"""Video processing pipeline for underwater video inspection.

Handles frame extraction, enhancement, object detection, and video writing.
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "UDnet"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhancement import enhance, get_default_weights, load_model
from detector import detect, load_model as load_detector
from tracker import ByteTrack


class VideoProcessor:
    """Process underwater videos frame-by-frame with enhancement and detection."""

    def __init__(self,
                 enhancement_model_type='v1',
                 enhancement_device='auto',
                 detection_conf=0.25,
                 detection_device='auto',
                 frame_sampling=1,
                 use_enhancement=True):
        """Initialize video processor.

        Args:
            enhancement_model_type: 'v1' or 'v2' for UDnet
            enhancement_device: device for enhancement ('cpu' or 'auto')
            detection_conf: confidence threshold for YOLO detection
            detection_device: device for YOLO inference
            frame_sampling: process every Nth frame (1 = all frames)
            use_enhancement: whether to apply UDnet enhancement
        """
        self.frame_sampling = frame_sampling
        self.use_enhancement = use_enhancement
        self.enhancement_device = enhancement_device
        self.detection_conf = detection_conf

        # Load enhancement model
        weights_path = get_default_weights(enhancement_model_type)
        self.enhancement_device_obj = pick_device(enhancement_device)
        self.enhancement_model = load_model(weights_path, self.enhancement_device_obj)

        # Load detection model
        self.detection_model = load_detector()
        self.detection_device = pick_device(detection_device)

        # Initialize tracker
        self.tracker = ByteTrack(
            track_thresh=0.5,
            track_buffer=30,
            match_thresh=0.8,
        )

    def process_frame(self, frame_bgr, frame_idx):
        """Process a single frame: enhance (optional) and detect objects.

        Args:
            frame_bgr: numpy array HxWx3 in BGR order
            frame_idx: frame index (for sampling)

        Returns:
            dict with 'enhanced' (BGR), 'detections' (list), 'tracked' (list)
        """
        result = {
            'frame_idx': frame_idx,
            'enhanced': None,
            'detections': [],
            'tracked': [],
        }

        # Apply enhancement on sampled frames only
        if self.use_enhancement and frame_idx % self.frame_sampling == 0:
            try:
                result['enhanced'] = enhance(
                    self.enhancement_model, frame_bgr, self.enhancement_device_obj
                )
            except Exception as e:
                print(f"  Enhancement error on frame {frame_idx}: {e}")
                result['enhanced'] = frame_bgr
        else:
            result['enhanced'] = frame_bgr

        # Run detection on sampled frames
        if frame_idx % self.frame_sampling == 0:
            try:
                result['detections'] = detect(
                    self.detection_model, result['enhanced'],
                    conf_threshold=self.detection_conf,
                    device=self.detection_device,
                )
            except Exception as e:
                print(f"  Detection error on frame {frame_idx}: {e}")
                result['detections'] = []
        else:
            # On unsampled frames, use previous detections (simple forward)
            result['detections'] = []

        # Run tracking
        result['tracked'] = self.tracker.update(result['detections'])

        return result

    def process_video(self, video_path, output_path=None, progress_callback=None):
        """Process an entire video file.

        Args:
            video_path: path to input video
            output_path: path to write annotated output video (None = no output)
            progress_callback: callback(progress_pct, frame_info) for UI updates

        Returns:
            dict with analytics results
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # Output video writer
        out = None
        if output_path:
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Analytics tracking
        frame_idx = 0
        analyzed_frames = 0
        total_detections = 0
        class_counts = {}
        all_track_ids = set()
        detection_timestamps = []  # frame_idx -> list of (class_name, confidence, track_id)
        frame_times = []  # processing time per frame
        last_save_time = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            start_time = cv2.getTickCountCount()

            # Process frame
            result = self.process_frame(frame, frame_idx)

            elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
            frame_times.append(elapsed)

            # Track analytics
            analyzed_frames += 1
            total_detections += len(result['tracked'])

            for det in result['tracked']:
                class_name = det['class_name']
                track_id = det['track_id']
                confidence = det['confidence']

                class_counts[class_name] = class_counts.get(class_name, 0) + 1
                all_track_ids.add(track_id)

                detection_timestamps.append({
                    'frame': frame_idx,
                    'class': class_name,
                    'track_id': track_id,
                    'confidence': confidence,
                })

            # Write output frame if requested
            if out is not None:
                # Draw tracked boxes on the enhanced frame
                output_frame = result['enhanced'].copy()
                for det in result['tracked']:
                    x1, y1, x2, y2 = det['bbox']
                    track_id = det['track_id']
                    class_name = det['class_name']
                    conf = det['confidence']

                    # Draw bounding box
                    cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Draw label
                    label = f"ID:{track_id} {class_name} {conf:.2f}"
                    cv2.putText(output_frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                out.write(output_frame)

            frame_idx += 1

            if progress_callback and frame_idx % 10 == 0:
                progress = min(100, int(frame_idx / total_frames * 100))
                progress_callback(progress, {
                    'frame': frame_idx,
                    'total': total_frames,
                    'analyzed': analyzed_frames,
                    'detections': total_detections,
                })

        # Release resources
        cap.release()
        if out is not None:
            out.release()

        # Compute final analytics
        processing_fps = analyzed_frames / sum(frame_times) if frame_times else 0
        unique_tracked_ids = len(all_track_ids)

        # Dedup track IDs across frames (count unique IDs only)
        unique_ids_overall = len(set(
            ts['track_id'] for ts in detection_timestamps
        ))

        # Detection counts by class (using unique track IDs per class)
        class_unique_ids = {}
        class_seen_ids = {}
        for det in detection_timestamps:
            cn = det['class']
            tid = det['track_id']
            if cn not in class_unique_ids:
                class_unique_ids[cn] = set()
            class_unique_ids[cn].add(tid)

        for cn, ids in class_unique_ids.items():
            class_seen_ids[cn] = len(ids)

        # Average confidence
        avg_conf = float(
            np.mean([ts['confidence'] for ts in detection_timestamps])
        ) if detection_timestamps else 0.0

        # Detection timestamps summary
        first_frame = min(ts['frame'] for ts in detection_timestamps) if detection_timestamps else 0
        last_frame = max(ts['frame'] for ts in detection_timestamps) if detection_timestamps else 0

        analytics = {
            'total_frames': total_frames,
            'analyzed_frames': analyzed_frames,
            'processing_fps': processing_fps,
            'total_detections': total_detections,
            'unique_tracked_ids': unique_tracked_ids,
            'unique_ids_overall': unique_ids_overall,
            'class_counts': class_counts,
            'class_unique_id_counts': class_seen_ids,
            'detection_timestamps': detection_timestamps,
            'average_confidence': avg_conf,
            'first_detection_frame': first_frame,
            'last_detection_frame': last_frame,
            'frame_times': frame_times,
        }

        return analytics