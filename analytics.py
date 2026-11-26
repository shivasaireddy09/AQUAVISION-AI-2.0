"""Video analytics and reporting for underwater inspection."""

import os
import json
from collections import Counter, defaultdict
import numpy as np


def compute_tracking_analytics(analytics_data):
    """Compute derived tracking analytics from processor output.

    Args:
        analytics_data: dict from VideoProcessor.process_video()

    Returns:
        dict with tracking metrics
    """
    total_frames = analytics_data['total_frames']
    analyzed_frames = analytics_data['analyzed_frames']
    unique_ids_overall = analytics_data['unique_ids_overall']
    unique_tracked_ids = analytics_data.get('unique_tracked_ids', unique_ids_overall)
    class_unique = analytics_data.get('class_unique_id_counts', {})
    avg_conf = analytics_data['average_confidence']
    detection_timestamps = analytics_data.get('detection_timestamps', [])

    # Detection rate per analyzed frame
    detection_rate = unique_ids_overall / analyzed_frames if analyzed_frames > 0 else 0.0

    # Time span of detections
    if detection_timestamps:
        first_frame = min(ts['frame'] for ts in detection_timestamps)
        last_frame = max(ts['frame'] for ts in detection_timestamps)
        time_span_frames = last_frame - first_frame + 1
    else:
        time_span_frames = 0

    # Frame span percentage
    frame_span_pct = (time_span_frames / total_frames * 100) if total_frames > 0 else 0.0

    # Class distribution
    class_dist = {}
    for k, v in class_unique.items():
        unique_for_class = v if isinstance(v, int) else len(v) if hasattr(v, '__len__') else 0
        class_dist[k] = {
            'unique_ids': unique_for_class,
            'percentage': (unique_for_class / unique_ids_overall * 100) if unique_ids_overall > 0 else 0,
        }

    # Temporal distribution - detections per frame interval
    temporal_bins = defaultdict(int)
    for ts in detection_timestamps:
        temporal_bins[ts['frame']] += 1

    # Compute FPS from frame times
    frame_times = analytics_data.get('frame_times', [])
    fps_values = []
    for i in range(1, len(frame_times)):
        diff = frame_times[i] - frame_times[i - 1]
        if diff > 0:
            fps_values.append(1.0 / diff)

    mean_fps = float(np.mean(fps_values)) if fps_values else 0.0
    median_fps = float(np.median(fps_values)) if fps_values else 0.0

    return {
        'detection_rate_per_frame': detection_rate,
        'time_span_frames': time_span_frames,
        'frame_span_percentage': frame_span_pct,
        'class_distribution': class_dist,
        'mean_processing_fps': mean_fps,
        'median_processing_fps': median_fps,
        'total_unique_objects': unique_ids_overall,
    }


def format_analytics_for_display(analytics_data):
    """Format analytics data for Streamlit dashboard display.

    Args:
        analytics_data: dict from VideoProcessor.process_video()

    Returns:
        dict with human-readable formatting
    """
    tracking = compute_tracking_analytics(analytics_data)

    # Format class counts
    class_counts = analytics_data.get('class_counts', {})
    class_unique_ids = analytics_data.get('class_unique_id_counts', {})

    formatted_classes = {}
    total_detections = analytics_data.get('total_detections', 0)
    for cls in sorted(set(list(class_counts.keys()) + list(class_unique_ids.keys()))):
        formatted_classes[cls] = {
            'total_detections': class_counts.get(cls, 0),
            'unique_ids': class_unique_ids.get(cls, 0),
            'percentage_of_total': (class_counts.get(cls, 0) / max(1, total_detections) * 100),
        }

    return {
        'total_frames': analytics_data.get('total_frames', 0),
        'analyzed_frames': analytics_data.get('analyzed_frames', 0),
        'processing_fps': analytics_data.get('processing_fps', 0),
        'mean_processing_fps': tracking['mean_processing_fps'],
        'unique_tracked_ids': analytics_data.get('unique_ids_overall', 0),
        'detection_rate_per_frame': tracking['detection_rate_per_frame'],
        'class_breakdown': formatted_classes,
        'average_confidence': analytics_data.get('average_confidence', 0),
        'time_span_percentage': tracking['frame_span_percentage'],
        'first_detection_frame': analytics_data.get('first_detection_frame', 0),
        'last_detection_frame': analytics_data.get('last_detection_frame', 0),
    }