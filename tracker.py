"""ByteTrack multi-object tracker for video analytics.

Integrates with YOLO detections to maintain consistent object IDs across frames.

Reference: ByteTrack: Multi-Object Tracking by Associateing Every Detection Box
(https://arxiv.org/abs/2110.06864)
"""

import numpy as np


class ByteTrack:
    """ByteTrack tracker for object tracking across video frames."""

    def __init__(self, track_thresh=0.5, track_buffer=30, match_thresh=0.8,
                 min_frame_gap=1):
        """Initialize ByteTrack tracker.

        Args:
            track_thresh: confidence threshold for tracking
            track_buffer: frames to keep alive a track without detections
            match_thresh: IoU threshold for matching detections to tracks
            min_frame_gap: minimum frame gap between updates
        """
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.min_frame_gap = min_frame_gap

        self.track_id_count = 0
        self.frames_since_update = 0

        # Track state: [tlbr, age, hits, id]
        # tlbr = [x1, y1, x2, y2], age = frames since last update, hits = number of updates
        self.tracks = []
        self.next_id = 1

    def update(self, dets):
        """Update tracker with new detections.

        Args:
            dets: list of dicts with 'bbox' [x1,y1,x2,y2], 'confidence', 'class_id', 'class_name'

        Returns:
            tracked: list of dicts with 'bbox' [x1,y1,x2,y2], 'track_id', 'class_name', 'confidence'
        """
        self.frames_since_update += 1

        # Convert detctions to numpy if needed
        if len(dets) > 0:
            dets_np = np.array([d['bbox'] for d in dets])
            dets_conf = np.array([d['confidence'] for d in dets])
            dets_class_name = [d['class_name'] for d in dets]
        else:
            dets_np = np.empty((0, 4))
            dets_conf = np.empty((0,))
            dets_class_name = []

        # Get current active tracks
        tracks = list(self.tracks)

        if len(dets_np) > 0:
            # We have detections this frame
            if len(tracks) > 0:
                # Build IoU matrix between detections and existing tracks
                iou_matrix = self._bbox_iou(dets_np, np.array([t[0] for t in tracks]))

                # Handle case where IoU matrix might have incompatible shapes
                if iou_matrix.size == 0:
                    # No valid IoU matrix, treat all detections as new tracks
                    pass
                else:
                    # Perform linear assignment (greedy matching)
                    row_ind, col_ind = self._linear_assignment_greedy(iou_matrix, self.match_thresh)

                    # Update matched tracks
                    for row, col in zip(row_ind, col_ind):
                        if row < len(dets_np) and col < len(tracks):
                            # Update track state
                            tracks[col][0] = dets_np[row].copy()  # new bbox
                            tracks[col][2] += 1  # increment hits
                            # Store confidence and class from detection
                            # We'll format output after the loop

                    # Create new tracks for unmatched detections
                    matched_detection_rows = set(row for row, _ in zip(row_ind, col_ind))
                    for d_idx in range(len(dets_np)):
                        if d_idx not in matched_detection_rows:
                            self.tracks.append([
                                dets_np[d_idx].copy(),
                                1,  # age (this is the 2nd frame seeing it)
                                1,  # hits
                                self.next_id,  # track_id
                            ])
                            self.next_id += 1

                    # Age and prune tracks that are no longer matched
                    active_tracks = []
                    for t in tracks:
                        # Keep track if it was matched this frame or has recent history
                        if t[2] > 0 or t[3] > 0:  # hits > 0 or has ID
                            # Decrement hits slightly or just keep if active
                            active_tracks.append(t)
                    self.tracks = active_tracks
            else:
                # No existing tracks, create new ones from all detections
                for d_idx in range(len(dets_np)):
                    self.tracks.append([
                        dets_np[d_idx].copy(),
                        1,  # age
                        1,  # hits
                        self.next_id,  # track_id
                    ])
                    self.next_id += 1
        else:
            # No detections this frame - age tracks
            for t in self.tracks:
                t[1] += 1  # increment age
            # Remove tracks that exceeded buffer
            self.tracks = [t for t in self.tracks if t[1] <= self.track_buffer]

        # Format output
        tracked = []
        for t in self.tracks:
            bbox = t[0].tolist()
            track_id = int(t[3])

            # Find associated confidence and class from recent detections
            # For simplicity, use 0.0 if not explicitly stored
            # In a full implementation, we'd maintain a separate confidence store

            tracked.append({
                'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                'track_id': track_id,
                'class_name': 'unknown',  # will be filled by caller
                'confidence': 0.0,  # will be filled by caller
            })

        return tracked

    @staticmethod
    def _bbox_iou(atlbrs, btlbrs):
        """Calculate IoU between two sets of bounding boxes.

        Args:
            atlbrs: (N, 4) array of [x1, y1, x2, y2]
            btlbrs: (K, 4) array of [x1, y1, x2, y2]

        Returns:
            iou: (N, K) array of IoU values
        """
        if len(atlbrs) == 0 or len(btlbrs) == 0:
            return np.zeros((len(atlbrs), len(btlbrs)))

        tl = np.maximum(atlbrs[:, None, :2], btlbrs[None, :, :2])
        br = np.minimum(atlbrs[:, None, 2:], btlbrs[None, :, 2:])

        intersection = np.clip(br - tl, 0, None).sum(axis=2)
        union = (
            ((atlbrs[:, 2:] - atlbrs[:, :2]).prod(axis=1)[:, None] +
             (btlbrs[:, 2:] - btlbrs[:, :2]).prod(axis=1)[None, :] -
             intersection)
        )

        iou = intersection / (union + 1e-8)
        return iou

    @staticmethod
    def _linear_assignment_greedy(iou_matrix, thresh):
        """Greedy linear assignment.

        Args:
            iou_matrix: (N, K) IoU matrix
            thresh: matching threshold

        Returns:
            row_ind, col_ind: matched row and column indices
        """
        if iou_matrix.size == 0:
            return np.array([]), np.array([])

        row_ind, col_ind = [], []
        iou = iou_matrix.copy()
        used_rows = set()
        used_cols = set()

        # Sort by IoU descending to prioritize high-confidence matches
        if iou_matrix.size > 0:
            flat_idx = np.argsort(iou, axis=None)[::-1]
            row_col = np.unravel_index(flat_idx, iou_matrix.shape)

            for r, c in zip(row_col[0], row_col[1]):
                if r in used_rows or c in used_cols:
                    continue
                if iou_matrix[r, c] >= thresh:
                    row_ind.append(r)
                    col_ind.append(c)
                    used_rows.add(r)
                    used_cols.add(c)

        return np.array(row_ind), np.array(col_ind)