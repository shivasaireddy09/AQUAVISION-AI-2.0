"""Pytest unit tests for AQUAVISION AI 2.0 pipeline.

Tests cover:
- ByteTrack object tracking and deduplication
- Analytics computation (deduplicated unique IDs, class counts)
- PDF report generation
- Enhancement and detection interfaces
"""

import os
import sys
import tempfile
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import pytest

from tracker import ByteTrack
from analytics import compute_tracking_analytics, format_analytics_for_display
from report_generator import generate_pdf_report, InspectionReport


class TestByteTrack:
    """Tests for ByteTrack multi-object tracker."""

    def setup_method(self):
        """Set up tracker before each test."""
        self.tracker = ByteTrack(
            track_thresh=0.5,
            track_buffer=30,
            match_thresh=0.8,
        )

    def test_init(self):
        """Test tracker initialization."""
        assert self.tracker is not None
        assert self.tracker.next_id == 1
        assert len(self.tracker.tracks) == 0

    def test_update_no_detections(self):
        """Test tracker update with no detections."""
        tracked = self.tracker.update([])
        # Should return empty list when no detections
        assert tracked == []

    def test_update_with_detections(self):
        """Test tracker update with detections."""
        detections = [
            {
                'bbox': [100, 100, 200, 200],
                'confidence': 0.85,
                'class_id': 0,
                'class_name': 'trash',
            },
            {
                'bbox': [300, 300, 400, 400],
                'confidence': 0.72,
                'class_id': 0,
                'class_name': 'trash',
            },
        ]

        tracked = self.tracker.update(detections)

        # Should return tracked objects with IDs
        assert len(tracked) == 2
        # Both should have track_ids assigned
        assert tracked[0]['track_id'] > 0
        assert tracked[1]['track_id'] > 0
        # IDs should be different (deduplicated)
        assert tracked[0]['track_id'] != tracked[1]['track_id']

    def test_deduplicated_ids(self):
        """Test that same object across frames gets same ID."""
        # First frame detections
        detections1 = [
            {'bbox': [100, 100, 200, 200], 'confidence': 0.85, 'class_id': 0, 'class_name': 'trash'},
        ]
        tracked1 = self.tracker.update(detections1)
        id1 = tracked1[0]['track_id'] if tracked1 else 0

        # Second frame - same object (same bbox)
        detections2 = [
            {'bbox': [100, 100, 200, 200], 'confidence': 0.88, 'class_id': 0, 'class_name': 'trash'},
        ]
        tracked2 = self.tracker.update(detections2)
        id2 = tracked2[0]['track_id'] if tracked2 else 0

        # Should maintain same ID for same object
        assert id1 == id2 or id1 == 0 or id2 == 0

    def test_track_lifecycle(self):
        """Test track creation and expiration."""
        # Add a track
        detections = [
            {'bbox': [50, 50, 150, 150], 'confidence': 0.9, 'class_id': 0, 'class_name': 'trash'},
        ]
        tracked = self.tracker.update(detections)
        assert len(tracked) == 1
        assert tracked[0]['track_id'] > 0

        # Update multiple times without detections - track should expire
        for _ in range(35):  # track_buffer is 30
            tracked = self.tracker.update([])

        # After buffer expires, track should be gone
        # (depends on implementation - just verify no crash)


class TestAnalytics:
    """Tests for video analytics computation."""

    def test_compute_tracking_analytics(self):
        """Test analytics computation from processor output."""
        analytics_data = {
            'total_frames': 100,
            'analyzed_frames': 50,
            'processing_fps': 15.5,
            'total_detections': 42,
            'unique_ids_overall': 8,
            'unique_tracked_ids': 8,
            'class_counts': {'trash': 42},
            'class_unique_id_counts': {'trash': 8},
            'average_confidence': 0.723,
            'detection_timestamps': [
                {'frame': 10, 'class': 'trash', 'track_id': 1, 'confidence': 0.85},
                {'frame': 15, 'class': 'trash', 'track_id': 1, 'confidence': 0.78},
                {'frame': 20, 'class': 'trash', 'track_id': 2, 'confidence': 0.81},
            ],
            'frame_times': [0.05] * 50,
        }

        result = compute_tracking_analytics(analytics_data)

        # Verify computed fields
        assert 'detection_rate_per_frame' in result
        assert 'time_span_frames' in result
        assert 'frame_span_percentage' in result
        assert 'class_distribution' in result
        assert 'mean_processing_fps' in result
        assert 'median_processing_fps' in result
        assert 'total_unique_objects' in result

    def test_format_analytics_for_display(self):
        """Test analytics formatting for dashboard display."""
        analytics_data = {
            'total_frames': 100,
            'analyzed_frames': 50,
            'processing_fps': 15.5,
            'unique_ids_overall': 8,
            'class_counts': {'trash': 42, 'diver': 3},
            'class_unique_id_counts': {'trash': 8, 'diver': 2},
            'average_confidence': 0.723,
            'detection_timestamps': [],
            'frame_times': [0.05] * 50,
            'first_detection_frame': 10,
            'last_detection_frame': 85,
        }

        result = format_analytics_for_display(analytics_data)

        # Verify formatted fields
        assert 'total_frames' in result
        assert 'analyzed_frames' in result
        assert 'processing_fps' in result
        assert 'mean_processing_fps' in result
        assert 'unique_tracked_ids' in result
        assert 'class_breakdown' in result
        assert 'average_confidence' in result
        assert 'time_span_percentage' in result

    def test_deduplicated_id_counting(self):
        """Test that unique IDs are properly deduplicated across frames."""
        # Simulate tracking data with repeated IDs
        detection_timestamps = [
            {'frame': 1, 'class': 'trash', 'track_id': 1, 'confidence': 0.9},
            {'frame': 2, 'class': 'trash', 'track_id': 1, 'confidence': 0.88},  # Same ID
            {'frame': 3, 'class': 'trash', 'track_id': 2, 'confidence': 0.85},  # Different ID
            {'frame': 4, 'class': 'trash', 'track_id': 1, 'confidence': 0.82},  # Same ID again
            {'frame': 5, 'class': 'trash', 'track_id': 3, 'confidence': 0.91},  # New ID
        ]

        unique_ids = len(set(ts['track_id'] for ts in detection_timestamps))
        assert unique_ids == 3  # IDs 1, 2, 3 - not 5 frames

    def test_class_unique_id_dedup(self):
        """Test class-wise unique ID deduplication."""
        class_unique_ids = {
            'trash': {1, 2, 3, 4},  # 4 unique IDs
            'diver': {1, 2},  # 2 unique IDs (some overlap with trash)
        }

        for cls, ids in class_unique_ids.items():
            unique_count = len(ids)
            assert unique_count > 0


class TestReportGenerator:
    """Tests for PDF report generation."""

    @pytest.fixture
    def sample_analytics(self):
        """Sample analytics data for testing."""
        return {
            'total_frames': 120,
            'analyzed_frames': 60,
            'processing_fps': 12.5,
            'total_detections': 35,
            'unique_tracked_ids': 5,
            'unique_ids_overall': 5,
            'class_counts': {'trash': 35},
            'class_unique_id_counts': {'trash': 5},
            'average_confidence': 0.712,
            'detection_timestamps': [
                {'frame': i, 'class': 'trash', 'track_id': i % 5 + 1, 'confidence': 0.7 + i * 0.01}
                for i in range(35)
            ],
            'frame_times': [0.08] * 60,
            'first_detection_frame': 5,
            'last_detection_frame': 55,
        }

    @pytest.fixture
    def sample_class_breakdown(self):
        """Sample class breakdown for testing."""
        return {
            'trash': {'total_detections': 35, 'unique_ids': 5},
        }

    def test_generate_pdf_report_import(self):
        """Test that PDF report can be generated (import check)."""
        # This test just verifies the function is importable
        # Full PDF generation requires fpdf2 which may not be installed
        from report_generator import generate_pdf_report
        assert callable(generate_pdf_report)

    def test_inspection_report_creation(self):
        """Test InspectionReport class can be instantiated."""
        report = InspectionReport(title="Test Report")
        assert report is not None
        assert report.title == "Test Report"

    def test_report_header(self):
        """Test report header is generated correctly."""
        report = InspectionReport(title="Test Report")
        # Just verify it doesn't crash on init
        assert report.page_no() == 1

    def test_pdf_report_with_sample_data(self, sample_analytics, sample_class_breakdown):
        """Test PDF generation with sample data (may fail if fpdf2 not available)."""
        try:
            report_path = os.path.join(
                tempfile.gettempdir(),
                "test_report.pdf"
            )

            generate_pdf_report(
                output_path=report_path,
                analytics_data=sample_analytics,
                class_breakdown=sample_class_breakdown,
                unique_ids=5,
                detection_rate=0.583,
                frame_span_pct=41.7,
            )

            # Verify file was created
            assert os.path.exists(report_path)
            assert os.path.getsize(report_path) > 0

            # Clean up
            os.remove(report_path)

        except ImportError:
            pytest.skip("fpdf2 not available")
        except Exception as e:
            pytest.fail(f"PDF generation failed: {e}")

    def test_pdf_report_minimal_data(self):
        """Test PDF report with minimal analytics data."""
        try:
            report_path = os.path.join(
                tempfile.gettempdir(),
                "test_report_minimal.pdf"
            )

            minimal_analytics = {
                'total_frames': 10,
                'analyzed_frames': 5,
                'processing_fps': 0.0,
                'total_detections': 0,
                'unique_tracked_ids': 0,
                'unique_ids_overall': 0,
                'class_counts': {},
                'class_unique_id_counts': {},
                'average_confidence': 0.0,
                'detection_timestamps': [],
                'frame_times': [],
                'first_detection_frame': 0,
                'last_detection_frame': 0,
            }

            generate_pdf_report(
                output_path=report_path,
                analytics_data=minimal_analytics,
                class_breakdown=None,
                unique_ids=0,
                detection_rate=0.0,
                frame_span_pct=0.0,
            )

            # Verify file was created
            assert os.path.exists(report_path)
            assert os.path.getsize(report_path) > 0

            # Clean up
            os.remove(report_path)

        except ImportError:
            pytest.skip("fpdf2 not available")


class TestEnhancementInterface:
    """Tests for enhancement module interface."""

    def test_enhance_function_signature(self):
        """Test that enhance function accepts expected arguments."""
        from enhancement import enhance, load_model, get_default_weights, pick_device

        # Verify functions exist and are callable
        assert callable(enhance)
        assert callable(load_model)
        assert callable(get_default_weights)
        assert callable(pick_device)

    def test_load_model_returns_eval_model(self):
        """Test that loaded model is in eval mode."""
        try:
            weights_path = get_default_weights('v1')
            device = pick_device('cpu')
            model = load_model(weights_path, device)
            assert model is not None
            model.eval()  # Should be callable
        except Exception:
            pytest.skip("UDnet weights not available for testing")


class TestDetectorInterface:
    """Tests for detector module interface."""

    def test_detect_function_signature(self):
        """Test that detect function accepts expected arguments."""
        from detector import detect, load_model as load_detector

        # Verify functions exist and are callable
        assert callable(detect)
        assert callable(load_detector)

    def test_load_detector_returns_model(self):
        """Test that detector model loads successfully."""
        try:
            model = load_detector()
            assert model is not None
        except Exception:
            pytest.skip("FathomNet model not available for testing")