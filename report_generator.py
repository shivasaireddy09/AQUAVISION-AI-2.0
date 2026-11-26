"""PDF report generation for inspection results.

Generates professional PDF reports with detection summaries, analytics,
and tracked object information.
"""

import os
try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False


class InspectionReport(FPDF):
    """Generate a PDF report for an underwater video inspection session."""

    HEADER_COLOR = (15, 32, 65)  # Deep navy
    ACCENT_COLOR = (33, 150, 243)  # Bright blue
    SUCCESS_GREEN = (39, 174, 96)
    WARNING_ORANGE = (230, 126, 34)
    TEXT_DARK = (33, 33, 33)
    TEXT_GRAY = (100, 100, 100)

    def __init__(self, title="Aquavision AI 2.0 Inspection Report"):
        super().__init__()
        self.title = title
        self.set_auto_page_break(auto=True, margin=20)
        self.add_page()

    def header(self):
        """Draw report header on each page."""
        self.set_fill_color(*self.HEADER_COLOR)
        self.rect(0, 0, 210, 12, 'F')
        self.set_font('Helvetica', 'B', 9)
        self.set_text_color(255, 255, 255)
        self.cell(0, 8, f'  {self.title}', 0, 1, 'L')
        self.set_draw_color(*self.ACCENT_COLOR)
        self.set_line_width(0.5)
        self.line(10, 14, 200, 14)
        self.ln(4)

    def footer(self):
        """Draw footer on each page."""
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(*self.TEXT_GRAY)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', 0, 0, 'C')

    def section_title(self, title, level=1):
        """Add a section title."""
        if level == 1:
            self.set_font('Helvetica', 'B', 14)
            self.set_text_color(*self.HEADER_COLOR)
            self.ln(6)
            self.cell(0, 8, title, 0, 1, 'L')
            self.set_draw_color(*self.ACCENT_COLOR)
            self.set_line_width(0.3)
            self.line(10, self.get_y(), 200, self.get_y())
            self.ln(4)
        elif level == 2:
            self.set_font('Helvetica', 'B', 12)
            self.set_text_color(*self.ACCENT_COLOR)
            self.ln(4)
            self.cell(0, 7, title, 0, 1, 'L')
            self.ln(2)
        elif level == 3:
            self.set_font('Helvetica', 'BI', 11)
            self.set_text_color(*self.TEXT_DARK)
            self.ln(3)
            self.cell(0, 6, title, 0, 1, 'L')
            self.ln(1)

    def table_row(self, cells, widths, bold=False, fill=False):
        """Add a table row."""
        self.set_font('Helvetica', 'B' if bold else '', 9)
        if fill:
            self.set_fill_color(230, 240, 250)
        else:
            self.set_fill_color(255, 255, 255)

        max_h = 7
        for i, (cell, w) in enumerate(zip(cells, widths)):
            self.cell(w, max_h, str(cell), 1, 0, 'L', fill)

        self.ln()

    def add_detection_table(self, class_breakdown):
        """Add a detection class summary table."""
        self.section_title('Detection Summary', level=2)

        if not class_breakdown:
            self.set_font('Helvetica', 'I', 10)
            self.set_text_color(*self.TEXT_GRAY)
            self.cell(0, 7, 'No detections recorded.', 0, 1, 'L')
            return

        # Table header
        widths = [8, 55, 40, 40, 47]  # % unique, class name, total, unique, %
        headers = ['Unique ID', 'Class Name', 'Total Detections', 'Unique IDs', '% of Total']

        self.table_row(headers, widths, bold=True, fill=True)

        total_all = sum(c.get('total_detections', 0) for c in class_breakdown.values())

        for cls, data in sorted(class_breakdown.items(), key=lambda x: x[1].get('total_detections', 0), reverse=True):
            unique_pct = (data.get('unique_ids', 0) / max(1, total_all) * 100) if total_all > 0 else 0
            total_pct = (data.get('total_detections', 0) / max(1, total_all) * 100) if total_all > 0 else 0
            row = [
                data.get('unique_ids', 0),
                cls,
                data.get('total_detections', 0),
                data.get('unique_ids', 0),
                f"{total_pct:.1f}%",
            ]
            self.table_row(row, widths, fill=False)

        self.ln(4)

    def add_analytics_summary(self, analytics):
        """Add an analytics summary section."""
        self.section_title('Video Analytics', level=2)

        # Total frames
        self.set_font('Helvetica', '', 10)
        self.set_text_color(*self.TEXT_DARK)
        rows = [
            ['Total Frames', str(analytics.get('total_frames', 'N/A'))],
            ['Analyzed Frames', str(analytics.get('analyzed_frames', 'N/A'))],
            ['Processing FPS', f"{analytics.get('processing_fps', 0):.2f}"],
            ['Mean Processing FPS', f"{analytics.get('mean_processing_fps', 0):.2f}"],
            ['Unique Tracked IDs', str(analytics.get('unique_tracked_ids', 0))],
            ['Average Confidence', f"{analytics.get('average_confidence', 0):.3f}"],
            ['Time Span %', f"{analytics.get('time_span_percentage', 0):.1f}%"],
            ['First Detection Frame', str(analytics.get('first_detection_frame', 'N/A'))],
            ['Last Detection Frame', str(analytics.get('last_detection_frame', 'N/A'))],
        ]

        col1_w = 50
        col2_w = 150
        for label, value in rows:
            self.set_font('Helvetica', 'B' if 'FPS' not in label and 'Span' not in label and 'Frame' not in label else '', 10)
            self.cell(col1_w, 7, label, 0, 0, 'L')
            self.set_font('Helvetica', '', 10)
            self.cell(col2_w, 7, value, 0, 1, 'L')

        self.ln(4)

    def add_class_breakdown(self, class_breakdown):
        """Add per-class breakdown."""
        self.section_title('Class Breakdown', level=2)

        if not class_breakdown:
            self.set_font('Helvetica', 'I', 10)
            self.set_text_color(*self.TEXT_GRAY)
            self.cell(0, 7, 'No class breakdown available.', 0, 1, 'L')
            return

        widths = [40, 70, 40, 40]
        headers = ['Class Name', 'Unique IDs', 'Total Detections', '% of Total']

        self.table_row(headers, widths, bold=True, fill=True)

        for cls, data in sorted(class_breakdown.items(), key=lambda x: x[1].get('total_detections', 0), reverse=True):
            total_pct = (data.get('total_detections', 0) / max(1, 100) * 100)
            row = [
                cls,
                str(data.get('unique_ids', 0)),
                str(data.get('total_detections', 0)),
                f"{total_pct:.1f}%",
            ]
            self.table_row(row, widths, fill=False)

        self.ln(4)

    def add_tracking_info(self, unique_ids, detection_rate, frame_span_pct):
        """Add tracking-specific information."""
        self.section_title('Object Tracking', level=2)

        rows = [
            ['Unique Tracked Objects', str(unique_ids)],
            ['Detection Rate (per frame)', f"{detection_rate:.3f}"],
            ['Object Presence Span', f"{frame_span_pct:.1f}% of video"],
        ]

        col1_w = 80
        col2_w = 120
        for label, value in rows:
            self.set_font('Helvetica', 'B', 10)
            self.cell(col1_w, 7, label, 0, 0, 'L')
            self.set_font('Helvetica', '', 10)
            self.cell(col2_w, 7, value, 0, 1, 'L')

        self.ln(4)

    def generate(self, output_path, analytics_data, class_breakdown=None,
                 unique_ids=0, detection_rate=0.0, frame_span_pct=0.0):
        """Generate the full PDF report.

        Args:
            output_path: path to write the PDF file
            analytics_data: dict from format_analytics_for_display
            class_breakdown: dict of class -> {unique_ids, total_detections}
            unique_ids: total unique tracked IDs
            detection_rate: detection rate per frame
            frame_span_pct: time span as percentage of video
        """
        self.add_page()
        self.set_font('Helvetica', 'B', 16)
        self.set_text_color(*self.HEADER_COLOR)
        self.cell(0, 12, self.title, 0, 1, 'C')
        self.ln(4)

        self.add_analytics_summary(analytics_data)
        self.ln(2)

        if class_breakdown is not None:
            self.add_detection_table(class_breakdown)

        self.add_tracking_info(unique_ids, detection_rate, frame_span_pct)

        # Add timestamp and version
        self.set_y(-20)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(*self.TEXT_GRAY)
        self.cell(0, 5, f'Aquavision AI 2.0  |  Generated: {__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 0, 0, 'C')

        self.output(output_path)


def generate_pdf_report(output_path, analytics_data, class_breakdown=None,
                        unique_ids=0, detection_rate=0.0, frame_span_pct=0.0):
    """Convenience function to generate a PDF report.

    Args:
        output_path: path where PDF will be saved
        analytics_data: formatted analytics dict
        class_breakdown: per-class breakdown dict
        unique_ids: total unique tracked IDs
        detection_rate: detection rate per frame
        frame_span_pct: time span percentage
    """
    if not HAS_FPDF:
        raise ImportError(
            "fpdf2 is required for PDF report generation. "
            "Install with: pip install fpdf2"
        )

    report = InspectionReport(title="Aquavision AI 2.0 - Inspection Report")
    report.generate(
        output_path=output_path,
        analytics_data=analytics_data,
        class_breakdown=class_breakdown,
        unique_ids=unique_ids,
        detection_rate=detection_rate,
        frame_span_pct=frame_span_pct,
    )