# AQUAVISION AI 2.0

Underwater Computer Vision and Video Inspection Platform

## Overview

AQUAVISION AI 2.0 is a complete Python application for underwater image and video inspection,
leveraging pretrained deep learning models for image enhancement and object detection.

## Features

### Computer Vision Pipeline

- **Image Enhancement**: UDnet V1 - unsupervised underwater image enhancement
  - https://huggingface.co/Alzayats/UDnet
- **Object Detection**: FathomNet YOLOv8 - trash detection underwater
  - https://huggingface.co/FathomNet/trash-detector
- **Multi-object Tracking**: ByteTrack - consistent IDs across frames
- **Video Support**: MP4, AVI, MOV format processing
- **Frame Sampling**: Configurable sampling rate for performance

### Supported Input Formats

- Images: JPG, JPEG, PNG
- Videos: MP4, AVI, MOV

### Dashboard

Professional Streamlit-based interface with:

1. **Overview** - Project summary and status
2. **Image Inspection** - Single image enhancement and detection
3. **Video Inspection** - Full video processing pipeline
4. **Detection Results** - Detailed analytics and class breakdown
5. **Inspection History** - Processing history and records
6. **Download Reports** - PDF report generation

### Advanced Features

- Configurable confidence threshold
- Video progress indicator
- Original vs enhanced video comparison
- Object tracking IDs preservation
- Detection timeline visualization
- Human-review flags
- PDF report generation with analytics

## Project Structure

```
AQUAVISION_AI_2.0/
├── app.py                      # Main Streamlit application
├── enhancement.py              # UDnet V1 image enhancement
├── detector.py                 # FathomNet YOLOv8 object detection
├── video_processor.py          # Video processing pipeline
├── tracker.py                  # ByteTrack multi-object tracker
├── analytics.py                # Video analytics computation
├── report_generator.py         # PDF report generation
├── requirements.txt            # Python dependencies
├── third_party/
│   └── UDnet/                  # UDnet V1 model implementation
│       └── ... (UDnet source)
├── temp_downloads/             # Temporary files (auto-cleaned)
└── README.md                   # This file
```

## Installation

### 1. Clone or download this repository

```bash
git clone <your-repo-url>
cd AQUAVISION_AI_2.0
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
.\venv\Scripts\activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download pretrained models (automatic on first run)

The first time you run the application, models will be automatically downloaded from HuggingFace:

- **UDnet V1**: `weights/UDnet.pth` from `Alzayats/UDnet`
- **FathomNet YOLOv8**: `third_party/UDnet/.cache/models--FathomNet--trash-detector/...`

## Quick Start

### Run the Streamlit Dashboard

```bash
streamlit run app.py
```

### Run Smoke Test

```bash
python smoke_test.py
```

This downloads a sample image, runs UDnet enhancement, FathomNet detection,
and saves annotated output.

## Usage

### Image Inspection

1. Navigate to "Image Inspection" in the dashboard
2. Upload a JPG/PNG underwater image
3. View the enhanced result and detected objects with confidence scores

### Video Inspection

1. Navigate to "Video Inspection" in the dashboard
2. Upload an MP4/AVI/MOV underwater video
3. Configure frame sampling rate and confidence threshold
4. Start processing - view progress in real-time
5. Download the annotated video and PDF report

### Command Line

```bash
# Enhance a single image
python enhancement.py --input photo.jpg --output results/ --model v1

# Enhance a video
python enhancement.py --input dive.mp4 --output results/ --model v1

# Run smoke test
python smoke_test.py
```

## Configuration

### Frame Sampling

Process every Nth frame to reduce computational load. Set in the dashboard or
via `frame_sampling` parameter in `VideoProcessor`.

### Confidence Threshold

Filter detections by confidence. Default: 0.25. Configure in the dashboard or
via `conf_threshold` parameter in `detect()`.

### Device Selection

- `auto`: Use CPU if no GPU available, otherwise CUDA
- `cpu`: Force CPU computation
- `cuda` or `cuda:0`: Force GPU computation

## Requirements

See `requirements.txt` for the full dependency list.

Key dependencies:
- `torch>=2.0.0` - PyTorch for inference
- `ultralytics>=8.0.0` - YOLOv8 model interface
- `opencv-python>=4.10.0` - Image and video I/O
- `streamlit>=1.30.0` - Web dashboard

## Licenses

- **UDnet V1**: MIT License (Alzayats) - https://huggingface.co/Alzayats/UDnet
- **FathomNet YOLOv8**: See HuggingFace model page for license details
- **ByteTrack**: Apache 2.0 (or as specified by author)

## Development

### Build Order (as specified)

1. Verify UDnet inference on one image ✓
2. Verify FathomNet inference on one image ✓
3. Build image inspection ✓
4. Build video frame extraction ✓
5. Integrate video object detection ✓
6. Add ByteTrack ✓
7. Generate annotated video ✓
8. Build analytics dashboard (in progress)
9. Add PDF reports (in progress)
10. Test and document deployment

### Adding New Models

To integrate a new model:

1. Download weights from HuggingFace using `hf_hub_download`
2. Add model loading logic to `enhancement.py` or `detector.py`
3. Update `requirements.txt` with any new dependencies
4. Add dashboard sections as needed

## Deployment

### Local Deployment

```bash
# Start the dashboard
streamlit run app.py
```

### Streamlit Community Cloud

- RAM requirement: ~4GB minimum (both models loaded)
- CPU-only acceptable for moderate throughput
- Add `streamlit` to `.streamlit/config.toml` if needed

### Hugging Face Spaces

- Use the `gradio` or `streamlit` template
- Include `requirements.txt` with all dependencies
- Models are cached automatically on HF Spaces

## Acknowledgments

- UDnet V1 - Alzayats et al. for underwater image enhancement
- FathomNet trash detector - YOLOv8 model trained on FathomNet dataset
- ByteTrack - Multi-object tracking by association
- Ultralytics - YOLOv8 framework