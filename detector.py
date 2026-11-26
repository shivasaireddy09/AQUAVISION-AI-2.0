"""FathomNet trash detection using YOLOv8.

Wraps the ultralytics YOLO model for object detection on enhanced underwater images.
"""

import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "UDnet"))

from ultralytics import YOLO


MODEL_FILE = 'trash_mbari_09072023_640imgsz_50epochs_yolov8.pt'


def get_model_path(cache_dir='.cache'):
    """Locate the FathomNet YOLOv8 model file in the HuggingFace cache."""
    import glob
    patterns = [
        os.path.join(cache_dir, 'models--FathomNet--trash-detector',
                     'snapshots', '*/trash_mbari_09072023_640imgsz_50epochs_yolov8.pt'),
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"FathomNet YOLOv8 model not found. "
        f"Expected at patterns: {patterns}"
    )


def load_model(cache_dir='.cache'):
    """Load the FathomNet trash-detector YOLOv8 model."""
    model_path = get_model_path(cache_dir)
    print(f'Loading FathomNet YOLOv8 model from: {model_path}')
    model = YOLO(model_path)
    return model


@torch.no_grad()
def detect(model, img_bgr, conf_threshold=0.25, device='cpu'):
    """Run FathomNet YOLOv8 detection on a BGR image.

    Args:
        model: loaded YOLOv8 model
        img_bgr: numpy array HxWx3 in BGR order
        conf_threshold: confidence threshold for detections
        device: computation device ('cpu' or 'cuda')

    Returns:
        detections: list of dicts with keys 'bbox' [x1,y1,x2,y2], 'confidence', 'class_id', 'class_name'
    """
    results = model(img_bgr, conf=conf_threshold, verbose=False)
    detections = []

    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu())
            cls_id = int(box.cls[0].cpu())
            class_name = model.names[cls_id]

            detections.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': conf,
                'class_id': cls_id,
                'class_name': class_name,
            })

    return detections