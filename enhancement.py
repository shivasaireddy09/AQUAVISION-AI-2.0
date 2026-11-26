"""Underwater image enhancement using UDnet V1.

Extracted from third_party/UDnet Inference.py with a clean inference interface.
"""

import os
import sys
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "UDnet"))

from model_utils.UDnet import load_udnet


WEIGHTS = {
    'v1': ('weights/UDnet.pth',
           'https://huggingface.co/Alzayats/UDnet/resolve/main/UDnet.pth'),
}


def ensure_weights(path, url):
    if os.path.isfile(path):
        return
    print(f'Weights not found at {path}, downloading from {url} ...')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    try:
        import torch
        torch.hub.download_url_to_file(url, path)
    except Exception as e:
        sys.exit(f'Download failed ({e}).\nPlease download {os.path.basename(url)} manually from {url}\n'
                 f'and save it as {path}')


def pick_device(device='auto'):
    if device == 'cpu':
        return torch.device('cpu')
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def load_model(weights_path, device):
    model = load_udnet(weights_path, str(device))
    return model.to(device).eval()


@torch.no_grad()
def enhance(model, img_bgr, device):
    """Enhance a BGR image using UDnet V1.

    Args:
        model: loaded UDnet model
        img_bgr: numpy array HxWx3 in BGR order (OpenCV default)
        device: torch.device

    Returns:
        enhanced_bgr: numpy array HxWx3 in BGR order
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        out = model.enhance(x)
    enhanced_rgb = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    enhanced_bgr = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)
    return enhanced_bgr


def get_default_weights(model_type='v1'):
    """Get default weights path, downloading if needed."""
    weights_path, url = WEIGHTS[model_type]
    if not os.path.isfile(weights_path):
        ensure_weights(weights_path, url)
    return weights_path