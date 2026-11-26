"""Smoke test for AQUAVISION AI 2.0.

Downloads a sample underwater image from the web, runs UDnet V1 enhancement,
runs FathomNet YOLO detection, and saves the annotated output.
"""

import os
import sys
import urllib.request
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhancement import enhance, load_model, get_default_weights, pick_device
from detector import detect, load_model as load_detector


def download_sample_image(download_dir):
    """Download a sample underwater image from Unsplash (public domain friendly)."""
    # Try to download a sample underwater image
    urls = [
        'https://images.unsplash.com/photo-1509395176808-6cf888d3ada0?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80',
        'https://images.unsplash.com/photo-1516972612528-6629d8f9ba5e?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80',
    ]

    sample_path = None
    for url in urls:
        try:
            print(f'Trying to download sample from: {url}')
            filepath = os.path.join(download_dir, 'sample_underwater.jpg')
            urllib.request.urlretrieve(url, filepath)

            # Verify it's a valid image
            import cv2
            img = cv2.imread(filepath)
            if img is not None and img.size > 0:
                print(f'Successfully downloaded sample image: {filepath} ({img.shape[1]}x{img.shape[0]})')
                sample_path = filepath
                break
            else:
                os.remove(filepath)
                print(f'Downloaded file is not a valid image, trying next URL...')
        except Exception as e:
            print(f'Failed URL {url}: {e}')
            continue

    return sample_path


def run_smoke_test():
    """Run the full smoke test pipeline."""
    print('=' * 60)
    print('AQUAVISION AI 2.0 - Smoke Test')
    print('=' * 60)

    # Create temp directory
    download_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp_downloads')
    os.makedirs(download_dir, exist_ok=True)

    try:
        # Step 1: Download sample image
        print('\n[1/5] Downloading sample underwater image...')
        sample_image = download_sample_image(download_dir)
        if sample_image is None:
            print('ERROR: Could not download sample image. Using synthetic test image instead.')
            import numpy as np
            import cv2
            sample_image = os.path.join(download_dir, 'synthetic.jpg')
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            cv2.imwrite(sample_image, img)
            sample_image = sample_image
        else:
            print(f'Using sample image: {sample_image}')

        # Step 2: Load and run UDnet V1 enhancement
        print('\n[2/5] Loading UDnet V1 enhancement model...')
        weights_path = get_default_weights('v1')
        device = pick_device('auto')
        enhancement_model = load_model(weights_path, device)
        print(f'UDnet V1 loaded on {device}')

        print('\n[3/5] Running UDnet V1 enhancement...')
        import cv2
        original_bgr = cv2.imread(sample_image)
        if original_bgr is None:
            print('ERROR: Could not read sample image')
            return False

        enhanced_bgr = enhance(enhancement_model, original_bgr, device)
        print(f'Enhancement complete: {original_bgr.shape} -> {enhanced_bgr.shape}')

        # Save enhanced image
        enhanced_path = os.path.join(download_dir, 'enhanced.jpg')
        cv2.imwrite(enhanced_path, enhanced_bgr)
        print(f'Enhanced image saved to: {enhanced_path}')

        # Step 3: Run FathomNet YOLO detection
        print('\n[4/5] Loading FathomNet YOLOv8 detector...')
        detection_model = load_detector()
        print('FathomNet YOLOv8 detector loaded')

        print('\n[5/5] Running FathomNet detection on enhanced image...')
        detections = detect(detection_model, enhanced_bgr, conf_threshold=0.25)

        print(f'Detection complete: found {len(detections)} objects')
        for det in detections:
            bbox = det['bbox']
            conf = det['confidence']
            cls_name = det['class_name']
            print(f'  - {cls_name}: confidence={conf:.3f}, bbox={bbox}')

        # Step 4: Save annotated output
        print('\n[6/5] Saving annotated output...')
        annotated = enhanced_bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            track_id = det.get('track_id', 0)
            cls_name = det['class_name']
            conf = det['confidence']

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            label = f"ID:{track_id} {cls_name} {conf:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        annotated_path = os.path.join(download_dir, 'annotated.jpg')
        cv2.imwrite(annotated_path, annotated)
        print(f'Annotated output saved to: {annotated_path}')

        # Summary
        print('\n' + '=' * 60)
        print('SMOKE TEST COMPLETE')
        print('=' * 60)
        print(f'Original image:   {sample_image}')
        print(f'Enhanced image:   {enhanced_path}')
        print(f'Annotated output: {annotated_path}')
        print(f'Objects detected: {len(detections)}')
        for det in detections:
            print(f'  - {det["class_name"]} (ID:{det.get("track_id", 0)}) conf:{det["confidence"]:.3f}')
        print('=' * 60)

        return True

    except Exception as e:
        print(f'\nSMOKE TEST FAILED: {e}')
        import traceback
        traceback.print_exc()
        return False

    finally:
        # Cleanup
        if os.path.exists(download_dir):
            shutil.rmtree(download_dir, ignore_errors=True)


if __name__ == '__main__':
    success = run_smoke_test()
    sys.exit(0 if success else 1)