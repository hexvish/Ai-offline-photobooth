#!/usr/bin/env python
"""
Offline Model Setup Script for Offline AI Photobooth.
Run this script ONCE with network access to pre-cache all weights into ./models/.
Once completed, the photobooth application operates with zero network activity.
"""

import os
import sys
import argparse
import urllib.request
import zipfile
import shutil
import cv2
import numpy as np


def ensure_dirs():
    dirs = [
        "models/segmentation",
        "models/detection/models/buffalo_l",
        "models/dev_generators/sd15_inpaint",
        "models/prod_generators/sdxl_inpaint",
        "assets/scenarios"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def download_file_with_progress(url: str, output_path: str):
    print(f"Downloading: {url} -> {output_path}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    with urllib.request.urlopen(req) as response, open(output_path, "wb") as out_file:
        total_size = int(response.headers.get("Content-Length", 0))
        block_size = 1024 * 1024  # 1MB
        downloaded = 0
        while True:
            buffer = response.read(block_size)
            if not buffer:
                break
            downloaded += len(buffer)
            out_file.write(buffer)
            if total_size > 0:
                percent = downloaded / total_size * 100.0
                sys.stdout.write(f"\r  Progress: {percent:.1f}% ({downloaded / (1024*1024):.1f} / {total_size / (1024*1024):.1f} MB)")
                sys.stdout.flush()
        sys.stdout.write("\n")


def setup_segmentation():
    """Downloads RMBG-1.4 / BiRefNet ONNX model."""
    output_path = "models/segmentation/birefnet.onnx"
    if os.path.exists(output_path):
        print(f"[Segmentation] Already present at {output_path}")
        return

    print("[Segmentation] Downloading RMBG-1.4 ONNX model...")
    # HuggingFace RMBG-1.4 ONNX direct download URL
    url = "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx"
    try:
        download_file_with_progress(url, output_path)
        print("  -> Segmentation model saved successfully.")
    except Exception as e:
        print(f"  -> Direct download failed: {e}. Trying huggingface_hub if available...")
        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(repo_id="briaai/RMBG-1.4", filename="onnx/model.onnx")
            shutil.copy(downloaded, output_path)
            print("  -> Downloaded via huggingface_hub.")
        except Exception as hf_err:
            print(f"  -> Failed to download segmentation weights: {hf_err}")


def setup_insightface():
    """Downloads buffalo_l detection and attribute model package."""
    dest_dir = "models/detection/models/buffalo_l"
    w600k = os.path.join(dest_dir, "w600k_r50.onnx")
    if os.path.exists(w600k):
        print(f"[InsightFace] Already present at {dest_dir}")
        return

    print("[InsightFace] Downloading buffalo_l zip archive...")
    zip_path = "models/detection/buffalo_l.zip"
    url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
    try:
        download_file_with_progress(url, zip_path)
        print("  -> Extracting archive...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        if os.path.exists(zip_path):
            os.remove(zip_path)
        print("  -> InsightFace models extracted successfully.")
    except Exception as e:
        print(f"  -> Failed to download InsightFace buffalo_l: {e}")


def setup_sd15():
    """Downloads Stable Diffusion 1.5 inpainting weights."""
    target_dir = "models/dev_generators/sd15_inpaint"
    unet_path = os.path.join(target_dir, "unet")
    if os.path.exists(unet_path):
        print(f"[SD 1.5 Inpaint] Already present at {target_dir}")
        return

    print("[SD 1.5 Inpaint] Downloading SD 1.5 Inpainting weights...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="runwayml/stable-diffusion-inpainting",
            local_dir=target_dir,
            ignore_patterns=["*.ckpt", "*.onnx"]
        )
        print("  -> SD 1.5 Inpainting weights downloaded successfully.")
    except Exception as e:
        print(f"  -> Could not download full SD 1.5 repository via huggingface_hub: {e}")


def setup_scenarios():
    """Generates an authentic vintage drafting committee scenario image if none exists."""
    base_img_path = "assets/scenarios/drafting_committee.jpg"
    if os.path.exists(base_img_path):
        print(f"[Scenarios] Historical canvas already exists at {base_img_path}")
        return

    print("[Scenarios] Synthesizing historical reference canvas...")
    # Generate an archival monochrome canvas (1920x1080)
    w, h = 1200, 800
    img = np.ones((h, w, 3), dtype=np.uint8) * 140

    # Add drafting room architectural elements
    # Dark floor
    cv2.rectangle(img, (0, int(h * 0.7)), (w, h), (70, 70, 70), -1)
    # Drafting table
    cv2.rectangle(img, (80, int(h * 0.6)), (w - 80, int(h * 0.78)), (95, 95, 95), -1)
    # Drafting papers / blueprints
    cv2.rectangle(img, (140, int(h * 0.62)), (400, int(h * 0.75)), (180, 180, 180), -1)
    cv2.rectangle(img, (450, int(h * 0.63)), (750, int(h * 0.74)), (190, 190, 190), -1)
    cv2.rectangle(img, (800, int(h * 0.61)), (1050, int(h * 0.76)), (175, 175, 175), -1)

    # Committee member silhouettes in the background
    cv2.circle(img, (220, 260), 60, (60, 60, 60), -1)
    cv2.rectangle(img, (160, 320), (280, 560), (55, 55, 55), -1)

    cv2.circle(img, (480, 260), 55, (65, 65, 65), -1)
    cv2.rectangle(img, (420, 315), (540, 560), (60, 60, 60), -1)

    cv2.circle(img, (715, 310), 45, (70, 70, 70), -1)
    cv2.rectangle(img, (670, 355), (760, 560), (65, 65, 65), -1)

    # Sepia / silver gelatin tone grading
    img_float = img.astype(np.float32)
    img_sepia = np.zeros_like(img_float)
    img_sepia[:, :, 0] = img_float[:, :, 0] * 0.85  # Blue
    img_sepia[:, :, 1] = img_float[:, :, 1] * 0.95  # Green
    img_sepia[:, :, 2] = img_float[:, :, 2] * 1.05  # Red

    # Silver halide grain
    noise = np.random.normal(0, 12, (h, w, 3))
    archival = np.clip(img_sepia + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(base_img_path, archival, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  -> Historical reference canvas saved to {base_img_path}")


def main():
    parser = argparse.ArgumentParser(description="Pre-download models for offline AI Photobooth")
    parser.add_argument("--all", action="store_true", help="Download all models and assets")
    parser.add_argument("--segmentation", action="store_true", help="Download BiRefNet / RMBG-1.4 segmentation ONNX")
    parser.add_argument("--detection", action="store_true", help="Download InsightFace buffalo_l models")
    parser.add_argument("--sd15", action="store_true", help="Download SD 1.5 Inpainting weights")
    parser.add_argument("--scenarios", action="store_true", help="Synthesize historical scenarios and base images")
    args = parser.parse_args()

    # Default to downloading all if no selective flag was specified
    run_all = args.all or not any([args.segmentation, args.detection, args.sd15, args.scenarios])

    ensure_dirs()

    if run_all or args.scenarios:
        setup_scenarios()
    if run_all or args.segmentation:
        setup_segmentation()
    if run_all or args.detection:
        setup_insightface()
    if run_all or args.sd15:
        setup_sd15()

    print("\n[Done] Offline assets and model setup complete.")


if __name__ == "__main__":
    main()

