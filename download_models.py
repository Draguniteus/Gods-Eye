#!/usr/bin/env python3
"""
download_models.py — Gods-Eye Model Downloader

Downloads YOLO models for object detection. Works on Android (Pydroid 3) and Desktop.
Supports multiple model sizes: nano (n), small (s), medium (m).

Usage:
    python download_models.py          # downloads default model for platform
    python download_models.py --size s # downloads small model
    python download_models.py --all    # downloads all sizes
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path


IS_ANDROID = (
    sys.platform.startswith("android")
    or "android" in os.environ.get("PATH", "").lower()
    or "ANDROID_ROOT" in os.environ
)

MODEL_SIZES = ["n", "s", "m"]  # nano, small, medium

YOLO_ONNX_URLS = {
    "n": [
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx?download=true",
        "https://huggingface.co/SpotLab/YOLOv8Detection/resolve/main/yolov8n.onnx?download=true",
        "https://github.com/yoobright/yolo-onnx/raw/master/yolov8n.onnx",
    ],
    "s": [
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8s.onnx?download=true",
        "https://huggingface.co/SpotLab/YOLOv8Detection/resolve/main/yolov8s.onnx?download=true",
    ],
    "m": [
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8m.onnx?download=true",
    ],
}


def resolve_model_dir():
    if IS_ANDROID:
        return Path("/storage/emulated/0/Python Projects/models")
    else:
        return Path.home() / "GodsEye" / "models"


def download_file(url, dst, min_bytes=1024 * 1024):
    temp = dst.with_suffix(dst.suffix + ".part")
    if temp.exists():
        try:
            temp.unlink()
        except Exception:
            pass

    print(f"  {url}")
    print(f"  -> {dst}")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 Gods-Eye", "Accept": "*/*"},
    )

    with urllib.request.urlopen(req, timeout=120) as response:
        total = response.headers.get("Content-Length")
        total = int(total) if total and total.isdigit() else None
        downloaded = 0
        chunk_size = 1024 * 256

        with open(temp, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100.0
                    print(f"\r  {downloaded / (1024*1024):.1f}MB / {total / (1024*1024):.1f}MB  {pct:.0f}%", end="")
                else:
                    print(f"\r  {downloaded / (1024*1024):.1f}MB", end="")
        print()

    size = temp.stat().st_size if temp.exists() else 0
    if size < min_bytes:
        try:
            temp.unlink()
        except Exception:
            pass
        raise RuntimeError(f"File too small: {size} bytes")

    if dst.exists():
        dst.unlink()
    temp.rename(dst)
    print(f"  Saved: {dst} ({dst.stat().st_size / (1024*1024):.1f}MB)")
    return True


def try_download(urls, dst, min_bytes=3*1024*1024):
    if dst.exists() and dst.stat().st_size >= min_bytes:
        print(f"  Already exists: {dst} ({dst.stat().st_size / (1024*1024):.1f}MB)")
        return True
    for url in urls:
        try:
            return download_file(url, dst, min_bytes=min_bytes)
        except Exception as exc:
            print(f"  Failed: {exc}")
    print(f"  All attempts failed for {dst.name}")
    return False


def main():
    parser = argparse.ArgumentParser(description="Download YOLO models for Gods-Eye")
    parser.add_argument("--size", choices=MODEL_SIZES, help="Model size to download")
    parser.add_argument("--all", action="store_true", help="Download all model sizes")
    args = parser.parse_args()

    model_dir = resolve_model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)

    platform = "Android" if IS_ANDROID else f"Desktop ({sys.platform})"
    print(f"Gods-Eye Model Downloader — {platform}")
    print(f"Model folder: {model_dir}")

    # Determine which sizes to download
    if args.all:
        sizes = MODEL_SIZES
    elif args.size:
        sizes = [args.size]
    else:
        # Default: nano for Android, small for desktop
        sizes = ["n"] if IS_ANDROID else ["s"]

    for size in sizes:
        urls = YOLO_ONNX_URLS.get(size, [])
        dst = model_dir / f"yolov8{size}.onnx"
        print(f"\nDownloading YOLOv8{size.upper()}...")
        try_download(urls, dst)

    # List what we have
    print("\nModels available:")
    for size in MODEL_SIZES:
        p = model_dir / f"yolov8{size}.onnx"
        if p.exists():
            print(f"  yolov8{size}.onnx — {p.stat().st_size / (1024*1024):.1f}MB")
        else:
            print(f"  yolov8{size}.onnx — NOT INSTALLED")

    print(f"\nDefault model for this platform: {sizes[0]}")


if __name__ == "__main__":
    main()
