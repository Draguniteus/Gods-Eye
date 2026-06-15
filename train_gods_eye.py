# train_gods_eye.py
# Gods-Eye Custom Detection Model Training Pipeline
#
# Trains YOLOv8 on extended classes for sky/surveillance detection.
# Uses publicly available datasets + data augmentation.
#
# Requirements:
#   pip install ultralytics roboflow
#
# Usage:
#   python train_gods_eye.py --download    # Download datasets first
#   python train_gods_eye.py --train       # Train the model
#   python train_gods_eye.py --export      # Export trained model to ONNX
#   python train_gods_eye.py --all         # Download, train, and export

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────

# Extended class list for Gods-Eye
# Maps to indices 0-N in the custom model
GODS_EYE_CLASSES = [
    # COCO classes we keep (subset of 80)
    "person",       # 0
    "bicycle",      # 1
    "car",          # 2
    "motorcycle",   # 3
    "airplane",     # 4
    "bus",          # 5
    "train",        # 6
    "truck",        # 7
    "boat",         # 8
    "bird",         # 9
    "dog",          # 10
    "horse",        # 11
    "sheep",        # 12
    "cow",          # 13
    "cat",          # 14
    "backpack",     # 15
    "umbrella",     # 16
    "handbag",      # 17
    # Sky/surveillance classes (need custom data)
    "drone",        # 18
    "helicopter",   # 19
    "balloon",      # 20
    "kite",         # 21
    "blimp",        # 22
    "parachute",    # 23
    "rocket",       # 24
    "satellite",    # 25
    "ufo",          # 26  — placeholder for unknown aerial objects
    "unknown",      # 27  — fallback
]

NUM_CLASSES = len(GODS_EYE_CLASSES)

# Dataset sources (public, free)
DATASETS = {
    "visdrone": {
        "url": "https://github.com/VisDrone/VisDrone-Dataset",
        "classes": ["person", "car", "bus", "truck", "bicycle", "motorcycle",
                     "tricycle", "awning-tricycle", "van"],
        "format": "yolo",
        "notes": "Aerial drone footage dataset — good for small objects from above",
    },
    "dota": {
        "url": "https://captain-whu.github.io/DOTA/",
        "classes": ["airplane", "ship", "storage-tank", "baseball-diamond",
                     "tennis-court", "basketball-court", "ground-track-field",
                     "harbor", "bridge", "large-vehicle", "small-vehicle",
                     "helicopter", "roundabout", "soccer-ball-field", "plane"],
        "format": "dota",
        "notes": "Aerial imagery — includes helicopter, airplane, vehicles",
    },
    "xview": {
        "url": "https://xviewdataset.org/",
        "classes": ["airplane", "helicopter", "car", "truck", "ship"],
        "format": "coco",
        "notes": "Satellite/aerial imagery",
    },
}

# Training config
TRAIN_CONFIG = {
    "model": "yolov8n.pt",        # Start from nano pretrained
    "epochs": 100,
    "batch_size": 16,             # Adjust based on GPU memory
    "img_size": 640,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "fl_gamma": 0.0,
    "label_smoothing": 0.0,
    "nbs": 64,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
}

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "training_data"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ── Dataset Download ─────────────────────────────────────────────────

def download_datasets():
    """Download and prepare training datasets."""
    ensure_dirs()
    print("=== Gods-Eye Dataset Download ===")
    print("\nRecommended approach:")
    print("1. Use Roboflow Universe for pre-formatted aerial detection datasets:")
    print("   https://universe.roboflow.com/search?q=drone+aerial+detection")
    print("\n2. Use VisDrone dataset (official):")
    print("   https://github.com/VisDrone/VisDrone-Dataset")
    print("\n3. Use DOTA dataset (aerial imagery):")
    print("   https://captain-whu.github.io/DOTA/")
    print("\n4. Use xView dataset (satellite):")
    print("   https://xviewdataset.org/")

    print("\n\nFor quick start, use Roboflow:")
    print("  pip install roboflow")
    print("  python -c \"")
    print("  from roboflow import Roboflow")
    print("  rf = Roboflow(api_key='YOUR_KEY')")
    print("  project = rf.workspace().project('drone-detection')")
    print("  dataset = project.version(1).download('yolov8')")
    print("  \"")

    print("\nAfter downloading, place dataset in:")
    print(f"  {DATA_DIR}/")
    print("  With structure:")
    print("  training_data/")
    print("  ├── train/")
    print("  │   ├── images/")
    print("  │   └── labels/")
    print("  ├── val/")
    print("  │   ├── images/")
    print("  │   └── labels/")
    print("  └── data.yaml")

    # Create a data.yaml template
    data_yaml = DATA_DIR / "data.yaml"
    if not data_yaml.exists():
        with open(data_yaml, "w") as f:
            f.write(f"""# Gods-Eye Training Dataset Configuration
# Replace paths with actual dataset location

path: {DATA_DIR}  # dataset root dir
train: train/images  # train images
val: val/images  # val images
test:  # test images (optional)

# Classes
nc: {NUM_CLASSES}  # number of classes
names: {json.dumps(GODS_EYE_CLASSES, indent=2)}

# Note: Most public datasets use a subset of these classes.
# The trainer will map them automatically.
# Classes with no training data will have low/no detection accuracy.
""")
    print(f"\nCreated data.yaml template at: {data_yaml}")
    print("Edit it with your actual dataset paths and class mappings.")


# ── Training ─────────────────────────────────────────────────────────

def train_model(data_yaml_path=None, resume=False):
    """Train YOLOv8 on the custom dataset."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Installing ultralytics...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
        from ultralytics import YOLO

    ensure_dirs()

    data_yaml = data_yaml_path or str(DATA_DIR / "data.yaml")
    if not Path(data_yaml).exists():
        print(f"ERROR: data.yaml not found at {data_yaml}")
        print("Run --download first and edit data.yaml with your dataset paths.")
        return

    print(f"=== Gods-Eye Model Training ===")
    print(f"Data config: {data_yaml}")
    print(f"Model: {TRAIN_CONFIG['model']}")
    print(f"Epochs: {TRAIN_CONFIG['epochs']}")
    print(f"Batch size: {TRAIN_CONFIG['batch_size']}")
    print(f"Image size: {TRAIN_CONFIG['img_size']}")
    print(f"Classes: {NUM_CLASSES}")

    # Load pretrained model
    model = YOLO(TRAIN_CONFIG["model"])

    # Train
    results = model.train(
        data=data_yaml,
        epochs=TRAIN_CONFIG["epochs"],
        batch=TRAIN_CONFIG["batch_size"],
        imgsz=TRAIN_CONFIG["img_size"],
        lr0=TRAIN_CONFIG["lr0"],
        lrf=TRAIN_CONFIG["lrf"],
        momentum=TRAIN_CONFIG["momentum"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
        warmup_epochs=TRAIN_CONFIG["warmup_epochs"],
        warmup_momentum=TRAIN_CONFIG["warmup_momentum"],
        warmup_bias_lr=TRAIN_CONFIG["warmup_bias_lr"],
        box=TRAIN_CONFIG["box"],
        cls=TRAIN_CONFIG["cls"],
        dfl=TRAIN_CONFIG["dfl"],
        hsv_h=TRAIN_CONFIG["hsv_h"],
        hsv_s=TRAIN_CONFIG["hsv_s"],
        hsv_v=TRAIN_CONFIG["hsv_v"],
        translate=TRAIN_CONFIG["translate"],
        scale=TRAIN_CONFIG["scale"],
        fliplr=TRAIN_CONFIG["fliplr"],
        mosaic=TRAIN_CONFIG["mosaic"],
        mixup=TRAIN_CONFIG["mixup"],
        copy_paste=TRAIN_CONFIG["copy_paste"],
        patience=20,
        save=True,
        save_period=10,
        cache=False,
        workers=4,
        name="gods_eye_v1",
        exist_ok=True,
        resume=resume,
    )

    print(f"\nTraining complete!")
    print(f"Best model: {results.save_dir / 'weights' / 'best.pt'}")
    print(f"Last model: {results.save_dir / 'weights' / 'last.pt'}")

    return results


# ── Export ───────────────────────────────────────────────────────────

def export_model(model_path=None, format="onnx"):
    """Export trained model to ONNX for OpenCV DNN compatibility."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Installing ultralytics...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
        from ultralytics import YOLO

    ensure_dirs()

    # Find the best model
    if model_path:
        pt_path = Path(model_path)
    else:
        # Search runs directory
        runs_dir = PROJECT_ROOT / "runs" / "detect" / "gods_eye_v1" / "weights"
        pt_path = runs_dir / "best.pt"
        if not pt_path.exists():
            print(f"ERROR: No trained model found at {pt_path}")
            print("Run --train first.")
            return

    if not pt_path.exists():
        print(f"ERROR: Model not found: {pt_path}")
        return

    print(f"=== Gods-Eye Model Export ===")
    print(f"Loading: {pt_path}")

    model = YOLO(str(pt_path))

    # Export to ONNX
    export_path = model.export(
        format=format,
        imgsz=TRAIN_CONFIG["img_size"],
        dynamic=False,
        simplify=True,
        opset=12,
    )

    # Copy to models directory
    dest = MODELS_DIR / f"gods_eye_v1.{format}"
    shutil.copy2(export_path, dest)
    print(f"\nExported model: {dest}")
    print(f"Size: {dest.stat().st_size / (1024*1024):.1f} MB")
    print(f"\nPlace this in your models directory for Gods-Eye to use.")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Gods-Eye Model Training Pipeline")
    parser.add_argument("--download", action="store_true", help="Download dataset info and create config")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--export", action="store_true", help="Export trained model to ONNX")
    parser.add_argument("--all", action="store_true", help="Download, train, and export")
    parser.add_argument("--data", type=str, help="Path to data.yaml (default: training_data/data.yaml)")
    parser.add_argument("--model", type=str, help="Path to trained .pt model for export")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    args = parser.parse_args()

    if args.all:
        download_datasets()
        print("\n" + "=" * 60)
        print("EDIT data.yaml WITH YOUR DATASET PATHS BEFORE TRAINING")
        print("=" * 60)
        input("\nPress Enter to continue with training...")
        results = train_model(args.data, args.resume)
        if results:
            export_model()
    else:
        if args.download:
            download_datasets()
        elif args.train:
            train_model(args.data, args.resume)
        elif args.export:
            export_model(args.model)
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
