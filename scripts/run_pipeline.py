"""
run_pipeline.py
----------------
Main entry point. Run this from the project root directory.

Train models on your labeled data:
    python scripts/run_pipeline.py train

Predict on a single new image:
    python scripts/run_pipeline.py predict --image data/raw/cow_0001.jpg

Predict on every image in a folder:
    python scripts/run_pipeline.py predict --folder data/raw/
"""
import sys
import os
import argparse

# Allow running this script directly from the scripts/ folder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_config
from src.train import train_models
from src.predict import run_prediction


def main():
    parser = argparse.ArgumentParser(description="Cattle CV pipeline: train and predict.")
    parser.add_argument("mode", choices=["train", "predict"], help="Which step to run.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--image", default=None, help="Path to a single image (predict mode)")
    parser.add_argument("--folder", default=None, help="Path to a folder of images (predict mode)")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.mode == "train":
        train_models(config)

    elif args.mode == "predict":
        if not args.image and not args.folder:
            parser.error("predict mode requires --image or --folder")
        run_prediction(config, image_path=args.image, folder_path=args.folder)


if __name__ == "__main__":
    main()
