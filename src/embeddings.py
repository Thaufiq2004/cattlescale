import os
import cv2
import gc
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import torch
import torchvision.models as models
import pandas as pd
import numpy as np
from PIL import Image
from src.detect import CattleDetector

def get_embedding_model():
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    return model, weights.transforms()

def extract_deep_features(config: dict) -> pd.DataFrame:
    labels_path = config["paths"]["labels_csv"]
    images_dir = config["paths"]["raw_images_dir"]

    labels_df = pd.read_csv(labels_path)
    detector = CattleDetector(
        model_path=config["detection"]["yolo_model"],
        cow_class_id=config["detection"]["cow_class_id"],
        confidence_threshold=config["detection"]["confidence_threshold"],
    )

    model, transform = get_embedding_model()
    device = torch.device("cpu")
    model = model.to(device)

    rows = []
    skipped = 0

    print("Extracting Multimodal Features (2048-dim ResNet50 + Crop Spatial Geometry)...")
    with torch.no_grad():
        for idx, row in labels_df.iterrows():
            img_path = os.path.join(images_dir, row["image_filename"])
            if not os.path.exists(img_path):
                skipped += 1
                continue

            image = cv2.imread(img_path)
            if image is None:
                skipped += 1
                continue

            crop, _ = detector.crop_largest_cow(image)
            if crop is None:
                skipped += 1
                continue

            img_h, img_w, _ = image.shape
            crop_h, crop_w, _ = crop.shape

            # Compute normalized bounding box geometry directly from crop dimensions
            bb_w = float(crop_w) / img_w
            bb_h = float(crop_h) / img_h
            bb_area = bb_w * bb_h
            aspect_ratio = bb_w / bb_h if bb_h > 0 else 0.0

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(crop_rgb)
            
            tensor_img = transform(pil_img).unsqueeze(0).to(device)
            embedding = model(tensor_img).numpy().squeeze()

            record = {
                "image_filename": row["image_filename"],
                "weight_kg": row["weight_kg"],
                "bb_w": bb_w,
                "bb_h": bb_h,
                "bb_area": bb_area,
                "aspect_ratio": aspect_ratio
            }
            for i, val in enumerate(embedding):
                record[f"emb_{i}"] = val

            rows.append(record)

            if (idx + 1) % 200 == 0:
                print(f"  Processed {idx + 1}/{len(labels_df)} images...")
                gc.collect()

    print(f"Extraction complete! Successfully processed {len(rows)} images ({skipped} skipped).")
    return pd.DataFrame(rows)