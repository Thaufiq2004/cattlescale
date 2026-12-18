"""CattleScale inference helpers: photos (+ optional cow details) -> estimated weight (kg)."""
import json
import os
import ssl

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image

MODEL_DIR = "models"
GEO = ["bb_w", "bb_h", "bb_area", "aspect_ratio"]


def load_card(model_dir=MODEL_DIR):
    with open(os.path.join(model_dir, "model_card.json")) as f:
        return json.load(f)


def load_bundle(name, model_dir=MODEL_DIR):
    """name: 'full' (photos + details) or 'photo' (photos only)."""
    return joblib.load(os.path.join(model_dir, f"cattlescale_{name}.joblib"))


def load_vision(yolo_path="yolov8n.pt", conf=0.35, cow_class_id=19):
    """Load cow detector (YOLOv8n) + ResNet50 feature extractor. Slow; call once."""
    import torch
    import torchvision.models as models
    from src.detect import CattleDetector

    detector = CattleDetector(model_path=yolo_path, cow_class_id=cow_class_id,
                              confidence_threshold=conf)
    weights = models.ResNet50_Weights.DEFAULT
    try:
        net = models.resnet50(weights=weights)
    except Exception:  # some Mac Python installs lack SSL certificates
        ssl._create_default_https_context = ssl._create_unverified_context
        net = models.resnet50(weights=weights)  # download is hash-checked by torchvision
    net.fc = torch.nn.Identity()
    net.eval()
    return detector, net, weights.transforms()


def view_features(image_bgr, detector, net, transform):
    """Features of ONE photo. Returns (features dict, annotated RGB preview) or (None, None)."""
    import torch

    crop, det = detector.crop_largest_cow(image_bgr)
    if crop is None:
        return None, None
    img_h, img_w = image_bgr.shape[:2]
    crop_h, crop_w = crop.shape[:2]
    bb_w, bb_h = crop_w / img_w, crop_h / img_h

    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        emb = net(transform(pil).unsqueeze(0)).numpy().squeeze()

    feats = {"bb_w": bb_w, "bb_h": bb_h, "bb_area": bb_w * bb_h,
             "aspect_ratio": bb_w / bb_h if bb_h > 0 else 0.0, "emb": emb}

    x1, y1, x2, y2 = det["bbox"]
    preview = image_bgr.copy()
    cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 200, 0), max(2, img_w // 250))
    return feats, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)


def combine_views(view_feats):
    """Average features over all photos of the same cow (matches how the model was trained)."""
    out = {g: float(np.mean([v[g] for v in view_feats])) for g in GEO}
    out["emb"] = np.mean([v["emb"] for v in view_feats], axis=0)
    return out


def build_row(emb_cols, combined, details=None):
    row = {c: float(v) for c, v in zip(emb_cols, combined["emb"])}
    row.update({g: combined[g] for g in GEO})
    if details:
        row.update(details)
    return pd.DataFrame([row])


def predict_weight(bundle, row):
    return float(np.exp(bundle["pipeline"].predict(row)[0]))
