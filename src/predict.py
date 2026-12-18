import os
import cv2
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import torch
import joblib
import torchvision.models as models
import numpy as np
from PIL import Image
from src.detect import CattleDetector

def get_embedding_model():
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    return model, weights.transforms()

def predict_single_image(image_path: str, config: dict):
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return

    model_path = os.path.join(config["paths"]["models_dir"], "weight_model.joblib")
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    weight_model = joblib.load(model_path)

    detector = CattleDetector(
        model_path=config["detection"]["yolo_model"],
        cow_class_id=config["detection"]["cow_class_id"],
        confidence_threshold=config["detection"]["confidence_threshold"],
    )

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image at {image_path}")
        return

    crop, bbox = detector.crop_largest_cow(image)
    if crop is None:
        print("No cattle detected in the image.")
        return

    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)

    embed_model, transform = get_embedding_model()
    device = torch.device("cpu")
    embed_model = embed_model.to(device)

    with torch.no_grad():
        tensor_img = transform(pil_img).unsqueeze(0).to(device)
        embedding = embed_model(tensor_img).numpy()

    predicted_weight = float(weight_model.predict(embedding)[0])

    print("\n========================================")
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Predicted Weight: {predicted_weight:.2f} kg")
    print("========================================\n")

def run_prediction(config: dict, image_path=None, folder_path=None):
    if image_path:
        predict_single_image(image_path, config)
    elif folder_path:
        for fname in os.listdir(folder_path):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                predict_single_image(os.path.join(folder_path, fname), config)