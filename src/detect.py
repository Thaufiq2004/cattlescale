"""
detect.py
---------
Detects cattle in an image using a PRETRAINED YOLOv8n model.

Why no training here: YOLOv8n is pretrained on COCO, which already
includes a "cow" class (class id 19). Since our camera is fixed and
cattle are the dominant subject in frame, the off-the-shelf detector
is accurate enough — no fine-tuning or custom detection dataset needed.
This saves the entire detection-training step given the tight timeline.

If you later want to fine-tune detection on your own footage (e.g. to
better separate 2 cows standing close together), Ultralytics supports
that directly — see the README for a note on how to extend this.
"""
from ultralytics import YOLO
import numpy as np
import cv2


class CattleDetector:
    def __init__(self, model_path: str = "yolov8n.pt", cow_class_id: int = 19,
                 confidence_threshold: float = 0.35):
        self.model = YOLO(model_path)  # auto-downloads pretrained weights on first run
        self.cow_class_id = cow_class_id
        self.confidence_threshold = confidence_threshold

    def detect(self, image: np.ndarray):
        """
        Run detection on a single image (numpy array, BGR from cv2.imread).

        Returns a list of dicts: [{"bbox": (x1, y1, x2, y2), "conf": float}, ...]
        sorted by confidence, descending. Empty list if no cow found.
        """
        results = self.model(image, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id == self.cow_class_id and conf >= self.confidence_threshold:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append({"bbox": (x1, y1, x2, y2), "conf": conf})

        detections.sort(key=lambda d: d["conf"], reverse=True)
        return detections

    def crop_largest_cow(self, image: np.ndarray):
        """
        Convenience method for the common case: one cow per frame
        (e.g. cattle passing single-file through a feeding/collection point).
        Returns the cropped image of the highest-confidence detection,
        or None if no cow was detected.
        """
        detections = self.detect(image)
        if not detections:
            return None, None

        x1, y1, x2, y2 = detections[0]["bbox"]
        crop = image[y1:y2, x1:x2]
        return crop, detections[0]
