"""
features.py
-----------
Extracts geometric measurements from a cattle silhouette contour and
converts them from pixels to real-world centimeters using the fixed
camera's calibration ratio (see calibrate.py).

These features (body length, height, girth proxy, area) are what the
weight/BCS regression models in train.py are trained on — this is the
"feature-based classical ML" approach described in the project summary,
chosen because it needs far less training data than an end-to-end deep
regression network.
"""
import cv2
import numpy as np
from src.segment import largest_contour


FEATURE_NAMES = [
    "body_length_cm",
    "body_height_cm",
    "girth_proxy_cm",
    "silhouette_area_cm2",
    "aspect_ratio",
    "solidity",
]


def extract_features(mask: np.ndarray, pixels_per_cm: float) -> dict:
    """
    Given a binary silhouette mask and the calibration ratio, return a
    dict of geometric features in real-world units.

    Returns None if no usable contour is found.
    """
    contour = largest_contour(mask)
    if contour is None or cv2.contourArea(contour) < 50:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    area_px = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area_px = cv2.contourArea(hull)

    # Body length = widest horizontal extent (cattle stand roughly
    # side-on to the fixed camera at a feeding/collection point).
    body_length_cm = w / pixels_per_cm
    # Body height = tallest vertical extent (withers to ground, roughly).
    body_height_cm = h / pixels_per_cm
    # Girth proxy: rather than true heart girth (not measurable from a
    # single side-view image), we use the silhouette's vertical extent
    # at its horizontal midpoint as a proxy correlated with body depth.
    mid_x = x + w // 2
    column = mask[:, mid_x] if mid_x < mask.shape[1] else None
    girth_proxy_px = int(np.sum(column > 0)) if column is not None else h
    girth_proxy_cm = girth_proxy_px / pixels_per_cm

    silhouette_area_cm2 = area_px / (pixels_per_cm ** 2)
    aspect_ratio = w / h if h > 0 else 0
    solidity = area_px / hull_area_px if hull_area_px > 0 else 0

    return {
        "body_length_cm": round(body_length_cm, 2),
        "body_height_cm": round(body_height_cm, 2),
        "girth_proxy_cm": round(girth_proxy_cm, 2),
        "silhouette_area_cm2": round(silhouette_area_cm2, 2),
        "aspect_ratio": round(aspect_ratio, 3),
        "solidity": round(solidity, 3),
    }


def features_to_vector(features: dict) -> list:
    """Convert a features dict to an ordered list matching FEATURE_NAMES."""
    return [features[name] for name in FEATURE_NAMES]
