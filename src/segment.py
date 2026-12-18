"""
segment.py
----------
Refines the YOLO bounding-box crop into a cleaner cattle silhouette
using GrabCut. We don't need a trained segmentation model (which would
require polygon-labeled masks — expensive to collect) because the
fixed-camera setup gives a fairly clean, consistent background, so a
classical foreground-extraction algorithm works well enough to get
accurate body measurements.
"""
import cv2
import numpy as np


def refine_silhouette(crop: np.ndarray, iterations: int = 5) -> np.ndarray:
    """
    Run GrabCut on a cropped cattle image to separate the animal from
    any remaining background inside the bounding box.

    Returns a binary mask (uint8, 0/255) the same size as `crop`.
    """
    if crop is None or crop.size == 0:
        return None

    mask = np.zeros(crop.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    h, w = crop.shape[:2]
    # Seed rectangle: assume the animal occupies the central ~90% of the
    # YOLO crop (YOLO boxes are usually tight, so this is a safe margin).
    margin_x, margin_y = int(w * 0.05), int(h * 0.05)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    try:
        cv2.grabCut(crop, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # GrabCut can fail on very small or low-contrast crops — fall back
        # to treating the whole box as foreground rather than crashing.
        return np.full((h, w), 255, dtype=np.uint8)

    binary_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Clean up small noise / holes
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    return binary_mask


def largest_contour(mask: np.ndarray):
    """Return the largest contour in a binary mask, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)
