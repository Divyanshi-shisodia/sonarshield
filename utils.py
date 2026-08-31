"""
utils.py
--------
Shared helper functions used across SONARSHIELD modules:
- image <-> array conversions
- drawing bounding boxes / masks / labels on sonar images
- small formatting helpers (status badges, colors)

Kept deliberately dependency-light (numpy + OpenCV + PIL only) so this
module never breaks even if optional libraries (YOLO, folium) are missing.
"""

from __future__ import annotations

import io
from typing import Optional

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Class / status color palette (BGR for OpenCV drawing)
# ---------------------------------------------------------------------------

CLASS_COLORS = {
    "Shipwreck": (0, 140, 255),        # orange
    "Fishing Gear": (0, 220, 0),       # green
    "Pipeline/Cable": (255, 200, 0),   # cyan-ish
    "Unknown": (0, 0, 255),            # red
}

STATUS_COLORS = {
    "Confirmed": "#2ECC71",
    "Review": "#F1C40F",
    "Unknown": "#E74C3C",
}

RISK_COLORS = {
    "Low": "#2ECC71",
    "Medium": "#F1C40F",
    "High": "#E67E22",
    "Critical": "#E74C3C",
}


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL image (any mode) to an OpenCV-style BGR numpy array."""
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR (or single-channel) numpy array to a PIL image."""
    if image.ndim == 2:
        return Image.fromarray(image)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def load_image_from_upload(uploaded_file) -> Optional[np.ndarray]:
    """
    Load a Streamlit UploadedFile (or file-like object) into a BGR numpy
    array. Returns None if the file cannot be decoded as an image.
    """
    try:
        raw_bytes = uploaded_file.read()
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
        return pil_to_bgr(pil_img)
    except Exception:
        return None


def draw_detections(
    image_bgr: np.ndarray,
    detections: list,
    show_boxes: bool = True,
    show_masks: bool = True,
    show_confidence: bool = True,
) -> np.ndarray:
    """
    Draw bounding boxes, segmentation masks and labels for a list of
    detection dicts (see detector.py for the expected schema) onto a copy
    of the given BGR image. Returns the annotated image.
    """
    annotated = image_bgr.copy()
    overlay = annotated.copy()

    for det in detections:
        cls_name = det.get("class", "Unknown")
        color = CLASS_COLORS.get(cls_name, CLASS_COLORS["Unknown"])
        bbox = det.get("bbox")
        mask = det.get("mask")

        if show_masks and mask is not None:
            try:
                mask_bool = mask.astype(bool)
                overlay[mask_bool] = color
            except Exception:
                pass

        if show_boxes and bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label_parts = [cls_name]
            if show_confidence and det.get("confidence") is not None:
                label_parts.append(f"{det['confidence'] * 100:.0f}%")
            label = " | ".join(label_parts)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty1 = max(0, y1 - th - 8)
            cv2.rectangle(annotated, (x1, ty1), (x1 + tw + 6, ty1 + th + 6), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 3, ty1 + th + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    if show_masks:
        annotated = cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0)

    return annotated


def crop_detection(image_bgr: np.ndarray, bbox, pad: int = 10) -> Optional[np.ndarray]:
    """Return a padded crop of image_bgr around bbox=[x1,y1,x2,y2]."""
    if bbox is None:
        return None
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return image_bgr[y1:y2, x1:x2]


def status_badge_html(status: str) -> str:
    color = STATUS_COLORS.get(status, "#95A5A6")
    return (
        f'<span style="background-color:{color};color:#0B1220;'
        f'padding:2px 10px;border-radius:10px;font-weight:600;'
        f'font-size:0.8rem;">{status}</span>'
    )


def risk_badge_html(category: str, score) -> str:
    color = RISK_COLORS.get(category, "#95A5A6")
    return (
        f'<span style="background-color:{color};color:#0B1220;'
        f'padding:3px 12px;border-radius:10px;font-weight:700;'
        f'font-size:0.85rem;">{score:.0f} &middot; {category.upper()}</span>'
    )


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    try:
        return a / b if b else default
    except Exception:
        return default
