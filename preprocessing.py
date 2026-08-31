"""
preprocessing.py
-----------------
Real (non-fake) OpenCV preprocessing pipeline for side-scan sonar imagery.

Steps performed, in order:
    1. Grayscale conversion
    2. Resize to a standard working resolution
    3. Contrast enhancement (CLAHE)
    4. Denoising (Non-Local Means)
    5. Normalization to the full 0-255 range

The functions here operate on plain numpy arrays (OpenCV BGR or single
channel) so they have no dependency on Streamlit and can be unit tested
independently.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_SIZE = (640, 640)  # (width, height)


@dataclass
class PreprocessResult:
    original_bgr: np.ndarray       # resized original, still BGR, for display
    grayscale: np.ndarray          # grayscale after resize
    clahe: np.ndarray              # after contrast enhancement
    denoised: np.ndarray           # after denoising
    normalized: np.ndarray         # final normalized single-channel output
    normalized_bgr: np.ndarray     # normalized image converted back to BGR for display/YOLO


def to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def resize_image(image: np.ndarray, size=DEFAULT_SIZE) -> np.ndarray:
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.5, tile_grid_size=(8, 8)) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization) is well suited
    to side-scan sonar because it boosts local contrast (useful for faint
    debris returns) without blowing out bright specular seabed returns the
    way global histogram equalization would.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def denoise(gray: np.ndarray, strength: float = 7.0) -> np.ndarray:
    """
    Non-local means denoising removes the speckle noise typical of sonar
    returns while preserving edges of man-made targets better than a plain
    Gaussian blur.
    """
    return cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=7, searchWindowSize=21)


def normalize(gray: np.ndarray) -> np.ndarray:
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def preprocess_sonar_image(image_bgr: np.ndarray, size=DEFAULT_SIZE) -> PreprocessResult:
    """Run the full preprocessing pipeline and return every intermediate stage."""
    resized_bgr = resize_image(image_bgr, size)
    gray = to_grayscale(resized_bgr)
    clahe_img = apply_clahe(gray)
    denoised_img = denoise(clahe_img)
    normalized_img = normalize(denoised_img)
    normalized_bgr = cv2.cvtColor(normalized_img, cv2.COLOR_GRAY2BGR)

    return PreprocessResult(
        original_bgr=resized_bgr,
        grayscale=gray,
        clahe=clahe_img,
        denoised=denoised_img,
        normalized=normalized_img,
        normalized_bgr=normalized_bgr,
    )
