"""
detector.py
-----------
SONARSHIELD detection engine.

Two honest, clearly-labelled modes:

CUSTOM MODEL MODE
    Used automatically when a trained Ultralytics YOLO(-Seg) checkpoint is
    found at ``models/sonar_model.pt`` (or another path you configure) AND
    the ``ultralytics`` package is installed. Real inference is performed
    and real confidences are returned.

DEMO MODE
    Used automatically otherwise. Runs a transparent, classical
    (non-deep-learning) OpenCV contour/shape pipeline on the actual
    uploaded/demo image so the UI always has *real* output to show -- it
    is never fabricated -- but it is clearly labelled as sample inference
    and must NOT be presented as the trained model's output.

Both modes return detections in the same schema so the rest of the app
(anomaly flagging, risk scoring, fusion, reporting) never needs to know
which mode produced them:

    {
        "class": "Shipwreck",
        "confidence": 0.87,
        "bbox": [x1, y1, x2, y2],
        "mask": <np.ndarray bool, same H,W as input, or None>,
        "area": <int, pixel area>,
    }
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

CLASS_NAMES = ["Shipwreck", "Fishing Gear", "Pipeline/Cable"]

# Try to import ultralytics lazily -- it (and torch) are heavy optional
# dependencies. If unavailable, we transparently fall back to demo mode.
try:
    from ultralytics import YOLO  # type: ignore
    _ULTRALYTICS_AVAILABLE = True
except Exception:
    _ULTRALYTICS_AVAILABLE = False


@dataclass
class DetectorInfo:
    mode: str                 # "custom" or "demo"
    model_path: Optional[str] = None
    class_names: List[str] = field(default_factory=lambda: list(CLASS_NAMES))
    message: str = ""


class SonarDetector:
    """Loads a custom model if present, otherwise runs in demo mode."""

    def __init__(self, model_path: str = "models/sonar_model.pt"):
        self.model_path = model_path
        self.model = None

        model_exists = os.path.isfile(model_path)

        if model_exists and _ULTRALYTICS_AVAILABLE:
            try:
                self.model = YOLO(model_path)
                names = self.model.names
                if isinstance(names, dict):
                    names = [names[k] for k in sorted(names.keys())]
                self.info = DetectorInfo(
                    mode="custom",
                    model_path=model_path,
                    class_names=list(names) if names else list(CLASS_NAMES),
                    message=f"Custom YOLO-Seg model loaded from {model_path}",
                )
            except Exception as exc:
                self.model = None
                self.info = DetectorInfo(
                    mode="demo",
                    model_path=model_path,
                    message=(
                        f"Found {model_path} but it could not be loaded "
                        f"({exc}). Falling back to demonstration mode."
                    ),
                )
        elif model_exists and not _ULTRALYTICS_AVAILABLE:
            self.info = DetectorInfo(
                mode="demo",
                model_path=model_path,
                message=(
                    "A model file was found but the 'ultralytics' package is "
                    "not installed in this environment. Falling back to "
                    "demonstration mode."
                ),
            )
        else:
            self.info = DetectorInfo(
                mode="demo",
                model_path=None,
                message=(
                    "No custom model found at "
                    f"'{model_path}'. Running in Demonstration / Sample "
                    "Inference mode (classical CV, not the trained model)."
                ),
            )

    @property
    def mode(self) -> str:
        return self.info.mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image_bgr: np.ndarray, conf_threshold: float = 0.5) -> List[dict]:
        """Run detection on a single BGR image and return a list of detections."""
        if self.info.mode == "custom" and self.model is not None:
            return self._detect_custom(image_bgr, conf_threshold)
        return self._detect_demo(image_bgr, conf_threshold)

    # ------------------------------------------------------------------
    # Custom YOLO-Seg inference
    # ------------------------------------------------------------------

    def _detect_custom(self, image_bgr: np.ndarray, conf_threshold: float) -> List[dict]:
        results = self.model.predict(image_bgr, conf=conf_threshold, verbose=False)
        detections: List[dict] = []
        if not results:
            return detections

        result = results[0]
        names = result.names if hasattr(result, "names") else self.info.class_names

        boxes = result.boxes
        masks = getattr(result, "masks", None)

        if boxes is None:
            return detections

        h, w = image_bgr.shape[:2]

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            xyxy = boxes.xyxy[i].tolist()
            cls_name = names.get(cls_id, "Unknown") if isinstance(names, dict) else (
                names[cls_id] if cls_id < len(names) else "Unknown"
            )

            mask_arr = None
            if masks is not None:
                try:
                    m = masks.data[i].cpu().numpy()
                    mask_arr = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                except Exception:
                    mask_arr = None

            area = int(mask_arr.sum()) if mask_arr is not None else int(
                max(0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            )

            detections.append(
                {
                    "class": cls_name,
                    "confidence": conf,
                    "bbox": xyxy,
                    "mask": mask_arr,
                    "area": area,
                }
            )

        return detections

    # ------------------------------------------------------------------
    # Demo mode: transparent classical CV pipeline
    # ------------------------------------------------------------------

    def _detect_demo(self, image_bgr: np.ndarray, conf_threshold: float) -> List[dict]:
        """
        A simple, honest, non-ML detector used only when no trained model
        is available. It isolates locally anomalous (compact, high-contrast)
        blobs on the actual image content -- separating them from the slow,
        low-frequency banding/texture typical of sonar waterfall imagery --
        then classifies each blob using basic shape heuristics (elongation
        -> pipeline/cable, low solidity -> fishing gear, large solid blob
        -> shipwreck). Confidence is a deterministic score derived from
        local contrast and blob regularity -- it is a *stand-in* for a
        trained model's confidence, not a real one.
        """
        gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        # Side-scan sonar waterfall imagery has strong along-track banding
        # (row-wise) and a dark nadir gap (column-wise) that are NOT
        # targets. Detrend both directions using a robust median baseline
        # before thresholding, so only locally-anomalous compact blobs
        # (real candidate targets) remain.
        gray_f = gray.astype(np.float32)
        row_baseline = np.median(gray_f, axis=1, keepdims=True)
        row_detrended = gray_f - row_baseline
        col_baseline = np.median(row_detrended, axis=0, keepdims=True)
        detrended = row_detrended - col_baseline
        detrended = cv2.GaussianBlur(detrended, (3, 3), 0)

        # Robust statistical threshold (median + k*MAD) rather than Otsu:
        # Otsu always finds *some* split point, even in pure noise, which
        # floods a demo with false positives. A z-score-style cutoff only
        # fires on blobs that are genuinely anomalous relative to the
        # image's own noise floor.
        abs_res = np.abs(detrended)
        med = float(np.median(abs_res))
        mad = float(np.median(np.abs(abs_res - med))) or 1.0
        cutoff = med + 4.0 * 1.4826 * mad  # ~4 robust-sigma
        thresh = (abs_res > cutoff).astype(np.uint8) * 255
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = (h * w) * 0.0015   # ignore speckle noise
        max_area = (h * w) * 0.12     # ignore residual whole-image artifacts
        detections: List[dict] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)

            # Reject only near-whole-image blobs (degenerate artifacts that
            # cover almost the entire frame in BOTH dimensions). A long,
            # thin pipeline/cable can legitimately span most of one axis,
            # so only both-axis coverage is treated as an artifact.
            if bw > 0.95 * w and bh > 0.95 * h:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull) or 1.0
            solidity = float(area) / float(hull_area)
            aspect_ratio = max(bw, bh) / max(1, min(bw, bh))

            cls_name, shape_score = self._classify_shape(aspect_ratio, solidity, area, h * w)

            # Local contrast between the blob and its immediate surroundings
            mask = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mean_inside = cv2.mean(gray, mask=mask)[0]
            dilated = cv2.dilate(mask, np.ones((15, 15), np.uint8))
            ring = cv2.subtract(dilated, mask)
            mean_ring = cv2.mean(gray, mask=ring)[0] if ring.sum() > 0 else mean_inside
            contrast = abs(mean_inside - mean_ring) / 255.0

            confidence = float(np.clip(0.35 + 0.4 * contrast + 0.25 * shape_score, 0.05, 0.97))

            if confidence < conf_threshold * 0.5:
                # Even in demo mode, drop the very weakest speckle so the
                # table isn't flooded with noise -- real threshold-based
                # filtering (known vs unknown) still happens downstream.
                continue

            mask_bool = mask.astype(bool)
            detections.append(
                {
                    "class": cls_name,
                    "confidence": round(confidence, 3),
                    "bbox": [x, y, x + bw, y + bh],
                    "mask": mask_bool,
                    "area": int(area),
                }
            )

        return detections

    @staticmethod
    def _classify_shape(aspect_ratio: float, solidity: float, area: float, image_area: float):
        """
        Returns (class_name, shape_confidence_score in [0,1]).
        Purely rule-based shape heuristic -- documented in the UI as such,
        and tuned for the scale of a ~640x640 preprocessed sonar tile.
        Elongated blobs read as linear infrastructure (pipeline/cable);
        large, fairly solid blobs read as a single hard target (shipwreck);
        smaller or irregular clusters read as gear/debris. Anything that
        doesn't clearly fit is left as Unknown for human review, which is
        the intended behaviour of a transparent, non-scientific heuristic.
        """
        area_ratio = area / image_area

        if aspect_ratio >= 3.5:
            return "Pipeline/Cable", float(np.clip(aspect_ratio / 10.0, 0.3, 0.95))

        if area_ratio >= 0.008 and solidity >= 0.5:
            return "Shipwreck", float(np.clip(solidity, 0.3, 0.9))

        if area_ratio < 0.008:
            return "Fishing Gear", float(np.clip(1.0 - solidity + 0.3, 0.3, 0.9))

        return "Unknown", 0.3
