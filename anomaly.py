"""
anomaly.py
----------
Two transparent, rule-based layers applied on top of raw detections:

1. UNKNOWN / OOD ANOMALY FLAGGING
   A simple confidence-threshold rule: unfamiliar or low-confidence
   patterns are flagged for human review instead of being forced into a
   class. This is NOT a rigorous out-of-distribution (OOD) detector --
   it is a transparent stand-in that demonstrates the concept.

2. NATURAL vs ARTIFICIAL FILTER
   A heuristic combining confidence, class, and segmentation area to
   suggest whether a target is likely man-made ("Likely Artificial") or
   possibly a natural seabed formation that deserves review
   ("Potential Natural / Review"). No scientific certainty is claimed.
"""

from __future__ import annotations

ANOMALY_LABEL_UNKNOWN = "UNKNOWN ANOMALY"
ANOMALY_LABEL_KNOWN = "KNOWN TARGET"

ARTIFICIAL_LABEL = "Likely Artificial"
NATURAL_REVIEW_LABEL = "Potential Natural / Review"

# Classes SONARSHIELD is trained to recognize as man-made in principle.
ARTIFICIAL_CLASSES = {"Shipwreck", "Fishing Gear", "Pipeline/Cable"}

# Minimum segmentation area (in pixels) below which a detection is treated
# with extra suspicion of being noise / a small natural feature rather than
# a confidently-identified artificial object.
MIN_CONFIDENT_AREA_PX = 250


def flag_unknown_anomaly(confidence: float, anomaly_threshold: float = 0.5) -> str:
    """
    Confidence-threshold anomaly flag.

    NOTE: this is intentionally simple and transparent -- it flags any
    detection below the configurable anomaly threshold for human review.
    It is explicitly NOT a claim of rigorous out-of-distribution detection.
    """
    if confidence is None:
        return ANOMALY_LABEL_UNKNOWN
    return ANOMALY_LABEL_UNKNOWN if confidence < anomaly_threshold else ANOMALY_LABEL_KNOWN


def classify_natural_vs_artificial(
    cls_name: str,
    confidence: float,
    area: float,
    threshold: float = 0.5,
) -> str:
    """
    Heuristic natural/artificial filter combining class, confidence and
    segmentation area. Purely rule-based -- meant to demonstrate reducing
    false positives from natural seabed clutter, not a scientific claim.
    """
    if cls_name not in ARTIFICIAL_CLASSES:
        return NATURAL_REVIEW_LABEL

    if confidence >= threshold and area >= MIN_CONFIDENT_AREA_PX:
        return ARTIFICIAL_LABEL

    return NATURAL_REVIEW_LABEL


def detection_status(confidence: float, conf_threshold: float, anomaly_threshold: float) -> str:
    """
    Maps a detection to the simple table status shown in the UI:
    Confirmed / Review / Unknown.
    """
    if confidence < anomaly_threshold:
        return "Unknown"
    if confidence < conf_threshold:
        return "Review"
    return "Confirmed"


def anomaly_explanation() -> str:
    return (
        "Detections below the anomaly threshold are labelled **UNKNOWN "
        "ANOMALY** and routed for human review instead of being forced "
        "into one of the known classes. This is a transparent confidence "
        "rule, not a certified out-of-distribution (OOD) detection system."
    )
