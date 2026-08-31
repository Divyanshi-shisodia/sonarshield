"""
risk.py
-------
Transparent, explainable risk scoring for detected targets.

Risk Score is always computed dynamically from real detection fields --
never hardcoded. Score range: 0-100.
"""

from __future__ import annotations

from typing import List, Tuple

CLASS_BASE_WEIGHT = {
    "Shipwreck": 70,
    "Fishing Gear": 80,
    "Pipeline/Cable": 75,
    "Unknown": 60,
}

# Reference area (in pixels, at the app's standard 640x640 preprocessing
# resolution) used to normalize the "size" contribution to risk.
REFERENCE_AREA_PX = 15000


def risk_category(score: float) -> str:
    if score <= 30:
        return "Low"
    if score <= 60:
        return "Medium"
    if score <= 80:
        return "High"
    return "Critical"


def compute_risk_score(
    cls_name: str,
    confidence: float,
    area: float,
    is_anomaly: bool,
    observation_count: int = 1,
) -> Tuple[float, List[str]]:
    """
    Combine transparent factors into a single 0-100 risk score.

    Returns (score, reasons) where `reasons` is a short list of
    human-readable bullet points explaining the score (shown as "WHY?"
    in the UI).
    """
    reasons: List[str] = []

    base = CLASS_BASE_WEIGHT.get(cls_name, CLASS_BASE_WEIGHT["Unknown"])
    reasons.append(f"Base hazard weight for class '{cls_name}': {base}")

    conf_factor = 0.6 + 0.4 * max(0.0, min(1.0, confidence))
    score = base * conf_factor
    if confidence >= 0.75:
        reasons.append("High detection confidence")
    elif confidence < 0.5:
        reasons.append("Low detection confidence (reduces certainty)")

    area_ratio = min(2.0, area / REFERENCE_AREA_PX) if area else 0.0
    area_bonus = area_ratio * 10
    score += area_bonus
    if area_ratio >= 1.0:
        reasons.append("Large detected area")
    elif area_ratio < 0.3:
        reasons.append("Small detected area")

    if is_anomaly:
        score += 8
        reasons.append("Flagged as an unknown anomaly (extra caution applied)")

    if observation_count > 1:
        repeat_bonus = min(10, (observation_count - 1) * 4)
        score += repeat_bonus
        reasons.append(f"Confirmed across {observation_count} repeated observations")

    score = max(0.0, min(100.0, score))
    return round(score, 1), reasons


def score_detection(detection: dict, is_anomaly: bool, observation_count: int = 1):
    """Convenience wrapper operating directly on a detection dict."""
    score, reasons = compute_risk_score(
        cls_name=detection.get("class", "Unknown"),
        confidence=detection.get("confidence", 0.0),
        area=detection.get("area", 0.0),
        is_anomaly=is_anomaly,
        observation_count=observation_count,
    )
    return score, risk_category(score), reasons
