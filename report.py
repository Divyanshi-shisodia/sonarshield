"""
report.py
---------
Generates the downloadable CSV and JSON reports from fused targets.
All values are pulled from actual processing results -- nothing is
hardcoded here.
"""

from __future__ import annotations

import json
from io import StringIO
from typing import List

import pandas as pd

CSV_COLUMNS = [
    "Detection ID",
    "Target ID",
    "Class",
    "Confidence",
    "Risk Score",
    "Status",
    "Latitude",
    "Longitude",
    "Observation Count",
    "Timestamp",
]


def build_report_rows(targets: List[dict]) -> List[dict]:
    """
    targets: list of enriched target dicts, each expected to contain:
        target_id, class, fused_confidence, risk_score, risk_category,
        latitude, longitude, observations, timestamp (optional)
    """
    rows = []
    for i, t in enumerate(targets, start=1):
        rows.append(
            {
                "Detection ID": f"D{i:04d}",
                "Target ID": t.get("target_id"),
                "Class": t.get("class"),
                "Confidence": round(float(t.get("fused_confidence", t.get("confidence", 0.0))), 3),
                "Risk Score": t.get("risk_score"),
                "Status": t.get("risk_category", t.get("status")),
                "Latitude": t.get("latitude"),
                "Longitude": t.get("longitude"),
                "Observation Count": t.get("observations", 1),
                "Timestamp": t.get("timestamp"),
            }
        )
    return rows


def generate_csv_bytes(targets: List[dict]) -> bytes:
    rows = build_report_rows(targets)
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    buf = StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def generate_json_bytes(targets: List[dict]) -> bytes:
    structured = []
    for t in targets:
        structured.append(
            {
                "target_id": t.get("target_id"),
                "class": t.get("class"),
                "confidence": round(float(t.get("fused_confidence", t.get("confidence", 0.0))), 3),
                "risk_score": t.get("risk_score"),
                "status": t.get("risk_category", t.get("status")),
                "latitude": t.get("latitude"),
                "longitude": t.get("longitude"),
                "observation_count": t.get("observations", 1),
                "timestamp": t.get("timestamp"),
            }
        )
    return json.dumps(structured, indent=2, default=str).encode("utf-8")
