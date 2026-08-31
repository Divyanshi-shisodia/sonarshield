"""
metadata.py
-----------
Loading and validating scan metadata (GPS + timestamp) and attaching it
to detections/scans. Coordinates are NEVER invented -- if metadata is
missing or invalid for a scan, downstream code must show
"Location unavailable" rather than a fabricated position.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

REQUIRED_COLUMNS = ["scan_id", "latitude", "longitude", "timestamp"]

LOCATION_UNAVAILABLE_MSG = "Location unavailable — GPS metadata not provided."


def load_metadata_csv(file_obj) -> "tuple[Optional[pd.DataFrame], Optional[str]]":
    """
    Parse an uploaded metadata.csv. Returns (dataframe, error_message).
    On success error_message is None. On failure dataframe is None.
    """
    try:
        df = pd.read_csv(file_obj)
    except Exception as exc:
        return None, f"Could not read metadata CSV: {exc}"

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, f"Metadata CSV is missing required column(s): {', '.join(missing)}"

    df["scan_id"] = df["scan_id"].astype(str)

    def _valid_coord(row) -> bool:
        try:
            lat, lon = float(row["latitude"]), float(row["longitude"])
            return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0
        except (TypeError, ValueError):
            return False

    df["_valid_coords"] = df.apply(_valid_coord, axis=1)
    return df, None


def lookup_scan_location(metadata_df: Optional[pd.DataFrame], scan_id: str):
    """
    Returns (latitude, longitude, timestamp) for a scan_id, or
    (None, None, None) if metadata is unavailable / invalid for that scan.
    Coordinates are only ever returned when explicitly present in the
    uploaded metadata -- never inferred or invented.
    """
    if metadata_df is None:
        return None, None, None

    match = metadata_df[metadata_df["scan_id"] == str(scan_id)]
    if match.empty:
        return None, None, None

    row = match.iloc[0]
    if not bool(row.get("_valid_coords", False)):
        return None, None, None

    return float(row["latitude"]), float(row["longitude"]), row.get("timestamp")
