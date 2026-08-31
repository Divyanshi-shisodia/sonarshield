"""
fusion.py
---------
Multi-scan fusion: merges detections that likely represent the same
physical target seen across multiple sonar passes/scans.

Matching signal (in order of preference, whichever is available):
    1. Same/similar class
    2. GPS proximity between the scans (haversine distance), if metadata
       is available
    3. Otherwise, normalized centroid distance + bounding-box size
       similarity within each scan's own image frame

This is a simple greedy clustering approach for demonstration purposes.
It does NOT claim to be a robust, production-grade multi-object tracker --
scans are assumed to be roughly of the same survey area.
"""

from __future__ import annotations

import math
from typing import List, Optional

CENTROID_DIST_THRESHOLD = 0.18   # normalized (0-1) image-diagonal fraction
SIZE_RATIO_THRESHOLD = 2.5       # max allowed ratio between bbox areas
GPS_DISTANCE_THRESHOLD_M = 120.0  # meters -- generous enough to cover GPS
                                   # drift/spacing between repeated survey
                                   # passes over the same seafloor target


def _centroid(bbox, w, h):
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2.0) / max(1, w)
    cy = ((y1 + y2) / 2.0) / max(1, h)
    return cx, cy


def _haversine_m(lat1, lon1, lat2, lon2) -> float:
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def _bbox_area(bbox):
    x1, y1, x2, y2 = bbox
    return max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))


def _same_target(a: dict, b: dict) -> bool:
    if a["class"] != b["class"]:
        return False

    lat_a, lon_a = a.get("latitude"), a.get("longitude")
    lat_b, lon_b = b.get("latitude"), b.get("longitude")

    if None not in (lat_a, lon_a, lat_b, lon_b):
        dist = _haversine_m(lat_a, lon_a, lat_b, lon_b)
        return dist <= GPS_DISTANCE_THRESHOLD_M

    # Fall back to in-frame geometry similarity when GPS is unavailable.
    cx_a, cy_a = a["centroid"]
    cx_b, cy_b = b["centroid"]
    centroid_dist = math.hypot(cx_a - cx_b, cy_a - cy_b)

    area_a = max(1.0, a["bbox_area"])
    area_b = max(1.0, b["bbox_area"])
    size_ratio = max(area_a, area_b) / min(area_a, area_b)

    return centroid_dist <= CENTROID_DIST_THRESHOLD and size_ratio <= SIZE_RATIO_THRESHOLD


def fuse_scans(scan_results: List[dict]) -> List[dict]:
    """
    scan_results: list of dicts, one per scan, each with:
        {
            "scan_id": str,
            "detections": [ {class, confidence, bbox, area, mask, ...}, ... ],
            "image_shape": (h, w),
            "latitude": Optional[float],
            "longitude": Optional[float],
        }

    Returns a list of fused "target" dicts:
        {
            "target_id": "T001",
            "class": "Fishing Gear",
            "observations": 3,
            "avg_confidence": 0.86,
            "fused_confidence": 0.90,
            "max_risk_inputs": {...},   # best area/confidence seen
            "latitude": Optional[float],
            "longitude": Optional[float],
            "scan_ids": [...],
            "source_detections": [...],
        }
    """
    flat = []
    for scan in scan_results:
        h, w = scan.get("image_shape", (1, 1))
        for det in scan.get("detections", []):
            cx, cy = _centroid(det["bbox"], w, h)
            flat.append(
                {
                    **det,
                    "scan_id": scan["scan_id"],
                    "centroid": (cx, cy),
                    "bbox_area": _bbox_area(det["bbox"]),
                    "latitude": scan.get("latitude"),
                    "longitude": scan.get("longitude"),
                }
            )

    clusters: List[List[dict]] = []
    for det in flat:
        placed = False
        for cluster in clusters:
            # Only merge with a cluster that doesn't already contain a
            # detection from the same scan (a single scan shouldn't fuse
            # with itself).
            if any(d["scan_id"] == det["scan_id"] for d in cluster):
                continue
            if any(_same_target(det, d) for d in cluster):
                cluster.append(det)
                placed = True
                break
        if not placed:
            clusters.append([det])

    targets = []
    for i, cluster in enumerate(clusters, start=1):
        confidences = [d["confidence"] for d in cluster]
        avg_conf = sum(confidences) / len(confidences)

        # Noisy-OR style fusion: independent confirmations increase
        # certainty. Clipped to keep it a believable probability.
        fused = 1.0
        for c in confidences:
            fused *= (1.0 - c)
        fused_conf = min(0.99, 1.0 - fused) if len(cluster) > 1 else avg_conf

        lat_vals = [d["latitude"] for d in cluster if d.get("latitude") is not None]
        lon_vals = [d["longitude"] for d in cluster if d.get("longitude") is not None]

        best = max(cluster, key=lambda d: d["confidence"])

        targets.append(
            {
                "target_id": f"T{i:03d}",
                "class": cluster[0]["class"],
                "observations": len(cluster),
                "avg_confidence": round(avg_conf, 3),
                "fused_confidence": round(fused_conf, 3),
                "area": best["area"],
                "bbox": best["bbox"],
                "mask": best.get("mask"),
                "latitude": (sum(lat_vals) / len(lat_vals)) if lat_vals else None,
                "longitude": (sum(lon_vals) / len(lon_vals)) if lon_vals else None,
                "scan_ids": [d["scan_id"] for d in cluster],
                "source_detections": cluster,
            }
        )

    return targets
