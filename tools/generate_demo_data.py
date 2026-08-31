"""
generate_demo_data.py
----------------------
Generates SYNTHETIC side-scan-sonar-*style* images used only for
'LOAD DEMO SONAR' / DEMO MODE in the SONARSHIELD prototype.

These are procedurally generated (speckle noise + horizontal waterfall
banding + a few embedded bright/dark shapes) -- they are NOT real sonar
recordings and are not claimed to be. They exist purely so the app has
something to run its preprocessing/detection pipeline on out of the box.

Re-run this script any time to regenerate sample_data/sonar/*.
Requires: numpy, opencv-python, pandas (already in requirements.txt).
"""

import os

import cv2
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_data", "sonar")
META_PATH = os.path.join(os.path.dirname(__file__), "..", "sample_data", "metadata.csv")

SIZE = (640, 640)  # (w, h)


def _base_seabed(size=SIZE, seed_offset=0):
    """Synthetic sonar 'waterfall' background: speckle + horizontal banding."""
    rng = np.random.default_rng(42 + seed_offset)
    w, h = size
    base = rng.normal(loc=90, scale=10, size=(h, w)).astype(np.float32)

    # Horizontal banding typical of side-scan waterfall imagery
    bands = 45 * np.sin(np.linspace(0, 30, h))[:, None]
    base += bands

    # Nadir gap (dark strip down the middle) common in real SSS mosaics
    cx = w // 2
    nadir_width = w // 18
    base[:, cx - nadir_width:cx + nadir_width] -= 45

    # Subtle low-frequency seabed texture (dunes / ripples) via blurred noise.
    # Kept mild so it reads as gentle seabed relief rather than clutter that
    # would be mistaken for targets by the demo-mode classical detector.
    coarse = rng.normal(0, 1, size=(h // 8, w // 8)).astype(np.float32)
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    base += coarse * 4

    base = np.clip(base, 0, 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (3, 3), 0)
    return base


def _draw_shipwreck(img, center):
    """Large, solid, irregular-but-compact high-return blob with an acoustic shadow."""
    cx, cy = center
    overlay = img.copy()
    pts = []
    n = 10
    for i in range(n):
        angle = 2 * np.pi * i / n
        r = RNG.uniform(28, 55)
        pts.append((int(cx + r * np.cos(angle)), int(cy + r * np.sin(angle) * 0.5)))
    pts = np.array(pts, dtype=np.int32)
    cv2.fillPoly(overlay, [pts], 235)
    # acoustic shadow trailing away from the sensor track (to the right)
    shadow_pts = pts.copy()
    shadow_pts[:, 0] += 40
    cv2.fillPoly(overlay, [shadow_pts], 20)
    cv2.fillPoly(overlay, [pts], 235)
    return cv2.addWeighted(overlay, 0.85, img, 0.15, 0)


def _draw_fishing_gear(img, center):
    """Irregular, low-solidity cluster of bright fragments (net/debris tangle).

    Drawn as a fairly tight, well-connected cluster so it reads (after the
    demo detector's closing operation) as a single tangled blob -- which is
    realistic, since individual net strands are well below the resolution
    typically achievable in side-scan sonar returns.
    """
    cx, cy = center
    out = img.copy()
    for _ in range(9):
        ox = cx + RNG.integers(-18, 18)
        oy = cy + RNG.integers(-14, 14)
        r = RNG.integers(6, 14)
        val = int(RNG.uniform(190, 245))
        cv2.circle(out, (ox, oy), r, val, -1)
    # thin connecting lines to mimic netting/rope
    for _ in range(6):
        p1 = (cx + RNG.integers(-18, 18), cy + RNG.integers(-14, 14))
        p2 = (cx + RNG.integers(-18, 18), cy + RNG.integers(-14, 14))
        cv2.line(out, p1, p2, int(RNG.uniform(170, 220)), 2)
    return out


def _draw_pipeline(img, start, end):
    """Long, thin, high-return linear feature (pipeline/cable)."""
    out = img.copy()
    cv2.line(out, start, end, 230, 5)
    cv2.line(out, (start[0], start[1] + 6), (end[0], end[1] + 6), 30, 3)  # shadow
    return out


def _add_speckle(img, amount=10):
    noise = RNG.normal(0, amount, img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def make_single_class_images():
    os.makedirs(os.path.join(OUT_DIR, "shipwreck"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "fishing_gear"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "pipeline"), exist_ok=True)

    ship = _base_seabed(seed_offset=1)
    ship = _draw_shipwreck(ship, (320, 300))
    ship = _add_speckle(ship)
    cv2.imwrite(os.path.join(OUT_DIR, "shipwreck", "shipwreck_demo.png"), ship)

    gear = _base_seabed(seed_offset=2)
    gear = _draw_fishing_gear(gear, (400, 260))
    gear = _add_speckle(gear)
    cv2.imwrite(os.path.join(OUT_DIR, "fishing_gear", "fishing_gear_demo.png"), gear)

    pipe = _base_seabed(seed_offset=3)
    pipe = _draw_pipeline(pipe, (50, 460), (590, 400))
    pipe = _add_speckle(pipe)
    cv2.imwrite(os.path.join(OUT_DIR, "pipeline", "pipeline_demo.png"), pipe)


def make_multiscan_series():
    """
    Three scans of the same small survey area, each containing:
      - the SAME fishing-gear target seen from slightly different positions
        (so multi-scan fusion has something real to merge), and
      - a shipwreck target seen in two of the three scans.
    """
    rows = []
    coords = [
        ("scan_01", 20.1234, 72.5678, "2026-08-30 10:30"),
        ("scan_02", 20.1238, 72.5682, "2026-08-30 10:31"),
        ("scan_03", 20.1236, 72.5680, "2026-08-30 10:32"),
    ]

    gear_positions = [(300, 300), (312, 292), (295, 310)]
    ship_positions = [(150, 420), None, (158, 428)]

    for i, ((scan_id, lat, lon, ts), gpos, spos) in enumerate(
        zip(coords, gear_positions, ship_positions)
    ):
        img = _base_seabed(seed_offset=10 + i)
        img = _draw_fishing_gear(img, gpos)
        if spos is not None:
            img = _draw_shipwreck(img, spos)
        img = _add_speckle(img)
        cv2.imwrite(os.path.join(OUT_DIR, f"{scan_id}.png"), img)
        rows.append({"scan_id": scan_id, "latitude": lat, "longitude": lon, "timestamp": ts})

    pd.DataFrame(rows).to_csv(META_PATH, index=False)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    make_single_class_images()
    make_multiscan_series()
    print("Synthetic demo sonar images + metadata.csv generated in sample_data/.")
