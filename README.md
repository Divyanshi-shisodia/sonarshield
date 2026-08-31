# SONARSHIELD

**AI-Powered Automated Underwater Marine Debris and Anomaly Detection System
using Side-Scan Sonar Imagery**

Team: **SonarSentinels** · Problem Statement: **SIH26057**

A single-file-entry Streamlit prototype demonstrating the full pipeline:

```
SONAR → PREPROCESS → DETECT → SEGMENT → CLASSIFY → ANOMALY → FUSE → RISK → GEOTAG → MAP → REPORT
```

---

## Features

- Side-Scan Sonar preprocessing (grayscale, resize, CLAHE, denoise, normalize)
- YOLO-Seg detection (with an honest classical-CV **Demonstration Mode** fallback
  when no trained model is available)
- Segmentation mask + bounding box visualization
- Confidence scoring
- Unknown / OOD anomaly flagging (transparent confidence-threshold rule)
- Natural / artificial filtering (rule-based, reduces seabed-clutter false positives)
- Multi-scan fusion (merges repeated observations of the same target)
- Transparent, explainable risk prioritization (0–100, with a "WHY?" breakdown)
- GPS geotagging (from an uploaded `metadata.csv` — never invented)
- Interactive map (Folium) with class / high-risk filters
- CSV / JSON report generation and download

---

## Local Setup

```bash
git clone <repo-url>
cd sonarshield
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## Demo (no dataset or model needed)

The app ships with small **synthetic** demo sonar images (see
`sample_data/README.md` for how they were generated) so it works out of
the box:

1. Go to **Analyze Sonar** → click **LOAD DEMO SONAR**.
2. Go to **Multi-Scan Analysis** → click **LOAD DEMO SCANS** → the bundled
   `sample_data/metadata.csv` is loaded automatically.
3. Go to **Map & Targets** to see fused targets plotted with GPS.
4. Go to **Reports** to download the CSV / JSON report.

## Adding a trained model

SONARSHIELD runs in **Demonstration / Sample Inference** mode (a
transparent, classical, non-deep-learning detector) until you provide a
real model. To switch to **Custom YOLO-Seg** mode:

1. Train a YOLO segmentation model on your annotated side-scan sonar data
   (see "Training your own model" below).
2. Copy the resulting weights to:
   ```
   models/sonar_model.pt
   ```
3. Restart the app (`streamlit run app.py`). The sidebar / detection
   banner will switch to **"Model: Custom YOLO-Seg"** automatically.

The app clearly labels which mode is active at all times and never
presents demo detections as if they came from the trained model.

## Training your own model

This prototype intentionally does **not** include a full training UI —
that's out of scope for the MVP. Steps to train separately:

1. Download a side-scan sonar dataset, e.g.:
   - **AI4Shipwrecks** (shipwreck imagery)
   - A Ghost Gear / fishing-gear dataset (fishing gear imagery)
   - **SubPipe** (pipeline/cable imagery)
2. Convert annotations to YOLO segmentation format (one class per
   `Shipwreck` / `Fishing Gear` / `Pipeline/Cable`).
3. Place the prepared dataset under `training_data/`.
4. Train separately, e.g.:
   ```bash
   yolo segment train data=training_data/data.yaml model=yolov8n-seg.pt epochs=100
   ```
5. Copy the resulting `best.pt` to `models/sonar_model.pt`.
6. Restart SONARSHIELD.

## Adding real datasets to the demo folders

See `sample_data/README.md`. In short: drop real SSS images into
`sample_data/sonar/shipwreck/`, `sample_data/sonar/fishing_gear/`, or
`sample_data/sonar/pipeline/`. Nothing is auto-downloaded.

---

## Deployment — Streamlit Community Cloud

1. Push this repository to GitHub (the `.gitignore` already excludes
   model weights and training data — upload those separately or use
   Git LFS / cloud storage if you want them versioned).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in, and
   click **New app**.
3. Point it at your repo, branch, and `app.py` as the entry file.
4. Deploy. `requirements.txt` installs everything needed automatically.

**If `torch` / `ultralytics` cause build issues or exceed free-tier
resource limits:** open `requirements.txt` and remove the `ultralytics`
and `torch` lines. SONARSHIELD will still run fully — it simply stays in
Demonstration Mode (no functionality is lost for the demo; only real
custom-model inference requires those two packages).

---

## Project Structure

```
sonarshield/
│
├── app.py                      # Streamlit UI + page orchestration
├── detector.py                 # Custom YOLO-Seg / Demo-mode detection engine
├── preprocessing.py            # OpenCV preprocessing pipeline
├── anomaly.py                  # Unknown-anomaly flagging + natural/artificial filter
├── risk.py                     # Transparent 0-100 risk scoring
├── fusion.py                   # Multi-scan detection fusion
├── metadata.py                 # GPS metadata loading / geotagging
├── report.py                   # CSV / JSON report generation
├── utils.py                    # Shared drawing / conversion helpers
│
├── tools/
│   └── generate_demo_data.py   # Regenerates the synthetic demo images
│
├── models/
│   ├── README.md
│   └── sonar_model.pt          # (you provide this — see above)
│
├── sample_data/
│   ├── README.md
│   ├── metadata.csv
│   └── sonar/
│       ├── shipwreck/
│       ├── fishing_gear/
│       ├── pipeline/
│       └── scan_01.png, scan_02.png, scan_03.png
│
├── training_data/               # (empty — you populate this for training)
├── .streamlit/config.toml       # dark navy/marine UI theme
├── requirements.txt
└── .gitignore
```

---

## Honesty / scope notes (read this before a demo or a judged session)

- **Demonstration Mode is not a trained model.** It's a transparent
  classical computer-vision detector (background-detrending + contour +
  shape heuristics) used only so the pipeline has something real to run
  end-to-end without a trained YOLO checkpoint. The UI always says which
  mode is active.
- **Unknown/OOD anomaly flagging** is a confidence-threshold rule, not a
  certified out-of-distribution detector.
- **Natural vs. artificial filtering** is a heuristic (class + confidence
  + area), not a scientific claim.
- **Multi-scan fusion** is simple greedy clustering by class + GPS/geometry
  proximity, not a production-grade multi-object tracker.
- **Coordinates are never invented.** If `metadata.csv` doesn't cover a
  scan, the UI shows "Location unavailable" instead of guessing.
- Nothing here implements user auth, a database, microservices, or any of
  the infrastructure explicitly out of scope for this MVP — it's one
  Streamlit process, by design.

---

## SIH Demo Script (~3 minutes)

1. **Dashboard** — show the empty state ("No analysis performed yet").
2. **Analyze Sonar** — click **LOAD DEMO SONAR**, pick the fishing-gear
   demo image. Point out: Original vs. Preprocessed panels, the
   bounding-box/mask/confidence toggles, the detection table, and open
   **Target Details** to show the risk "WHY?" breakdown.
3. Point out the **Mode: Demonstration / Sample Data** banner — explain
   it would say "Custom YOLO-Seg" once a trained model is dropped into
   `models/`.
4. **Multi-Scan Analysis** — click **LOAD DEMO SCANS**. Show the 3
   per-scan detection counts, then the **Fused Targets** cards
   ("Observations: 3, Average Confidence: X%, Fused Confidence: Y%") —
   this is the "reduce false alarms via repeated observations" story.
5. **Map & Targets** — show markers plotted from the bundled
   `metadata.csv`, filter by **High Risk**, click **Fit All Targets**.
6. **Reports** — show the live Analysis Summary metrics, then click
   **Download CSV** and **Download JSON**.
7. **Dashboard** (revisit) — now populated: Scans Analyzed, Objects
   Detected, Unknown Anomalies, High-Risk Targets, plus the two
   distribution charts.
8. **About** — one line: "manual SSS review is slow; this automates
   detection, flags what it isn't sure about, prioritizes risk, and
   hands back a geotagged report" — then name the future scope
   (Edge AI → AUV/ROV → near-real-time) as explicitly future work.
