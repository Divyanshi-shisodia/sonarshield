"""
SONARSHIELD
-----------
AI-Powered Automated Underwater Marine Debris and Anomaly Detection System
using Side-Scan Sonar Imagery.

Team: SonarSentinels | PS: SIH26057

Single-file-entry Streamlit app. Run with:
    streamlit run app.py
"""

from __future__ import annotations

import glob
import hashlib
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from anomaly import (
    ANOMALY_LABEL_UNKNOWN,
    anomaly_explanation,
    classify_natural_vs_artificial,
    detection_status,
    flag_unknown_anomaly,
)
from detector import SonarDetector
from fusion import fuse_scans
from metadata import LOCATION_UNAVAILABLE_MSG, load_metadata_csv, lookup_scan_location
from preprocessing import preprocess_sonar_image
from report import generate_csv_bytes, generate_json_bytes
from risk import score_detection
from utils import (
    bgr_to_pil,
    crop_detection,
    draw_detections,
    load_image_from_upload,
    risk_badge_html,
    status_badge_html,
)

try:
    import folium
    from streamlit_folium import st_folium

    FOLIUM_AVAILABLE = True
except Exception:
    FOLIUM_AVAILABLE = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_PATH = "models/sonar_model.pt"
SAMPLE_DIR = "sample_data/sonar"
SAMPLE_METADATA_PATH = "sample_data/metadata.csv"
ACCEPTED_TYPES = ["png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(
    page_title="SONARSHIELD",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 12px 14px;
    }
    .sonarshield-card {
        background-color: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .sonarshield-tag {
        color: #7FDBFF;
        letter-spacing: 1px;
        font-size: 0.78rem;
        text-transform: uppercase;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def init_state():
    defaults = {
        "conf_threshold": 0.50,
        "anomaly_threshold": 0.50,
        "targets": [],          # unified registry powering Dashboard / Map / Reports
        "scans_analyzed": 0,
        "next_target_num": 1,
        "current_scan": None,   # currently displayed single-scan result (Analyze Sonar page)
        "current_scan_key": None,
        "multi_scan_result": None,  # currently displayed multi-scan / fusion result
        "metadata_df": None,
        "metadata_source": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


@st.cache_resource(show_spinner=False)
def get_detector(model_path: str) -> SonarDetector:
    return SonarDetector(model_path)


detector = get_detector(MODEL_PATH)


def next_target_id() -> str:
    n = st.session_state.next_target_num
    st.session_state.next_target_num += 1
    return f"T{n:03d}"


def file_signature(raw_bytes: bytes) -> str:
    return hashlib.md5(raw_bytes).hexdigest()


# ---------------------------------------------------------------------------
# Shared enrichment: detection -> scored target (anomaly + nature + risk)
# ---------------------------------------------------------------------------


def enrich_detection(det: dict, conf_threshold: float, anomaly_threshold: float,
                      observations: int = 1, scan_ids=None, latitude=None,
                      longitude=None, confidence_override=None, crop=None,
                      timestamp=None) -> dict:
    conf = confidence_override if confidence_override is not None else det.get("confidence", 0.0)
    anomaly_status = flag_unknown_anomaly(conf, anomaly_threshold)
    is_anomaly = anomaly_status == ANOMALY_LABEL_UNKNOWN
    nature_status = classify_natural_vs_artificial(
        det.get("class", "Unknown"), conf, det.get("area", 0), conf_threshold
    )
    status = detection_status(conf, conf_threshold, anomaly_threshold)

    scoring_input = {"class": det.get("class", "Unknown"), "confidence": conf, "area": det.get("area", 0)}
    score, category, reasons = score_detection(scoring_input, is_anomaly, observations)

    return {
        "target_id": next_target_id(),
        "class": det.get("class", "Unknown"),
        "confidence": conf,
        "area": det.get("area", 0),
        "bbox": det.get("bbox"),
        "mask": det.get("mask"),
        "observations": observations,
        "scan_ids": scan_ids or [],
        "latitude": latitude,
        "longitude": longitude,
        "anomaly_status": anomaly_status,
        "nature_status": nature_status,
        "status": status,
        "risk_score": score,
        "risk_category": category,
        "risk_reasons": reasons,
        "crop": crop,
        "timestamp": timestamp,
    }


def targets_dataframe(targets, include_class_filter=None, high_risk_only=False):
    rows = []
    for t in targets:
        if include_class_filter and include_class_filter != "All":
            if include_class_filter == "High Risk":
                if t["risk_category"] not in ("High", "Critical"):
                    continue
            elif t["class"] != include_class_filter:
                continue
        if high_risk_only and t["risk_category"] not in ("High", "Critical"):
            continue
        rows.append(
            {
                "Target ID": t["target_id"],
                "Class": t["class"],
                "Confidence": f'{t["confidence"] * 100:.0f}%',
                "Risk": f'{t["risk_score"]:.0f} ({t["risk_category"]})',
                "Observations": t["observations"],
                "Latitude": t["latitude"],
                "Longitude": t["longitude"],
                "Status": t["status"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


def render_header():
    st.markdown(
        """
        <div class="sonarshield-tag">SIH26057 &nbsp;|&nbsp; Side-Scan Sonar Analysis</div>
        <h1 style="margin-top:0;margin-bottom:0;">🌊 SONARSHIELD</h1>
        <p style="opacity:0.75;margin-top:2px;">AI-Powered Underwater Debris &amp; Anomaly Intelligence</p>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------


def page_dashboard():
    render_header()
    st.markdown(
        "> *“Automated analysis of Side-Scan Sonar imagery for underwater debris "
        "and anomalous target detection.”*"
    )
    st.markdown("---")

    targets = st.session_state.targets
    if not targets:
        st.info("No analysis performed yet. Upload sonar data to begin.")
        st.caption("Head to **Analyze Sonar** or **Multi-Scan Analysis** in the sidebar to get started.")
        return

    unknown_count = sum(1 for t in targets if t["anomaly_status"] == ANOMALY_LABEL_UNKNOWN)
    high_risk_count = sum(1 for t in targets if t["risk_category"] in ("High", "Critical"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scans Analyzed", st.session_state.scans_analyzed)
    c2.metric("Objects Detected", len(targets))
    c3.metric("Unknown Anomalies", unknown_count)
    c4.metric("High-Risk Targets", high_risk_count)

    st.markdown("###")
    col_a, col_b = st.columns(2)

    with col_a:
        class_counts = pd.Series([t["class"] for t in targets]).value_counts().reset_index()
        class_counts.columns = ["Class", "Count"]
        fig = px.bar(class_counts, x="Class", y="Count", title="Detections by Class")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        risk_counts = pd.Series([t["risk_category"] for t in targets]).value_counts()
        risk_order = ["Low", "Medium", "High", "Critical"]
        risk_counts = risk_counts.reindex(risk_order).fillna(0).reset_index()
        risk_counts.columns = ["Risk", "Count"]
        fig2 = px.bar(
            risk_counts, x="Risk", y="Count", title="Targets by Risk Category",
            color="Risk",
            color_discrete_map={"Low": "#2ECC71", "Medium": "#F1C40F", "High": "#E67E22", "Critical": "#E74C3C"},
        )
        fig2.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    avg_conf = np.mean([t["confidence"] for t in targets]) if targets else 0.0
    known_count = len(targets) - unknown_count
    st.markdown("#### Analysis Summary")
    s1, s2, s3 = st.columns(3)
    s1.metric("Known Targets", known_count)
    s2.metric("Average Confidence", f"{avg_conf * 100:.1f}%")
    s3.metric("Detector Mode", "Custom YOLO-Seg" if detector.mode == "custom" else "Demonstration")


# ---------------------------------------------------------------------------
# Page: Analyze Sonar
# ---------------------------------------------------------------------------


def list_single_demo_images():
    paths = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*", "*.png")))
    return paths


def render_mode_banner():
    if detector.mode == "custom":
        st.success(f"**Model: Custom YOLO-Seg** — {detector.info.message}")
    else:
        st.warning(f"**Mode: Demonstration / Sample Data** — {detector.info.message}")


def process_single_image(image_bgr: np.ndarray, source_label: str):
    pre = preprocess_sonar_image(image_bgr)
    raw_detections = detector.detect(pre.normalized_bgr, conf_threshold=st.session_state.conf_threshold)

    lat, lon = None, None
    if st.session_state.metadata_df is not None:
        lat, lon, _ = lookup_scan_location(st.session_state.metadata_df, os.path.splitext(source_label)[0])

    targets = []
    for det in raw_detections:
        crop = crop_detection(pre.normalized_bgr, det.get("bbox"))
        t = enrich_detection(
            det,
            st.session_state.conf_threshold,
            st.session_state.anomaly_threshold,
            observations=1,
            scan_ids=[source_label],
            latitude=lat,
            longitude=lon,
            crop=crop,
        )
        targets.append(t)

    result = {
        "source_label": source_label,
        "preprocess": pre,
        "targets": targets,
        "latitude": lat,
        "longitude": lon,
    }
    st.session_state.current_scan = result
    st.session_state.targets.extend(targets)
    st.session_state.scans_analyzed += 1


def page_analyze_sonar():
    render_header()
    st.subheader("Analyze Sonar")
    render_mode_banner()

    col_up, col_demo = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload a side-scan sonar image", type=ACCEPTED_TYPES, key="single_upload"
        )
    with col_demo:
        demo_paths = list_single_demo_images()
        demo_labels = [os.path.relpath(p, SAMPLE_DIR) for p in demo_paths]
        chosen_demo = st.selectbox("Demo sample", demo_labels) if demo_labels else None
        load_demo_clicked = st.button("📡 LOAD DEMO SONAR", use_container_width=True)

    new_image_bgr = None
    new_source_label = None

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        sig = f"upload:{file_signature(raw_bytes)}"
        if sig != st.session_state.current_scan_key:
            img = load_image_from_upload(uploaded)
            if img is None:
                st.error("Could not read that file as an image. Please upload a valid PNG/JPG/TIFF.")
            else:
                new_image_bgr = img
                new_source_label = uploaded.name
                st.session_state.current_scan_key = sig

    elif load_demo_clicked and chosen_demo:
        demo_path = os.path.join(SAMPLE_DIR, chosen_demo)
        sig = f"demo:{demo_path}"
        img = cv2.imread(demo_path)
        if img is None:
            st.error(f"Could not load demo image at {demo_path}.")
        else:
            new_image_bgr = img
            new_source_label = os.path.basename(demo_path)
            st.session_state.current_scan_key = sig

    if new_image_bgr is not None:
        with st.spinner("Running preprocessing + detection pipeline..."):
            process_single_image(new_image_bgr, new_source_label)

    result = st.session_state.current_scan
    if result is None:
        st.info("Upload a sonar image or click **LOAD DEMO SONAR** to begin.")
        return

    pre = result["preprocess"]
    targets = result["targets"]

    st.markdown("---")
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.markdown("**ORIGINAL SONAR**")
        st.image(bgr_to_pil(pre.original_bgr), use_container_width=True)
    with img_col2:
        st.markdown("**PREPROCESSED SONAR**")
        st.image(pre.normalized, use_container_width=True, clamp=True)

    st.markdown("#### Detection Visualization")
    t1, t2, t3 = st.columns(3)
    show_boxes = t1.checkbox("☑ Bounding Boxes", value=True)
    show_masks = t2.checkbox("☑ Segmentation Masks", value=True)
    show_conf = t3.checkbox("☑ Confidence", value=True)

    annotated = draw_detections(pre.normalized_bgr, targets, show_boxes, show_masks, show_conf)
    st.image(bgr_to_pil(annotated), use_container_width=True)

    if not targets:
        st.warning("No detections found. Try lowering the Confidence Threshold in the sidebar.")
        return

    st.markdown("#### Detection Table")
    table_rows = [
        {
            "ID": t["target_id"],
            "Class": t["class"],
            "Confidence": f'{t["confidence"] * 100:.0f}%',
            "Area (px)": t["area"],
            "Status": t["status"],
        }
        for t in targets
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    with st.expander("ℹ️ UNKNOWN / OOD ANOMALY FLAGGING — how this works"):
        st.write(anomaly_explanation())

    st.markdown("#### Target Details")
    target_ids = [t["target_id"] for t in targets]
    selected_id = st.selectbox("Select a detection", target_ids)
    selected = next(t for t in targets if t["target_id"] == selected_id)
    render_target_details(selected)


def render_target_details(t: dict):
    d1, d2 = st.columns([1, 2])
    with d1:
        if t.get("crop") is not None and t["crop"].size > 0:
            st.image(bgr_to_pil(t["crop"]), caption=f"Crop — {t['target_id']}", use_container_width=True)
        else:
            st.caption("No crop available.")
    with d2:
        st.markdown(f"### TARGET {t['target_id']}")
        st.markdown(f"**Class:** {t['class']}")
        st.markdown(f"**Confidence:** {t['confidence'] * 100:.0f}%")
        st.markdown(
            f"**Risk:** {risk_badge_html(t['risk_category'], t['risk_score'])}", unsafe_allow_html=True
        )
        st.markdown(f"**Observations:** {t['observations']}")
        if t["latitude"] is not None and t["longitude"] is not None:
            st.markdown(f"**Location:** {t['latitude']:.4f}, {t['longitude']:.4f}")
        else:
            st.markdown(f"**Location:** {LOCATION_UNAVAILABLE_MSG}")
        st.markdown(f"**Anomaly Status:** {t['anomaly_status']}")
        st.markdown(f"**Nature:** {t['nature_status']}")
        st.markdown(f"**Status:** {status_badge_html(t['status'])}", unsafe_allow_html=True)

        with st.expander("WHY? (risk score breakdown)"):
            for r in t["risk_reasons"]:
                st.write(f"- {r}")


# ---------------------------------------------------------------------------
# Page: Multi-Scan Analysis
# ---------------------------------------------------------------------------


def list_multiscan_demo_files():
    return sorted(glob.glob(os.path.join(SAMPLE_DIR, "scan_*.png")))


def page_multiscan():
    render_header()
    st.subheader("Multi-Scan Analysis")
    st.caption("Fuse multiple scans for better accuracy")
    render_mode_banner()

    st.markdown("#### 1. Provide scans")
    up_col, demo_col = st.columns([2, 1])
    with up_col:
        uploaded_files = st.file_uploader(
            "Upload multiple sonar images", type=ACCEPTED_TYPES,
            accept_multiple_files=True, key="multi_upload",
        )
    with demo_col:
        load_demo = st.button("📡 LOAD DEMO SCANS", use_container_width=True)

    st.markdown("#### 2. (Optional) Upload GPS metadata")
    meta_file = st.file_uploader(
        "metadata.csv — columns: scan_id, latitude, longitude, timestamp",
        type=["csv"], key="metadata_upload",
    )
    if meta_file is not None:
        df, err = load_metadata_csv(meta_file)
        if err:
            st.error(err)
        else:
            st.session_state.metadata_df = df
            st.session_state.metadata_source = meta_file.name
            st.success(f"Loaded metadata for {len(df)} scan(s) from {meta_file.name}.")

    run_clicked = st.button("▶ Run Multi-Scan Analysis", type="primary")

    scans_to_process = None  # list of (label, bgr_image)

    if load_demo:
        demo_files = list_multiscan_demo_files()
        if not demo_files:
            st.error("No demo scans found in sample_data/sonar/.")
        else:
            scans_to_process = [(os.path.basename(p), cv2.imread(p)) for p in demo_files]
            if st.session_state.metadata_df is None and os.path.isfile(SAMPLE_METADATA_PATH):
                df, err = load_metadata_csv(SAMPLE_METADATA_PATH)
                if not err:
                    st.session_state.metadata_df = df
                    st.session_state.metadata_source = "sample_data/metadata.csv (bundled demo)"

    elif run_clicked and uploaded_files:
        scans_to_process = []
        for f in uploaded_files:
            img = load_image_from_upload(f)
            if img is None:
                st.error(f"Skipped '{f.name}' — could not read it as an image.")
                continue
            scans_to_process.append((f.name, img))

    elif run_clicked and not uploaded_files:
        st.warning("Upload at least one image, or use LOAD DEMO SCANS.")

    if scans_to_process:
        with st.spinner(f"Analyzing {len(scans_to_process)} scan(s) and fusing detections..."):
            scan_results = []
            per_scan_summary = []
            for label, img in scans_to_process:
                pre = preprocess_sonar_image(img)
                dets = detector.detect(pre.normalized_bgr, conf_threshold=st.session_state.conf_threshold)
                scan_id = os.path.splitext(label)[0]
                lat, lon, ts = lookup_scan_location(st.session_state.metadata_df, scan_id)
                scan_results.append(
                    {
                        "scan_id": scan_id,
                        "detections": dets,
                        "image_shape": pre.normalized_bgr.shape[:2],
                        "latitude": lat,
                        "longitude": lon,
                    }
                )
                per_scan_summary.append(
                    {"Scan": label, "Detections": len(dets), "Latitude": lat, "Longitude": lon}
                )

            fused = fuse_scans(scan_results)
            enriched_targets = []
            for ft in fused:
                enriched = enrich_detection(
                    {"class": ft["class"], "area": ft.get("area", 0)},
                    st.session_state.conf_threshold,
                    st.session_state.anomaly_threshold,
                    observations=ft["observations"],
                    scan_ids=ft["scan_ids"],
                    latitude=ft["latitude"],
                    longitude=ft["longitude"],
                    confidence_override=ft["fused_confidence"],
                )
                enriched["avg_confidence"] = ft["avg_confidence"]
                enriched["fused_confidence"] = ft["fused_confidence"]
                enriched["bbox"] = ft.get("bbox")
                enriched["mask"] = ft.get("mask")
                enriched_targets.append(enriched)

            st.session_state.multi_scan_result = {
                "per_scan_summary": per_scan_summary,
                "targets": enriched_targets,
            }
            st.session_state.targets.extend(enriched_targets)
            st.session_state.scans_analyzed += len(scan_results)

    result = st.session_state.multi_scan_result
    if result is None:
        st.info("Provide scans and run analysis to see fused targets here.")
        return

    st.markdown("---")
    st.markdown("#### Per-Scan Detections")
    st.dataframe(pd.DataFrame(result["per_scan_summary"]), use_container_width=True, hide_index=True)

    st.markdown("#### Fused Targets")
    if not result["targets"]:
        st.warning("No detections found across the provided scans.")
        return

    for t in result["targets"]:
        with st.container():
            st.markdown(
                f"""
                <div class="sonarshield-card">
                <b>Target {t['target_id']}</b><br>
                Class: {t['class']}<br>
                Observations: {t['observations']}<br>
                Average Confidence: {t.get('avg_confidence', t['confidence']) * 100:.0f}%<br>
                Fused Confidence: {t.get('fused_confidence', t['confidence']) * 100:.0f}%<br>
                Risk: {risk_badge_html(t['risk_category'], t['risk_score'])}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "Fusion matches repeated detections across scans using class, GPS proximity "
        "(when available) or in-frame position/size similarity otherwise. This is a "
        "simple demonstration, not a certified multi-object tracker."
    )


# ---------------------------------------------------------------------------
# Page: Map & Targets
# ---------------------------------------------------------------------------


def page_map():
    render_header()
    st.subheader("Map & Targets")

    targets = st.session_state.targets
    if not targets:
        st.info("No analysis performed yet. Upload sonar data to begin.")
        return

    classes_present = sorted({t["class"] for t in targets})
    filter_options = ["All"] + classes_present + ["High Risk"]
    selected_filter = st.selectbox("Filter", filter_options)

    filtered = []
    for t in targets:
        if selected_filter == "All":
            filtered.append(t)
        elif selected_filter == "High Risk":
            if t["risk_category"] in ("High", "Critical"):
                filtered.append(t)
        elif t["class"] == selected_filter:
            filtered.append(t)

    geo_targets = [t for t in filtered if t["latitude"] is not None and t["longitude"] is not None]
    missing_geo = len(filtered) - len(geo_targets)

    if missing_geo:
        st.caption(f"⚠️ {LOCATION_UNAVAILABLE_MSG} ({missing_geo} target(s) without GPS.)")

    if not geo_targets:
        st.warning(LOCATION_UNAVAILABLE_MSG)
        return

    fit_clicked = st.button("🎯 Fit All Targets")

    if FOLIUM_AVAILABLE:
        center_lat = float(np.mean([t["latitude"] for t in geo_targets]))
        center_lon = float(np.mean([t["longitude"] for t in geo_targets]))
        fmap = folium.Map(location=[center_lat, center_lon], zoom_start=15, tiles="CartoDB dark_matter")

        color_map = {"Shipwreck": "orange", "Fishing Gear": "green", "Pipeline/Cable": "cadetblue", "Unknown": "red"}
        bounds = []
        for t in geo_targets:
            popup_html = (
                f"<b>{t['target_id']}</b><br>"
                f"Class: {t['class']}<br>"
                f"Confidence: {t['confidence'] * 100:.0f}%<br>"
                f"Risk Score: {t['risk_score']:.0f} ({t['risk_category']})<br>"
                f"Lat/Lon: {t['latitude']:.5f}, {t['longitude']:.5f}<br>"
                f"Observations: {t['observations']}<br>"
                f"Status: {t['status']}"
            )
            folium.Marker(
                location=[t["latitude"], t["longitude"]],
                popup=folium.Popup(popup_html, max_width=250),
                icon=folium.Icon(color=color_map.get(t["class"], "gray")),
            ).add_to(fmap)
            bounds.append([t["latitude"], t["longitude"]])

        if fit_clicked and bounds:
            fmap.fit_bounds(bounds)

        st_folium(fmap, use_container_width=True, height=520, key="sonarshield_map")
    else:
        st.warning(
            "The 'folium' / 'streamlit-folium' packages are not installed in this "
            "environment — showing a simplified fallback map instead."
        )
        map_df = pd.DataFrame(
            {"lat": [t["latitude"] for t in geo_targets], "lon": [t["longitude"] for t in geo_targets]}
        )
        st.map(map_df, use_container_width=True)

    st.markdown("#### Targets")
    st.dataframe(targets_dataframe(geo_targets), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: Reports
# ---------------------------------------------------------------------------


def page_reports():
    render_header()
    st.subheader("Reports")

    targets = st.session_state.targets
    if not targets:
        st.info("No analysis performed yet. Upload sonar data to begin.")
        return

    unknown_count = sum(1 for t in targets if t["anomaly_status"] == ANOMALY_LABEL_UNKNOWN)
    known_count = len(targets) - unknown_count
    high_risk_count = sum(1 for t in targets if t["risk_category"] in ("High", "Critical"))
    avg_conf = np.mean([t["confidence"] for t in targets])

    st.markdown("#### Analysis Summary")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Scans", st.session_state.scans_analyzed)
    m2.metric("Objects", len(targets))
    m3.metric("Known", known_count)
    m4.metric("Unknown", unknown_count)
    m5.metric("High-Risk", high_risk_count)
    m6.metric("Avg. Confidence", f"{avg_conf * 100:.0f}%")

    st.markdown("#### All Targets")
    st.dataframe(targets_dataframe(targets), use_container_width=True, hide_index=True)

    st.markdown("#### Download")
    csv_bytes = generate_csv_bytes(targets)
    json_bytes = generate_json_bytes(targets)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "⬇ Download CSV", data=csv_bytes, file_name="sonarshield_report.csv",
        mime="text/csv", use_container_width=True,
    )
    dl2.download_button(
        "⬇ Download JSON", data=json_bytes, file_name="sonarshield_report.json",
        mime="application/json", use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Page: About
# ---------------------------------------------------------------------------


def page_about():
    render_header()
    st.subheader("About")

    st.markdown("#### Problem")
    st.write(
        "Manual inspection of large Side-Scan Sonar logs is slow, tedious and prone to error."
    )

    st.markdown("#### Solution")
    st.write(
        "SONARSHIELD automates sonar analysis to detect man-made underwater targets, "
        "flag unknown anomalies, prioritize risks and generate location-based reports."
    )

    st.markdown("#### Prototype Scope")
    st.write("Shipwreck | Fishing Gear | Pipeline/Cable | Unknown Anomaly")

    st.markdown("#### Future Scope")
    st.info("Edge AI → AUV/ROV → Near-real-time analysis *(future scope — not implemented in this prototype)*")

    st.markdown("---")
    st.caption("Team: SonarSentinels · Problem Statement: SIH26057")


# ---------------------------------------------------------------------------
# Sidebar / navigation
# ---------------------------------------------------------------------------


def render_sidebar():
    with st.sidebar:
        st.markdown("## 🌊 SONARSHIELD")
        page = st.radio(
            "Navigation",
            ["Dashboard", "Analyze Sonar", "Multi-Scan Analysis", "Map & Targets", "Reports", "About"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.session_state.conf_threshold = st.slider(
            "Confidence Threshold", 0.0, 1.0, st.session_state.conf_threshold, 0.05
        )
        st.session_state.anomaly_threshold = st.slider(
            "Anomaly Threshold", 0.0, 1.0, st.session_state.anomaly_threshold, 0.05
        )
        st.markdown("---")
        st.caption(f"Detector mode: **{'Custom YOLO-Seg' if detector.mode == 'custom' else 'Demonstration'}**")
        if st.session_state.metadata_source:
            st.caption(f"Metadata: {st.session_state.metadata_source}")
        if st.button("🔄 Reset Session", use_container_width=True):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
        st.markdown("---")
        st.caption("SONARSHIELD · SIH26057 · SonarSentinels")
        return page


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    page = render_sidebar()
    pages = {
        "Dashboard": page_dashboard,
        "Analyze Sonar": page_analyze_sonar,
        "Multi-Scan Analysis": page_multiscan,
        "Map & Targets": page_map,
        "Reports": page_reports,
        "About": page_about,
    }
    pages[page]()


if __name__ == "__main__":
    main()
