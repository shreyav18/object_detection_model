# ============================================================
# VisionScan AI — Main Streamlit Application
# Project: Object Detection System using CNN Pipeline
# Author: Shreya Mishra
# File: app.py
# ============================================================

import sys
import os
import cv2
import time
import numpy as np
import streamlit as st
from PIL import Image
import json

# ────────────────────────────────────────────────────────────
# PATH FIX — Add project root to Python path
# ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from model.pipeline import (
    run_image_pipeline,
    _webcam_pipeline,
    run_video_pipeline,
    get_pipeline_status
)
from utils.export import (
    image_to_bytes,
    dataframe_to_csv_bytes,
    load_detection_history,
    clear_detection_history
)

# [FIXED] Top-level imports handled correctly to avoid loop lag
from utils.visualize import draw_all_detections
from model.detect import load_labels

# ════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="VisionScan AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


def inject_custom_css():
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #0d1117 50%, #0a0f1a 100%);
        color: #e0e0e0;
    }
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
        animation: fadeInDown 0.8s ease-out;
    }
    .main-title {
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00d4ff, #7b2ff7, #ff006e, #00d4ff);
        background-size: 300% 300%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradientShift 4s ease infinite;
        letter-spacing: -1px;
    }
    .main-subtitle {
        font-size: 1.1rem;
        color: #8899aa;
        margin-top: 0.5rem;
        animation: fadeIn 1.2s ease-out;
    }
    @keyframes gradientShift {
        0%   { background-position: 0% 50%;   }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%;   }
    }
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-30px); }
        to   { opacity: 1; transform: translateY(0);     }
    }
    @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 10px rgba(0, 212, 255, 0.3); }
        50%       { box-shadow: 0 0 25px rgba(0, 212, 255, 0.7); }
    }
    @keyframes slideInUp {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0);    }
    }
    .result-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
        animation: slideInUp 0.5s ease-out;
        animation: pulse 3s ease-in-out infinite;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(123, 47, 247, 0.3);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(0, 212, 255, 0.6);
    }
    .metric-value {
        font-size: 2.4rem;
        font-weight: 700;
        color: #00d4ff;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8899aa;
        margin-top: 0.3rem;
    }
    .uploadedFile {
        border: 2px dashed rgba(0, 212, 255, 0.4) !important;
        border-radius: 12px !important;
        background: rgba(0, 212, 255, 0.03) !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #8899aa;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d4ff22, #7b2ff722) !important;
        color: #00d4ff !important;
        border-bottom: 2px solid #00d4ff !important;
    }
    [data-testid="stSidebar"] {
        background: rgba(10, 10, 20, 0.9) !important;
        border-right: 1px solid rgba(0, 212, 255, 0.1) !important;
    }
    .stDownloadButton > button {
        background: linear-gradient(135deg, #00d4ff, #7b2ff7) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    .stDownloadButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.4) !important;
    }
    .stButton > button {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(0, 212, 255, 0.3) !important;
        color: #00d4ff !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        background: rgba(0, 212, 255, 0.1) !important;
        border-color: #00d4ff !important;
        transform: translateY(-2px) !important;
    }
    .detection-badge {
        display: inline-block;
        background: linear-gradient(135deg, #00d4ff22, #7b2ff722);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.85rem;
        color: #00d4ff;
        margin: 3px;
    }
    .status-ready { color: #00ff88; font-weight: 600; }
    .status-warning { color: #ffaa00; font-weight: 600; }
    .history-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(123, 47, 247, 0.2);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        transition: border-color 0.2s ease;
    }
    .history-card:hover { border-color: rgba(0, 212, 255, 0.4); }
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #00d4ff44, transparent);
        margin: 1.5rem 0;
    }
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0a0a0f; }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(#00d4ff, #7b2ff7);
        border-radius: 3px;
    }
    </style>
    """, unsafe_allow_html=True)


def init_session_state():
    defaults = {
        'detection_results': None,
        'webcam_active': False,
        'frame_counter': 0,
        'last_detections': [],
        'video_results': None,
        'confidence_threshold': 0.5,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_header():
    st.markdown("""
    <div class="main-header">
        <div class="main-title">🎯 VisionScan AI</div>
        <div class="main-subtitle">
            Real-Time Object Detection System &nbsp;|&nbsp;
            CNN Pipeline &nbsp;|&nbsp; MobileNetV2 &nbsp;|&nbsp;
            80 COCO Classes
        </div>
    </div>
    <div class="custom-divider"></div>
    """, unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Controls")
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

        st.markdown("### 🎯 Confidence Threshold")
        confidence = st.slider(
            label="Minimum confidence for detection",
            min_value=0.1,
            max_value=1.0,
            value=st.session_state.confidence_threshold,
            step=0.05,
            help="Higher value = fewer but more accurate detections\nLower value = more detections but may include false positives"
        )
        st.session_state.confidence_threshold = confidence

        if confidence >= 0.8:
            st.markdown("<span class='status-ready'>🟢 High Precision</span>", unsafe_allow_html=True)
        elif confidence >= 0.5:
            st.markdown("<span class='status-ready'>🟡 Balanced</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='status-warning'>🔴 High Recall (more noise)</span>", unsafe_allow_html=True)

        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

        st.markdown("### 📡 Pipeline Status")
        status = get_pipeline_status()
        for msg in status['messages']:
            st.markdown(msg)

        if status['all_ready']:
            st.markdown("<span class='status-ready'>✅ System Ready</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='status-warning'>⚠️ Check setup</span>", unsafe_allow_html=True)

        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

        st.markdown("### 🧠 Model Info")
        st.markdown("""
        | Property | Value |
        |---|---|
        | Backbone | MobileNetV2 |
        | Dataset | COCO |
        | Classes | 80 |
        | Input Size | 224×224 |
        | Framework | TensorFlow |
        """)

        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='text-align:center; color:#555; font-size:0.8rem;'>"
            "VisionScan AI v1.0<br>Shreya Mishra</div>",
            unsafe_allow_html=True
        )

    return confidence


def render_metrics(summary, nms_stats=None):
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{summary.get('total_count', 0)}</div>
            <div class='metric-label'>Objects Detected</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{summary.get('unique_classes', 0)}</div>
            <div class='metric-label'>Unique Classes</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        suppressed = nms_stats.get('suppressed_count', 0) if nms_stats else 0
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{suppressed}</div>
            <div class='metric-label'>Boxes Suppressed (NMS)</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        rate = nms_stats.get('suppression_rate', 0) if nms_stats else 0
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{rate}%</div>
            <div class='metric-label'>NMS Suppression Rate</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)


def render_detection_badges(detections):
    if not detections:
        st.info("No objects detected above the confidence threshold.")
        return

    badges_html = "<div style='margin: 0.5rem 0;'>"
    for det in detections:
        label = det['label']
        score = det['score'] * 100
        badges_html += f"<span class='detection-badge'>🔍 {label} {score:.0f}%</span>"
    badges_html += "</div>"

    st.markdown(badges_html, unsafe_allow_html=True)

def render_image_tab(confidence):
    st.markdown("### 📸 Upload Image for Detection")
    uploaded_file = st.file_uploader(
        label="Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="image_tab_uploader"  # Unique key for stability
    )

    if uploaded_file is not None:
        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            detect_clicked = st.button("🚀 Detect Objects", type="primary", use_container_width=True)
        with col_info:
            st.markdown(f"📁 **{uploaded_file.name}** | "
                        f"📏 {uploaded_file.size // 1024} KB | "
                        f"🎯 Threshold: {confidence:.0%}")

        # ── Step 1: Click hone par pipeline chalega aur state save hogi ──
        if detect_clicked:
            with st.spinner("🔍 Running CNN detection pipeline..."):
                results = run_image_pipeline(uploaded_file, confidence)
                st.session_state.detection_results = results
            st.rerun()  # Screen ko fresh render dene ke liye force rerun

        # ── Step 2: Results ko button block ke BAHAR render karenge ──
        if st.session_state.detection_results is not None:
            results = st.session_state.detection_results

            if results.get('success'):
                st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
                st.markdown("## 🎯 Detection Results")

                # Metrics row
                render_metrics(results['summary'], results.get('nms_stats'))

                # Before / After comparison
                st.markdown("### 🖼️ Before & After Comparison")
                col_orig, col_annot = st.columns(2)

                with col_orig:
                    st.markdown("**Original Image**")
                    st.image(results['original_image'], use_container_width=True)

                with col_annot:
                    st.markdown("**Detected Objects**")
                    st.image(results['annotated_image'], use_container_width=True)

                st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

                # Detection badges
                st.markdown("### 🏷️ Detected Objects")
                render_detection_badges(results['detections'])

                st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

                # Charts
                if results.get('bar_chart'):
                    st.markdown("### 📊 Object Frequency Chart")
                    st.plotly_chart(results['bar_chart'], use_container_width=True)

                if results.get('confidence_chart'):
                    st.markdown("### 📈 Confidence Scores")
                    st.plotly_chart(results['confidence_chart'], use_container_width=True)

                st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)

                # Export section
                st.markdown("### 📥 Export Results")
                col_dl1, col_dl2, col_dl3 = st.columns(3)

                with col_dl1:
                    img_bytes = image_to_bytes(results['annotated_image'], format="PNG")
                    st.download_button(
                        label="📸 Download Image",
                        data=img_bytes,
                        file_name="visionscan_detection.png",
                        mime="image/png",
                        use_container_width=True
                    )

                with col_dl2:
                    csv_bytes = dataframe_to_csv_bytes(results['dataframe'])
                    st.download_button(
                        label="📋 Download CSV",
                        data=csv_bytes,
                        file_name="visionscan_report.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with col_dl3:
                    st.download_button(
                        label="📄 Download Report",
                        data=results['text_report'].encode('utf-8'),
                        file_name="visionscan_report.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
            else:
                error_msg = results.get('error', 'Unknown error')
                st.error(f"❌ Pipeline Failed: {error_msg}")


def render_webcam_tab(confidence):
    st.markdown("### 🎥 Live Webcam Detection")
    col_start, col_stop, col_info = st.columns([1, 1, 3])

    with col_start:
        if st.button("▶️ Start Webcam", use_container_width=True):
            st.session_state.webcam_active = True
            st.session_state.frame_counter = 0
            st.session_state.last_detections = []

    with col_stop:
        if st.button("⏹️ Stop Webcam", use_container_width=True):
            st.session_state.webcam_active = False

    if st.session_state.webcam_active:
        webcam_placeholder = st.empty()
        cap = cv2.VideoCapture(0)  # Changed default fallback to 0 first

        if not cap.isOpened():
            cap = cv2.VideoCapture(1)

        if not cap.isOpened():
            st.error("❌ Webcam access failed.")
            st.session_state.webcam_active = False
            return

        max_frames = 500
        frames_captured = 0

        while st.session_state.webcam_active and frames_captured < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            st.session_state.frame_counter += 1
            frames_captured += 1

            result = _webcam_pipeline(frame_bgr, confidence, st.session_state.frame_counter)

            if result.get('success'):
                if not result.get('skipped'):
                    st.session_state.last_detections = result.get('detections', [])
                    display_frame = result.get('annotated_frame')
                else:
                    # [OPTIMIZED] Cleaned up repetitive local imports inside loop
                    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    display_frame = draw_all_detections(rgb_frame, st.session_state.last_detections, load_labels())

                if display_frame is not None:
                    webcam_placeholder.image(
                        display_frame,
                        channels="RGB",
                        use_container_width=True,
                        caption=f"Frame #{st.session_state.frame_counter} | Objects: {len(st.session_state.last_detections)}"
                    )

            time.sleep(0.03)

        cap.release()
        st.session_state.webcam_active = False
    else:
        st.markdown("<div style='text-align:center; padding: 3rem; border: 2px dashed rgba(0,212,255,0.2); border-radius: 16px; color: #8899aa;'>📷<br>Click Start Webcam</div>", unsafe_allow_html=True)


def render_video_tab(confidence):
    st.markdown("### 📹 Video File Detection")
    uploaded_video = st.file_uploader(label="Choose a video file", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_video is not None:
        temp_video_path = os.path.join(BASE_DIR, "temp_input_video.mp4")
        with open(temp_video_path, 'wb') as f:
            f.write(uploaded_video.read())

        if st.button("🎬 Process Video", type="primary"):
            output_path = os.path.join(BASE_DIR, "output_detected.mp4")
            with st.spinner("🎬 Processing video..."):
                progress_bar = st.progress(0)
                results = run_video_pipeline(temp_video_path, confidence, output_path)
                progress_bar.progress(100)
                st.session_state.video_results = results

        if st.session_state.video_results:
            results = st.session_state.video_results
            if results.get('success'):
                st.success("✅ Video processed successfully!")
                render_metrics(results.get('overall_summary', {}))

                output_path = results.get('output_path')
                if output_path and os.path.exists(output_path):
                    with open(output_path, 'rb') as f:
                        st.download_button(label="📥 Download Annotated Video", data=f.read(), file_name="output.mp4", mime="video/mp4")


def render_history_tab():
    st.markdown("### 🕐 Detection History")
    col_refresh, col_clear = st.columns(2)

    with col_refresh:
        if st.button("🔄 Refresh History"):
            st.rerun()

    with col_clear:
        if st.button("🗑️ Clear History"):
            clear_detection_history()
            st.success("History cleared!")
            st.rerun()

    history = load_detection_history()
    if not history:
        st.info("No history logs found.")
        return

    for i, session in enumerate(history):
        timestamp = session.get('timestamp', 'Unknown time')
        source = session.get('source_type', 'image').upper()
        total = session.get('total_objects', 0)
        classes = session.get('unique_classes', 0)

        st.markdown(f"""
        <div class='history-card'>
            <strong>Session #{i+1} — {source}</strong> <small>({timestamp})</small>
            <br>Total Objects: {total} | Classes: {classes}
        </div>
        """, unsafe_allow_html=True)


def main():
    init_session_state()
    inject_custom_css()
    render_header()
    confidence = render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(["📸 Image Detection", "🎥 Live Webcam", "📹 Video Detection", "🕐 History"])

    with tab1: render_image_tab(confidence)
    with tab2: render_webcam_tab(confidence)
    with tab3: render_video_tab(confidence)
    with tab4: render_history_tab()


if __name__ == "__main__":
    main()
