"""
Modern Streamlit Frontend for Blind Assistant Navigation System.

Architecture notes:
- Uses st.session_state to persist camera, models, and audio across reruns.
- Camera is opened/closed explicitly via Start/Stop buttons; never left
  dangling between reruns.
- The detection loop uses st.empty() placeholders and time.sleep() to yield
  back to Streamlit's event loop so button clicks are responsive.
- The AudioFeedbackManager lives in session_state and is reused across reruns
  (its background thread keeps running).
"""

import streamlit as st
import cv2
import time
from pathlib import Path
import sys

# ---------------------------------------------------------------------------
# Path setup — allow importing `backend.*` regardless of CWD
# ---------------------------------------------------------------------------
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from backend.detector import ObjectDetector
from backend.vision import VisualizationUtils
from backend.navigation import NavigationIntelligence
from backend.audio import AudioFeedbackManager

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Blind Assistant Navigation",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark, high-contrast, accessibility-first
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Global dark background */
    .stApp {
        background-color: #0B0F19;
        color: #FFFFFF;
    }

    /* Header area */
    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #00FF88;
        text-align: center;
        padding: 10px 0 0 0;
        margin: 0;
    }
    .sub-title {
        font-size: 20px;
        color: #8899AA;
        text-align: center;
        padding: 0 0 15px 0;
        margin: 0;
    }

    /* Navigation instruction card */
    .instruction-card {
        font-size: 32px;
        font-weight: 700;
        color: #00FF88;
        text-align: center;
        padding: 20px;
        margin: 8px 0;
        background: rgba(0, 255, 136, 0.08);
        border: 2px solid rgba(0, 255, 136, 0.3);
        border-radius: 12px;
    }

    /* Emergency alert card */
    .alert-card {
        font-size: 34px;
        font-weight: 800;
        color: #FF3B30;
        text-align: center;
        padding: 22px;
        margin: 8px 0;
        background: rgba(255, 59, 48, 0.15);
        border: 3px solid #FF3B30;
        border-radius: 12px;
        animation: pulse-border 1.2s ease-in-out infinite;
    }
    @keyframes pulse-border {
        0%, 100% { border-color: #FF3B30; }
        50%      { border-color: #FF8880; }
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 16px;
        font-weight: 600;
        margin: 4px 4px;
    }
    .status-active  { background: rgba(0,255,136,0.2); color: #00FF88; border: 1px solid #00FF88; }
    .status-stopped { background: rgba(255,59,48,0.15); color: #FF3B30; border: 1px solid #FF3B30; }
    .status-ready   { background: rgba(255,214,0,0.15); color: #FFD600; border: 1px solid #FFD600; }

    /* Voice status line */
    .voice-status {
        font-size: 18px;
        color: #8899AA;
        text-align: center;
        padding: 6px;
    }

    /* Big readable section headers */
    .section-header {
        font-size: 22px;
        font-weight: 700;
        color: #CCDDEE;
        margin-bottom: 4px;
    }

    /* Hide Streamlit's default hamburger & footer for cleaner look */
    #MainMenu {visibility: hidden;}
    footer    {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<p class="main-title">👁️ Blind Assistant Navigation System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Real-Time AI Object Detection &amp; Voice Guidance</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
if "detection_running" not in st.session_state:
    st.session_state.detection_running = False
if "camera_id" not in st.session_state:
    st.session_state.camera_id = 0
if "dev_mode" not in st.session_state:
    st.session_state.dev_mode = False
if "muted" not in st.session_state:
    st.session_state.muted = False


# ---------------------------------------------------------------------------
# Model loading (cached across reruns — heavy resources)
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_detector():
    return ObjectDetector()

@st.cache_resource
def _load_visualizer():
    return VisualizationUtils()

@st.cache_resource
def _load_navigator():
    return NavigationIntelligence()

@st.cache_resource
def _load_audio():
    return AudioFeedbackManager()


detector   = _load_detector()
visualizer = _load_visualizer()
navigator  = _load_navigator()
audio_mgr  = _load_audio()

# ---------------------------------------------------------------------------
# Sidebar — minimal settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.session_state.camera_id = st.number_input(
        "Camera ID", value=st.session_state.camera_id, min_value=0, max_value=5, step=1
    )
    st.session_state.dev_mode = st.checkbox("Developer Mode (FPS)", value=st.session_state.dev_mode)
    st.session_state.muted = st.checkbox("Mute Voice", value=st.session_state.muted)

# Sync mute state into the audio manager
audio_mgr.is_muted = st.session_state.muted

# ---------------------------------------------------------------------------
# Control buttons
# ---------------------------------------------------------------------------
btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])

with btn_col1:
    start_clicked = st.button(
        "🟢 Start Detection",
        width="stretch",
        disabled=st.session_state.detection_running,
    )
with btn_col2:
    stop_clicked = st.button(
        "🔴 Stop Detection",
        width="stretch",
        disabled=not st.session_state.detection_running,
    )

if start_clicked:
    st.session_state.detection_running = True
    st.rerun()

if stop_clicked:
    st.session_state.detection_running = False
    st.rerun()

# ---------------------------------------------------------------------------
# Status indicators
# ---------------------------------------------------------------------------
status_html = ""
if st.session_state.detection_running:
    status_html += '<span class="status-badge status-active">● Detection Active</span>'
else:
    status_html += '<span class="status-badge status-stopped">● Detection Stopped</span>'

if audio_mgr.voice_ready and not st.session_state.muted:
    status_html += '<span class="status-badge status-active">🔊 Voice Active</span>'
elif st.session_state.muted:
    status_html += '<span class="status-badge status-stopped">🔇 Voice Muted</span>'
else:
    status_html += '<span class="status-badge status-ready">⏳ Voice Initialising…</span>'

st.markdown(status_html, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main layout: camera feed | guidance panel
# ---------------------------------------------------------------------------
col_cam, col_nav = st.columns([2, 1])

with col_cam:
    st.markdown('<p class="section-header">📹 Live Camera Feed</p>', unsafe_allow_html=True)
    frame_placeholder = st.empty()

with col_nav:
    st.markdown('<p class="section-header">🧭 Navigation Guidance</p>', unsafe_allow_html=True)
    instruction_placeholder = st.empty()
    st.markdown('<p class="section-header">🚨 Emergency Alerts</p>', unsafe_allow_html=True)
    alert_placeholder = st.empty()
    st.markdown('<p class="section-header">🔊 Last Voice Message</p>', unsafe_allow_html=True)
    voice_placeholder = st.empty()

# ---------------------------------------------------------------------------
# Detection loop
# ---------------------------------------------------------------------------
if not st.session_state.detection_running:
    frame_placeholder.markdown(
        '<div style="text-align:center; padding:80px 20px; color:#556677; font-size:22px;">'
        'Press <b>🟢 Start Detection</b> to begin.</div>',
        unsafe_allow_html=True,
    )
    instruction_placeholder.markdown(
        '<div class="instruction-card">—</div>', unsafe_allow_html=True
    )
    alert_placeholder.empty()
    voice_placeholder.markdown(
        '<div class="voice-status">Waiting…</div>', unsafe_allow_html=True
    )
else:
    # Open the camera
    cap = cv2.VideoCapture(int(st.session_state.camera_id))
    if not cap.isOpened():
        st.error(f"❌ Cannot open camera {st.session_state.camera_id}. "
                 "Check the Camera ID in the sidebar and try again.")
        st.session_state.detection_running = False
        st.stop()

    # Speak startup announcement at LOW priority so it never blocks navigation
    audio_mgr.speak("Blind assistant activated. Starting navigation.", priority=3)

    prev_time = time.time()
    last_voice_msg = ""

    try:
        while st.session_state.detection_running:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Lost camera feed. Attempting to reconnect…")
                cap.release()
                time.sleep(1.0)
                cap = cv2.VideoCapture(int(st.session_state.camera_id))
                continue

            # Mirror for intuitive left/right
            frame = cv2.flip(frame, 1)

            # Convert to RGB for YOLO
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- Detection ---
            detections = detector.detect(rgb_frame, conf_threshold=0.5)

            # --- Visualisation (works on BGR) ---
            annotated = visualizer.draw_detections(frame, detections)

            # --- Navigation intelligence ---
            # Pass actual frame dimensions so zone boundaries are correct
            fh, fw = frame.shape[:2]
            instruction, alert = navigator.get_navigation_instruction(
                detections, frame_w=fw, frame_h=fh
            )

            # --- Audio feedback ---
            # Emergency alerts: priority 1 (shortest cooldown, loudest urgency)
            # Navigation instructions: priority 2
            # Path clear: priority 3 (long cooldown — don't spam when safe)
            if alert:
                audio_mgr.speak(alert, priority=1)
                last_voice_msg = alert
            elif instruction and instruction != "Path is clear":
                audio_mgr.speak(instruction, priority=2)
                last_voice_msg = instruction
            else:
                # Speak "path is clear" only occasionally (priority-3 cooldown = 12s)
                audio_mgr.speak("Path is clear", priority=3)
                last_voice_msg = instruction

            # --- Developer FPS overlay ---
            if st.session_state.dev_mode:
                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                cv2.putText(
                    annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2,
                )

            # --- Update UI placeholders ---
            display_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(display_rgb, channels="RGB", width="stretch")

            instruction_placeholder.markdown(
                f'<div class="instruction-card">{instruction}</div>',
                unsafe_allow_html=True,
            )

            if alert:
                alert_placeholder.markdown(
                    f'<div class="alert-card">⚠️ {alert}</div>',
                    unsafe_allow_html=True,
                )
            else:
                alert_placeholder.empty()

            if last_voice_msg:
                voice_placeholder.markdown(
                    f'<div class="voice-status">🔊 {last_voice_msg}</div>',
                    unsafe_allow_html=True,
                )

            # Yield to Streamlit event loop — keeps buttons responsive
            time.sleep(0.03)

    except Exception as exc:
        st.error(f"Detection error: {exc}")
    finally:
        cap.release()
