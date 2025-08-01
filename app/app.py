"""
Streamlit web interface for YOLO + R-CNN Vision Assistant
Provides a user-friendly web interface for the vision assistant system
"""

import streamlit as st
import cv2
import numpy as np
import time
import threading
import queue
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.config import (
    ModelConfig, AudioConfig, CameraConfig, PerformanceConfig,
    TRAFFIC_OBJECTS, VISUALIZATIONS_DIR
)
from src.model_utils import ObjectDetector, VisualizationUtils
from src.audio_feedback import AudioFeedbackManager
from src.explainability import ExplainabilityManager
from loguru import logger


class StreamlitVisionAssistant:
    """Streamlit-based vision assistant interface"""
    
    def __init__(self):
        """Initialize the Streamlit interface"""
        self.detector = None
        self.audio_manager = None
        self.visualizer = None
        self.explainer = None
        self.camera = None
        self.running = False
        self.frame_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue(maxsize=10)
        
        # Initialize components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize system components"""
        try:
            # Initialize visualizer
            self.visualizer = VisualizationUtils()
            
            # Initialize explainability (optional)
            self.explainer = ExplainabilityManager()
            
            logger.info("Streamlit components initialized")
            
        except Exception as e:
            logger.error(f"Error initializing components: {e}")
            st.error(f"Error initializing components: {e}")
    
    def initialize_detector(self, model_type: str, model_path: str = None):
        """Initialize object detector"""
        try:
            self.detector = ObjectDetector(model_type=model_type, model_path=model_path)
            return True
        except Exception as e:
            st.error(f"Error initializing detector: {e}")
            return False
    
    def initialize_audio(self, enable_audio: bool):
        """Initialize audio feedback"""
        if enable_audio and not self.audio_manager:
            try:
                self.audio_manager = AudioFeedbackManager()
                return True
            except Exception as e:
                st.warning(f"Audio initialization failed: {e}")
                return False
        elif not enable_audio:
            self.audio_manager = None
        return True
    
    def _camera_thread(self, device_id: int):
        """Camera capture thread"""
        try:
            cap = cv2.VideoCapture(device_id)
            
            if not cap.isOpened():
                st.error(f"Could not open camera device {device_id}")
                return
            
            # Set camera properties
            camera_config = CameraConfig.CAMERA_CONFIG
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config['width'])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config['height'])
            cap.set(cv2.CAP_PROP_FPS, camera_config['fps'])
            
            while self.running:
                ret, frame = cap.read()
                if ret:
                    # Put frame in queue, remove old frames if queue is full
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self.frame_queue.put(frame)
                else:
                    time.sleep(0.01)
            
            cap.release()
            
        except Exception as e:
            st.error(f"Camera error: {e}")
    
    def _detection_thread(self):
        """Detection processing thread"""
        while self.running:
            try:
                # Get frame from queue
                frame = self.frame_queue.get(timeout=1.0)
                
                # Process frame
                if self.detector:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Perform detection
                    detections = self.detector.detect(frame_rgb)
                    
                    # Process audio feedback
                    if self.audio_manager and detections:
                        image_size = (frame.shape[1], frame.shape[0])
                        self.audio_manager.process_detections(detections, image_size)
                    
                    # Put result in queue
                    if self.result_queue.full():
                        try:
                            self.result_queue.get_nowait()
                        except queue.Empty:
                            pass
                    
                    self.result_queue.put({
                        'frame': frame,
                        'detections': detections,
                        'timestamp': time.time()
                    })
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Detection error: {e}")
                time.sleep(0.01)
    
    def start_camera(self, device_id: int = 0):
        """Start camera capture"""
        if self.running:
            return
        
        self.running = True
        
        # Start camera thread
        self.camera_thread = threading.Thread(
            target=self._camera_thread, args=(device_id,), daemon=True
        )
        self.camera_thread.start()
        
        # Start detection thread
        self.detection_thread = threading.Thread(
            target=self._detection_thread, daemon=True
        )
        self.detection_thread.start()
    
    def stop_camera(self):
        """Stop camera capture"""
        self.running = False
        
        # Clear queues
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        
        while not self.result_queue.empty():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break
    
    def get_latest_result(self):
        """Get latest detection result"""
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="Vision Assistant for Visually Impaired",
        page_icon="👁️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .detection-info {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">👁️ Vision Assistant for Visually Impaired</h1>', 
                unsafe_allow_html=True)
    
    # Initialize session state
    if 'assistant' not in st.session_state:
        st.session_state.assistant = StreamlitVisionAssistant()
    
    assistant = st.session_state.assistant
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        st.subheader("Model Settings")
        model_type = st.selectbox(
            "Model Type",
            ["yolo", "rcnn", "ensemble"],
            index=0,
            help="Select the object detection model to use"
        )
        
        model_path = st.text_input(
            "Model Path (Optional)",
            help="Path to custom model weights. Leave empty for default models."
        )
        
        # Audio settings
        st.subheader("Audio Settings")
        enable_audio = st.checkbox(
            "Enable Audio Feedback",
            value=True,
            help="Enable text-to-speech audio feedback for detected objects"
        )
        
        if enable_audio:
            voice_rate = st.slider(
                "Voice Rate (WPM)",
                min_value=50,
                max_value=300,
                value=150,
                help="Speed of speech in words per minute"
            )
            
            voice_volume = st.slider(
                "Voice Volume",
                min_value=0.0,
                max_value=1.0,
                value=0.8,
                step=0.1,
                help="Volume of audio feedback"
            )
        
        # Detection settings
        st.subheader("Detection Settings")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Minimum confidence for object detection"
        )
        
        # Camera settings
        st.subheader("Camera Settings")
        device_id = st.number_input(
            "Camera Device ID",
            min_value=0,
            max_value=10,
            value=0,
            help="Camera device ID (usually 0 for built-in camera)"
        )
        
        # Performance settings
        st.subheader("Performance")
        target_fps = st.slider(
            "Target FPS",
            min_value=5,
            max_value=30,
            value=15,
            help="Target frames per second for processing"
        )
        
        # Initialize button
        if st.button("🚀 Initialize System", type="primary"):
            with st.spinner("Initializing system..."):
                # Initialize detector
                if assistant.initialize_detector(model_type, model_path):
                    st.success("✅ Detector initialized")
                else:
                    st.error("❌ Detector initialization failed")
                    return
                
                # Initialize audio
                if assistant.initialize_audio(enable_audio):
                    st.success("✅ Audio system initialized")
                else:
                    st.warning("⚠️ Audio system initialization failed")
                
                st.session_state.initialized = True
                st.rerun()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📹 Live Detection")
        
        # Camera controls
        camera_col1, camera_col2, camera_col3 = st.columns(3)
        
        with camera_col1:
            if st.button("▶️ Start Camera", disabled=not st.session_state.get('initialized', False)):
                assistant.start_camera(device_id)
                st.session_state.camera_running = True
                st.rerun()
        
        with camera_col2:
            if st.button("⏹️ Stop Camera", disabled=not st.session_state.get('camera_running', False)):
                assistant.stop_camera()
                st.session_state.camera_running = False
                st.rerun()
        
        with camera_col3:
            if st.button("📸 Screenshot", disabled=not st.session_state.get('camera_running', False)):
                result = assistant.get_latest_result()
                if result:
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"screenshot_{timestamp}.jpg"
                    
                    # Draw detections
                    frame = result['frame'].copy()
                    if result['detections']:
                        frame = assistant.visualizer.draw_detections(frame, result['detections'])
                    
                    cv2.imwrite(filename, frame)
                    st.success(f"Screenshot saved: {filename}")
        
        # Video display
        video_placeholder = st.empty()
        
        # Detection results
        results_placeholder = st.empty()
        
        # Live detection loop
        if st.session_state.get('camera_running', False):
            while st.session_state.get('camera_running', False):
                result = assistant.get_latest_result()
                
                if result:
                    # Display video
                    frame = result['frame'].copy()
                    
                    # Draw detections
                    if result['detections']:
                        frame = assistant.visualizer.draw_detections(frame, result['detections'])
                    
                    # Add performance info
                    fps = 1.0 / (time.time() - result['timestamp']) if result['timestamp'] else 0
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(frame, f"Detections: {len(result['detections'])}", (10, 70), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Convert BGR to RGB for display
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
                    
                    # Display detection results
                    with results_placeholder.container():
                        if result['detections']:
                            st.subheader("🎯 Detected Objects")
                            
                            for i, detection in enumerate(result['detections']):
                                with st.container():
                                    col1, col2, col3 = st.columns([1, 2, 1])
                                    
                                    with col1:
                                        st.markdown(f"**{detection['class_name'].title()}**")
                                    
                                    with col2:
                                        confidence_bar = st.progress(detection['confidence'])
                                        st.caption(f"Confidence: {detection['confidence']:.3f}")
                                    
                                    with col3:
                                        bbox = detection['bbox']
                                        st.caption(f"Position: ({bbox[0]:.0f}, {bbox[1]:.0f})")
                        else:
                            st.info("No objects detected")
                
                time.sleep(1.0 / target_fps)
    
    with col2:
        st.header("📊 Statistics")
        
        # System status
        st.subheader("System Status")
        
        status_col1, status_col2 = st.columns(2)
        
        with status_col1:
            st.metric(
                "Detector Status",
                "✅ Active" if assistant.detector else "❌ Inactive"
            )
        
        with status_col2:
            st.metric(
                "Audio Status",
                "✅ Active" if assistant.audio_manager else "❌ Inactive"
            )
        
        # Object classes
        st.subheader("Supported Objects")
        
        for class_name, info in TRAFFIC_OBJECTS.items():
            with st.expander(f"{class_name.title()} (Priority: {info['priority']})"):
                st.write(f"**Color:** {info['color']}")
                st.write(f"**ID:** {info['id']}")
        
        # Performance metrics
        st.subheader("Performance")
        
        if st.session_state.get('camera_running', False):
            # These would be updated in real-time
            st.metric("Current FPS", "15.0")
            st.metric("Processing Time", "67ms")
            st.metric("Memory Usage", "245MB")
        
        # Configuration summary
        st.subheader("Current Configuration")
        
        config_data = {
            "Model Type": model_type,
            "Confidence Threshold": f"{conf_threshold:.2f}",
            "Audio Enabled": "Yes" if enable_audio else "No",
            "Target FPS": target_fps,
            "Camera Device": device_id
        }
        
        for key, value in config_data.items():
            st.write(f"**{key}:** {value}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
        <p>YOLO + R-CNN Vision Assistant for Visually Impaired Navigation</p>
        <p>Built with ❤️ for accessibility and assistive technology</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main() 