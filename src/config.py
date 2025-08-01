"""
Configuration file for YOLO + R-CNN Vision Assistant
Centralized hyperparameters, paths, and settings
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"
YOLO_MODEL_PATH = MODELS_DIR / "yolov5s.pt"
RCNN_MODEL_PATH = MODELS_DIR / "faster_rcnn.pth"
ENSEMBLE_MODEL_PATH = MODELS_DIR / "ensemble_model.pkl"

# Visualization paths
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"

# Report paths
REPORT_DIR = PROJECT_ROOT / "report"

# Test paths
TESTS_DIR = PROJECT_ROOT / "tests"

# App paths
APP_DIR = PROJECT_ROOT / "app"

# Docker paths
DOCKER_DIR = PROJECT_ROOT / "docker"

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR,
                  MODELS_DIR, VISUALIZATIONS_DIR, REPORT_DIR, TESTS_DIR, APP_DIR, DOCKER_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model Configuration
class ModelConfig:
    """Configuration for different model architectures"""
    
    # YOLOv5 Configuration
    YOLO_CONFIG = {
        "model_size": "s",  # s, m, l, x
        "input_size": (640, 640),
        "confidence_threshold": 0.5,
        "nms_threshold": 0.4,
        "max_detections": 100,
        "device": "auto",  # auto, cpu, cuda, mps
    }
    
    # Faster R-CNN Configuration
    RCNN_CONFIG = {
        "backbone": "resnet50",
        "input_size": (800, 1333),
        "confidence_threshold": 0.7,
        "nms_threshold": 0.5,
        "max_detections": 50,
        "device": "auto",
    }
    
    # Ensemble Configuration
    ENSEMBLE_CONFIG = {
        "weights": [0.6, 0.4],  # [yolo_weight, rcnn_weight]
        "confidence_threshold": 0.6,
        "nms_threshold": 0.45,
        "iou_threshold": 0.5,
    }

# Audio Configuration
class AudioConfig:
    """Configuration for audio feedback system"""
    
    TTS_CONFIG = {
        "engine": "pyttsx3",
        "voice_rate": 150,  # words per minute
        "voice_volume": 0.8,
        "voice_id": None,  # None for default voice
        "language": "en",
    }
    
    AUDIO_FEEDBACK_CONFIG = {
        "enable_audio": True,
        "min_confidence_for_audio": 0.6,
        "audio_cooldown": 2.0,  # seconds between audio feedback
        "priority_objects": ["traffic_light", "car", "person", "crosswalk"],
        "distance_threshold": 50,  # pixels for "near" objects
    }

# Camera Configuration
class CameraConfig:
    """Configuration for camera input"""
    
    CAMERA_CONFIG = {
        "device_id": 0,
        "width": 640,
        "height": 480,
        "fps": 30,
        "buffer_size": 1,
        "flip_horizontal": False,
        "flip_vertical": False,
    }

# Object Detection Classes
TRAFFIC_OBJECTS = {
    "traffic_light": {"id": 0, "color": "red", "priority": 1},
    "car": {"id": 1, "color": "blue", "priority": 2},
    "truck": {"id": 2, "color": "green", "priority": 2},
    "bus": {"id": 3, "color": "yellow", "priority": 2},
    "motorcycle": {"id": 4, "color": "orange", "priority": 2},
    "bicycle": {"id": 5, "color": "purple", "priority": 3},
    "person": {"id": 6, "color": "pink", "priority": 1},
    "crosswalk": {"id": 7, "color": "white", "priority": 1},
    "stop_sign": {"id": 8, "color": "red", "priority": 1},
    "yield_sign": {"id": 9, "color": "yellow", "priority": 2},
}

# Performance Configuration
class PerformanceConfig:
    """Configuration for performance optimization"""
    
    OPTIMIZATION_CONFIG = {
        "enable_quantization": True,
        "enable_tensorrt": False,  # Requires NVIDIA GPU
        "enable_openvino": True,   # For Intel/ARM devices
        "enable_onnx": True,
        "target_fps": 15,
        "max_memory_usage": 512,  # MB
    }
    
    # Raspberry Pi specific settings
    RASPBERRY_PI_CONFIG = {
        "input_size": (416, 416),
        "confidence_threshold": 0.6,
        "max_detections": 20,
        "enable_audio": True,
        "audio_cooldown": 3.0,
    }

# Explainability Configuration
class ExplainabilityConfig:
    """Configuration for explainability methods"""
    
    SHAP_CONFIG = {
        "enable_shap": True,
        "background_samples": 100,
        "max_evals": 1000,
    }
    
    GRAD_CAM_CONFIG = {
        "enable_gradcam": True,
        "target_layer": "layer4",  # For ResNet
        "colormap": "jet",
    }
    
    LIME_CONFIG = {
        "enable_lime": True,
        "num_samples": 1000,
        "num_features": 10,
    }

# Training Configuration
class TrainingConfig:
    """Configuration for model training"""
    
    TRAINING_CONFIG = {
        "batch_size": 16,
        "learning_rate": 0.001,
        "epochs": 100,
        "validation_split": 0.2,
        "early_stopping_patience": 10,
        "model_save_path": str(MODELS_DIR),
    }
    
    AUGMENTATION_CONFIG = {
        "horizontal_flip": True,
        "vertical_flip": False,
        "rotation": 15,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.1,
        "noise": 0.05,
    }

# Logging Configuration
class LoggingConfig:
    """Configuration for logging"""
    
    LOGGING_CONFIG = {
        "level": "INFO",
        "format": "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}",
        "file_path": str(PROJECT_ROOT / "logs" / "vision_assistant.log"),
        "max_file_size": "10 MB",
        "backup_count": 5,
    }

# Web Interface Configuration
class WebConfig:
    """Configuration for web interface"""
    
    STREAMLIT_CONFIG = {
        "page_title": "Vision Assistant for Visually Impaired",
        "page_icon": "👁️",
        "layout": "wide",
        "initial_sidebar_state": "expanded",
    }

# Load configuration from YAML file if exists
def load_config_from_yaml(config_path: Optional[str] = None) -> Dict:
    """Load configuration from YAML file"""
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}

# Save configuration to YAML file
def save_config_to_yaml(config: Dict, config_path: Optional[str] = None):
    """Save configuration to YAML file"""
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)

# Environment-specific configurations
def get_environment_config() -> Dict:
    """Get environment-specific configuration"""
    env = os.getenv("VISION_ASSISTANT_ENV", "development")
    
    if env == "production":
        return {
            "debug": False,
            "log_level": "WARNING",
            "enable_audio": True,
            "performance_mode": "optimized",
        }
    elif env == "testing":
        return {
            "debug": True,
            "log_level": "DEBUG",
            "enable_audio": False,
            "performance_mode": "fast",
        }
    else:  # development
        return {
            "debug": True,
            "log_level": "INFO",
            "enable_audio": True,
            "performance_mode": "balanced",
        }

# Export all configurations
__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "MODELS_DIR",
    "VISUALIZATIONS_DIR",
    "ModelConfig",
    "AudioConfig",
    "CameraConfig",
    "TRAFFIC_OBJECTS",
    "PerformanceConfig",
    "ExplainabilityConfig",
    "TrainingConfig",
    "LoggingConfig",
    "WebConfig",
    "load_config_from_yaml",
    "save_config_to_yaml",
    "get_environment_config",
] 