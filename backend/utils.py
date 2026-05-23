"""
Utility configurations for the Blind Assistant Navigation System.
This module holds common variables, configuration defaults, and COCO labels mapping for accessibility.
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data and Model paths
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# Check models/ first, then project root (the .pt file may live in either place)
_model_in_models_dir = MODELS_DIR / "yolov5su.pt"
_model_in_root = PROJECT_ROOT / "yolov5su.pt"
YOLO_MODEL_PATH = _model_in_models_dir if _model_in_models_dir.exists() else _model_in_root

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Accessibility-first configuration for Object Detection Classes (COCO mapped)
# Priorities: 1 (High Danger), 2 (Warning), 3 (Information)
# Colors: Hex strings optimized for High Contrast UI
COCO_OBJECTS_PRIORITY = {
    "person": {"color": "#FF3B30", "priority": 1},
    "bicycle": {"color": "#FFD600", "priority": 2},
    "car": {"color": "#FF3B30", "priority": 1},
    "motorcycle": {"color": "#FF3B30", "priority": 1},
    "bus": {"color": "#FF3B30", "priority": 1},
    "truck": {"color": "#FF3B30", "priority": 1},
    "traffic light": {"color": "#FFD600", "priority": 2},
    "fire hydrant": {"color": "#FFD600", "priority": 2},
    "stop sign": {"color": "#FFD600", "priority": 2},
    "parking meter": {"color": "#00FF88", "priority": 3},
    "bench": {"color": "#00FF88", "priority": 3},
    "bird": {"color": "#00FF88", "priority": 3},
    "cat": {"color": "#00FF88", "priority": 2},
    "dog": {"color": "#00FF88", "priority": 2},
    "horse": {"color": "#FFD600", "priority": 2},
    "sheep": {"color": "#00FF88", "priority": 3},
    "cow": {"color": "#FFD600", "priority": 2},
    "elephant": {"color": "#FFD600", "priority": 2},
    "bear": {"color": "#FF3B30", "priority": 1},
    "zebra": {"color": "#FFD600", "priority": 2},
    "giraffe": {"color": "#FFD600", "priority": 2},
    "backpack": {"color": "#00FF88", "priority": 3},
    "umbrella": {"color": "#00FF88", "priority": 3},
    "handbag": {"color": "#00FF88", "priority": 3},
    "tie": {"color": "#00FF88", "priority": 3},
    "suitcase": {"color": "#FFD600", "priority": 2},
    "frisbee": {"color": "#00FF88", "priority": 3},
    "skis": {"color": "#00FF88", "priority": 3},
    "snowboard": {"color": "#00FF88", "priority": 3},
    "sports ball": {"color": "#00FF88", "priority": 3},
    "kite": {"color": "#00FF88", "priority": 3},
    "baseball bat": {"color": "#00FF88", "priority": 3},
    "baseball glove": {"color": "#00FF88", "priority": 3},
    "skateboard": {"color": "#FFD600", "priority": 2},
    "surfboard": {"color": "#00FF88", "priority": 3},
    "tennis racket": {"color": "#00FF88", "priority": 3},
    "bottle": {"color": "#00FF88", "priority": 3},
    "wine glass": {"color": "#00FF88", "priority": 3},
    "cup": {"color": "#00FF88", "priority": 3},
    "fork": {"color": "#00FF88", "priority": 3},
    "knife": {"color": "#00FF88", "priority": 3},
    "spoon": {"color": "#00FF88", "priority": 3},
    "bowl": {"color": "#00FF88", "priority": 3},
    "banana": {"color": "#00FF88", "priority": 3},
    "apple": {"color": "#00FF88", "priority": 3},
    "sandwich": {"color": "#00FF88", "priority": 3},
    "orange": {"color": "#00FF88", "priority": 3},
    "broccoli": {"color": "#00FF88", "priority": 3},
    "carrot": {"color": "#00FF88", "priority": 3},
    "hot dog": {"color": "#00FF88", "priority": 3},
    "pizza": {"color": "#00FF88", "priority": 3},
    "donut": {"color": "#00FF88", "priority": 3},
    "cake": {"color": "#00FF88", "priority": 3},
    "chair": {"color": "#00FF88", "priority": 3},
    "couch": {"color": "#00FF88", "priority": 3},
    "potted plant": {"color": "#00FF88", "priority": 3},
    "bed": {"color": "#00FF88", "priority": 3},
    "dining table": {"color": "#00FF88", "priority": 3},
    "toilet": {"color": "#00FF88", "priority": 3},
    "tv": {"color": "#00FF88", "priority": 3},
    "laptop": {"color": "#00FF88", "priority": 3},
    "mouse": {"color": "#00FF88", "priority": 3},
    "remote": {"color": "#00FF88", "priority": 3},
    "keyboard": {"color": "#00FF88", "priority": 3},
    "cell phone": {"color": "#00FF88", "priority": 3},
    "microwave": {"color": "#00FF88", "priority": 3},
    "oven": {"color": "#00FF88", "priority": 3},
    "toaster": {"color": "#00FF88", "priority": 3},
    "sink": {"color": "#00FF88", "priority": 3},
    "refrigerator": {"color": "#00FF88", "priority": 3},
    "book": {"color": "#00FF88", "priority": 3},
    "clock": {"color": "#00FF88", "priority": 3},
    "vase": {"color": "#00FF88", "priority": 3},
    "scissors": {"color": "#00FF88", "priority": 3},
    "teddy bear": {"color": "#00FF88", "priority": 3},
    "hair drier": {"color": "#00FF88", "priority": 3},
    "toothbrush": {"color": "#00FF88", "priority": 3},
}

DEFAULT_OBJECT_CONFIG = {"color": "#00FF88", "priority": 3}

# Camera Configuration
CAMERA_CONFIG = {
    "device_id": 0,
    "width": 640,
    "height": 480,
    "fps": 30,
}

def hex_to_rgb(hex_color: str) -> tuple:
    """Convert a hex color string to an RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
