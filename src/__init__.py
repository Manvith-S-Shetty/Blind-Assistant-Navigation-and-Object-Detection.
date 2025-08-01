"""
YOLO + R-CNN Vision Assistant for Visually Impaired Navigation

A comprehensive computer vision system designed to assist visually impaired individuals
in urban navigation through real-time object detection and audio feedback.
"""

__version__ = "1.0.0"
__author__ = "Vision Assistant Team"
__email__ = "vision.assistant@example.com"

# Import main modules
from . import config
from . import data_preprocessing
from . import model_training
from . import model_utils
from . import audio_feedback
from . import explainability

# Import key classes and functions
from .config import (
    ModelConfig,
    AudioConfig,
    CameraConfig,
    TRAFFIC_OBJECTS,
    PerformanceConfig,
    ExplainabilityConfig,
    TrainingConfig,
    LoggingConfig,
    WebConfig,
)

__all__ = [
    "__version__",
    "__author__",
    "__email__",
    "config",
    "data_preprocessing",
    "model_training",
    "model_utils",
    "audio_feedback",
    "explainability",
    "ModelConfig",
    "AudioConfig",
    "CameraConfig",
    "TRAFFIC_OBJECTS",
    "PerformanceConfig",
    "ExplainabilityConfig",
    "TrainingConfig",
    "LoggingConfig",
    "WebConfig",
] 