"""
Object detection module for Blind Assistant Navigation System.
Handles model loading and inference using YOLOv5.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict

try:
    from ultralytics import YOLO
except ImportError:
    pass  # We will assume it's installed via requirements.txt or environment

from backend.utils import YOLO_MODEL_PATH

class ObjectDetector:
    """YOLO Object Detector"""
    
    def __init__(self, model_path: str = None):
        """
        Initialize the YOLO object detector.
        """
        path = model_path if model_path else str(YOLO_MODEL_PATH)
        
        # Load YOLO model
        if not Path(path).exists():
            print(f"Model not found at {path}, downloading pretrained yolov5su.pt...")
            self.model = YOLO("yolov5su.pt")
        else:
            self.model = YOLO(path)
            
        self.class_names = self.model.names
        print("YOLO model initialized successfully.")

    def detect(self, image: np.ndarray, conf_threshold: float = 0.5) -> List[Dict]:
        """
        Perform YOLO detection on the given image.
        
        Args:
            image: Input image (RGB or BGR, YOLO handles BGR internally well but usually RGB is passed)
            conf_threshold: Minimum confidence for a detection
            
        Returns:
            List of dictionaries with bounding box and class info.
        """
        results = self.model(image, conf=conf_threshold, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    
                    if cls < len(self.class_names):
                        class_name = self.class_names[cls]
                        detections.append({
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': conf,
                            'class_id': cls,
                            'class_name': class_name,
                        })
        return detections
