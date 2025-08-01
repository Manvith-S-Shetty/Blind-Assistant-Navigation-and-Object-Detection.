"""
Model utilities for YOLO + R-CNN Vision Assistant
Handles model loading, inference, optimization, and utility functions
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import json
import time
from loguru import logger
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont

from .config import (
    MODELS_DIR, TRAFFIC_OBJECTS, ModelConfig, PerformanceConfig
)


class ModelLoader:
    """Model loading and management utility"""
    
    def __init__(self):
        self.models = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
    
    def load_yolo_model(self, model_path: Optional[str] = None) -> Any:
        """
        Load YOLOv5 model
        
        Args:
            model_path: Path to model weights
            
        Returns:
            Loaded YOLO model
        """
        try:
            from ultralytics import YOLO
            
            if model_path is None:
                model_path = MODELS_DIR / "yolov5s.pt"
            
            if not Path(model_path).exists():
                logger.warning(f"Model not found at {model_path}, loading pretrained model")
                model = YOLO("yolov5s.pt")
            else:
                model = YOLO(str(model_path))
            
            self.models['yolo'] = model
            logger.info(f"Loaded YOLO model from {model_path}")
            return model
            
        except ImportError:
            logger.error("ultralytics not installed. Please install with: pip install ultralytics")
            raise
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            raise
    
    def load_rcnn_model(self, model_path: Optional[str] = None) -> Any:
        """
        Load Faster R-CNN model
        
        Args:
            model_path: Path to model weights
            
        Returns:
            Loaded R-CNN model
        """
        try:
            import torchvision
            from torchvision.models.detection import fasterrcnn_resnet50_fpn
            
            if model_path is None:
                model_path = MODELS_DIR / "faster_rcnn.pth"
            
            # Load model architecture
            model = fasterrcnn_resnet50_fpn(pretrained=False)
            
            # Load weights if available
            if Path(model_path).exists():
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                logger.info(f"Loaded R-CNN weights from {model_path}")
            else:
                logger.warning(f"R-CNN weights not found at {model_path}, using pretrained")
                model = fasterrcnn_resnet50_fpn(pretrained=True)
            
            model.to(self.device)
            model.eval()
            
            self.models['rcnn'] = model
            logger.info("Loaded R-CNN model")
            return model
            
        except ImportError:
            logger.error("torchvision not installed. Please install with: pip install torchvision")
            raise
        except Exception as e:
            logger.error(f"Error loading R-CNN model: {e}")
            raise
    
    def load_ensemble_config(self, config_path: Optional[str] = None) -> Dict:
        """
        Load ensemble configuration
        
        Args:
            config_path: Path to ensemble config file
            
        Returns:
            Ensemble configuration dictionary
        """
        if config_path is None:
            config_path = MODELS_DIR / "ensemble" / "ensemble_config.json"
        
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            logger.info(f"Loaded ensemble config from {config_path}")
            return config
        else:
            logger.warning(f"Ensemble config not found at {config_path}, using defaults")
            return ModelConfig.ENSEMBLE_CONFIG


class ObjectDetector:
    """Main object detection class"""
    
    def __init__(self, model_type: str = 'yolo', model_path: Optional[str] = None):
        """
        Initialize object detector
        
        Args:
            model_type: Type of model ('yolo', 'rcnn', 'ensemble')
            model_path: Path to model weights
        """
        self.model_type = model_type
        self.model_loader = ModelLoader()
        self.class_names = list(TRAFFIC_OBJECTS.keys())
        self.colors = self._generate_colors()
        
        # Load model
        if model_type == 'yolo':
            self.model = self.model_loader.load_yolo_model(model_path)
        elif model_type == 'rcnn':
            self.model = self.model_loader.load_rcnn_model(model_path)
        elif model_type == 'ensemble':
            self._load_ensemble_models(model_path)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _generate_colors(self) -> Dict[str, Tuple[int, int, int]]:
        """Generate colors for visualization"""
        colors = {}
        for i, class_name in enumerate(self.class_names):
            # Generate distinct colors
            hue = (i * 137.508) % 360  # Golden angle approximation
            rgb = self._hsv_to_rgb(hue / 360, 0.7, 0.9)
            colors[class_name] = tuple(int(c * 255) for c in rgb)
        return colors
    
    def _hsv_to_rgb(self, h: float, s: float, v: float) -> Tuple[float, float, float]:
        """Convert HSV to RGB"""
        if s == 0.0:
            return (v, v, v)
        
        i = int(h * 6.0)
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        i = i % 6
        
        if i == 0:
            return (v, t, p)
        elif i == 1:
            return (q, v, p)
        elif i == 2:
            return (p, v, t)
        elif i == 3:
            return (p, q, v)
        elif i == 4:
            return (t, p, v)
        else:
            return (v, p, q)
    
    def _load_ensemble_models(self, model_path: Optional[str] = None):
        """Load ensemble models"""
        # Load YOLO model
        self.yolo_model = self.model_loader.load_yolo_model()
        
        # Load R-CNN model
        self.rcnn_model = self.model_loader.load_rcnn_model()
        
        # Load ensemble config
        self.ensemble_config = self.model_loader.load_ensemble_config()
        
        logger.info("Loaded ensemble models")
    
    def preprocess_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Preprocess image for inference
        
        Args:
            image: Input image
            target_size: Target size (width, height)
            
        Returns:
            Preprocessed image
        """
        # Resize image
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        
        return normalized
    
    def detect_yolo(self, image: np.ndarray, conf_threshold: float = 0.5) -> List[Dict]:
        """
        Perform YOLO detection
        
        Args:
            image: Input image
            conf_threshold: Confidence threshold
            
        Returns:
            List of detections
        """
        results = self.model(image, conf=conf_threshold)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    if cls < len(self.class_names):
                        detection = {
                            'bbox': [x1, y1, x2, y2],
                            'confidence': float(conf),
                            'class_id': cls,
                            'class_name': self.class_names[cls],
                            'model': 'yolo'
                        }
                        detections.append(detection)
        
        return detections
    
    def detect_rcnn(self, image: np.ndarray, conf_threshold: float = 0.7) -> List[Dict]:
        """
        Perform R-CNN detection
        
        Args:
            image: Input image
            conf_threshold: Confidence threshold
            
        Returns:
            List of detections
        """
        # Preprocess for R-CNN
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        image_tensor = image_tensor.to(self.model_loader.device)
        
        with torch.no_grad():
            predictions = self.model(image_tensor)
        
        detections = []
        for prediction in predictions:
            boxes = prediction['boxes'].cpu().numpy()
            scores = prediction['scores'].cpu().numpy()
            labels = prediction['labels'].cpu().numpy()
            
            for box, score, label in zip(boxes, scores, labels):
                if score >= conf_threshold and label < len(self.class_names):
                    detection = {
                        'bbox': box.tolist(),
                        'confidence': float(score),
                        'class_id': int(label),
                        'class_name': self.class_names[label],
                        'model': 'rcnn'
                    }
                    detections.append(detection)
        
        return detections
    
    def detect_ensemble(self, image: np.ndarray) -> List[Dict]:
        """
        Perform ensemble detection
        
        Args:
            image: Input image
            
        Returns:
            List of detections
        """
        # Get detections from both models
        yolo_detections = self.detect_yolo(image, self.ensemble_config['confidence_threshold'])
        rcnn_detections = self.detect_rcnn(image, self.ensemble_config['confidence_threshold'])
        
        # Combine detections using weighted averaging
        all_detections = []
        
        # Add YOLO detections with weight
        for det in yolo_detections:
            det['weight'] = self.ensemble_config['weights'][0]
            all_detections.append(det)
        
        # Add R-CNN detections with weight
        for det in rcnn_detections:
            det['weight'] = self.ensemble_config['weights'][1]
            all_detections.append(det)
        
        # Apply non-maximum suppression
        final_detections = self._apply_nms(all_detections)
        
        return final_detections
    
    def _apply_nms(self, detections: List[Dict]) -> List[Dict]:
        """
        Apply non-maximum suppression
        
        Args:
            detections: List of detections
            
        Returns:
            Filtered detections
        """
        if not detections:
            return []
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        final_detections = []
        used = set()
        
        for i, det1 in enumerate(detections):
            if i in used:
                continue
            
            final_detections.append(det1)
            used.add(i)
            
            # Check overlap with remaining detections
            for j, det2 in enumerate(detections[i+1:], i+1):
                if j in used:
                    continue
                
                iou = self._calculate_iou(det1['bbox'], det2['bbox'])
                if iou > self.ensemble_config['iou_threshold']:
                    used.add(j)
        
        return final_detections
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate Intersection over Union
        
        Args:
            bbox1: First bounding box [x1, y1, x2, y2]
            bbox2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value
        """
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def detect(self, image: np.ndarray, conf_threshold: Optional[float] = None) -> List[Dict]:
        """
        Perform object detection
        
        Args:
            image: Input image
            conf_threshold: Confidence threshold (optional)
            
        Returns:
            List of detections
        """
        if conf_threshold is None:
            if self.model_type == 'yolo':
                conf_threshold = ModelConfig.YOLO_CONFIG['confidence_threshold']
            elif self.model_type == 'rcnn':
                conf_threshold = ModelConfig.RCNN_CONFIG['confidence_threshold']
            else:
                conf_threshold = ModelConfig.ENSEMBLE_CONFIG['confidence_threshold']
        
        if self.model_type == 'yolo':
            return self.detect_yolo(image, conf_threshold)
        elif self.model_type == 'rcnn':
            return self.detect_rcnn(image, conf_threshold)
        elif self.model_type == 'ensemble':
            return self.detect_ensemble(image)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")


class ModelOptimizer:
    """Model optimization utilities"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def quantize_model(self, model: nn.Module, calibration_data: List[np.ndarray]) -> nn.Module:
        """
        Quantize model to INT8
        
        Args:
            model: PyTorch model
            calibration_data: Calibration data
            
        Returns:
            Quantized model
        """
        try:
            import torch.quantization as quantization
            
            # Prepare model for quantization
            model.eval()
            model.qconfig = quantization.get_default_qconfig('fbgemm')
            
            # Prepare model
            quantization.prepare(model, inplace=True)
            
            # Calibrate with data
            with torch.no_grad():
                for data in calibration_data:
                    if isinstance(data, np.ndarray):
                        data = torch.from_numpy(data).unsqueeze(0)
                    model(data)
            
            # Convert to quantized model
            quantized_model = quantization.convert(model, inplace=False)
            
            logger.info("Model quantized successfully")
            return quantized_model
            
        except Exception as e:
            logger.error(f"Quantization failed: {e}")
            return model
    
    def export_to_onnx(self, model: nn.Module, dummy_input: torch.Tensor, 
                      output_path: str) -> bool:
        """
        Export model to ONNX format
        
        Args:
            model: PyTorch model
            dummy_input: Example input tensor
            output_path: Output path for ONNX file
            
        Returns:
            Success status
        """
        try:
            import torch.onnx
            
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            logger.info(f"Model exported to ONNX: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            return False
    
    def optimize_for_raspberry_pi(self, model_path: str, output_path: str) -> bool:
        """
        Optimize model for Raspberry Pi deployment
        
        Args:
            model_path: Path to model
            output_path: Output path for optimized model
            
        Returns:
            Success status
        """
        try:
            # Load model
            model = torch.load(model_path, map_location='cpu')
            
            # Apply optimizations
            model.eval()
            
            # Use TorchScript for optimization
            dummy_input = torch.randn(1, 3, 416, 416)
            traced_model = torch.jit.trace(model, dummy_input)
            
            # Save optimized model
            traced_model.save(output_path)
            
            logger.info(f"Model optimized for Raspberry Pi: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Raspberry Pi optimization failed: {e}")
            return False


class VisualizationUtils:
    """Visualization utilities"""
    
    def __init__(self):
        self.colors = self._generate_colors()
        self.font = self._load_font()
    
    def _generate_colors(self) -> Dict[str, Tuple[int, int, int]]:
        """Generate colors for visualization"""
        colors = {}
        for i, class_name in enumerate(TRAFFIC_OBJECTS.keys()):
            hue = (i * 137.508) % 360
            rgb = self._hsv_to_rgb(hue / 360, 0.7, 0.9)
            colors[class_name] = tuple(int(c * 255) for c in rgb)
        return colors
    
    def _hsv_to_rgb(self, h: float, s: float, v: float) -> Tuple[float, float, float]:
        """Convert HSV to RGB"""
        if s == 0.0:
            return (v, v, v)
        
        i = int(h * 6.0)
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        i = i % 6
        
        if i == 0:
            return (v, t, p)
        elif i == 1:
            return (q, v, p)
        elif i == 2:
            return (p, v, t)
        elif i == 3:
            return (p, q, v)
        elif i == 4:
            return (t, p, v)
        else:
            return (v, p, q)
    
    def _load_font(self):
        """Load font for text rendering"""
        try:
            # Try to load a system font
            font_paths = [
                "/System/Library/Fonts/Arial.ttf",  # macOS
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
                "C:/Windows/Fonts/arial.ttf",  # Windows
            ]
            
            for font_path in font_paths:
                if os.path.exists(font_path):
                    return ImageFont.truetype(font_path, 16)
            
            # Fallback to default font
            return ImageFont.load_default()
            
        except Exception:
            return ImageFont.load_default()
    
    def draw_detections(self, image: np.ndarray, detections: List[Dict], 
                       show_labels: bool = True, show_confidence: bool = True) -> np.ndarray:
        """
        Draw detections on image
        
        Args:
            image: Input image
            detections: List of detections
            show_labels: Whether to show class labels
            show_confidence: Whether to show confidence scores
            
        Returns:
            Image with detections drawn
        """
        # Convert to PIL for better text rendering
        pil_image = Image.fromarray(image)
        draw = ImageDraw.Draw(pil_image)
        
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            color = self.colors.get(class_name, (255, 0, 0))
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            
            # Prepare label text
            label_parts = []
            if show_labels:
                label_parts.append(class_name)
            if show_confidence:
                label_parts.append(f"{confidence:.2f}")
            
            if label_parts:
                label = " ".join(label_parts)
                
                # Get text size
                bbox_text = draw.textbbox((0, 0), label, font=self.font)
                text_width = bbox_text[2] - bbox_text[0]
                text_height = bbox_text[3] - bbox_text[1]
                
                # Draw background rectangle for text
                draw.rectangle([x1, y1 - text_height - 4, x1 + text_width + 4, y1], 
                             fill=color)
                
                # Draw text
                draw.text((x1 + 2, y1 - text_height - 2), label, 
                         fill=(255, 255, 255), font=self.font)
        
        return np.array(pil_image)
    
    def create_detection_video(self, video_path: str, detections_per_frame: List[List[Dict]], 
                              output_path: str, fps: int = 30) -> bool:
        """
        Create video with detections
        
        Args:
            video_path: Input video path
            detections_per_frame: Detections for each frame
            output_path: Output video path
            fps: Frames per second
            
        Returns:
            Success status
        """
        try:
            cap = cv2.VideoCapture(video_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Draw detections for this frame
                if frame_idx < len(detections_per_frame):
                    frame = self.draw_detections(frame, detections_per_frame[frame_idx])
                
                out.write(frame)
                frame_idx += 1
            
            cap.release()
            out.release()
            
            logger.info(f"Detection video saved to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating detection video: {e}")
            return False


def main():
    """Main function for model utilities testing"""
    logger.info("Testing model utilities")
    
    # Test model loading
    loader = ModelLoader()
    
    # Test YOLO loading
    try:
        yolo_model = loader.load_yolo_model()
        logger.info("YOLO model loaded successfully")
    except Exception as e:
        logger.warning(f"YOLO loading failed: {e}")
    
    # Test R-CNN loading
    try:
        rcnn_model = loader.load_rcnn_model()
        logger.info("R-CNN model loaded successfully")
    except Exception as e:
        logger.warning(f"R-CNN loading failed: {e}")
    
    logger.info("Model utilities testing completed")


if __name__ == "__main__":
    main() 