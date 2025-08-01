"""
Data preprocessing module for YOLO + R-CNN Vision Assistant
Handles image loading, augmentation, and dataset preparation
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import albumentations as A
from PIL import Image
import json
import xml.etree.ElementTree as ET
from loguru import logger

from .config import (
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, TRAFFIC_OBJECTS,
    TrainingConfig, ModelConfig
)


class DataPreprocessor:
    """Main data preprocessing class for vision assistant"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize data preprocessor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.augmentation_pipeline = self._create_augmentation_pipeline()
        self.class_mapping = TRAFFIC_OBJECTS
        self.class_names = list(self.class_mapping.keys())
        
    def _create_augmentation_pipeline(self) -> A.Compose:
        """Create data augmentation pipeline"""
        config = TrainingConfig.AUGMENTATION_CONFIG
        
        return A.Compose([
            A.HorizontalFlip(p=0.5 if config["horizontal_flip"] else 0.0),
            A.VerticalFlip(p=0.5 if config["vertical_flip"] else 0.0),
            A.Rotate(limit=config["rotation"], p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=config["brightness"],
                contrast_limit=config["contrast"],
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=config["hue"],
                sat_shift_limit=config["saturation"],
                p=0.5
            ),
            A.GaussNoise(var_limit=config["noise"], p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """
        Load image from path
        
        Args:
            image_path: Path to image file
            
        Returns:
            Loaded image as numpy array
        """
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise
    
    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Resize image to target size
        
        Args:
            image: Input image
            target_size: Target (width, height)
            
        Returns:
            Resized image
        """
        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [0, 1] range
        
        Args:
            image: Input image
            
        Returns:
            Normalized image
        """
        return image.astype(np.float32) / 255.0
    
    def load_coco_annotations(self, annotation_file: Union[str, Path]) -> Dict:
        """
        Load COCO format annotations
        
        Args:
            annotation_file: Path to COCO annotation file
            
        Returns:
            Dictionary containing annotations
        """
        try:
            with open(annotation_file, 'r') as f:
                annotations = json.load(f)
            return annotations
        except Exception as e:
            logger.error(f"Error loading COCO annotations {annotation_file}: {e}")
            raise
    
    def load_pascal_annotations(self, annotation_file: Union[str, Path]) -> List[Dict]:
        """
        Load Pascal VOC format annotations
        
        Args:
            annotation_file: Path to Pascal VOC annotation file
            
        Returns:
            List of annotation dictionaries
        """
        try:
            tree = ET.parse(annotation_file)
            root = tree.getroot()
            
            annotations = []
            for obj in root.findall('object'):
                annotation = {
                    'name': obj.find('name').text,
                    'bbox': [
                        float(obj.find('bndbox/xmin').text),
                        float(obj.find('bndbox/ymin').text),
                        float(obj.find('bndbox/xmax').text),
                        float(obj.find('bndbox/ymax').text)
                    ]
                }
                annotations.append(annotation)
            
            return annotations
        except Exception as e:
            logger.error(f"Error loading Pascal annotations {annotation_file}: {e}")
            raise
    
    def convert_bbox_to_yolo(self, bbox: List[float], image_size: Tuple[int, int]) -> List[float]:
        """
        Convert bounding box to YOLO format (x_center, y_center, width, height)
        
        Args:
            bbox: Bounding box in [x1, y1, x2, y2] format
            image_size: Image (width, height)
            
        Returns:
            YOLO format bbox [x_center, y_center, width, height]
        """
        x1, y1, x2, y2 = bbox
        img_w, img_h = image_size
        
        x_center = (x1 + x2) / 2 / img_w
        y_center = (y1 + y2) / 2 / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h
        
        return [x_center, y_center, width, height]
    
    def convert_bbox_to_coco(self, bbox: List[float], image_size: Tuple[int, int]) -> List[float]:
        """
        Convert bounding box to COCO format [x, y, width, height]
        
        Args:
            bbox: Bounding box in [x1, y1, x2, y2] format
            image_size: Image (width, height)
            
        Returns:
            COCO format bbox [x, y, width, height]
        """
        x1, y1, x2, y2 = bbox
        return [x1, y1, x2 - x1, y2 - y1]
    
    def filter_annotations(self, annotations: List[Dict], 
                          min_area: float = 100.0,
                          max_area: float = 1e6) -> List[Dict]:
        """
        Filter annotations based on area and other criteria
        
        Args:
            annotations: List of annotation dictionaries
            min_area: Minimum bounding box area
            max_area: Maximum bounding box area
            
        Returns:
            Filtered annotations
        """
        filtered = []
        for ann in annotations:
            bbox = ann.get('bbox', [])
            if len(bbox) == 4:
                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                if min_area <= area <= max_area:
                    filtered.append(ann)
        return filtered
    
    def create_dataset_split(self, data_dir: Union[str, Path], 
                           train_ratio: float = 0.8,
                           val_ratio: float = 0.1,
                           test_ratio: float = 0.1) -> Dict[str, List[str]]:
        """
        Create train/validation/test splits
        
        Args:
            data_dir: Directory containing data
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            
        Returns:
            Dictionary with split file lists
        """
        data_path = Path(data_dir)
        image_files = list(data_path.glob("*.jpg")) + list(data_path.glob("*.png"))
        
        np.random.shuffle(image_files)
        n_files = len(image_files)
        
        train_end = int(n_files * train_ratio)
        val_end = train_end + int(n_files * val_ratio)
        
        splits = {
            'train': [str(f) for f in image_files[:train_end]],
            'val': [str(f) for f in image_files[train_end:val_end]],
            'test': [str(f) for f in image_files[val_end:]]
        }
        
        return splits
    
    def prepare_yolo_dataset(self, data_dir: Union[str, Path],
                           output_dir: Union[str, Path],
                           target_size: Tuple[int, int] = (640, 640)) -> None:
        """
        Prepare dataset in YOLO format
        
        Args:
            data_dir: Input data directory
            output_dir: Output directory for processed data
            target_size: Target image size
        """
        data_path = Path(data_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (output_path / "images").mkdir(exist_ok=True)
        (output_path / "labels").mkdir(exist_ok=True)
        
        image_files = list(data_path.glob("*.jpg")) + list(data_path.glob("*.png"))
        
        for img_file in image_files:
            try:
                # Load and process image
                image = self.load_image(img_file)
                image = self.resize_image(image, target_size)
                
                # Save processed image
                output_img_path = output_path / "images" / img_file.name
                cv2.imwrite(str(output_img_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                
                # Process annotations if available
                annotation_file = img_file.with_suffix('.txt')
                if annotation_file.exists():
                    with open(annotation_file, 'r') as f:
                        annotations = f.readlines()
                    
                    # Convert annotations to YOLO format
                    yolo_annotations = []
                    for ann in annotations:
                        parts = ann.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            bbox = [float(x) for x in parts[1:5]]
                            yolo_annotations.append(f"{class_id} {' '.join(map(str, bbox))}")
                    
                    # Save YOLO annotations
                    output_label_path = output_path / "labels" / (img_file.stem + '.txt')
                    with open(output_label_path, 'w') as f:
                        f.write('\n'.join(yolo_annotations))
                
            except Exception as e:
                logger.warning(f"Error processing {img_file}: {e}")
                continue
    
    def create_data_yaml(self, dataset_dir: Union[str, Path],
                        output_path: Union[str, Path]) -> None:
        """
        Create YOLO data.yaml configuration file
        
        Args:
            dataset_dir: Dataset directory
            output_path: Output path for data.yaml
        """
        dataset_path = Path(dataset_dir)
        
        yaml_content = {
            'path': str(dataset_path.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(self.class_names),
            'names': self.class_names
        }
        
        import yaml
        with open(output_path, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False)
    
    def augment_data(self, image: np.ndarray, bboxes: List[List[float]], 
                    class_labels: List[int]) -> Tuple[np.ndarray, List[List[float]], List[int]]:
        """
        Apply data augmentation to image and annotations
        
        Args:
            image: Input image
            bboxes: Bounding boxes in YOLO format
            class_labels: Class labels
            
        Returns:
            Augmented image, bboxes, and class labels
        """
        augmented = self.augmentation_pipeline(
            image=image,
            bboxes=bboxes,
            class_labels=class_labels
        )
        
        return augmented['image'], augmented['bboxes'], augmented['class_labels']
    
    def create_balanced_dataset(self, data_dir: Union[str, Path],
                              output_dir: Union[str, Path],
                              max_samples_per_class: int = 1000) -> None:
        """
        Create balanced dataset with equal samples per class
        
        Args:
            data_dir: Input data directory
            output_dir: Output directory
            max_samples_per_class: Maximum samples per class
        """
        data_path = Path(data_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Count samples per class
        class_counts = {class_name: 0 for class_name in self.class_names}
        
        # Process files
        image_files = list(data_path.glob("*.jpg")) + list(data_path.glob("*.png"))
        
        for img_file in image_files:
            annotation_file = img_file.with_suffix('.txt')
            if annotation_file.exists():
                with open(annotation_file, 'r') as f:
                    annotations = f.readlines()
                
                # Check if we need more samples for any class
                needed_classes = []
                for ann in annotations:
                    parts = ann.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        if class_id < len(self.class_names):
                            class_name = self.class_names[class_id]
                            if class_counts[class_name] < max_samples_per_class:
                                needed_classes.append(class_name)
                
                if needed_classes:
                    # Copy file to output directory
                    output_img_path = output_path / img_file.name
                    output_ann_path = output_path / annotation_file.name
                    
                    import shutil
                    shutil.copy2(img_file, output_img_path)
                    shutil.copy2(annotation_file, output_ann_path)
                    
                    # Update counts
                    for class_name in needed_classes:
                        class_counts[class_name] += 1
        
        logger.info(f"Created balanced dataset with class counts: {class_counts}")


class TrafficSignPreprocessor(DataPreprocessor):
    """Specialized preprocessor for traffic sign detection"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.traffic_sign_classes = [
            'stop', 'yield', 'speed_limit', 'traffic_light',
            'pedestrian_crossing', 'school_zone', 'construction'
        ]
    
    def preprocess_traffic_signs(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image specifically for traffic sign detection
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image
        """
        # Enhance contrast for better sign detection
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        return enhanced


class VehiclePreprocessor(DataPreprocessor):
    """Specialized preprocessor for vehicle detection"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.vehicle_classes = ['car', 'truck', 'bus', 'motorcycle', 'bicycle']
    
    def preprocess_vehicles(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image specifically for vehicle detection
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image
        """
        # Normalize and enhance for vehicle detection
        image = self.normalize_image(image)
        
        # Apply slight blur to reduce noise
        image = cv2.GaussianBlur(image, (3, 3), 0)
        
        return image


def main():
    """Main function for data preprocessing pipeline"""
    logger.info("Starting data preprocessing pipeline")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Process datasets
    datasets = ['coco', 'traffic_signs', 'custom_traffic']
    
    for dataset in datasets:
        logger.info(f"Processing {dataset} dataset")
        
        input_dir = RAW_DATA_DIR / dataset
        output_dir = PROCESSED_DATA_DIR / dataset
        
        if input_dir.exists():
            preprocessor.prepare_yolo_dataset(input_dir, output_dir)
            
            # Create data.yaml
            yaml_path = output_dir / "data.yaml"
            preprocessor.create_data_yaml(output_dir, yaml_path)
            
            logger.info(f"Completed processing {dataset}")
        else:
            logger.warning(f"Dataset {dataset} not found at {input_dir}")
    
    logger.info("Data preprocessing pipeline completed")


if __name__ == "__main__":
    main() 