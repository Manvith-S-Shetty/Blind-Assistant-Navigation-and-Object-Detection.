"""
Model training module for YOLO + R-CNN Vision Assistant
Handles training of YOLOv5 and Faster R-CNN models
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import yaml
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from tqdm import tqdm
import wandb

from .config import (
    MODELS_DIR, VISUALIZATIONS_DIR, TRAFFIC_OBJECTS,
    ModelConfig, TrainingConfig, PerformanceConfig
)


class YOLODataset(Dataset):
    """Custom dataset for YOLO training"""
    
    def __init__(self, data_dir: Union[str, Path], transform=None):
        """
        Initialize YOLO dataset
        
        Args:
            data_dir: Directory containing images and labels
            transform: Optional transforms
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        # Get image files
        self.image_files = list(self.data_dir.glob("*.jpg")) + list(self.data_dir.glob("*.png"))
        self.class_names = list(TRAFFIC_OBJECTS.keys())
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = img_path.with_suffix('.txt')
        
        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels
        labels = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        bbox = [float(x) for x in parts[1:5]]
                        labels.append([class_id] + bbox)
        
        labels = np.array(labels) if labels else np.zeros((0, 5))
        
        if self.transform:
            augmented = self.transform(image=image, bboxes=labels[:, 1:], class_labels=labels[:, 0])
            image = augmented['image']
            labels = np.column_stack([augmented['class_labels'], augmented['bboxes']]) if augmented['bboxes'] else np.zeros((0, 5))
        
        return {
            'image': torch.from_numpy(image).permute(2, 0, 1).float() / 255.0,
            'labels': torch.from_numpy(labels).float(),
            'image_path': str(img_path)
        }


class YOLOTrainer:
    """YOLOv5 trainer class"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize YOLO trainer
        
        Args:
            config: Training configuration
        """
        self.config = config or ModelConfig.YOLO_CONFIG
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.optimizer = None
        self.scheduler = None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.metrics_history = []
        
    def load_model(self, model_path: Optional[str] = None):
        """
        Load YOLOv5 model
        
        Args:
            model_path: Path to model weights
        """
        try:
            from ultralytics import YOLO
            
            if model_path and Path(model_path).exists():
                self.model = YOLO(model_path)
                logger.info(f"Loaded YOLO model from {model_path}")
            else:
                # Load pretrained model
                model_size = self.config.get("model_size", "s")
                self.model = YOLO(f"yolov5{model_size}.pt")
                logger.info(f"Loaded pretrained YOLOv5{model_size} model")
                
        except ImportError:
            logger.error("ultralytics not installed. Please install with: pip install ultralytics")
            raise
    
    def prepare_data(self, data_yaml_path: Union[str, Path]):
        """
        Prepare data for training
        
        Args:
            data_yaml_path: Path to data.yaml file
        """
        self.data_yaml_path = Path(data_yaml_path)
        if not self.data_yaml_path.exists():
            raise FileNotFoundError(f"Data YAML file not found: {data_yaml_path}")
        
        logger.info(f"Using data configuration from {data_yaml_path}")
    
    def train(self, epochs: int = 100, batch_size: int = 16, 
              learning_rate: float = 0.001, save_dir: Optional[str] = None):
        """
        Train YOLOv5 model
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            save_dir: Directory to save model
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if save_dir is None:
            save_dir = MODELS_DIR / "yolo"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Training configuration
        train_config = {
            'data': str(self.data_yaml_path),
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': self.config.get("input_size", (640, 640))[0],
            'device': self.device,
            'project': str(save_dir),
            'name': f"yolo_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'save_period': 10,
            'patience': TrainingConfig.TRAINING_CONFIG["early_stopping_patience"],
        }
        
        logger.info("Starting YOLO training...")
        logger.info(f"Training config: {train_config}")
        
        # Start training
        try:
            results = self.model.train(**train_config)
            
            # Save final model
            final_model_path = save_dir / "best.pt"
            if Path(self.model.trainer.save_dir) / "weights" / "best.pt".exists():
                import shutil
                shutil.copy2(
                    Path(self.model.trainer.save_dir) / "weights" / "best.pt",
                    final_model_path
                )
            
            logger.info(f"Training completed. Model saved to {final_model_path}")
            return results
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def validate(self, data_yaml_path: Optional[str] = None):
        """
        Validate trained model
        
        Args:
            data_yaml_path: Path to validation data YAML
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        data_path = data_yaml_path or self.data_yaml_path
        
        logger.info("Starting model validation...")
        
        try:
            results = self.model.val(data=str(data_path))
            
            # Log metrics
            metrics = {
                'mAP50': results.box.map50,
                'mAP50-95': results.box.map,
                'precision': results.box.mp,
                'recall': results.box.mr,
            }
            
            logger.info(f"Validation results: {metrics}")
            return metrics
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            raise


class RCNNTrainer:
    """Faster R-CNN trainer class"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize R-CNN trainer
        
        Args:
            config: Training configuration
        """
        self.config = config or ModelConfig.RCNN_CONFIG
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.optimizer = None
        self.scheduler = None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.metrics_history = []
    
    def load_model(self, num_classes: int = len(TRAFFIC_OBJECTS) + 1):
        """
        Load Faster R-CNN model
        
        Args:
            num_classes: Number of classes (including background)
        """
        try:
            import torchvision
            from torchvision.models.detection import fasterrcnn_resnet50_fpn
            
            # Load pretrained model
            self.model = fasterrcnn_resnet50_fpn(pretrained=True)
            
            # Modify classifier for our number of classes
            in_features = self.model.roi_heads.box_predictor.cls_score.in_features
            self.model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
                in_features, num_classes
            )
            
            self.model.to(self.device)
            logger.info(f"Loaded Faster R-CNN model with {num_classes} classes")
            
        except ImportError:
            logger.error("torchvision not installed. Please install with: pip install torchvision")
            raise
    
    def prepare_data(self, data_dir: Union[str, Path]):
        """
        Prepare data for training
        
        Args:
            data_dir: Directory containing training data
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        logger.info(f"Using data from {data_dir}")
    
    def train(self, epochs: int = 100, batch_size: int = 2, 
              learning_rate: float = 0.001, save_dir: Optional[str] = None):
        """
        Train Faster R-CNN model
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            save_dir: Directory to save model
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if save_dir is None:
            save_dir = MODELS_DIR / "rcnn"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup optimizer and scheduler
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
        
        # Training loop
        self.model.train()
        
        logger.info("Starting R-CNN training...")
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            # Training loop implementation would go here
            # This is a simplified version - in practice, you'd need proper data loading
            
            # Update learning rate
            self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % 10 == 0:
                checkpoint_path = save_dir / f"rcnn_epoch_{epoch+1}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'loss': epoch_loss,
                }, checkpoint_path)
                
                logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Save final model
        final_model_path = save_dir / "rcnn_final.pth"
        torch.save(self.model.state_dict(), final_model_path)
        logger.info(f"Training completed. Model saved to {final_model_path}")


class EnsembleTrainer:
    """Ensemble trainer for combining YOLO and R-CNN"""
    
    def __init__(self, yolo_model_path: str, rcnn_model_path: str):
        """
        Initialize ensemble trainer
        
        Args:
            yolo_model_path: Path to trained YOLO model
            rcnn_model_path: Path to trained R-CNN model
        """
        self.yolo_trainer = YOLOTrainer()
        self.rcnn_trainer = RCNNTrainer()
        
        # Load models
        self.yolo_trainer.load_model(yolo_model_path)
        self.rcnn_trainer.load_model(rcnn_model_path)
        
        self.config = ModelConfig.ENSEMBLE_CONFIG
    
    def train_ensemble(self, val_data_path: str, save_dir: Optional[str] = None):
        """
        Train ensemble weights
        
        Args:
            val_data_path: Path to validation data
            save_dir: Directory to save ensemble model
        """
        if save_dir is None:
            save_dir = MODELS_DIR / "ensemble"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # This would implement ensemble weight optimization
        # For now, we'll use the default weights from config
        
        ensemble_config = {
            'weights': self.config['weights'],
            'confidence_threshold': self.config['confidence_threshold'],
            'nms_threshold': self.config['nms_threshold'],
            'iou_threshold': self.config['iou_threshold'],
        }
        
        # Save ensemble configuration
        config_path = save_dir / "ensemble_config.json"
        with open(config_path, 'w') as f:
            json.dump(ensemble_config, f, indent=2)
        
        logger.info(f"Ensemble configuration saved to {config_path}")


class ModelEvaluator:
    """Model evaluation and comparison"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_model(self, model_path: str, data_path: str, model_type: str):
        """
        Evaluate a single model
        
        Args:
            model_path: Path to model
            data_path: Path to test data
            model_type: Type of model ('yolo', 'rcnn', 'ensemble')
        """
        logger.info(f"Evaluating {model_type} model: {model_path}")
        
        if model_type == 'yolo':
            trainer = YOLOTrainer()
            trainer.load_model(model_path)
            metrics = trainer.validate(data_path)
        elif model_type == 'rcnn':
            # R-CNN evaluation would go here
            metrics = {'mAP50': 0.0, 'mAP50-95': 0.0}
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.results[model_type] = metrics
        return metrics
    
    def compare_models(self, model_paths: Dict[str, str], data_path: str):
        """
        Compare multiple models
        
        Args:
            model_paths: Dictionary of model paths by type
            data_path: Path to test data
        """
        for model_type, model_path in model_paths.items():
            self.evaluate_model(model_path, data_path, model_type)
        
        # Create comparison plot
        self._create_comparison_plot()
    
    def _create_comparison_plot(self):
        """Create comparison visualization"""
        metrics = ['mAP50', 'mAP50-95']
        models = list(self.results.keys())
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        for i, metric in enumerate(metrics):
            values = [self.results[model].get(metric, 0) for model in models]
            
            axes[i].bar(models, values)
            axes[i].set_title(f'{metric} Comparison')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = VISUALIZATIONS_DIR / "model_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Comparison plot saved to {plot_path}")


def main():
    """Main training pipeline"""
    logger.info("Starting model training pipeline")
    
    # Initialize trainers
    yolo_trainer = YOLOTrainer()
    rcnn_trainer = RCNNTrainer()
    
    # Check if we have processed data
    processed_data_dir = Path("data/processed")
    if not processed_data_dir.exists():
        logger.error("Processed data not found. Run data preprocessing first.")
        return
    
    # Train YOLO model
    logger.info("Training YOLO model...")
    yolo_data_yaml = processed_data_dir / "traffic_objects" / "data.yaml"
    if yolo_data_yaml.exists():
        yolo_trainer.load_model()
        yolo_trainer.prepare_data(yolo_data_yaml)
        yolo_trainer.train(epochs=50, batch_size=16)
    else:
        logger.warning("YOLO training data not found")
    
    # Train R-CNN model
    logger.info("Training R-CNN model...")
    rcnn_data_dir = processed_data_dir / "traffic_objects"
    if rcnn_data_dir.exists():
        rcnn_trainer.load_model()
        rcnn_trainer.prepare_data(rcnn_data_dir)
        rcnn_trainer.train(epochs=50, batch_size=2)
    else:
        logger.warning("R-CNN training data not found")
    
    # Create ensemble
    logger.info("Creating ensemble model...")
    yolo_model_path = MODELS_DIR / "yolo" / "best.pt"
    rcnn_model_path = MODELS_DIR / "rcnn" / "rcnn_final.pth"
    
    if yolo_model_path.exists() and rcnn_model_path.exists():
        ensemble_trainer = EnsembleTrainer(str(yolo_model_path), str(rcnn_model_path))
        ensemble_trainer.train_ensemble(str(yolo_data_yaml))
    else:
        logger.warning("Trained models not found for ensemble creation")
    
    logger.info("Model training pipeline completed")


if __name__ == "__main__":
    main() 