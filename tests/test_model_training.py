"""
Unit tests for model training module
"""

import unittest
import torch
import numpy as np
from pathlib import Path
import tempfile
import shutil

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.model_training import YOLOTrainer, RCNNTrainer, ModelEvaluator
from src.config import TRAFFIC_OBJECTS


class TestYOLOTrainer(unittest.TestCase):
    """Test cases for YOLO trainer"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.trainer = YOLOTrainer()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test trainer initialization"""
        self.assertIsNotNone(self.trainer)
        self.assertEqual(self.trainer.device, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        self.assertIsNone(self.trainer.model)
    
    def test_load_model(self):
        """Test model loading"""
        try:
            # This will fail if ultralytics is not installed, which is expected
            self.trainer.load_model()
            self.assertIsNotNone(self.trainer.model)
        except ImportError:
            # Skip test if ultralytics not available
            self.skipTest("ultralytics not installed")
    
    def test_prepare_data(self):
        """Test data preparation"""
        # Create dummy data.yaml
        data_yaml_path = Path(self.temp_dir) / "data.yaml"
        data_yaml_content = """
path: ./data
train: images/train
val: images/val
test: images/test
nc: 10
names: ['traffic_light', 'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'person', 'crosswalk', 'stop_sign', 'yield_sign']
        """
        data_yaml_path.write_text(data_yaml_content)
        
        self.trainer.prepare_data(str(data_yaml_path))
        self.assertEqual(self.trainer.data_yaml_path, data_yaml_path)


class TestRCNNTrainer(unittest.TestCase):
    """Test cases for R-CNN trainer"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.trainer = RCNNTrainer()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test trainer initialization"""
        self.assertIsNotNone(self.trainer)
        self.assertEqual(self.trainer.device, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        self.assertIsNone(self.trainer.model)
    
    def test_load_model(self):
        """Test model loading"""
        try:
            self.trainer.load_model(num_classes=len(TRAFFIC_OBJECTS) + 1)
            self.assertIsNotNone(self.trainer.model)
            self.assertEqual(self.trainer.model.roi_heads.box_predictor.cls_score.out_features, 
                           len(TRAFFIC_OBJECTS) + 1)
        except ImportError:
            # Skip test if torchvision not available
            self.skipTest("torchvision not installed")
    
    def test_prepare_data(self):
        """Test data preparation"""
        # Create dummy data directory
        data_dir = Path(self.temp_dir) / "data"
        data_dir.mkdir()
        
        self.trainer.prepare_data(str(data_dir))
        self.assertEqual(self.trainer.data_dir, data_dir)


class TestModelEvaluator(unittest.TestCase):
    """Test cases for model evaluator"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.evaluator = ModelEvaluator()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test evaluator initialization"""
        self.assertIsNotNone(self.evaluator)
        self.assertEqual(self.evaluator.results, {})
    
    def test_evaluate_model(self):
        """Test model evaluation"""
        # This test would require actual model files
        # For now, just test the method exists
        self.assertTrue(hasattr(self.evaluator, 'evaluate_model'))
    
    def test_compare_models(self):
        """Test model comparison"""
        # This test would require actual model files
        # For now, just test the method exists
        self.assertTrue(hasattr(self.evaluator, 'compare_models'))


class TestYOLODataset(unittest.TestCase):
    """Test cases for YOLO dataset"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.create_dummy_dataset()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def create_dummy_dataset(self):
        """Create dummy dataset for testing"""
        # Create dummy image
        image_path = Path(self.temp_dir) / "test_image.jpg"
        dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        import cv2
        cv2.imwrite(str(image_path), dummy_image)
        
        # Create dummy label
        label_path = Path(self.temp_dir) / "test_image.txt"
        label_content = "0 0.5 0.5 0.1 0.1\n1 0.7 0.3 0.2 0.2"
        label_path.write_text(label_content)
    
    def test_dataset_creation(self):
        """Test dataset creation"""
        from src.model_training import YOLODataset
        
        dataset = YOLODataset(self.temp_dir)
        self.assertEqual(len(dataset), 1)
        self.assertEqual(len(dataset.class_names), len(TRAFFIC_OBJECTS))
    
    def test_dataset_getitem(self):
        """Test dataset item retrieval"""
        from src.model_training import YOLODataset
        
        dataset = YOLODataset(self.temp_dir)
        item = dataset[0]
        
        self.assertIn('image', item)
        self.assertIn('labels', item)
        self.assertIn('image_path', item)
        
        # Check image shape
        self.assertEqual(item['image'].shape, (3, 640, 640))
        
        # Check labels
        self.assertGreaterEqual(item['labels'].shape[0], 0)


class TestTrainingConfig(unittest.TestCase):
    """Test cases for training configuration"""
    
    def test_yolo_config(self):
        """Test YOLO configuration"""
        from src.config import ModelConfig
        
        config = ModelConfig.YOLO_CONFIG
        self.assertIn('model_size', config)
        self.assertIn('input_size', config)
        self.assertIn('confidence_threshold', config)
        self.assertIn('nms_threshold', config)
        self.assertIn('max_detections', config)
        self.assertIn('device', config)
    
    def test_rcnn_config(self):
        """Test R-CNN configuration"""
        from src.config import ModelConfig
        
        config = ModelConfig.RCNN_CONFIG
        self.assertIn('backbone', config)
        self.assertIn('input_size', config)
        self.assertIn('confidence_threshold', config)
        self.assertIn('nms_threshold', config)
        self.assertIn('max_detections', config)
        self.assertIn('device', config)
    
    def test_ensemble_config(self):
        """Test ensemble configuration"""
        from src.config import ModelConfig
        
        config = ModelConfig.ENSEMBLE_CONFIG
        self.assertIn('weights', config)
        self.assertIn('confidence_threshold', config)
        self.assertIn('nms_threshold', config)
        self.assertIn('iou_threshold', config)
        
        # Check weights sum to 1
        self.assertAlmostEqual(sum(config['weights']), 1.0, places=5)


class TestTrainingConfigValidation(unittest.TestCase):
    """Test cases for training configuration validation"""
    
    def test_confidence_threshold_range(self):
        """Test confidence threshold is in valid range"""
        from src.config import ModelConfig
        
        yolo_conf = ModelConfig.YOLO_CONFIG['confidence_threshold']
        rcnn_conf = ModelConfig.RCNN_CONFIG['confidence_threshold']
        ensemble_conf = ModelConfig.ENSEMBLE_CONFIG['confidence_threshold']
        
        for conf in [yolo_conf, rcnn_conf, ensemble_conf]:
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)
    
    def test_nms_threshold_range(self):
        """Test NMS threshold is in valid range"""
        from src.config import ModelConfig
        
        yolo_nms = ModelConfig.YOLO_CONFIG['nms_threshold']
        rcnn_nms = ModelConfig.RCNN_CONFIG['nms_threshold']
        ensemble_nms = ModelConfig.ENSEMBLE_CONFIG['nms_threshold']
        
        for nms in [yolo_nms, rcnn_nms, ensemble_nms]:
            self.assertGreaterEqual(nms, 0.0)
            self.assertLessEqual(nms, 1.0)
    
    def test_input_sizes(self):
        """Test input sizes are valid"""
        from src.config import ModelConfig
        
        yolo_size = ModelConfig.YOLO_CONFIG['input_size']
        rcnn_size = ModelConfig.RCNN_CONFIG['input_size']
        
        # Check dimensions
        self.assertEqual(len(yolo_size), 2)
        self.assertEqual(len(rcnn_size), 2)
        
        # Check positive values
        for size in [yolo_size, rcnn_size]:
            for dim in size:
                self.assertGreater(dim, 0)


class TestModelSaving(unittest.TestCase):
    """Test cases for model saving functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_save_directory_creation(self):
        """Test save directory creation"""
        save_dir = Path(self.temp_dir) / "models" / "yolo"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        self.assertTrue(save_dir.exists())
        self.assertTrue(save_dir.is_dir())
    
    def test_model_path_validation(self):
        """Test model path validation"""
        from src.config import MODELS_DIR
        
        # Test that models directory exists or can be created
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.assertTrue(MODELS_DIR.exists())


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2) 