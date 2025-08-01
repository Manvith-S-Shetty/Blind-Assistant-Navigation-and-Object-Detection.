"""
Explainability module for YOLO + R-CNN Vision Assistant
Implements SHAP, Grad-CAM, and other interpretability techniques
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
import json
import time

from .config import (
    VISUALIZATIONS_DIR, TRAFFIC_OBJECTS, ExplainabilityConfig
)


class SHAPExplainer:
    """SHAP-based explainability for object detection"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize SHAP explainer
        
        Args:
            config: SHAP configuration
        """
        self.config = config or ExplainabilityConfig.SHAP_CONFIG
        self.explainer = None
        self.background_data = None
        
        try:
            import shap
            self.shap = shap
        except ImportError:
            logger.error("SHAP not installed. Please install with: pip install shap")
            raise
    
    def prepare_background_data(self, model, data_loader, num_samples: int = 100):
        """
        Prepare background data for SHAP explainer
        
        Args:
            model: Trained model
            data_loader: Data loader for background samples
            num_samples: Number of background samples
        """
        logger.info(f"Preparing {num_samples} background samples for SHAP")
        
        background_data = []
        count = 0
        
        for batch in data_loader:
            if count >= num_samples:
                break
            
            if isinstance(batch, dict):
                images = batch['image']
            else:
                images = batch
            
            background_data.extend(images[:num_samples - count])
            count += len(images)
        
        self.background_data = torch.stack(background_data)
        logger.info(f"Background data prepared: {self.background_data.shape}")
    
    def create_explainer(self, model, background_data: Optional[torch.Tensor] = None):
        """
        Create SHAP explainer
        
        Args:
            model: Trained model
            background_data: Background data for explainer
        """
        if background_data is None:
            background_data = self.background_data
        
        if background_data is None:
            raise ValueError("Background data not provided. Call prepare_background_data() first.")
        
        try:
            # Create DeepExplainer for neural networks
            self.explainer = self.shap.DeepExplainer(model, background_data)
            logger.info("SHAP explainer created successfully")
            
        except Exception as e:
            logger.error(f"Error creating SHAP explainer: {e}")
            raise
    
    def explain_prediction(self, image: torch.Tensor, target_class: Optional[int] = None) -> Dict:
        """
        Explain model prediction for a single image
        
        Args:
            image: Input image tensor
            target_class: Target class for explanation
            
        Returns:
            Explanation results
        """
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_explainer() first.")
        
        try:
            # Get SHAP values
            shap_values = self.explainer.shap_values(image.unsqueeze(0))
            
            # Process SHAP values
            if isinstance(shap_values, list):
                # Multiple outputs (e.g., multiple classes)
                if target_class is not None and target_class < len(shap_values):
                    shap_values = shap_values[target_class]
                else:
                    shap_values = shap_values[0]  # Use first output
            else:
                shap_values = shap_values
            
            # Calculate feature importance
            feature_importance = np.abs(shap_values).mean(axis=0)
            
            explanation = {
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'base_value': self.explainer.expected_value,
                'target_class': target_class
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error explaining prediction: {e}")
            raise
    
    def create_summary_plot(self, explanations: List[Dict], save_path: Optional[str] = None):
        """
        Create SHAP summary plot
        
        Args:
            explanations: List of explanation dictionaries
            save_path: Path to save plot
        """
        if not explanations:
            logger.warning("No explanations provided for summary plot")
            return
        
        try:
            # Extract SHAP values
            shap_values = [exp['shap_values'] for exp in explanations]
            shap_values = np.concatenate(shap_values, axis=0)
            
            # Create summary plot
            plt.figure(figsize=(10, 8))
            self.shap.summary_plot(shap_values, show=False)
            
            if save_path is None:
                save_path = VISUALIZATIONS_DIR / "shap_summary.png"
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"SHAP summary plot saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error creating SHAP summary plot: {e}")
    
    def create_force_plot(self, explanation: Dict, save_path: Optional[str] = None):
        """
        Create SHAP force plot
        
        Args:
            explanation: Explanation dictionary
            save_path: Path to save plot
        """
        try:
            plt.figure(figsize=(12, 6))
            self.shap.force_plot(
                explanation['base_value'],
                explanation['shap_values'],
                show=False
            )
            
            if save_path is None:
                save_path = VISUALIZATIONS_DIR / "shap_force.png"
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"SHAP force plot saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error creating SHAP force plot: {e}")


class GradCAMExplainer:
    """Grad-CAM explainability for object detection"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize Grad-CAM explainer
        
        Args:
            config: Grad-CAM configuration
        """
        self.config = config or ExplainabilityConfig.GRAD_CAM_CONFIG
        self.target_layer = self.config.get('target_layer', 'layer4')
        self.colormap = self.config.get('colormap', 'jet')
        
    def get_target_layer(self, model: nn.Module) -> nn.Module:
        """
        Get target layer for Grad-CAM
        
        Args:
            model: Neural network model
            
        Returns:
            Target layer
        """
        if hasattr(model, 'backbone'):
            # For models with backbone (e.g., Faster R-CNN)
            backbone = model.backbone
        else:
            backbone = model
        
        # Find target layer
        target_layer = None
        for name, layer in backbone.named_modules():
            if self.target_layer in name:
                target_layer = layer
                break
        
        if target_layer is None:
            # Fallback to last convolutional layer
            for name, layer in backbone.named_modules():
                if isinstance(layer, nn.Conv2d):
                    target_layer = layer
        
        if target_layer is None:
            raise ValueError(f"Target layer '{self.target_layer}' not found in model")
        
        return target_layer
    
    def compute_gradcam(self, model: nn.Module, image: torch.Tensor, 
                       target_class: int, target_layer: Optional[nn.Module] = None) -> np.ndarray:
        """
        Compute Grad-CAM for a single image
        
        Args:
            model: Trained model
            image: Input image tensor
            target_class: Target class for explanation
            target_layer: Target layer (optional)
            
        Returns:
            Grad-CAM heatmap
        """
        if target_layer is None:
            target_layer = self.get_target_layer(model)
        
        # Set model to evaluation mode
        model.eval()
        
        # Register hooks
        gradients = []
        activations = []
        
        def save_gradient(grad):
            gradients.append(grad)
        
        def save_activation(module, input, output):
            activations.append(output)
        
        # Register hooks
        handle_forward = target_layer.register_forward_hook(save_activation)
        handle_backward = target_layer.register_backward_hook(
            lambda module, grad_input, grad_output: save_gradient(grad_output[0])
        )
        
        try:
            # Forward pass
            image.requires_grad_(True)
            output = model(image.unsqueeze(0))
            
            # Handle different output formats
            if isinstance(output, dict):
                # Faster R-CNN output
                scores = output['scores']
                labels = output['labels']
                
                # Find target class in predictions
                target_idx = None
                for i, label in enumerate(labels):
                    if label == target_class:
                        target_idx = i
                        break
                
                if target_idx is None:
                    raise ValueError(f"Target class {target_class} not found in predictions")
                
                target_score = scores[target_idx]
            else:
                # Standard classification output
                target_score = output[0, target_class]
            
            # Backward pass
            model.zero_grad()
            target_score.backward()
            
            # Compute Grad-CAM
            if gradients and activations:
                gradient = gradients[0]
                activation = activations[0]
                
                # Global average pooling of gradients
                weights = torch.mean(gradient, dim=[2, 3])
                
                # Weighted combination of activation maps
                cam = torch.zeros(activation.shape[2:], dtype=torch.float32)
                for i, w in enumerate(weights[0]):
                    cam += w * activation[0, i, :, :]
                
                # Apply ReLU
                cam = torch.relu(cam)
                
                # Normalize
                cam = cam / (cam.max() + 1e-8)
                
                return cam.detach().numpy()
            else:
                raise ValueError("No gradients or activations captured")
                
        finally:
            # Remove hooks
            handle_forward.remove()
            handle_backward.remove()
    
    def overlay_heatmap(self, image: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.6) -> np.ndarray:
        """
        Overlay heatmap on image
        
        Args:
            image: Input image
            heatmap: Grad-CAM heatmap
            alpha: Transparency factor
            
        Returns:
            Image with overlaid heatmap
        """
        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(
            (heatmap_resized * 255).astype(np.uint8), 
            cv2.COLORMAP_JET
        )
        
        # Convert to RGB
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlay = image.astype(np.float32) * (1 - alpha) + heatmap_colored.astype(np.float32) * alpha
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        
        return overlay
    
    def explain_detection(self, model: nn.Module, image: torch.Tensor, 
                         detection: Dict) -> Dict:
        """
        Explain a specific detection
        
        Args:
            model: Trained model
            image: Input image tensor
            detection: Detection dictionary
            
        Returns:
            Explanation results
        """
        target_class = detection.get('class_id', 0)
        
        # Compute Grad-CAM
        heatmap = self.compute_gradcam(model, image, target_class)
        
        # Convert image to numpy for overlay
        image_np = image.permute(1, 2, 0).numpy()
        image_np = (image_np * 255).astype(np.uint8)
        
        # Overlay heatmap
        overlay = self.overlay_heatmap(image_np, heatmap)
        
        explanation = {
            'heatmap': heatmap,
            'overlay': overlay,
            'target_class': target_class,
            'detection': detection
        }
        
        return explanation


class LIMEExplainer:
    """LIME-based explainability for object detection"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize LIME explainer
        
        Args:
            config: LIME configuration
        """
        self.config = config or ExplainabilityConfig.LIME_CONFIG
        self.explainer = None
        
        try:
            import lime
            from lime import lime_image
            self.lime = lime
            self.lime_image = lime_image
        except ImportError:
            logger.error("LIME not installed. Please install with: pip install lime")
            raise
    
    def create_explainer(self, model, num_samples: int = 1000, num_features: int = 10):
        """
        Create LIME explainer
        
        Args:
            model: Trained model
            num_samples: Number of samples for explanation
            num_features: Number of features to explain
        """
        def predict_fn(images):
            # Convert images to tensor format expected by model
            if isinstance(images, np.ndarray):
                if len(images.shape) == 3:
                    images = images[np.newaxis, ...]
                
                # Convert to tensor and normalize
                images_tensor = torch.from_numpy(images).float()
                if images_tensor.shape[1] != 3:  # If channels not in correct position
                    images_tensor = images_tensor.permute(0, 3, 1, 2)
                
                # Normalize
                images_tensor = images_tensor / 255.0
                
                # Get predictions
                with torch.no_grad():
                    outputs = model(images_tensor)
                
                # Handle different output formats
                if isinstance(outputs, dict):
                    # Faster R-CNN output
                    scores = outputs['scores']
                    labels = outputs['labels']
                    
                    # Create probability distribution
                    probs = torch.zeros(len(images), len(TRAFFIC_OBJECTS))
                    for i, (score, label) in enumerate(zip(scores, labels)):
                        if label < len(TRAFFIC_OBJECTS):
                            probs[i, label] = score
                    
                    return probs.numpy()
                else:
                    # Standard classification output
                    return torch.softmax(outputs, dim=1).numpy()
            else:
                return np.zeros((len(images), len(TRAFFIC_OBJECTS)))
        
        self.explainer = self.lime_image.LimeImageExplainer()
        self.predict_fn = predict_fn
        
        logger.info("LIME explainer created successfully")
    
    def explain_prediction(self, image: np.ndarray, target_class: int = 0) -> Dict:
        """
        Explain model prediction using LIME
        
        Args:
            image: Input image
            target_class: Target class for explanation
            
        Returns:
            Explanation results
        """
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_explainer() first.")
        
        try:
            # Get explanation
            explanation = self.explainer.explain_instance(
                image,
                self.predict_fn,
                top_labels=1,
                hide_color=0,
                num_samples=self.config.get('num_samples', 1000)
            )
            
            # Get explanation for target class
            exp, mask = explanation.get_image_and_mask(
                target_class,
                positive_only=True,
                num_features=self.config.get('num_features', 10),
                hide_rest=True
            )
            
            lime_result = {
                'explanation': explanation,
                'mask': mask,
                'explained_image': exp,
                'target_class': target_class
            }
            
            return lime_result
            
        except Exception as e:
            logger.error(f"Error explaining prediction with LIME: {e}")
            raise


class ExplainabilityManager:
    """Main explainability manager"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize explainability manager
        
        Args:
            config: Explainability configuration
        """
        self.config = config or {}
        self.shap_explainer = None
        self.gradcam_explainer = None
        self.lime_explainer = None
        
        # Initialize explainers based on config
        if self.config.get('enable_shap', True):
            self.shap_explainer = SHAPExplainer()
        
        if self.config.get('enable_gradcam', True):
            self.gradcam_explainer = GradCAMExplainer()
        
        if self.config.get('enable_lime', True):
            self.lime_explainer = LIMEExplainer()
    
    def explain_detection(self, model: nn.Module, image: torch.Tensor, 
                         detection: Dict) -> Dict:
        """
        Explain a detection using multiple methods
        
        Args:
            model: Trained model
            image: Input image tensor
            detection: Detection dictionary
            
        Returns:
            Combined explanation results
        """
        explanations = {}
        
        # Grad-CAM explanation
        if self.gradcam_explainer:
            try:
                gradcam_exp = self.gradcam_explainer.explain_detection(model, image, detection)
                explanations['gradcam'] = gradcam_exp
            except Exception as e:
                logger.warning(f"Grad-CAM explanation failed: {e}")
        
        # LIME explanation
        if self.lime_explainer:
            try:
                image_np = image.permute(1, 2, 0).numpy()
                image_np = (image_np * 255).astype(np.uint8)
                
                lime_exp = self.lime_explainer.explain_prediction(
                    image_np, detection.get('class_id', 0)
                )
                explanations['lime'] = lime_exp
            except Exception as e:
                logger.warning(f"LIME explanation failed: {e}")
        
        return explanations
    
    def create_explanation_visualization(self, explanations: Dict, 
                                       save_path: Optional[str] = None):
        """
        Create visualization of explanations
        
        Args:
            explanations: Dictionary of explanations
            save_path: Path to save visualization
        """
        if not explanations:
            logger.warning("No explanations provided for visualization")
            return
        
        # Determine number of subplots
        num_methods = len(explanations)
        fig, axes = plt.subplots(1, num_methods, figsize=(5 * num_methods, 5))
        
        if num_methods == 1:
            axes = [axes]
        
        for i, (method, exp) in enumerate(explanations.items()):
            ax = axes[i]
            
            if method == 'gradcam':
                overlay = exp.get('overlay')
                if overlay is not None:
                    ax.imshow(overlay)
                    ax.set_title(f'Grad-CAM: {exp["detection"]["class_name"]}')
            
            elif method == 'lime':
                explained_image = exp.get('explained_image')
                if explained_image is not None:
                    ax.imshow(explained_image)
                    ax.set_title(f'LIME: {exp["target_class"]}')
            
            ax.axis('off')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = VISUALIZATIONS_DIR / "explanation_visualization.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Explanation visualization saved to {save_path}")
    
    def analyze_model_confidence(self, model: nn.Module, test_data: List[torch.Tensor]) -> Dict:
        """
        Analyze model confidence calibration
        
        Args:
            model: Trained model
            test_data: Test data
            
        Returns:
            Confidence analysis results
        """
        confidences = []
        predictions = []
        
        model.eval()
        with torch.no_grad():
            for data in test_data:
                output = model(data.unsqueeze(0))
                
                if isinstance(output, dict):
                    # Faster R-CNN output
                    scores = output['scores']
                    confidences.extend(scores.cpu().numpy())
                else:
                    # Standard classification output
                    probs = torch.softmax(output, dim=1)
                    confidences.extend(probs.max(dim=1)[0].cpu().numpy())
        
        # Calculate confidence statistics
        confidences = np.array(confidences)
        
        analysis = {
            'mean_confidence': float(np.mean(confidences)),
            'std_confidence': float(np.std(confidences)),
            'min_confidence': float(np.min(confidences)),
            'max_confidence': float(np.max(confidences)),
            'confidence_histogram': np.histogram(confidences, bins=20)
        }
        
        return analysis
    
    def create_confidence_plot(self, analysis: Dict, save_path: Optional[str] = None):
        """
        Create confidence calibration plot
        
        Args:
            analysis: Confidence analysis results
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        # Plot confidence histogram
        hist, bins = analysis['confidence_histogram']
        plt.hist(bins[:-1], bins, weights=hist, alpha=0.7, edgecolor='black')
        
        plt.xlabel('Confidence')
        plt.ylabel('Frequency')
        plt.title('Model Confidence Distribution')
        plt.grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f"Mean: {analysis['mean_confidence']:.3f}\nStd: {analysis['std_confidence']:.3f}"
        plt.text(0.7, 0.9, stats_text, transform=plt.gca().transAxes, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        if save_path is None:
            save_path = VISUALIZATIONS_DIR / "confidence_analysis.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Confidence analysis plot saved to {save_path}")


def main():
    """Main function for explainability testing"""
    logger.info("Testing explainability module")
    
    # Test Grad-CAM explainer
    try:
        gradcam_explainer = GradCAMExplainer()
        logger.info("Grad-CAM explainer initialized successfully")
    except Exception as e:
        logger.error(f"Grad-CAM explainer initialization failed: {e}")
    
    # Test LIME explainer
    try:
        lime_explainer = LIMEExplainer()
        logger.info("LIME explainer initialized successfully")
    except Exception as e:
        logger.error(f"LIME explainer initialization failed: {e}")
    
    # Test SHAP explainer
    try:
        shap_explainer = SHAPExplainer()
        logger.info("SHAP explainer initialized successfully")
    except Exception as e:
        logger.error(f"SHAP explainer initialization failed: {e}")
    
    logger.info("Explainability module testing completed")


if __name__ == "__main__":
    main() 