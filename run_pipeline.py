#!/usr/bin/env python3
"""
Main pipeline script for YOLO + R-CNN Vision Assistant
Orchestrates the entire system with command-line interface
"""

import os
import sys
import cv2
import numpy as np
import argparse
import time
import threading
from pathlib import Path
from typing import Optional, Dict, Any
import signal
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import (
    PROJECT_ROOT, ModelConfig, AudioConfig, CameraConfig, 
    PerformanceConfig, get_environment_config
)
from src.model_utils import ObjectDetector, VisualizationUtils
from src.audio_feedback import AudioFeedbackManager
from src.explainability import ExplainabilityManager
from loguru import logger


class VisionAssistant:
    """Main vision assistant class"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize vision assistant
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.running = False
        self.camera = None
        self.detector = None
        self.audio_manager = None
        self.visualizer = None
        self.explainer = None
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Detection history
        self.detection_history = []
        self.max_history = 100
        
        # Initialize components
        self._initialize_components()
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info("Received shutdown signal, cleaning up...")
        self.stop()
        sys.exit(0)
    
    def _initialize_components(self):
        """Initialize system components"""
        try:
            # Initialize object detector
            model_type = self.config.get('model_type', 'yolo')
            model_path = self.config.get('model_path')
            
            logger.info(f"Initializing {model_type} detector...")
            self.detector = ObjectDetector(model_type=model_type, model_path=model_path)
            
            # Initialize audio feedback
            if self.config.get('enable_audio', True):
                logger.info("Initializing audio feedback...")
                self.audio_manager = AudioFeedbackManager()
            
            # Initialize visualizer
            logger.info("Initializing visualizer...")
            self.visualizer = VisualizationUtils()
            
            # Initialize explainability (optional)
            if self.config.get('enable_explainability', False):
                logger.info("Initializing explainability...")
                self.explainer = ExplainabilityManager()
            
            logger.info("All components initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing components: {e}")
            raise
    
    def _initialize_camera(self, device_id: int = 0):
        """Initialize camera"""
        try:
            self.camera = cv2.VideoCapture(device_id)
            
            if not self.camera.isOpened():
                raise ValueError(f"Could not open camera device {device_id}")
            
            # Set camera properties
            camera_config = CameraConfig.CAMERA_CONFIG
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config['width'])
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config['height'])
            self.camera.set(cv2.CAP_PROP_FPS, camera_config['fps'])
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, camera_config['buffer_size'])
            
            logger.info(f"Camera initialized: {camera_config['width']}x{camera_config['height']} @ {camera_config['fps']}fps")
            
        except Exception as e:
            logger.error(f"Error initializing camera: {e}")
            raise
    
    def _process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Process a single frame
        
        Args:
            frame: Input frame
            
        Returns:
            Processing results
        """
        start_time = time.time()
        
        # Preprocess frame
        if self.config.get('flip_horizontal', False):
            frame = cv2.flip(frame, 1)
        
        if self.config.get('flip_vertical', False):
            frame = cv2.flip(frame, 0)
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Perform detection
        detections = self.detector.detect(frame_rgb)
        
        # Process audio feedback
        if self.audio_manager and detections:
            image_size = (frame.shape[1], frame.shape[0])
            self.audio_manager.process_detections(detections, image_size)
        
        # Update detection history
        self.detection_history.append({
            'timestamp': time.time(),
            'detections': detections,
            'frame_shape': frame.shape
        })
        
        # Keep only recent history
        if len(self.detection_history) > self.max_history:
            self.detection_history.pop(0)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Update FPS
        self.fps_counter += 1
        if time.time() - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = time.time()
        
        return {
            'frame': frame,
            'detections': detections,
            'processing_time': processing_time,
            'fps': self.current_fps
        }
    
    def _display_frame(self, frame: np.ndarray, detections: list, fps: float, 
                      processing_time: float):
        """
        Display frame with detections
        
        Args:
            frame: Input frame
            detections: List of detections
            fps: Current FPS
            processing_time: Processing time
        """
        # Draw detections
        if detections:
            frame = self.visualizer.draw_detections(frame, detections)
        
        # Add performance info
        info_text = [
            f"FPS: {fps:.1f}",
            f"Processing: {processing_time*1000:.1f}ms",
            f"Detections: {len(detections)}"
        ]
        
        for i, text in enumerate(info_text):
            cv2.putText(frame, text, (10, 30 + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow('Vision Assistant', frame)
    
    def run_live_detection(self, device_id: int = 0, save_video: bool = False, 
                          video_path: str = "output.mp4"):
        """
        Run live detection from camera
        
        Args:
            device_id: Camera device ID
            save_video: Whether to save video
            video_path: Output video path
        """
        logger.info("Starting live detection...")
        
        try:
            # Initialize camera
            self._initialize_camera(device_id)
            
            # Initialize video writer if needed
            video_writer = None
            if save_video:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fps = int(self.camera.get(cv2.CAP_PROP_FPS))
                width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
                video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
                logger.info(f"Video recording to {video_path}")
            
            self.running = True
            
            # Speak startup message
            if self.audio_manager:
                self.audio_manager.speak_system_message('startup')
            
            logger.info("Live detection started. Press 'q' to quit, 's' to save screenshot")
            
            while self.running:
                # Read frame
                ret, frame = self.camera.read()
                if not ret:
                    logger.warning("Failed to read frame from camera")
                    continue
                
                # Process frame
                results = self._process_frame(frame)
                
                # Display frame
                self._display_frame(
                    results['frame'], 
                    results['detections'], 
                    results['fps'], 
                    results['processing_time']
                )
                
                # Save frame to video if recording
                if video_writer:
                    video_writer.write(results['frame'])
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_screenshot(results['frame'], results['detections'])
                elif key == ord('e') and self.explainer:
                    self._explain_detection(results['frame'], results['detections'])
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Error in live detection: {e}")
        finally:
            self.stop()
            
            # Cleanup video writer
            if video_writer:
                video_writer.release()
    
    def run_video_detection(self, video_path: str, output_path: str = "output.mp4"):
        """
        Run detection on video file
        
        Args:
            video_path: Input video path
            output_path: Output video path
        """
        logger.info(f"Processing video: {video_path}")
        
        try:
            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video: {video_path}")
            
            # Get video properties
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            logger.info(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
            
            frame_count = 0
            self.running = True
            
            while self.running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                results = self._process_frame(frame)
                
                # Draw detections
                if results['detections']:
                    results['frame'] = self.visualizer.draw_detections(
                        results['frame'], results['detections']
                    )
                
                # Write frame
                out.write(results['frame'])
                
                # Progress update
                frame_count += 1
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
            
            cap.release()
            out.release()
            
            logger.info(f"Video processing completed: {output_path}")
            
        except Exception as e:
            logger.error(f"Error processing video: {e}")
        finally:
            self.stop()
    
    def run_image_detection(self, image_path: str, output_path: Optional[str] = None):
        """
        Run detection on single image
        
        Args:
            image_path: Input image path
            output_path: Output image path
        """
        logger.info(f"Processing image: {image_path}")
        
        try:
            # Load image
            frame = cv2.imread(image_path)
            if frame is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Process frame
            results = self._process_frame(frame)
            
            # Draw detections
            if results['detections']:
                results['frame'] = self.visualizer.draw_detections(
                    results['frame'], results['detections']
                )
            
            # Save or display result
            if output_path:
                cv2.imwrite(output_path, results['frame'])
                logger.info(f"Result saved to: {output_path}")
            else:
                # Display result
                cv2.imshow('Detection Result', results['frame'])
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            
            # Print detections
            logger.info(f"Found {len(results['detections'])} objects:")
            for det in results['detections']:
                logger.info(f"  - {det['class_name']}: {det['confidence']:.3f}")
            
        except Exception as e:
            logger.error(f"Error processing image: {e}")
    
    def _save_screenshot(self, frame: np.ndarray, detections: list):
        """Save screenshot with detections"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.jpg"
        
        # Draw detections if not already drawn
        if detections:
            frame = self.visualizer.draw_detections(frame, detections)
        
        cv2.imwrite(filename, frame)
        logger.info(f"Screenshot saved: {filename}")
    
    def _explain_detection(self, frame: np.ndarray, detections: list):
        """Explain detections using explainability methods"""
        if not self.explainer or not detections:
            return
        
        logger.info("Generating explanations...")
        
        # Convert frame to tensor
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame_rgb).float() / 255.0
        frame_tensor = frame_tensor.permute(2, 0, 1)
        
        # Explain each detection
        for i, detection in enumerate(detections[:3]):  # Limit to 3 detections
            try:
                explanations = self.explainer.explain_detection(
                    self.detector.model, frame_tensor, detection
                )
                
                # Save explanation visualization
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                save_path = f"explanation_{timestamp}_{i}.png"
                self.explainer.create_explanation_visualization(explanations, save_path)
                
                logger.info(f"Explanation saved: {save_path}")
                
            except Exception as e:
                logger.warning(f"Failed to explain detection {i}: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get system statistics"""
        if not self.detection_history:
            return {}
        
        # Calculate statistics
        total_detections = sum(len(h['detections']) for h in self.detection_history)
        avg_detections_per_frame = total_detections / len(self.detection_history)
        
        # Class distribution
        class_counts = {}
        for history in self.detection_history:
            for det in history['detections']:
                class_name = det['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Average confidence
        confidences = []
        for history in self.detection_history:
            for det in history['detections']:
                confidences.append(det['confidence'])
        
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        return {
            'total_frames_processed': len(self.detection_history),
            'total_detections': total_detections,
            'avg_detections_per_frame': avg_detections_per_frame,
            'class_distribution': class_counts,
            'avg_confidence': avg_confidence,
            'current_fps': self.current_fps
        }
    
    def stop(self):
        """Stop the vision assistant"""
        logger.info("Stopping vision assistant...")
        
        self.running = False
        
        # Stop audio
        if self.audio_manager:
            self.audio_manager.speak_system_message('shutdown')
            self.audio_manager.stop()
        
        # Release camera
        if self.camera:
            self.camera.release()
        
        # Close windows
        cv2.destroyAllWindows()
        
        logger.info("Vision assistant stopped")


def main():
    """Main function with command-line interface"""
    parser = argparse.ArgumentParser(
        description="YOLO + R-CNN Vision Assistant for Visually Impaired Navigation"
    )
    
    # Mode selection
    parser.add_argument('--mode', choices=['live', 'video', 'image'], 
                       default='live', help='Detection mode')
    
    # Model options
    parser.add_argument('--model', choices=['yolo', 'rcnn', 'ensemble'], 
                       default='yolo', help='Model type')
    parser.add_argument('--model-path', type=str, help='Path to model weights')
    
    # Input options
    parser.add_argument('--device', type=int, default=0, help='Camera device ID')
    parser.add_argument('--input', type=str, help='Input video/image path')
    parser.add_argument('--output', type=str, help='Output path')
    
    # Configuration options
    parser.add_argument('--enable-audio', action='store_true', default=True,
                       help='Enable audio feedback')
    parser.add_argument('--enable-explainability', action='store_true',
                       help='Enable explainability features')
    parser.add_argument('--save-video', action='store_true',
                       help='Save video output')
    
    # Performance options
    parser.add_argument('--conf-threshold', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--target-fps', type=int, default=15,
                       help='Target FPS')
    
    # Logging options
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Log level')
    parser.add_argument('--log-file', type=str, help='Log file path')
    
    args = parser.parse_args()
    
    # Setup logging
    log_config = {
        'handlers': [
            {'sink': sys.stdout, 'level': args.log_level},
        ]
    }
    
    if args.log_file:
        log_config['handlers'].append({
            'sink': args.log_file, 'level': args.log_level
        })
    
    logger.configure(**log_config)
    
    # Create configuration
    config = {
        'model_type': args.model,
        'model_path': args.model_path,
        'enable_audio': args.enable_audio,
        'enable_explainability': args.enable_explainability,
        'conf_threshold': args.conf_threshold,
        'target_fps': args.target_fps,
    }
    
    # Update model config
    if args.model == 'yolo':
        ModelConfig.YOLO_CONFIG['confidence_threshold'] = args.conf_threshold
    elif args.model == 'rcnn':
        ModelConfig.RCNN_CONFIG['confidence_threshold'] = args.conf_threshold
    else:
        ModelConfig.ENSEMBLE_CONFIG['confidence_threshold'] = args.conf_threshold
    
    try:
        # Initialize vision assistant
        assistant = VisionAssistant(config)
        
        # Run based on mode
        if args.mode == 'live':
            assistant.run_live_detection(
                device_id=args.device,
                save_video=args.save_video,
                video_path=args.output or "live_output.mp4"
            )
        
        elif args.mode == 'video':
            if not args.input:
                logger.error("Input video path required for video mode")
                return
            
            assistant.run_video_detection(
                video_path=args.input,
                output_path=args.output or "video_output.mp4"
            )
        
        elif args.mode == 'image':
            if not args.input:
                logger.error("Input image path required for image mode")
                return
            
            assistant.run_image_detection(
                image_path=args.input,
                output_path=args.output
            )
        
        # Print statistics
        stats = assistant.get_statistics()
        if stats:
            logger.info("Final Statistics:")
            for key, value in stats.items():
                logger.info(f"  {key}: {value}")
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error running vision assistant: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main() 