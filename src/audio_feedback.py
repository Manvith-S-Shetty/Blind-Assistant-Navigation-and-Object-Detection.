"""
Audio feedback module for YOLO + R-CNN Vision Assistant
Handles text-to-speech synthesis and audio processing
"""

import os
import time
import threading
import queue
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
from loguru import logger
import json

from .config import AudioConfig, TRAFFIC_OBJECTS


class AudioEngine:
    """Base audio engine class"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize audio engine
        
        Args:
            config: Audio configuration
        """
        self.config = config or AudioConfig.TTS_CONFIG
        self.is_speaking = False
        self.audio_queue = queue.Queue()
        self.stop_event = threading.Event()
        
        # Initialize TTS engine
        self._initialize_engine()
    
    def _initialize_engine(self):
        """Initialize TTS engine"""
        try:
            import pyttsx3
            
            self.engine = pyttsx3.init()
            
            # Configure engine
            self.engine.setProperty('rate', self.config.get('voice_rate', 150))
            self.engine.setProperty('volume', self.config.get('voice_volume', 0.8))
            
            # Set voice if specified
            voice_id = self.config.get('voice_id')
            if voice_id:
                voices = self.engine.getProperty('voices')
                for voice in voices:
                    if voice_id in voice.id:
                        self.engine.setProperty('voice', voice.id)
                        break
            
            logger.info("Audio engine initialized successfully")
            
        except ImportError:
            logger.error("pyttsx3 not installed. Please install with: pip install pyttsx3")
            raise
        except Exception as e:
            logger.error(f"Error initializing audio engine: {e}")
            raise
    
    def speak(self, text: str, priority: int = 1):
        """
        Speak text
        
        Args:
            text: Text to speak
            priority: Priority level (1=high, 2=medium, 3=low)
        """
        try:
            if not self.is_speaking:
                self.is_speaking = True
                self.engine.say(text)
                self.engine.runAndWait()
                self.is_speaking = False
            else:
                # Queue the text for later
                self.audio_queue.put((text, priority))
                
        except Exception as e:
            logger.error(f"Error speaking text: {e}")
            self.is_speaking = False
    
    def speak_async(self, text: str, priority: int = 1):
        """
        Speak text asynchronously
        
        Args:
            text: Text to speak
            priority: Priority level
        """
        thread = threading.Thread(target=self.speak, args=(text, priority))
        thread.daemon = True
        thread.start()
    
    def stop(self):
        """Stop audio engine"""
        self.stop_event.set()
        if hasattr(self, 'engine'):
            self.engine.stop()


class AudioFeedbackManager:
    """Manages audio feedback for detected objects"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize audio feedback manager
        
        Args:
            config: Audio feedback configuration
        """
        self.config = config or AudioConfig.AUDIO_FEEDBACK_CONFIG
        self.audio_engine = AudioEngine()
        self.last_audio_time = {}
        self.priority_objects = self.config.get('priority_objects', [])
        self.min_confidence = self.config.get('min_confidence_for_audio', 0.6)
        self.cooldown = self.config.get('audio_cooldown', 2.0)
        self.distance_threshold = self.config.get('distance_threshold', 50)
        
        # Start audio processing thread
        self.audio_thread = threading.Thread(target=self._audio_processor, daemon=True)
        self.audio_thread.start()
    
    def _audio_processor(self):
        """Background audio processing thread"""
        while not self.audio_engine.stop_event.is_set():
            try:
                # Process queued audio
                while not self.audio_engine.audio_queue.empty():
                    text, priority = self.audio_engine.audio_queue.get_nowait()
                    self.audio_engine.speak(text, priority)
                
                time.sleep(0.1)  # Small delay to prevent busy waiting
                
            except Exception as e:
                logger.error(f"Error in audio processor: {e}")
                time.sleep(1.0)
    
    def _calculate_distance(self, bbox: List[float], image_size: Tuple[int, int]) -> float:
        """
        Calculate approximate distance based on bounding box size
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            image_size: Image size (width, height)
            
        Returns:
            Approximate distance in pixels
        """
        x1, y1, x2, y2 = bbox
        bbox_center_x = (x1 + x2) / 2
        bbox_center_y = (y1 + y2) / 2
        
        image_center_x = image_size[0] / 2
        image_center_y = image_size[1] / 2
        
        distance = np.sqrt((bbox_center_x - image_center_x)**2 + (bbox_center_y - image_center_y)**2)
        return distance
    
    def _get_direction(self, bbox: List[float], image_size: Tuple[int, int]) -> str:
        """
        Get direction of object relative to image center
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            image_size: Image size (width, height)
            
        Returns:
            Direction string
        """
        x1, y1, x2, y2 = bbox
        bbox_center_x = (x1 + x2) / 2
        bbox_center_y = (y1 + y2) / 2
        
        image_center_x = image_size[0] / 2
        image_center_y = image_size[1] / 2
        
        # Determine horizontal direction
        if bbox_center_x < image_center_x - 50:
            h_direction = "left"
        elif bbox_center_x > image_center_x + 50:
            h_direction = "right"
        else:
            h_direction = "center"
        
        # Determine vertical direction
        if bbox_center_y < image_center_y - 50:
            v_direction = "top"
        elif bbox_center_y > image_center_y + 50:
            v_direction = "bottom"
        else:
            v_direction = "center"
        
        if h_direction == "center" and v_direction == "center":
            return "ahead"
        elif h_direction == "center":
            return v_direction
        elif v_direction == "center":
            return h_direction
        else:
            return f"{h_direction} {v_direction}"
    
    def _get_distance_description(self, distance: float) -> str:
        """
        Get distance description
        
        Args:
            distance: Distance in pixels
            
        Returns:
            Distance description
        """
        if distance < self.distance_threshold:
            return "near"
        elif distance < self.distance_threshold * 2:
            return "medium distance"
        else:
            return "far"
    
    def _should_speak(self, class_name: str, confidence: float, 
                     current_time: float) -> bool:
        """
        Determine if we should speak about this detection
        
        Args:
            class_name: Object class name
            confidence: Detection confidence
            current_time: Current timestamp
            
        Returns:
            Whether to speak
        """
        # Check confidence threshold
        if confidence < self.min_confidence:
            return False
        
        # Check cooldown
        last_time = self.last_audio_time.get(class_name, 0)
        if current_time - last_time < self.cooldown:
            return False
        
        return True
    
    def process_detections(self, detections: List[Dict], 
                          image_size: Tuple[int, int] = (640, 480)):
        """
        Process detections and generate audio feedback
        
        Args:
            detections: List of detections
            image_size: Image size (width, height)
        """
        if not self.config.get('enable_audio', True):
            return
        
        current_time = time.time()
        
        # Sort detections by priority
        priority_detections = []
        regular_detections = []
        
        for detection in detections:
            class_name = detection.get('class_name', '')
            confidence = detection.get('confidence', 0.0)
            
            if class_name in self.priority_objects:
                priority_detections.append(detection)
            else:
                regular_detections.append(detection)
        
        # Process priority detections first
        for detection in priority_detections:
            self._process_single_detection(detection, image_size, current_time)
        
        # Process regular detections
        for detection in regular_detections:
            self._process_single_detection(detection, image_size, current_time)
    
    def _process_single_detection(self, detection: Dict, image_size: Tuple[int, int], 
                                 current_time: float):
        """
        Process a single detection
        
        Args:
            detection: Detection dictionary
            image_size: Image size
            current_time: Current timestamp
        """
        class_name = detection.get('class_name', '')
        confidence = detection.get('confidence', 0.0)
        bbox = detection.get('bbox', [])
        
        if not self._should_speak(class_name, confidence, current_time):
            return
        
        # Calculate distance and direction
        distance = self._calculate_distance(bbox, image_size)
        direction = self._get_direction(bbox, image_size)
        distance_desc = self._get_distance_description(distance)
        
        # Generate audio message
        message = self._generate_audio_message(class_name, direction, distance_desc, confidence)
        
        # Speak the message
        priority = TRAFFIC_OBJECTS.get(class_name, {}).get('priority', 2)
        self.audio_engine.speak_async(message, priority)
        
        # Update last audio time
        self.last_audio_time[class_name] = current_time
    
    def _generate_audio_message(self, class_name: str, direction: str, 
                               distance_desc: str, confidence: float) -> str:
        """
        Generate audio message for detection
        
        Args:
            class_name: Object class name
            direction: Direction of object
            distance_desc: Distance description
            confidence: Detection confidence
            
        Returns:
            Audio message
        """
        # Format class name for speech
        class_name_formatted = class_name.replace('_', ' ')
        
        # Generate message based on priority
        priority = TRAFFIC_OBJECTS.get(class_name, {}).get('priority', 2)
        
        if priority == 1:  # High priority (traffic lights, people, crosswalks)
            if confidence > 0.8:
                return f"Warning: {class_name_formatted} {direction}, {distance_desc}"
            else:
                return f"Possible {class_name_formatted} {direction}"
        
        elif priority == 2:  # Medium priority (vehicles)
            if distance_desc == "near":
                return f"Vehicle {direction}, {distance_desc}"
            else:
                return f"Vehicle {direction}"
        
        else:  # Low priority
            return f"{class_name_formatted} {direction}"
    
    def speak_custom_message(self, message: str, priority: int = 2):
        """
        Speak a custom message
        
        Args:
            message: Custom message to speak
            priority: Priority level
        """
        self.audio_engine.speak_async(message, priority)
    
    def speak_system_message(self, message_type: str):
        """
        Speak system messages
        
        Args:
            message_type: Type of system message
        """
        system_messages = {
            'startup': "Vision assistant activated",
            'shutdown': "Vision assistant deactivated",
            'no_detection': "No objects detected",
            'low_confidence': "Low confidence detection",
            'error': "System error detected",
            'battery_low': "Battery low",
            'connection_lost': "Connection lost",
        }
        
        message = system_messages.get(message_type, "Unknown system message")
        self.audio_engine.speak_async(message, priority=1)
    
    def stop(self):
        """Stop audio feedback manager"""
        self.audio_engine.stop()


class AudioRecorder:
    """Audio recording utility for training data"""
    
    def __init__(self, output_dir: str = "audio_samples"):
        """
        Initialize audio recorder
        
        Args:
            output_dir: Output directory for audio samples
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            import pyaudio
            self.pyaudio = pyaudio
            self.audio = pyaudio.PyAudio()
            self.is_recording = False
            
        except ImportError:
            logger.error("pyaudio not installed. Please install with: pip install pyaudio")
            raise
    
    def start_recording(self, filename: str, duration: float = 5.0, 
                       sample_rate: int = 44100, channels: int = 1):
        """
        Start recording audio
        
        Args:
            filename: Output filename
            duration: Recording duration in seconds
            sample_rate: Audio sample rate
            channels: Number of audio channels
        """
        if self.is_recording:
            logger.warning("Already recording")
            return
        
        try:
            # Open audio stream
            stream = self.audio.open(
                format=self.pyaudio.paFloat32,
                channels=channels,
                rate=sample_rate,
                input=True,
                frames_per_buffer=1024
            )
            
            self.is_recording = True
            frames = []
            
            logger.info(f"Recording audio for {duration} seconds...")
            
            # Record audio
            for _ in range(0, int(sample_rate / 1024 * duration)):
                if not self.is_recording:
                    break
                data = stream.read(1024)
                frames.append(data)
            
            # Stop recording
            stream.stop_stream()
            stream.close()
            self.is_recording = False
            
            # Save audio file
            output_path = self.output_dir / filename
            self._save_audio(frames, output_path, sample_rate, channels)
            
            logger.info(f"Audio saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error recording audio: {e}")
            self.is_recording = False
    
    def _save_audio(self, frames: List[bytes], output_path: Path, 
                   sample_rate: int, channels: int):
        """
        Save recorded audio to file
        
        Args:
            frames: Audio frames
            output_path: Output file path
            sample_rate: Audio sample rate
            channels: Number of audio channels
        """
        try:
            import wave
            
            with wave.open(str(output_path), 'wb') as wf:
                wf.setnchannels(channels)
                wf.setsampwidth(self.audio.get_sample_size(self.pyaudio.paFloat32))
                wf.setframerate(sample_rate)
                wf.writeframes(b''.join(frames))
                
        except Exception as e:
            logger.error(f"Error saving audio: {e}")
    
    def stop_recording(self):
        """Stop recording"""
        self.is_recording = False
    
    def cleanup(self):
        """Cleanup audio resources"""
        if hasattr(self, 'audio'):
            self.audio.terminate()


class AudioAnalyzer:
    """Audio analysis utilities"""
    
    def __init__(self):
        try:
            import librosa
            self.librosa = librosa
        except ImportError:
            logger.error("librosa not installed. Please install with: pip install librosa")
            raise
    
    def analyze_audio_file(self, audio_path: str) -> Dict:
        """
        Analyze audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Analysis results
        """
        try:
            # Load audio
            y, sr = self.librosa.load(audio_path)
            
            # Calculate features
            features = {
                'duration': len(y) / sr,
                'sample_rate': sr,
                'rms_energy': np.sqrt(np.mean(y**2)),
                'spectral_centroid': np.mean(self.librosa.feature.spectral_centroid(y=y, sr=sr)),
                'spectral_bandwidth': np.mean(self.librosa.feature.spectral_bandwidth(y=y, sr=sr)),
                'zero_crossing_rate': np.mean(self.librosa.feature.zero_crossing_rate(y)),
            }
            
            return features
            
        except Exception as e:
            logger.error(f"Error analyzing audio: {e}")
            return {}
    
    def detect_speech(self, audio_path: str) -> bool:
        """
        Detect if audio contains speech
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            True if speech is detected
        """
        try:
            # Load audio
            y, sr = self.librosa.load(audio_path)
            
            # Simple speech detection based on spectral features
            spectral_centroid = self.librosa.feature.spectral_centroid(y=y, sr=sr)
            spectral_rolloff = self.librosa.feature.spectral_rolloff(y=y, sr=sr)
            
            # Speech typically has spectral centroid between 1000-4000 Hz
            # and spectral rolloff around 4000-8000 Hz
            avg_centroid = np.mean(spectral_centroid)
            avg_rolloff = np.mean(spectral_rolloff)
            
            is_speech = (1000 <= avg_centroid <= 4000) and (4000 <= avg_rolloff <= 8000)
            
            return is_speech
            
        except Exception as e:
            logger.error(f"Error detecting speech: {e}")
            return False


def main():
    """Main function for audio feedback testing"""
    logger.info("Testing audio feedback system")
    
    # Test audio engine
    try:
        audio_engine = AudioEngine()
        audio_engine.speak("Audio engine test successful")
        time.sleep(2)
        audio_engine.stop()
        
    except Exception as e:
        logger.error(f"Audio engine test failed: {e}")
    
    # Test audio feedback manager
    try:
        feedback_manager = AudioFeedbackManager()
        
        # Simulate detections
        test_detections = [
            {
                'class_name': 'traffic_light',
                'confidence': 0.85,
                'bbox': [100, 100, 150, 200]
            },
            {
                'class_name': 'car',
                'confidence': 0.75,
                'bbox': [300, 250, 400, 350]
            }
        ]
        
        feedback_manager.process_detections(test_detections)
        time.sleep(3)
        feedback_manager.stop()
        
    except Exception as e:
        logger.error(f"Audio feedback manager test failed: {e}")
    
    logger.info("Audio feedback testing completed")


if __name__ == "__main__":
    main() 