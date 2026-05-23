"""
Visualization utilities for the Blind Assistant Navigation System.
Focuses on high contrast, readable bounding boxes, avoiding technical clutter.
"""

import cv2
import numpy as np
from typing import List, Dict
from PIL import Image, ImageDraw, ImageFont
import os

from backend.utils import COCO_OBJECTS_PRIORITY, DEFAULT_OBJECT_CONFIG, hex_to_rgb

class VisualizationUtils:
    def __init__(self):
        self.font = self._load_font()

    def _load_font(self):
        try:
            font_paths = [
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "C:/Windows/Fonts/arialbd.ttf", # Arial Bold
                "C:/Windows/Fonts/arial.ttf"
            ]
            for font_path in font_paths:
                if os.path.exists(font_path):
                    # Use a large font size for accessibility
                    return ImageFont.truetype(font_path, 24)
            return ImageFont.load_default()
        except Exception:
            return ImageFont.load_default()

    def draw_detections(self, image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw thick, high-contrast bounding boxes with clear labels.
        """
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            
            # Fetch color from config, fallback to default
            config = COCO_OBJECTS_PRIORITY.get(class_name, DEFAULT_OBJECT_CONFIG)
            hex_color = config["color"]
            color_rgb = hex_to_rgb(hex_color)
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Draw thick bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=5)
            
            label = class_name.upper()
            
            try:
                # Pillow >= 8.0.0
                bbox_text = draw.textbbox((0, 0), label, font=self.font)
                text_width = bbox_text[2] - bbox_text[0]
                text_height = bbox_text[3] - bbox_text[1]
            except AttributeError:
                # Fallback for older Pillow versions
                text_width, text_height = draw.textsize(label, font=self.font)
            
            # Draw background for text to ensure high contrast
            padding = 4
            draw.rectangle(
                [x1, max(0, y1 - text_height - padding * 2), x1 + text_width + padding * 2, max(0, y1)], 
                fill=color_rgb
            )
            
            # White or Black text depending on background brightness
            # Simple heuristic: if color is bright, use black text. Our colors (#00FF88, #FFD600) are bright.
            # #FF3B30 is red, white text is okay but black is also readable. Let's stick to black for all our selected colors for contrast.
            text_color = (0, 0, 0)
            
            draw.text((x1 + padding, max(0, y1 - text_height - padding)), label, fill=text_color, font=self.font)
            
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
