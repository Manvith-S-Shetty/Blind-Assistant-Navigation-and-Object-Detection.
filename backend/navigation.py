"""
Navigation intelligence module for Blind Assistant Navigation System.

This is the brain of the assistive system. It converts raw YOLO bounding box
detections into natural, actionable navigation guidance for blind users.

Design principles:
- Every detection gets a danger score (area × priority multiplier)
- The single highest-scoring object drives the navigation decision
- Frame is split into LEFT / CENTER / RIGHT zones (33% each)
- Proximity is estimated from bounding box area relative to frame
- Natural language phrases are used — no raw class names shouted at users
- A secondary "all-objects summary" phrase is also returned for the UI panel
"""

from typing import List, Dict, Tuple
from backend.utils import COCO_OBJECTS_PRIORITY, DEFAULT_OBJECT_CONFIG


# ---------------------------------------------------------------------------
# Human-readable names for objects (cleaner than raw COCO labels in speech)
# ---------------------------------------------------------------------------
_SPEECH_NAMES: Dict[str, str] = {
    "person":        "person",
    "bicycle":       "bicycle",
    "car":           "car",
    "motorcycle":    "motorcycle",
    "bus":           "bus",
    "truck":         "truck",
    "traffic light": "traffic light",
    "fire hydrant":  "fire hydrant",
    "stop sign":     "stop sign",
    "bench":         "bench",
    "cat":           "cat",
    "dog":           "dog",
    "horse":         "horse",
    "cow":           "cow",
    "elephant":      "elephant",
    "bear":          "bear",
    "chair":         "chair",
    "couch":         "couch",
    "bed":           "bed",
    "dining table":  "table",
    "potted plant":  "plant",
    "backpack":      "backpack",
    "suitcase":      "suitcase",
    "skateboard":    "skateboard",
    "laptop":        "laptop",
    "cell phone":    "phone",
    "bottle":        "bottle",
    "cup":           "cup",
    "book":          "book",
}

# Override priorities for objects that are common indoor obstacles
# (chair, table, couch etc. are priority 3 in utils but should be 2 for navigation)
_PRIORITY_OVERRIDES: Dict[str, int] = {
    "chair":        2,
    "couch":        2,
    "bed":          2,
    "dining table": 2,
    "potted plant": 2,
    "bench":        2,
    "suitcase":     2,
    "skateboard":   2,
    "bicycle":      1,   # moving hazard
}


class NavigationIntelligence:
    """
    Converts a list of YOLO detections into:
      - instruction  : a natural-language navigation instruction (displayed + spoken)
      - alert        : a high-priority emergency string (empty when safe)
    """

    # Zone thresholds (fraction of frame width)
    LEFT_ZONE_END   = 0.35
    RIGHT_ZONE_START = 0.65

    # Proximity thresholds (fraction of frame area)
    VERY_CLOSE_AREA  = 0.35   # object covers >35% of frame → emergency
    CLOSE_AREA       = 0.18   # object covers >18% of frame → obstacle ahead
    MEDIUM_AREA      = 0.07   # object covers >7%  of frame → caution

    def __init__(self, image_width: int = 640, image_height: int = 480):
        # These are defaults — the real values are passed per-frame via
        # get_navigation_instruction(detections, frame_w, frame_h)
        self._default_w = image_width
        self._default_h = image_height

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_navigation_instruction(
        self,
        detections: List[Dict],
        frame_w: int = 0,
        frame_h: int = 0,
    ) -> Tuple[str, str]:
        """
        Analyse detections and return (instruction, alert).

        Args:
            detections: List of dicts from ObjectDetector.detect()
            frame_w:    Actual camera frame width  (0 → use default)
            frame_h:    Actual camera frame height (0 → use default)

        Returns:
            instruction : Natural-language guidance shown on UI + spoken
            alert       : Emergency string (non-empty only when danger is immediate)
        """
        w = frame_w if frame_w > 0 else self._default_w
        h = frame_h if frame_h > 0 else self._default_h
        frame_area = w * h

        if not detections:
            return "Path is clear", ""

        # --- Score every detection ----------------------------------------
        scored = []
        for det in detections:
            class_name = det["class_name"]
            x1, y1, x2, y2 = det["bbox"]
            conf = det.get("confidence", 1.0)

            # Effective priority (allow indoor-obstacle overrides)
            base_cfg = COCO_OBJECTS_PRIORITY.get(class_name, DEFAULT_OBJECT_CONFIG)
            priority = _PRIORITY_OVERRIDES.get(class_name, base_cfg["priority"])

            obj_area = max((x2 - x1) * (y2 - y1), 1)
            area_ratio = obj_area / frame_area

            # Priority multiplier: 1=danger×3, 2=warning×2, 3=info×1
            p_mult = {1: 3.0, 2: 2.0, 3: 1.0}.get(priority, 1.0)
            score = area_ratio * p_mult * conf

            scored.append({
                "det":        det,
                "class_name": class_name,
                "priority":   priority,
                "area_ratio": area_ratio,
                "center_x":   (x1 + x2) / 2,
                "center_y":   (y1 + y2) / 2,
                "score":      score,
            })

        # Pick the most critical object
        scored.sort(key=lambda x: x["score"], reverse=True)
        top = scored[0]

        name        = _SPEECH_NAMES.get(top["class_name"], top["class_name"].replace("_", " "))
        area_ratio  = top["area_ratio"]
        cx          = top["center_x"]
        priority    = top["priority"]

        # --- Determine horizontal zone ------------------------------------
        zone = self._zone(cx, w)

        # --- Build instruction and alert ----------------------------------
        alert = ""
        instruction = ""

        # EMERGENCY: Very close AND in center lane
        if area_ratio >= self.VERY_CLOSE_AREA and zone == "center":
            alert       = f"Warning! {name.capitalize()} very close. Stop immediately."
            instruction = f"Stop — {name} blocking your path"
            return instruction, alert

        # DANGER: High priority object (person/car/etc.) anywhere close
        if priority == 1 and area_ratio >= self.MEDIUM_AREA:
            if zone == "center":
                if area_ratio >= self.CLOSE_AREA:
                    instruction = f"{name.capitalize()} directly ahead — stop"
                else:
                    instruction = f"{name.capitalize()} ahead — slow down"
            elif zone == "left":
                instruction = f"{name.capitalize()} on your left — move right"
            else:
                instruction = f"{name.capitalize()} on your right — move left"
            return instruction, alert

        # OBSTACLE: Medium priority or sizeable object
        if area_ratio >= self.CLOSE_AREA:
            if zone == "center":
                instruction = f"Obstacle ahead — {name}. Stop or move aside."
            elif zone == "left":
                instruction = f"{name.capitalize()} on your left — move right"
            else:
                instruction = f"{name.capitalize()} on your right — move left"
            return instruction, alert

        if area_ratio >= self.MEDIUM_AREA:
            if zone == "center":
                instruction = f"{name.capitalize()} ahead — proceed with caution"
            elif zone == "left":
                instruction = f"{name.capitalize()} detected on your left"
            else:
                instruction = f"{name.capitalize()} detected on your right"
            return instruction, alert

        # Low-scoring detections (small, far, low-priority) → path clear
        instruction = "Path is clear"
        return instruction, alert

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _zone(self, center_x: float, frame_w: int) -> str:
        """Return 'left', 'center', or 'right' based on object's horizontal position."""
        ratio = center_x / frame_w
        if ratio < self.LEFT_ZONE_END:
            return "left"
        if ratio > self.RIGHT_ZONE_START:
            return "right"
        return "center"
