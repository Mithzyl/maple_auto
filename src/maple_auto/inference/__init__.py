"""YOLO26 entity inference and target-selection helpers."""

from .entities import (
    EntityDetection,
    TargetDistance,
    Yolo26EntityDetector,
    calculate_monster_detection_distances,
    find_nearest_monster,
    suppress_duplicate_entity_detections,
)

__all__ = [
    "EntityDetection",
    "TargetDistance",
    "Yolo26EntityDetector",
    "calculate_monster_detection_distances",
    "find_nearest_monster",
    "suppress_duplicate_entity_detections",
]
