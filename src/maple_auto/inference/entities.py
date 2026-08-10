"""Normalize YOLO26 results and measure current monsters from the own player."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from maple_auto.runtime_environment import configure_vision_runtime_directories
from maple_auto.tracking import BoundingBox, OwnPlayerObservation


@dataclass(frozen=True, slots=True)
class EntityDetection:
    """Represent one normalized entity prediction in gameplay image coordinates."""

    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox
    mask: np.ndarray | None = None

    @property
    def feet(self) -> tuple[float, float]:
        """Return the object's bottom-center point for platform-relative distance."""

        return self.bounding_box.feet


@dataclass(frozen=True, slots=True)
class TargetDistance:
    """Pair one current-frame monster with component and weighted distances."""

    detection: EntityDetection
    horizontal_distance_pixels: float
    vertical_distance_pixels: float
    weighted_distance_pixels: float


class Yolo26EntityDetector:
    """Run an Ultralytics YOLO26 model and normalize detect/segment outputs."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        confidence_threshold: float = 0.35,
        image_size: int = 640,
        device: str | None = None,
    ) -> None:
        """Load one local YOLO26 model for bounded single-frame inference."""

        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0, 1]")
        if image_size < 128 or image_size > 2048:
            raise ValueError("image_size must be between 128 and 2048")
        configure_vision_runtime_directories()
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.device = device or ("0" if torch.cuda.is_available() else "cpu")

    def detect(self, frame_bgr: np.ndarray) -> list[EntityDetection]:
        """Return normalized detections for one BGR frame without persisting output."""

        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape HxWx3")
        predictions = self.model.predict(
            source=frame_bgr,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        if not predictions:
            return []
        return normalize_ultralytics_result(predictions[0], frame_bgr.shape[:2])


def normalize_ultralytics_result(
    ultralytics_result: object,
    frame_shape: tuple[int, int],
) -> list[EntityDetection]:
    """Convert one Ultralytics Results object into stable project dataclasses."""

    boxes = getattr(ultralytics_result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = _to_numpy(boxes.xyxy)
    confidences = _to_numpy(boxes.conf).reshape(-1)
    class_ids = _to_numpy(boxes.cls).astype(np.int64).reshape(-1)
    names = getattr(ultralytics_result, "names", {})
    masks_object = getattr(ultralytics_result, "masks", None)
    mask_data = None
    if masks_object is not None and getattr(masks_object, "data", None) is not None:
        mask_data = _to_numpy(masks_object.data)

    frame_height, frame_width = frame_shape
    detections: list[EntityDetection] = []
    for index, (coordinates, confidence, class_id) in enumerate(
        zip(xyxy, confidences, class_ids, strict=True)
    ):
        left, top, right, bottom = (int(round(float(value))) for value in coordinates)
        bounding_box = BoundingBox(left, top, right, bottom).clamped(
            frame_width,
            frame_height,
        )
        if bounding_box.width == 0 or bounding_box.height == 0:
            continue
        visible_mask = None
        if mask_data is not None and index < len(mask_data):
            visible_mask = cv2.resize(
                mask_data[index].astype(np.float32),
                (frame_width, frame_height),
                interpolation=cv2.INTER_LINEAR,
            )
            visible_mask = (visible_mask >= 0.5).astype(np.uint8) * 255
        detections.append(
            EntityDetection(
                class_id=int(class_id),
                class_name=_class_name(names, int(class_id)),
                confidence=float(confidence),
                bounding_box=bounding_box,
                mask=visible_mask,
            )
        )
    return detections


def find_nearest_monster(
    detections: Sequence[EntityDetection],
    own_player: OwnPlayerObservation,
    *,
    excluded_class_names: frozenset[str] = frozenset({"player", "player_character"}),
    vertical_distance_weight: float = 1.5,
) -> TargetDistance | None:
    """Select the closest non-player entity using weighted feet-point distance.

    Vertical distance is weighted more heavily by default because a visually near
    monster on another platform is usually not immediately reachable. Callers can
    later replace this heuristic with minimap/platform graph distance without
    changing the normalized detection format.
    """

    distances = calculate_monster_detection_distances(
        detections,
        own_player,
        excluded_class_names=excluded_class_names,
        vertical_distance_weight=vertical_distance_weight,
    )
    return distances[0] if distances else None


def calculate_monster_detection_distances(
    detections: Sequence[EntityDetection],
    own_player: OwnPlayerObservation,
    *,
    excluded_class_names: frozenset[str] = frozenset({"player", "player_character"}),
    vertical_distance_weight: float = 1.5,
) -> list[TargetDistance]:
    """Return sorted distances for current-frame monsters without trajectory state.

    Generic player detections are excluded by default. If the own-player
    identity is unavailable, the function returns no distances rather than
    using a stale position. The result contains no predicted or persisted
    monster state and is therefore safe to discard when detection is skipped.
    """

    if vertical_distance_weight <= 0:
        raise ValueError("vertical_distance_weight must be positive")
    if own_player.feet is None:
        return []
    player_x, player_y = own_player.feet
    distances: list[TargetDistance] = []
    for detection in detections:
        if detection.class_name in excluded_class_names:
            continue
        entity_x, entity_y = detection.feet
        horizontal_distance = abs(entity_x - player_x)
        vertical_distance = abs(entity_y - player_y)
        weighted_distance = float(
            np.hypot(
                horizontal_distance,
                vertical_distance * vertical_distance_weight,
            )
        )
        distances.append(
            TargetDistance(
                detection=detection,
                horizontal_distance_pixels=float(horizontal_distance),
                vertical_distance_pixels=float(vertical_distance),
                weighted_distance_pixels=weighted_distance,
            )
        )
    return sorted(distances, key=lambda item: item.weighted_distance_pixels)


def suppress_duplicate_entity_detections(
    detections: Sequence[EntityDetection],
    *,
    iou_threshold: float = 0.7,
) -> list[EntityDetection]:
    """Suppress highly overlapping same-class boxes using confidence order.

    The operation is class-aware so an overlapping player and monster are both
    retained. A high default intersection-over-union threshold removes near
    duplicate predictions while preserving tightly packed adjacent monsters.
    """

    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    kept: list[EntityDetection] = []
    for detection in sorted(
        detections,
        key=lambda item: item.confidence,
        reverse=True,
    ):
        is_duplicate = any(
            detection.class_name == existing.class_name
            and _bounding_box_iou(detection.bounding_box, existing.bounding_box)
            >= iou_threshold
            for existing in kept
        )
        if not is_duplicate:
            kept.append(detection)
    return kept


def _bounding_box_iou(left_box: BoundingBox, right_box: BoundingBox) -> float:
    """Calculate intersection over union for two integer bounding boxes."""

    intersection_left = max(left_box.left, right_box.left)
    intersection_top = max(left_box.top, right_box.top)
    intersection_right = min(left_box.right, right_box.right)
    intersection_bottom = min(left_box.bottom, right_box.bottom)
    intersection_width = max(0, intersection_right - intersection_left)
    intersection_height = max(0, intersection_bottom - intersection_top)
    intersection_area = intersection_width * intersection_height
    if intersection_area == 0:
        return 0.0
    left_area = left_box.width * left_box.height
    right_area = right_box.width * right_box.height
    union_area = left_area + right_area - intersection_area
    return intersection_area / union_area if union_area > 0 else 0.0


def _to_numpy(tensor_like: object) -> np.ndarray:
    """Move a Torch-like value to CPU when necessary and return a NumPy array."""

    detached = tensor_like.detach() if hasattr(tensor_like, "detach") else tensor_like
    cpu_value = detached.cpu() if hasattr(detached, "cpu") else detached
    numpy_value = cpu_value.numpy() if hasattr(cpu_value, "numpy") else cpu_value
    return np.asarray(numpy_value)


def _class_name(names: Mapping[int, str] | Sequence[str], class_id: int) -> str:
    """Resolve class names from either Ultralytics mapping or sequence metadata."""

    if isinstance(names, Mapping):
        return str(names.get(class_id, f"class_{class_id}"))
    if 0 <= class_id < len(names):
        return str(names[class_id])
    return f"class_{class_id}"
