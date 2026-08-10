"""Run entity detection on saved screenshots without screen capture or game input.

This module keeps offline evaluation separate from the real-time monitor. It
accepts a detector through a small protocol so JSON and visualization behavior
can be tested without loading model weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np

from maple_auto.inference import EntityDetection


class EntityDetector(Protocol):
    """Describe the detector operation required by saved-image inference."""

    def detect(self, frame_bgr: np.ndarray) -> list[EntityDetection]:
        """Return normalized entity detections for one BGR image."""


def serialize_entity_detection(detection: EntityDetection) -> dict[str, object]:
    """Convert one normalized detection into a stable JSON-compatible object."""

    box = detection.bounding_box
    feet_x, feet_y = detection.feet
    return {
        "class_id": detection.class_id,
        "class_name": detection.class_name,
        "confidence": round(detection.confidence, 6),
        "bounding_box": {
            "left": box.left,
            "top": box.top,
            "right": box.right,
            "bottom": box.bottom,
        },
        "feet": [feet_x, feet_y],
        "mask_pixel_count": (
            int(np.count_nonzero(detection.mask)) if detection.mask is not None else 0
        ),
    }


def render_entity_detections(
    frame_bgr: np.ndarray,
    detections: Sequence[EntityDetection],
) -> np.ndarray:
    """Draw masks, boxes, labels, and feet points on a copied screenshot."""

    rendered = frame_bgr.copy()
    mask_overlay = np.zeros_like(rendered)
    combined_mask = np.zeros(rendered.shape[:2], dtype=bool)
    for detection in detections:
        if detection.mask is None or detection.mask.shape != rendered.shape[:2]:
            continue
        visible_pixels = detection.mask > 0
        mask_overlay[visible_pixels] = (40, 190, 255)
        combined_mask |= visible_pixels
    rendered[combined_mask] = cv2.addWeighted(
        rendered,
        0.55,
        mask_overlay,
        0.45,
        0,
    )[combined_mask]

    for detection in detections:
        box = detection.bounding_box
        cv2.rectangle(
            rendered,
            (box.left, box.top),
            (box.right, box.bottom),
            (0, 40, 255),
            2,
        )
        feet_x, feet_y = detection.feet
        cv2.circle(rendered, (round(feet_x), round(feet_y)), 4, (255, 255, 0), -1)
        cv2.putText(
            rendered,
            f"{detection.class_name} {detection.confidence:.3f}",
            (box.left, max(16, box.top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 40, 255),
            1,
            cv2.LINE_AA,
        )
    return rendered


def run_offline_image_inference(
    detector: EntityDetector,
    image_paths: Sequence[Path],
    output_root: Path,
) -> Path:
    """Infer saved screenshots and write one JSON report plus annotated PNGs.

    The output directory must be empty or absent so reports from different
    weights or confidence thresholds cannot be mixed silently. Missing or
    undecodable input images fail the complete run instead of producing a
    misleading partial report.
    """

    if not image_paths:
        raise ValueError("At least one input image is required")
    if len(image_paths) > 10_000:
        raise ValueError("Offline inference is limited to 10000 images per run")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Offline inference output is not empty: {output_root}")
    # Validate the complete batch before creating output so bad later inputs do
    # not leave an incomplete directory that resembles a successful report.
    for image_path in image_paths:
        if not image_path.is_file():
            raise FileNotFoundError(f"Input screenshot does not exist: {image_path}")
        if cv2.imread(str(image_path), cv2.IMREAD_COLOR) is None:
            raise ValueError(f"Could not decode input screenshot: {image_path}")
    output_root.mkdir(parents=True, exist_ok=True)

    image_reports: list[dict[str, object]] = []
    for image_index, image_path in enumerate(image_paths):
        frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError(f"Could not decode input screenshot: {image_path}")
        detections = detector.detect(frame_bgr)
        annotated_filename = f"{image_index:04d}_{image_path.stem}_detections.png"
        annotated_path = output_root / annotated_filename
        rendered = render_entity_detections(frame_bgr, detections)
        if not cv2.imwrite(str(annotated_path), rendered):
            raise OSError(f"Could not write annotated screenshot: {annotated_path}")
        image_reports.append(
            {
                "source_image": str(image_path.resolve()),
                "width": frame_bgr.shape[1],
                "height": frame_bgr.shape[0],
                "annotated_image": annotated_filename,
                "detection_count": len(detections),
                "detections": [
                    serialize_entity_detection(detection) for detection in detections
                ],
            }
        )

    report_path = output_root / "detections.json"
    report_path.write_text(
        json.dumps(
            {
                "image_count": len(image_reports),
                "images": image_reports,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return report_path
