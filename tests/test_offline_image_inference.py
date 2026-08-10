"""Tests for repeatable entity inference on saved screenshots."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from maple_auto.inference import EntityDetection
from maple_auto.offline_image_inference import run_offline_image_inference
from maple_auto.tracking import BoundingBox


class _FixedEntityDetector:
    """Return a fixed detection so file output can be tested without model weights."""

    def detect(self, frame_bgr: np.ndarray) -> list[EntityDetection]:
        """Return one masked player detection inside the supplied frame."""

        mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        mask[12:32, 18:38] = 255
        return [
            EntityDetection(
                class_id=18,
                class_name="player_character",
                confidence=0.875,
                bounding_box=BoundingBox(18, 12, 38, 32),
                mask=mask,
            )
        ]


def _write_test_screenshot(path: Path) -> None:
    """Write a small decodable screenshot fixture for offline inference."""

    screenshot = np.full((48, 64, 3), (35, 45, 55), dtype=np.uint8)
    assert cv2.imwrite(str(path), screenshot)


def test_offline_inference_writes_json_and_annotated_images(tmp_path: Path) -> None:
    """Saved screenshots should produce stable coordinates and visible overlays."""

    screenshot_path = tmp_path / "scene.png"
    _write_test_screenshot(screenshot_path)
    output_root = tmp_path / "inference"

    report_path = run_offline_image_inference(
        _FixedEntityDetector(),
        [screenshot_path],
        output_root,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["image_count"] == 1
    assert report["images"][0]["detections"] == [
        {
            "class_id": 18,
            "class_name": "player_character",
            "confidence": 0.875,
            "bounding_box": {"left": 18, "top": 12, "right": 38, "bottom": 32},
            "feet": [28.0, 32.0],
            "mask_pixel_count": 400,
        }
    ]
    annotated_path = output_root / report["images"][0]["annotated_image"]
    annotated = cv2.imread(str(annotated_path), cv2.IMREAD_COLOR)
    original = cv2.imread(str(screenshot_path), cv2.IMREAD_COLOR)
    assert annotated is not None
    assert not np.array_equal(annotated, original)


def test_offline_inference_refuses_nonempty_output_directory(tmp_path: Path) -> None:
    """A previous report must not be silently mixed with a new screenshot run."""

    screenshot_path = tmp_path / "scene.png"
    _write_test_screenshot(screenshot_path)
    output_root = tmp_path / "inference"
    output_root.mkdir()
    (output_root / "old.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not empty"):
        run_offline_image_inference(
            _FixedEntityDetector(),
            [screenshot_path],
            output_root,
        )


def test_offline_inference_validates_all_inputs_before_writing(tmp_path: Path) -> None:
    """A missing later image must not leave a partial report or annotated output."""

    screenshot_path = tmp_path / "scene.png"
    _write_test_screenshot(screenshot_path)
    output_root = tmp_path / "inference"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        run_offline_image_inference(
            _FixedEntityDetector(),
            [screenshot_path, tmp_path / "missing.png"],
            output_root,
        )

    assert not output_root.exists()
