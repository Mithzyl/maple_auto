"""Tests for the Qt-independent offline analysis service used by phase 1 UI."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from maple_auto.inference import EntityDetection
from maple_auto.tracking import BoundingBox
from maple_auto.ui.offline_analysis import (
    EntityModelConfiguration,
    OfflineAnalysisConfiguration,
    OfflineAnalysisRunner,
)
from maple_auto.ui.offline_media import OfflineMediaConfiguration, OfflineMediaKind


class _FixedDetector:
    """Return one deterministic monster without loading an Ultralytics model."""

    def detect(self, frame_bgr: np.ndarray) -> list[EntityDetection]:
        """Return one entity inside every supplied frame."""

        return [
            EntityDetection(
                class_id=0,
                class_name="monster",
                confidence=0.8,
                bounding_box=BoundingBox(8, 6, 24, 22),
            )
        ]


def _write_image(path: Path) -> np.ndarray:
    """Write and return one small image used by the analysis tests."""

    image = np.full((32, 40, 3), (30, 40, 50), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return image


def test_model_configuration_validates_paths_and_numeric_bounds(tmp_path: Path) -> None:
    """Model startup must reject missing weights, templates, and invalid thresholds."""

    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"test model placeholder")
    template_path = tmp_path / "stand.png"
    _write_image(template_path)

    EntityModelConfiguration(
        model_path=model_path,
        template_paths=(template_path,),
        confidence_threshold=0.25,
        image_size=640,
        duplicate_iou_threshold=0.7,
        device="cpu",
    ).validate()

    with pytest.raises(FileNotFoundError, match="Model weights do not exist"):
        EntityModelConfiguration(model_path=tmp_path / "missing.pt").validate()
    with pytest.raises(FileNotFoundError, match="Own-player template does not exist"):
        EntityModelConfiguration(
            model_path=model_path,
            template_paths=(tmp_path / "missing.png",),
        ).validate()
    with pytest.raises(ValueError, match="confidence_threshold"):
        EntityModelConfiguration(
            model_path=model_path,
            confidence_threshold=0.0,
        ).validate()


def test_analysis_runner_emits_rendered_current_entities(tmp_path: Path) -> None:
    """Each offline frame must yield entity metadata and a copied annotated preview."""

    image_path = tmp_path / "scene.png"
    original = _write_image(image_path)
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"test model placeholder")
    configuration = OfflineAnalysisConfiguration(
        media=OfflineMediaConfiguration(
            kind=OfflineMediaKind.IMAGE,
            source_path=image_path,
        ),
        model=EntityModelConfiguration(model_path=model_path),
    )
    results = []
    runner = OfflineAnalysisRunner(detector_factory=lambda _: _FixedDetector())

    summary = runner.run(configuration, on_result=results.append)

    assert summary.processed_frame_count == 1
    assert summary.cancelled is False
    assert len(results) == 1
    assert results[0].source_label == "scene.png"
    assert results[0].detections[0].class_name == "monster"
    assert not np.array_equal(results[0].rendered_frame_bgr, original)
    assert results[0].own_player is None


def test_analysis_runner_returns_cancelled_summary_without_stale_result(
    tmp_path: Path,
) -> None:
    """Cancellation before the first frame must not emit a previous preview result."""

    image_path = tmp_path / "scene.png"
    _write_image(image_path)
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"test model placeholder")
    configuration = OfflineAnalysisConfiguration(
        media=OfflineMediaConfiguration(
            kind=OfflineMediaKind.IMAGE,
            source_path=image_path,
        ),
        model=EntityModelConfiguration(model_path=model_path),
    )
    results = []
    runner = OfflineAnalysisRunner(detector_factory=lambda _: _FixedDetector())

    summary = runner.run(
        configuration,
        on_result=results.append,
        cancel_requested=lambda: True,
    )

    assert summary.processed_frame_count == 0
    assert summary.cancelled is True
    assert results == []
