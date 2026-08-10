"""Tests for preparing mixed Roboflow labels as pure YOLO detection data."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from maple_auto.dataset.prepare_yolo_detection import prepare_yolo_detection_dataset
from maple_auto.dataset.yolo_detection_audit import audit_yolo_detection_dataset


def _write_fixture_image(path: Path, value: int) -> None:
    """Write a deterministic image used by the prepared-dataset fixture."""

    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((24, 32, 3), value, dtype=np.uint8))


def _make_mixed_dataset(root: Path) -> Path:
    """Create train/validation data containing boxes, polygons, and a duplicate."""

    for split_name, value in (("train", 60), ("valid", 120)):
        _write_fixture_image(root / split_name / "images" / "sample.jpg", value)
        label_path = root / split_name / "labels" / "sample.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    polygon = "1 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n"
    (root / "train" / "labels" / "sample.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n" + polygon + polygon,
        encoding="utf-8",
    )
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "train": "train/images",
                "val": "valid/images",
                "names": ["monster", "player"],
                "nc": 2,
                "roboflow": {"license": "CC BY 4.0"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return yaml_path


def test_prepare_converts_polygons_deduplicates_and_preserves_source(tmp_path: Path) -> None:
    """Prepared labels must be pure boxes without changing downloaded labels."""

    source_yaml = _make_mixed_dataset(tmp_path / "source")
    source_label = tmp_path / "source" / "train" / "labels" / "sample.txt"
    source_content = source_label.read_text(encoding="utf-8")

    report = prepare_yolo_detection_dataset(source_yaml, tmp_path / "prepared")

    prepared_rows = (
        tmp_path / "prepared" / "train" / "labels" / "sample.txt"
    ).read_text(encoding="utf-8").splitlines()
    assert all(len(row.split()) == 5 for row in prepared_rows)
    assert len(prepared_rows) == 2
    assert source_label.read_text(encoding="utf-8") == source_content
    assert report.image_count == 2
    assert report.box_instance_count == 2
    assert report.converted_polygon_instance_count == 1
    assert report.removed_duplicate_instance_count == 1

    audit = audit_yolo_detection_dataset(tmp_path / "prepared" / "data.yaml")
    assert audit.box_instance_count == 3
    assert audit.polygon_instance_count == 0
    assert (tmp_path / "prepared" / "train" / "images" / "sample.jpg").is_file()


def test_prepare_refuses_to_overwrite_existing_output(tmp_path: Path) -> None:
    """An existing output directory must be preserved instead of overwritten."""

    source_yaml = _make_mixed_dataset(tmp_path / "source")
    output_directory = tmp_path / "prepared"
    output_directory.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        prepare_yolo_detection_dataset(source_yaml, output_directory)


def test_prepare_deduplicates_polygons_with_the_same_detection_box(tmp_path: Path) -> None:
    """Different outlines yielding one class/box must not duplicate detection loss."""

    source_yaml = _make_mixed_dataset(tmp_path / "source")
    train_label = tmp_path / "source" / "train" / "labels" / "sample.txt"
    train_label.write_text(
        "1 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n"
        "1 0.2 0.2 0.4 0.2 0.4 0.4\n",
        encoding="utf-8",
    )

    report = prepare_yolo_detection_dataset(source_yaml, tmp_path / "prepared")

    prepared_rows = (
        tmp_path / "prepared" / "train" / "labels" / "sample.txt"
    ).read_text(encoding="utf-8").splitlines()
    assert len(prepared_rows) == 1
    assert report.converted_polygon_instance_count == 1
    assert report.removed_duplicate_instance_count == 1


def test_prepare_recovers_nested_roboflow_export_paths(tmp_path: Path) -> None:
    """Preparation must use local splits when downloaded YAML points above its export."""

    source_yaml = _make_mixed_dataset(tmp_path / "download" / "dataset.yolo26")
    payload = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    payload.update({"train": "../train/images", "val": "../valid/images"})
    source_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    report = prepare_yolo_detection_dataset(source_yaml, tmp_path / "prepared")

    assert report.image_count == 2
    assert (tmp_path / "prepared" / "train" / "images" / "sample.jpg").is_file()
    assert (tmp_path / "prepared" / "valid" / "images" / "sample.jpg").is_file()


def test_prepare_clips_edge_overflow_and_reports_the_correction(tmp_path: Path) -> None:
    """A normalized source box crossing an edge must be clipped in the copy."""

    source_yaml = _make_mixed_dataset(tmp_path / "source")
    source_label = tmp_path / "source" / "train" / "labels" / "sample.txt"
    source_label.write_text("0 1.01 0.5 0.04 0.5\n", encoding="utf-8")

    report = prepare_yolo_detection_dataset(source_yaml, tmp_path / "prepared")

    prepared_values = tuple(
        map(
            float,
            (tmp_path / "prepared" / "train" / "labels" / "sample.txt")
            .read_text(encoding="utf-8")
            .split(),
        )
    )
    _, center_x, center_y, width, height = prepared_values
    assert center_x + width / 2.0 <= 1.0
    assert center_y + height / 2.0 <= 1.0
    assert report.clipped_box_instance_count == 1


def test_prepare_drops_non_intersecting_box_and_reports_the_removal(tmp_path: Path) -> None:
    """A fully invisible source box must not become a zero-area prepared label."""

    source_yaml = _make_mixed_dataset(tmp_path / "source")
    source_label = tmp_path / "source" / "train" / "labels" / "sample.txt"
    source_label.write_text("0 1.2 0.5 0.1 0.5\n", encoding="utf-8")

    report = prepare_yolo_detection_dataset(source_yaml, tmp_path / "prepared")

    prepared_label = tmp_path / "prepared" / "train" / "labels" / "sample.txt"
    assert prepared_label.read_text(encoding="utf-8") == ""
    assert report.removed_non_intersecting_box_instance_count == 1
