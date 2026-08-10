"""Tests for defensive validation of downloaded YOLO detection datasets."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from maple_auto.dataset.yolo_detection_audit import (
    YoloDetectionDatasetAuditError,
    audit_yolo_detection_dataset,
)


def _write_image(path: Path, value: int) -> None:
    """Write one small deterministic JPEG fixture for dataset audits."""

    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((32, 48, 3), value, dtype=np.uint8)
    cv2.circle(image, (12 + value % 10, 16), 6, (0, 200, 255), -1)
    assert cv2.imwrite(str(path), image)


def _write_detection(path: Path, class_id: int) -> None:
    """Write one valid normalized YOLO detection label."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{class_id} 0.5 0.5 0.25 0.5\n", encoding="utf-8")


def _make_dataset(root: Path) -> Path:
    """Create a complete two-class train/validation/test fixture."""

    for index, split_name in enumerate(("train", "valid", "test")):
        _write_image(root / split_name / "images" / f"sample_{index}.jpg", 40 + index * 50)
        _write_detection(root / split_name / "labels" / f"sample_{index}.txt", index % 2)
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "names": ["monster", "player"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return yaml_path


def test_audit_accepts_complete_two_class_detection_dataset(tmp_path: Path) -> None:
    """A complete dataset must report split, image, label, and instance counts."""

    report = audit_yolo_detection_dataset(
        _make_dataset(tmp_path),
        expected_class_names=frozenset({"player", "monster"}),
    )

    assert report.class_names == ("monster", "player")
    assert report.image_count_by_split == {"train": 1, "val": 1, "test": 1}
    assert report.label_count_by_split == {"train": 1, "val": 1, "test": 1}
    assert report.instance_count_by_class == {"monster": 2, "player": 1}
    assert report.box_instance_count == 3
    assert report.polygon_instance_count == 0
    assert report.exact_cross_split_duplicate_count == 0


def test_audit_accepts_segmentation_polygon_in_detection_source(tmp_path: Path) -> None:
    """A polygon annotation must remain valid as a more detailed detection source."""

    yaml_path = _make_dataset(tmp_path)
    polygon_label = tmp_path / "train" / "labels" / "sample_0.txt"
    polygon_label.write_text(
        "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n",
        encoding="utf-8",
    )

    report = audit_yolo_detection_dataset(yaml_path)

    assert report.box_instance_count == 2
    assert report.polygon_instance_count == 1


def test_audit_rejects_missing_label_before_training(tmp_path: Path) -> None:
    """An image without its label file must stop the downloaded-data audit."""

    yaml_path = _make_dataset(tmp_path)
    (tmp_path / "valid" / "labels" / "sample_1.txt").unlink()

    with pytest.raises(YoloDetectionDatasetAuditError, match="missing label"):
        audit_yolo_detection_dataset(yaml_path)


def test_audit_rejects_invalid_class_and_coordinates(tmp_path: Path) -> None:
    """Unknown classes and out-of-range normalized boxes must be rejected."""

    yaml_path = _make_dataset(tmp_path)
    invalid_label = tmp_path / "train" / "labels" / "sample_0.txt"
    invalid_label.write_text("2 1.2 0.5 0.25 0.5\n", encoding="utf-8")

    with pytest.raises(YoloDetectionDatasetAuditError, match="class id"):
        audit_yolo_detection_dataset(yaml_path)


def test_audit_allows_subpixel_box_rounding_at_image_edge(tmp_path: Path) -> None:
    """Roboflow subpixel rounding within one normalized pixel must stay valid."""

    yaml_path = _make_dataset(tmp_path)
    edge_label = tmp_path / "train" / "labels" / "sample_0.txt"
    edge_label.write_text(
        "0 0.994140625 0.5 0.01220703125 0.5\n",
        encoding="utf-8",
    )

    report = audit_yolo_detection_dataset(yaml_path)

    assert report.box_instance_count == 3


def test_audit_rejects_box_with_material_edge_overflow(tmp_path: Path) -> None:
    """An edge overflow larger than export rounding must still stop the audit."""

    yaml_path = _make_dataset(tmp_path)
    overflow_label = tmp_path / "train" / "labels" / "sample_0.txt"
    overflow_label.write_text("0 0.99 0.5 0.08 0.5\n", encoding="utf-8")

    with pytest.raises(YoloDetectionDatasetAuditError, match="box edges"):
        audit_yolo_detection_dataset(yaml_path)


def test_audit_reports_explicitly_allowed_box_edge_clipping(tmp_path: Path) -> None:
    """Preparation audits may count clippable edge overflow without hiding it."""

    yaml_path = _make_dataset(tmp_path)
    overflow_label = tmp_path / "train" / "labels" / "sample_0.txt"
    overflow_label.write_text("0 0.99 0.5 0.08 0.5\n", encoding="utf-8")

    report = audit_yolo_detection_dataset(yaml_path, allow_box_edge_clipping=True)

    assert report.box_edge_overflow_count == 1


def test_audit_allows_clipping_when_box_center_is_outside_but_box_intersects(
    tmp_path: Path,
) -> None:
    """An edge-truncated box may have an external center if some area is visible."""

    yaml_path = _make_dataset(tmp_path)
    overflow_label = tmp_path / "train" / "labels" / "sample_0.txt"
    overflow_label.write_text("0 1.01 0.5 0.04 0.5\n", encoding="utf-8")

    report = audit_yolo_detection_dataset(yaml_path, allow_box_edge_clipping=True)

    assert report.box_edge_overflow_count == 1


def test_audit_rejects_non_intersecting_box_even_when_clipping_is_allowed(
    tmp_path: Path,
) -> None:
    """Clipping mode must not preserve an annotation fully outside the image."""

    yaml_path = _make_dataset(tmp_path)
    outside_label = tmp_path / "train" / "labels" / "sample_0.txt"
    outside_label.write_text("0 1.2 0.5 0.1 0.5\n", encoding="utf-8")

    with pytest.raises(YoloDetectionDatasetAuditError, match="does not intersect"):
        audit_yolo_detection_dataset(yaml_path, allow_box_edge_clipping=True)


def test_audit_reports_explicitly_allowed_non_intersecting_box_removal(
    tmp_path: Path,
) -> None:
    """Preparation audits may count fully invisible boxes that will be removed."""

    yaml_path = _make_dataset(tmp_path)
    outside_label = tmp_path / "train" / "labels" / "sample_0.txt"
    outside_label.write_text("0 1.2 0.5 0.1 0.5\n", encoding="utf-8")

    report = audit_yolo_detection_dataset(
        yaml_path,
        allow_box_edge_clipping=True,
        allow_non_intersecting_box_removal=True,
    )

    assert report.non_intersecting_box_count == 1


def test_audit_rejects_exact_duplicate_across_splits(tmp_path: Path) -> None:
    """The same encoded image in train and validation must stop the audit."""

    yaml_path = _make_dataset(tmp_path)
    train_bytes = (tmp_path / "train" / "images" / "sample_0.jpg").read_bytes()
    (tmp_path / "valid" / "images" / "sample_1.jpg").write_bytes(train_bytes)

    with pytest.raises(YoloDetectionDatasetAuditError, match="cross-split duplicate"):
        audit_yolo_detection_dataset(yaml_path)


def test_audit_recovers_nested_roboflow_export_paths(tmp_path: Path) -> None:
    """A nested export must recover when Roboflow paths point one level too high."""

    export_root = tmp_path / "download" / "dataset.yolo26"
    yaml_path = _make_dataset(export_root)
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    payload.update(
        {
            "train": "../train/images",
            "val": "../valid/images",
            "test": "../test/images",
        }
    )
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    report = audit_yolo_detection_dataset(yaml_path)

    assert report.image_count_by_split == {"train": 1, "val": 1, "test": 1}


def test_audit_accepts_images_first_split_layout(tmp_path: Path) -> None:
    """Generated datasets using images/train and labels/train must be auditable."""

    for index, split_name in enumerate(("train", "val")):
        _write_image(tmp_path / "images" / split_name / f"sample_{index}.jpg", 70 + index)
        _write_detection(tmp_path / "labels" / split_name / f"sample_{index}.txt", 0)
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "names": ["monster"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    report = audit_yolo_detection_dataset(yaml_path)

    assert report.image_count_by_split == {"train": 1, "val": 1}
    assert report.label_count_by_split == {"train": 1, "val": 1}
