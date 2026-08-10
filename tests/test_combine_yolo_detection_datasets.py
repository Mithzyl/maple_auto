"""Tests for combining compatible prepared detection datasets by manifest."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from maple_auto.dataset.combine_yolo_detection import (
    combine_yolo_detection_datasets,
)


def _make_detection_dataset(
    root: Path,
    *,
    class_names: tuple[str, ...] = ("monster", "player"),
    pixel_offset: int,
) -> Path:
    """Create a small unique pure-box dataset for manifest combination tests."""

    for split_index, split_name in enumerate(("train", "valid", "test")):
        image_path = root / split_name / "images" / f"sample_{split_index}.jpg"
        label_path = root / split_name / "labels" / f"sample_{split_index}.txt"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((32, 48, 3), pixel_offset + split_index * 20, dtype=np.uint8)
        cv2.circle(image, (10 + split_index * 5, 16), 5, (0, 200, 255), -1)
        assert cv2.imwrite(str(image_path), image)
        label_path.write_text("0 0.5 0.5 0.25 0.5\n", encoding="utf-8")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "names": list(class_names),
                "nc": len(class_names),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return yaml_path


def test_combine_writes_multi_source_manifest_without_copying_images(
    tmp_path: Path,
) -> None:
    """Compatible sources must become path lists with aggregate split counts."""

    first_yaml = _make_detection_dataset(tmp_path / "first", pixel_offset=20)
    second_yaml = _make_detection_dataset(tmp_path / "second", pixel_offset=120)
    output_yaml = tmp_path / "combined" / "data.yaml"

    report = combine_yolo_detection_datasets(
        (first_yaml, second_yaml),
        output_yaml,
    )

    payload = yaml.safe_load(output_yaml.read_text(encoding="utf-8"))
    assert payload["names"] == ["monster", "player"]
    assert len(payload["train"]) == 2
    assert len(payload["val"]) == 2
    assert len(payload["test"]) == 2
    assert report.image_count_by_split == {"train": 2, "val": 2, "test": 2}
    assert not (output_yaml.parent / "train").exists()


def test_combine_rejects_incompatible_classes_without_writing_output(
    tmp_path: Path,
) -> None:
    """Different class semantics must stop before a combined manifest is written."""

    first_yaml = _make_detection_dataset(tmp_path / "first", pixel_offset=20)
    incompatible_yaml = _make_detection_dataset(
        tmp_path / "incompatible",
        class_names=("mob", "player"),
        pixel_offset=120,
    )
    output_yaml = tmp_path / "combined" / "data.yaml"

    with pytest.raises(ValueError, match="class names"):
        combine_yolo_detection_datasets(
            (first_yaml, incompatible_yaml),
            output_yaml,
        )

    assert not output_yaml.exists()


def test_combine_refuses_to_overwrite_existing_manifest(tmp_path: Path) -> None:
    """An existing manifest must be preserved instead of silently replaced."""

    first_yaml = _make_detection_dataset(tmp_path / "first", pixel_offset=20)
    second_yaml = _make_detection_dataset(tmp_path / "second", pixel_offset=120)
    output_yaml = tmp_path / "combined" / "data.yaml"
    output_yaml.parent.mkdir(parents=True)
    output_yaml.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        combine_yolo_detection_datasets(
            (first_yaml, second_yaml),
            output_yaml,
        )

    assert output_yaml.read_text(encoding="utf-8") == "existing"
