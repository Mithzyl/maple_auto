"""Tests for deterministic synthetic YOLO dataset creation."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from maple_auto.dataset import DatasetBuildConfig, SyntheticEntityDatasetBuilder


def _write_rgba_sprite(path: Path, color: tuple[int, int, int]) -> None:
    """Write a small connected alpha sprite for dataset construction tests."""

    image = np.zeros((18, 20, 4), dtype=np.uint8)
    cv2.ellipse(image, (10, 9), (8, 7), 0, 0, 360, (*color, 255), -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)


def test_detection_dataset_writes_normalized_labels_and_yaml(tmp_path: Path) -> None:
    """A minimal detection build should contain bounded boxes and stable classes."""

    asset_root = tmp_path / "assets"
    _write_rgba_sprite(asset_root / "mobs" / "1110100_green_mushroom" / "stand.png", (0, 200, 0))
    _write_rgba_sprite(
        asset_root / "characters" / "player_character" / "stand.png",
        (200, 100, 50),
    )
    output_root = tmp_path / "detect_dataset"
    builder = SyntheticEntityDatasetBuilder(
        asset_root,
        output_root,
        DatasetBuildConfig(
            image_size=128,
            train_image_count=2,
            validation_image_count=1,
            maximum_instances_per_image=3,
            task="detect",
            random_seed=7,
        ),
    )

    yaml_path = builder.build()

    dataset_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert dataset_yaml["names"] == {0: "green_mushroom", 1: "player_character"}
    label_paths = sorted((output_root / "labels").rglob("*.txt"))
    assert len(label_paths) == 3
    for label_path in label_paths:
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            assert len(values) == 5
            assert 0 <= int(values[0]) <= 1
            assert all(0.0 <= float(value) <= 1.0 for value in values[1:])


def test_segmentation_dataset_writes_polygon_coordinates(tmp_path: Path) -> None:
    """Alpha silhouettes should become valid normalized segmentation polygons."""

    asset_root = tmp_path / "assets"
    _write_rgba_sprite(asset_root / "mobs" / "2110200_horny_mushroom" / "move.png", (200, 0, 0))
    output_root = tmp_path / "segment_dataset"
    builder = SyntheticEntityDatasetBuilder(
        asset_root,
        output_root,
        DatasetBuildConfig(
            image_size=128,
            train_image_count=1,
            validation_image_count=1,
            task="segment",
            random_seed=9,
        ),
    )

    builder.build()

    first_label = next((output_root / "labels" / "train").glob("*.txt"))
    label_lines = first_label.read_text(encoding="utf-8").splitlines()
    assert label_lines
    for label_line in label_lines:
        values = label_line.split()
        assert len(values) >= 7
        assert len(values[1:]) % 2 == 0
        assert all(0.0 <= float(value) <= 1.0 for value in values[1:])


def test_dataset_builder_refuses_to_mix_with_existing_output(tmp_path: Path) -> None:
    """A non-empty target must fail instead of mixing incompatible class orders."""

    asset_root = tmp_path / "assets"
    _write_rgba_sprite(asset_root / "mobs" / "1_test_mob" / "stand.png", (1, 2, 3))
    output_root = tmp_path / "existing"
    output_root.mkdir()
    (output_root / "old.txt").write_text("old", encoding="utf-8")
    builder = SyntheticEntityDatasetBuilder(
        asset_root,
        output_root,
        DatasetBuildConfig(image_size=128, train_image_count=1, validation_image_count=1),
    )

    with pytest.raises(FileExistsError):
        builder.build()
