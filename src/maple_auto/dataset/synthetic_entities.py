"""Build detection or segmentation datasets from transparent 2D sprites.

Map backgrounds are intentionally out of scope for this first research stage.
When no screenshot background directory is supplied, the builder uses varied
procedural pixel textures so models do not learn a single solid background.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Literal

import cv2
import numpy as np
import yaml


DatasetTask = Literal["detect", "segment"]


@dataclass(frozen=True, slots=True)
class DatasetBuildConfig:
    """Configure deterministic synthetic dataset construction."""

    image_size: int = 640
    train_image_count: int = 400
    validation_image_count: int = 100
    minimum_instances_per_image: int = 1
    maximum_instances_per_image: int = 7
    task: DatasetTask = "segment"
    random_seed: int = 20260809
    minimum_visible_fraction: float = 0.25

    def validate(self) -> None:
        """Reject values that would create invalid or unexpectedly large datasets."""

        if self.image_size < 128 or self.image_size > 2048:
            raise ValueError("image_size must be between 128 and 2048")
        if self.train_image_count < 1 or self.validation_image_count < 1:
            raise ValueError("train and validation image counts must be positive")
        if self.train_image_count + self.validation_image_count > 100_000:
            raise ValueError("total image count must not exceed 100000")
        if not 1 <= self.minimum_instances_per_image <= self.maximum_instances_per_image:
            raise ValueError("instance count range is invalid")
        if self.maximum_instances_per_image > 100:
            raise ValueError("maximum_instances_per_image must not exceed 100")
        if self.task not in ("detect", "segment"):
            raise ValueError("task must be 'detect' or 'segment'")
        if not 0.0 < self.minimum_visible_fraction <= 1.0:
            raise ValueError("minimum_visible_fraction must be in (0, 1]")


@dataclass(slots=True)
class _PlacedInstance:
    """Retain a class and mask until later sprites have applied occlusion."""

    class_id: int
    full_mask: np.ndarray
    visible_mask: np.ndarray


class SyntheticEntityDatasetBuilder:
    """Compose sprite cutouts into reproducible YOLO images and labels."""

    def __init__(
        self,
        asset_root: Path,
        output_root: Path,
        config: DatasetBuildConfig,
        *,
        background_directory: Path | None = None,
    ) -> None:
        """Prepare deterministic build state without writing dataset files yet."""

        config.validate()
        self.asset_root = asset_root
        self.output_root = output_root
        self.config = config
        self.background_directory = background_directory
        self.random = random.Random(config.random_seed)
        self.numpy_random = np.random.default_rng(config.random_seed)

    def build(self) -> Path:
        """Create train/validation images, labels, manifest, and YOLO data YAML.

        The output directory must be empty or absent. This prevents a changed
        class order from silently mixing labels produced by different builds.
        """

        if self.output_root.exists() and any(self.output_root.iterdir()):
            raise FileExistsError(
                f"Dataset output is not empty; choose a new directory: {self.output_root}"
            )
        sprites_by_class = self._discover_sprites()
        class_names = sorted(sprites_by_class)
        class_id_by_name = {class_name: index for index, class_name in enumerate(class_names)}
        backgrounds = self._discover_backgrounds()

        self.output_root.mkdir(parents=True, exist_ok=True)
        split_counts = {
            "train": self.config.train_image_count,
            "val": self.config.validation_image_count,
        }
        generated_annotations = 0
        for split_name, image_count in split_counts.items():
            image_directory = self.output_root / "images" / split_name
            label_directory = self.output_root / "labels" / split_name
            image_directory.mkdir(parents=True, exist_ok=True)
            label_directory.mkdir(parents=True, exist_ok=True)
            for image_index in range(image_count):
                image, annotations = self._compose_image(
                    sprites_by_class,
                    class_id_by_name,
                    backgrounds,
                )
                stem = f"{split_name}_{image_index:06d}"
                image_path = image_directory / f"{stem}.jpg"
                label_path = label_directory / f"{stem}.txt"
                if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise OSError(f"Could not write generated image: {image_path}")
                label_path.write_text("\n".join(annotations) + "\n", encoding="utf-8")
                generated_annotations += len(annotations)

        yaml_path = self._write_dataset_yaml(class_names)
        manifest = {
            "config": asdict(self.config),
            "class_names": class_names,
            "source_sprite_counts": {
                class_name: len(paths) for class_name, paths in sprites_by_class.items()
            },
            "background_mode": "screenshots" if backgrounds else "procedural",
            "background_count": len(backgrounds),
            "generated_annotation_count": generated_annotations,
        }
        (self.output_root / "build_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return yaml_path

    def _discover_sprites(self) -> dict[str, list[Path]]:
        """Find RGBA mob and generic-character sprites by class directory."""

        sprites_by_class: dict[str, list[Path]] = {}
        mob_root = self.asset_root / "mobs"
        if mob_root.exists():
            for directory in sorted(path for path in mob_root.iterdir() if path.is_dir()):
                name_parts = directory.name.split("_", 1)
                class_name = name_parts[1] if len(name_parts) == 2 else directory.name
                png_paths = self._validated_rgba_paths(directory)
                if png_paths:
                    sprites_by_class[class_name] = png_paths

        character_root = self.asset_root / "characters"
        if character_root.exists():
            for directory in sorted(path for path in character_root.iterdir() if path.is_dir()):
                png_paths = self._validated_rgba_paths(directory)
                if png_paths:
                    sprites_by_class[directory.name] = png_paths
        if not sprites_by_class:
            raise FileNotFoundError(f"No usable sprites found under {self.asset_root}")
        return sprites_by_class

    @staticmethod
    def _validated_rgba_paths(directory: Path) -> list[Path]:
        """Return only decodable PNGs containing at least one visible alpha pixel."""

        valid_paths: list[Path] = []
        for path in sorted(directory.rglob("*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if (
                image is not None
                and image.ndim == 3
                and image.shape[2] == 4
                and np.any(image[:, :, 3] > 0)
            ):
                valid_paths.append(path)
        return valid_paths

    def _discover_backgrounds(self) -> list[Path]:
        """Return decodable optional screenshot backgrounds without interpreting maps."""

        if self.background_directory is None or not self.background_directory.exists():
            return []
        candidates: list[Path] = []
        for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"):
            for path in self.background_directory.rglob(pattern):
                if cv2.imread(str(path), cv2.IMREAD_COLOR) is not None:
                    candidates.append(path)
        return sorted(set(candidates))

    def _compose_image(
        self,
        sprites_by_class: dict[str, list[Path]],
        class_id_by_name: dict[str, int],
        backgrounds: list[Path],
        attempt_number: int = 0,
    ) -> tuple[np.ndarray, list[str]]:
        """Compose one canvas and produce labels after accounting for occlusion."""

        if attempt_number >= 20:
            raise RuntimeError("Could not compose a visible annotated image after 20 attempts")

        canvas = self._make_background(backgrounds)
        placed_instances: list[_PlacedInstance] = []
        class_names = list(sprites_by_class)
        instance_count = self.random.randint(
            self.config.minimum_instances_per_image,
            self.config.maximum_instances_per_image,
        )

        for _ in range(instance_count):
            class_name = self.random.choice(class_names)
            sprite_path = self.random.choice(sprites_by_class[class_name])
            sprite = cv2.imread(str(sprite_path), cv2.IMREAD_UNCHANGED)
            if sprite is None:
                continue
            sprite = self._augment_sprite(sprite)
            if sprite.shape[0] >= self.config.image_size or sprite.shape[1] >= self.config.image_size:
                continue
            maximum_x = self.config.image_size - sprite.shape[1]
            maximum_y = self.config.image_size - sprite.shape[0]
            left = self.random.randint(0, maximum_x)
            top = self.random.randint(0, maximum_y)
            full_mask = np.zeros((self.config.image_size, self.config.image_size), dtype=np.uint8)
            alpha = sprite[:, :, 3]
            full_mask[top : top + sprite.shape[0], left : left + sprite.shape[1]] = alpha

            for existing in placed_instances:
                existing.visible_mask[full_mask > 0] = 0
            self._alpha_composite(canvas, sprite, left, top)
            placed_instances.append(
                _PlacedInstance(
                    class_id=class_id_by_name[class_name],
                    full_mask=full_mask,
                    visible_mask=full_mask.copy(),
                )
            )

        annotations: list[str] = []
        for instance in placed_instances:
            full_pixels = int(np.count_nonzero(instance.full_mask))
            visible_pixels = int(np.count_nonzero(instance.visible_mask))
            if full_pixels == 0 or visible_pixels / full_pixels < self.config.minimum_visible_fraction:
                continue
            annotation = self._format_annotation(instance.class_id, instance.visible_mask)
            if annotation is not None:
                annotations.append(annotation)
        if not annotations:
            return self._compose_image(
                sprites_by_class,
                class_id_by_name,
                backgrounds,
                attempt_number + 1,
            )
        return canvas, annotations

    def _make_background(self, backgrounds: list[Path]) -> np.ndarray:
        """Load a screenshot crop or create a varied non-semantic pixel texture."""

        size = self.config.image_size
        if backgrounds:
            image = cv2.imread(str(self.random.choice(backgrounds)), cv2.IMREAD_COLOR)
            if image is not None:
                scale = max(size / image.shape[0], size / image.shape[1])
                resized = cv2.resize(
                    image,
                    (round(image.shape[1] * scale), round(image.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                )
                maximum_x = resized.shape[1] - size
                maximum_y = resized.shape[0] - size
                left = self.random.randint(0, maximum_x)
                top = self.random.randint(0, maximum_y)
                return resized[top : top + size, left : left + size].copy()

        palette = self.numpy_random.integers(25, 155, size=(4, 3), dtype=np.uint8)
        coarse_size = max(4, size // 32)
        coarse_indices = self.numpy_random.integers(0, len(palette), size=(coarse_size, coarse_size))
        coarse = palette[coarse_indices]
        canvas = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_NEAREST)
        noise = self.numpy_random.normal(0, 9, size=canvas.shape).astype(np.int16)
        return np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def _augment_sprite(self, sprite: np.ndarray) -> np.ndarray:
        """Apply scale, flip, and brightness changes while preserving sprite alpha."""

        scale = self.random.uniform(0.8, 2.0)
        target_width = max(4, round(sprite.shape[1] * scale))
        target_height = max(4, round(sprite.shape[0] * scale))
        interpolation = cv2.INTER_NEAREST if scale >= 1 else cv2.INTER_AREA
        augmented = cv2.resize(sprite, (target_width, target_height), interpolation=interpolation)
        if self.random.random() < 0.5:
            augmented = cv2.flip(augmented, 1)
        brightness = self.random.uniform(0.82, 1.18)
        augmented = augmented.copy()
        augmented[:, :, :3] = np.clip(
            augmented[:, :, :3].astype(np.float32) * brightness,
            0,
            255,
        ).astype(np.uint8)
        return augmented

    @staticmethod
    def _alpha_composite(canvas: np.ndarray, sprite: np.ndarray, left: int, top: int) -> None:
        """Blend one RGBA sprite into a BGR canvas in place."""

        height, width = sprite.shape[:2]
        destination = canvas[top : top + height, left : left + width]
        alpha = sprite[:, :, 3:4].astype(np.float32) / 255.0
        blended = sprite[:, :, :3].astype(np.float32) * alpha + destination * (1.0 - alpha)
        destination[:] = np.clip(blended, 0, 255).astype(np.uint8)

    def _format_annotation(self, class_id: int, mask: np.ndarray) -> str | None:
        """Convert a visible mask into YOLO detection or segmentation text."""

        points = cv2.findNonZero((mask > 0).astype(np.uint8))
        if points is None:
            return None
        x, y, width, height = cv2.boundingRect(points)
        image_size = float(self.config.image_size)
        if self.config.task == "detect":
            center_x = (x + width / 2.0) / image_size
            center_y = (y + height / 2.0) / image_size
            return (
                f"{class_id} {center_x:.6f} {center_y:.6f} "
                f"{width / image_size:.6f} {height / image_size:.6f}"
            )

        contours, _ = cv2.findContours(
            (mask > 0).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return None
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) < 4:
            return None
        epsilon = max(0.75, 0.004 * cv2.arcLength(largest_contour, True))
        polygon = cv2.approxPolyDP(largest_contour, epsilon, True).reshape(-1, 2)
        if polygon.shape[0] < 3:
            return None
        normalized_coordinates = [
            f"{coordinate / image_size:.6f}"
            for point in polygon
            for coordinate in point
        ]
        return f"{class_id} " + " ".join(normalized_coordinates)

    def _write_dataset_yaml(self, class_names: list[str]) -> Path:
        """Write an absolute-path YOLO dataset configuration for local training."""

        yaml_path = self.output_root / "data.yaml"
        dataset_yaml_payload = {
            "path": str(self.output_root.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": {index: name for index, name in enumerate(class_names)},
        }
        yaml_path.write_text(
            yaml.safe_dump(dataset_yaml_payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return yaml_path
