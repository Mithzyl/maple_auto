"""Audit downloaded YOLO detection datasets before local training.

The audit validates split paths, image decoding, one-to-one label presence,
class IDs, normalized boxes, expected class names, and exact cross-split image
duplicates. It also reports perceptually similar cross-split pairs as an
advisory signal for video-frame leakage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
import yaml


# Roboflow may round a boundary-touching center and width independently.  A
# one-thousandth normalized allowance is subpixel at the 1120p/2048px source
# resolution, while still rejecting annotations that materially leave an image.
_NORMALIZED_BOX_EDGE_ROUNDING_TOLERANCE = 1e-3


class YoloDetectionDatasetAuditError(ValueError):
    """Report a dataset condition that makes training unsafe or ambiguous."""


@dataclass(frozen=True, slots=True)
class YoloDetectionDatasetAuditReport:
    """Summarize validated split sizes, classes, instances, and duplicate risk."""

    dataset_yaml: str
    class_names: tuple[str, ...]
    image_count_by_split: dict[str, int]
    label_count_by_split: dict[str, int]
    instance_count_by_class: dict[str, int]
    box_instance_count: int
    polygon_instance_count: int
    box_edge_overflow_count: int
    non_intersecting_box_count: int
    exact_cross_split_duplicate_count: int
    perceptual_cross_split_near_duplicate_count: int
    perceptual_cross_split_near_duplicate_examples: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        """Convert the immutable report into JSON-serializable values."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class _AuditedImage:
    """Retain split identity and hashes for cross-split duplicate checks."""

    split_name: str
    image_path: Path
    sha256: str
    difference_hash: int


def audit_yolo_detection_dataset(
    dataset_yaml: Path,
    *,
    expected_class_names: frozenset[str] | None = None,
    perceptual_hash_distance_threshold: int = 3,
    allow_box_edge_clipping: bool = False,
    allow_non_intersecting_box_removal: bool = False,
) -> YoloDetectionDatasetAuditReport:
    """Validate a YOLO box dataset and return a bounded audit report.

    The YAML must define ``train`` and ``val`` image directories; ``test`` is
    optional. Every image must have a same-stem label in the sibling ``labels``
    directory. Exact duplicates crossing split boundaries raise an error.
    Perceptual near-duplicates are reported for manual review but do not fail
    automatically because similar game frames may still contain valid motion.
    Material box edge overflow fails by default; preparation code may opt in to
    counting clippable boxes before it writes a bounded immutable-source copy.
    """

    if not 0 <= perceptual_hash_distance_threshold <= 16:
        raise ValueError("perceptual_hash_distance_threshold must be between 0 and 16")
    yaml_path = dataset_yaml.resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {yaml_path}")
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise YoloDetectionDatasetAuditError("dataset YAML must contain a mapping")
    class_names = _read_class_names(payload.get("names"))
    if expected_class_names is not None and set(class_names) != set(expected_class_names):
        raise YoloDetectionDatasetAuditError(
            "dataset classes do not match expected classes: "
            f"actual={class_names}, expected={sorted(expected_class_names)}"
        )

    split_directories = resolve_yolo_split_directories(payload, yaml_path.parent)
    audited_images: list[_AuditedImage] = []
    image_count_by_split: dict[str, int] = {}
    label_count_by_split: dict[str, int] = {}
    instance_count_by_class_id: Counter[int] = Counter()
    annotation_kind_counts: Counter[str] = Counter()
    for split_name, image_directory in split_directories.items():
        split_images = _list_images(image_directory)
        if not split_images:
            raise YoloDetectionDatasetAuditError(
                f"split contains no decodable image candidates: {split_name}"
            )
        if len(split_images) > 100_000:
            raise YoloDetectionDatasetAuditError(
                f"split exceeds the 100000 image audit limit: {split_name}"
            )
        label_directory = resolve_yolo_label_directory(image_directory)
        label_count = 0
        for image_path in split_images:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise YoloDetectionDatasetAuditError(
                    f"could not decode image: {image_path}"
                )
            label_path = label_directory / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise YoloDetectionDatasetAuditError(
                    f"missing label for image: {image_path}"
                )
            label_count += 1
            _count_valid_labels(
                label_path,
                class_count=len(class_names),
                instance_count_by_class_id=instance_count_by_class_id,
                annotation_kind_counts=annotation_kind_counts,
                allow_box_edge_clipping=allow_box_edge_clipping,
                allow_non_intersecting_box_removal=(
                    allow_non_intersecting_box_removal
                ),
            )
            audited_images.append(
                _AuditedImage(
                    split_name=split_name,
                    image_path=image_path,
                    sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                    difference_hash=_difference_hash(image),
                )
            )
        image_count_by_split[split_name] = len(split_images)
        label_count_by_split[split_name] = label_count

    exact_duplicate_count = _count_exact_cross_split_duplicates(audited_images)
    if exact_duplicate_count:
        raise YoloDetectionDatasetAuditError(
            f"found {exact_duplicate_count} exact cross-split duplicate image groups"
        )
    near_duplicate_examples = _find_perceptual_cross_split_near_duplicates(
        audited_images,
        maximum_distance=perceptual_hash_distance_threshold,
    )
    instance_count_by_class = {
        class_name: instance_count_by_class_id.get(class_id, 0)
        for class_id, class_name in enumerate(class_names)
    }
    return YoloDetectionDatasetAuditReport(
        dataset_yaml=str(yaml_path),
        class_names=class_names,
        image_count_by_split=image_count_by_split,
        label_count_by_split=label_count_by_split,
        instance_count_by_class=instance_count_by_class,
        box_instance_count=annotation_kind_counts.get("box", 0),
        polygon_instance_count=annotation_kind_counts.get("polygon", 0),
        box_edge_overflow_count=annotation_kind_counts.get("box_edge_overflow", 0),
        non_intersecting_box_count=annotation_kind_counts.get(
            "non_intersecting_box",
            0,
        ),
        exact_cross_split_duplicate_count=0,
        perceptual_cross_split_near_duplicate_count=len(near_duplicate_examples),
        perceptual_cross_split_near_duplicate_examples=tuple(
            (str(left), str(right)) for left, right in near_duplicate_examples[:20]
        ),
    )


def _read_class_names(raw_names: object) -> tuple[str, ...]:
    """Normalize YOLO list or integer-keyed mapping class metadata."""

    if isinstance(raw_names, Sequence) and not isinstance(raw_names, (str, bytes)):
        class_names = tuple(str(name).strip() for name in raw_names)
    elif isinstance(raw_names, Mapping):
        try:
            indexed_names = sorted((int(key), str(value).strip()) for key, value in raw_names.items())
        except (TypeError, ValueError) as error:
            raise YoloDetectionDatasetAuditError(
                "class-name mapping keys must be integer-like"
            ) from error
        if [index for index, _ in indexed_names] != list(range(len(indexed_names))):
            raise YoloDetectionDatasetAuditError(
                "class-name mapping keys must be contiguous from zero"
            )
        class_names = tuple(name for _, name in indexed_names)
    else:
        raise YoloDetectionDatasetAuditError(
            "dataset YAML must define names as a list or integer-keyed mapping"
        )
    if not class_names or any(not name for name in class_names):
        raise YoloDetectionDatasetAuditError("class names must be non-empty")
    if len(set(class_names)) != len(class_names):
        raise YoloDetectionDatasetAuditError("class names must be unique")
    return class_names


def resolve_yolo_split_directories(
    payload: Mapping[object, object],
    yaml_directory: Path,
) -> dict[str, Path]:
    """Resolve required split directories, including nested Roboflow exports.

    Some downloaded archives keep ``data.yaml`` beside ``train`` while the
    YAML still contains ``../train/images``.  The declared path remains the
    first choice; when it does not exist, the final split-directory suffix is
    resolved beside the YAML without mutating the downloaded manifest.
    """

    split_directories: dict[str, Path] = {}
    for split_name, yaml_key in (("train", "train"), ("val", "val"), ("test", "test")):
        raw_path = payload.get(yaml_key)
        if raw_path in (None, ""):
            if split_name == "test":
                continue
            raise YoloDetectionDatasetAuditError(
                f"dataset YAML is missing required split: {yaml_key}"
            )
        if not isinstance(raw_path, str):
            raise YoloDetectionDatasetAuditError(
                f"split path must be a string directory: {yaml_key}"
            )
        declared_directory = Path(raw_path)
        if declared_directory.is_absolute():
            candidate_directories = [declared_directory.resolve()]
        else:
            candidate_directories = [(yaml_directory / declared_directory).resolve()]
            local_parts = tuple(
                part for part in declared_directory.parts if part not in (".", "..")
            )
            if len(local_parts) >= 2:
                local_export_directory = (
                    yaml_directory / Path(*local_parts[-2:])
                ).resolve()
                if local_export_directory not in candidate_directories:
                    candidate_directories.append(local_export_directory)
        image_directory = next(
            (candidate for candidate in candidate_directories if candidate.is_dir()),
            None,
        )
        if image_directory is None:
            raise YoloDetectionDatasetAuditError(
                "split image directory does not exist; checked: "
                + ", ".join(str(candidate) for candidate in candidate_directories)
            )
        split_directories[split_name] = image_directory
    return split_directories


def _list_images(image_directory: Path) -> list[Path]:
    """Return supported image files in deterministic path order."""

    supported_suffixes = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
    return sorted(
        path
        for path in image_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_suffixes
    )


def resolve_yolo_label_directory(image_directory: Path) -> Path:
    """Resolve labels for split-first or images-first YOLO directory layouts."""

    if image_directory.name == "images":
        label_directory = image_directory.with_name("labels")
    elif image_directory.parent.name == "images":
        label_directory = image_directory.parent.with_name("labels") / image_directory.name
    else:
        raise YoloDetectionDatasetAuditError(
            "split directory must be '<split>/images' or 'images/<split>': "
            f"{image_directory}"
        )
    if not label_directory.is_dir():
        raise YoloDetectionDatasetAuditError(
            f"split label directory does not exist: {label_directory}"
        )
    return label_directory


def _count_valid_labels(
    label_path: Path,
    *,
    class_count: int,
    instance_count_by_class_id: Counter[int],
    annotation_kind_counts: Counter[str],
    allow_box_edge_clipping: bool,
    allow_non_intersecting_box_removal: bool,
) -> None:
    """Validate YOLO box or polygon rows and accumulate instance totals."""

    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        columns = line.split()
        if len(columns) != 5 and (len(columns) < 7 or len(columns) % 2 == 0):
            raise YoloDetectionDatasetAuditError(
                "YOLO annotation must be a 5-column box or class plus coordinate "
                f"pairs for a polygon: {label_path}:{line_number}"
            )
        try:
            class_id = int(columns[0])
            coordinates = tuple(map(float, columns[1:]))
        except ValueError as error:
            raise YoloDetectionDatasetAuditError(
                f"detection label contains a non-numeric value: {label_path}:{line_number}"
            ) from error
        if not 0 <= class_id < class_count:
            raise YoloDetectionDatasetAuditError(
                f"class id is outside dataset names: {label_path}:{line_number}"
            )
        if not all(np.isfinite(value) for value in coordinates):
            raise YoloDetectionDatasetAuditError(
                f"YOLO annotation contains a non-finite coordinate: {label_path}:{line_number}"
            )
        if len(columns) == 5:
            has_edge_overflow, is_non_intersecting = _validate_box_coordinates(
                coordinates,
                label_path,
                line_number,
                allow_box_edge_clipping=allow_box_edge_clipping,
                allow_non_intersecting_box_removal=(
                    allow_non_intersecting_box_removal
                ),
            )
            annotation_kind_counts["box"] += 1
            if has_edge_overflow:
                annotation_kind_counts["box_edge_overflow"] += 1
            if is_non_intersecting:
                annotation_kind_counts["non_intersecting_box"] += 1
        else:
            _validate_polygon_coordinates(coordinates, label_path, line_number)
            annotation_kind_counts["polygon"] += 1
        instance_count_by_class_id[class_id] += 1


def _validate_box_coordinates(
    coordinates: tuple[float, ...],
    label_path: Path,
    line_number: int,
    *,
    allow_box_edge_clipping: bool,
    allow_non_intersecting_box_removal: bool,
) -> tuple[bool, bool]:
    """Validate one box and return edge-overflow and non-intersection flags."""

    center_x, center_y, width, height = coordinates
    if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
        raise YoloDetectionDatasetAuditError(
            f"box size is outside normalized range: {label_path}:{line_number}"
        )
    left = center_x - width / 2.0
    right = center_x + width / 2.0
    top = center_y - height / 2.0
    bottom = center_y + height / 2.0
    has_external_center = not (
        0.0 <= center_x <= 1.0 and 0.0 <= center_y <= 1.0
    )
    if has_external_center and not allow_box_edge_clipping:
        raise YoloDetectionDatasetAuditError(
            f"box center is outside normalized range: {label_path}:{line_number}"
        )
    is_non_intersecting = has_external_center and (
        right <= 0.0 or left >= 1.0 or bottom <= 0.0 or top >= 1.0
    )
    if is_non_intersecting and not allow_non_intersecting_box_removal:
        raise YoloDetectionDatasetAuditError(
            f"box does not intersect the normalized image: {label_path}:{line_number}"
        )
    has_material_edge_overflow = (
        left < -_NORMALIZED_BOX_EDGE_ROUNDING_TOLERANCE
        or right > 1.0 + _NORMALIZED_BOX_EDGE_ROUNDING_TOLERANCE
        or top < -_NORMALIZED_BOX_EDGE_ROUNDING_TOLERANCE
        or bottom > 1.0 + _NORMALIZED_BOX_EDGE_ROUNDING_TOLERANCE
    )
    if has_material_edge_overflow and not allow_box_edge_clipping:
        raise YoloDetectionDatasetAuditError(
            f"box edges exceed normalized image bounds: {label_path}:{line_number}"
        )
    return has_material_edge_overflow, is_non_intersecting


def _validate_polygon_coordinates(
    coordinates: tuple[float, ...],
    label_path: Path,
    line_number: int,
) -> None:
    """Validate normalized polygon points and reject zero-area outlines."""

    if any(value < 0.0 or value > 1.0 for value in coordinates):
        raise YoloDetectionDatasetAuditError(
            f"polygon point is outside normalized range: {label_path}:{line_number}"
        )
    points = np.asarray(coordinates, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3:
        raise YoloDetectionDatasetAuditError(
            f"polygon must contain at least three points: {label_path}:{line_number}"
        )
    x_coordinates = points[:, 0]
    y_coordinates = points[:, 1]
    doubled_area = abs(
        float(
            np.dot(x_coordinates, np.roll(y_coordinates, 1))
            - np.dot(y_coordinates, np.roll(x_coordinates, 1))
        )
    )
    if doubled_area <= 1e-10:
        raise YoloDetectionDatasetAuditError(
            f"polygon has zero normalized area: {label_path}:{line_number}"
        )


def _difference_hash(image_bgr: np.ndarray) -> int:
    """Create a deterministic 64-bit difference hash for near-duplicate review."""

    resized = cv2.resize(image_bgr, (9, 8), interpolation=cv2.INTER_AREA)
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    bits = grayscale[:, 1:] > grayscale[:, :-1]
    return sum(int(value) << index for index, value in enumerate(bits.flat))


def _count_exact_cross_split_duplicates(images: Sequence[_AuditedImage]) -> int:
    """Count encoded-image hashes that occur in more than one dataset split."""

    splits_by_hash: defaultdict[str, set[str]] = defaultdict(set)
    for image in images:
        splits_by_hash[image.sha256].add(image.split_name)
    return sum(1 for splits in splits_by_hash.values() if len(splits) > 1)


def _find_perceptual_cross_split_near_duplicates(
    images: Sequence[_AuditedImage],
    *,
    maximum_distance: int,
) -> list[tuple[Path, Path]]:
    """Return cross-split image pairs with nearby 64-bit difference hashes."""

    near_duplicates: list[tuple[Path, Path]] = []
    for left_index, left in enumerate(images):
        for right in images[left_index + 1 :]:
            if left.split_name == right.split_name or left.sha256 == right.sha256:
                continue
            distance = (left.difference_hash ^ right.difference_hash).bit_count()
            if distance <= maximum_distance:
                near_duplicates.append((left.image_path, right.image_path))
    return near_duplicates
