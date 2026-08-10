"""Prepare mixed Roboflow box/polygon exports as pure YOLO detection data.

The source download is treated as immutable. Images are copied to a separate
output dataset, polygon outlines are reduced to bounding boxes, exact duplicate
annotation rows are removed, and a portable relative-path ``data.yaml`` is
written beside the prepared splits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
import tempfile
from typing import Mapping, Sequence

import yaml

from .yolo_detection_audit import (
    audit_yolo_detection_dataset,
    resolve_yolo_label_directory,
    resolve_yolo_split_directories,
)


@dataclass(frozen=True, slots=True)
class PreparedYoloDetectionDatasetReport:
    """Summarize the immutable-source conversion into a pure box dataset."""

    source_dataset_yaml: str
    prepared_dataset_yaml: str
    image_count: int
    box_instance_count: int
    converted_polygon_instance_count: int
    clipped_box_instance_count: int
    removed_non_intersecting_box_instance_count: int
    removed_duplicate_instance_count: int

    def to_dict(self) -> dict[str, object]:
        """Convert the report into JSON-serializable values."""

        return asdict(self)


def prepare_yolo_detection_dataset(
    source_dataset_yaml: Path,
    output_directory: Path,
) -> PreparedYoloDetectionDatasetReport:
    """Create a pure detection dataset without mutating the downloaded source.

    The source must first pass the standard YOLO audit. The output directory
    must not exist, which prevents accidental overwrite of a prior prepared
    dataset or training input. If copying or conversion fails, the temporary
    partial output is removed and the original exception is preserved.
    """

    source_yaml_path = source_dataset_yaml.resolve()
    audit_yolo_detection_dataset(
        source_yaml_path,
        allow_box_edge_clipping=True,
        allow_non_intersecting_box_removal=True,
    )
    output_path = output_directory.resolve()
    if output_path.exists():
        raise FileExistsError(f"output dataset directory already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = yaml.safe_load(source_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("source dataset YAML must contain a mapping")
    source_split_directories = resolve_yolo_split_directories(
        payload,
        source_yaml_path.parent,
    )

    temporary_path = Path(
        tempfile.mkdtemp(prefix=f".{output_path.name}-", dir=output_path.parent)
    )
    image_count = 0
    box_instance_count = 0
    converted_polygon_instance_count = 0
    clipped_box_instance_count = 0
    removed_non_intersecting_box_instance_count = 0
    removed_duplicate_instance_count = 0
    prepared_split_paths: dict[str, str] = {}
    try:
        for split_key in ("train", "val", "test"):
            source_images = source_split_directories.get(split_key)
            if source_images is None:
                continue
            source_labels = resolve_yolo_label_directory(source_images)
            output_split_name = "valid" if split_key == "val" else split_key
            output_images = temporary_path / output_split_name / "images"
            output_labels = temporary_path / output_split_name / "labels"
            prepared_split_paths[split_key] = f"{output_split_name}/images"

            for source_image in _list_supported_images(source_images):
                relative_image_path = source_image.relative_to(source_images)
                destination_image = output_images / relative_image_path
                destination_image.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_image, destination_image)

                relative_label_path = relative_image_path.with_suffix(".txt")
                source_label = source_labels / relative_label_path
                destination_label = output_labels / relative_label_path
                destination_label.parent.mkdir(parents=True, exist_ok=True)
                conversion = _convert_label_file_to_boxes(source_label)
                destination_label.write_text(
                    "\n".join(conversion.rows) + ("\n" if conversion.rows else ""),
                    encoding="utf-8",
                )
                image_count += 1
                box_instance_count += conversion.box_instance_count
                converted_polygon_instance_count += (
                    conversion.converted_polygon_instance_count
                )
                clipped_box_instance_count += conversion.clipped_box_instance_count
                removed_non_intersecting_box_instance_count += (
                    conversion.removed_non_intersecting_box_instance_count
                )
                removed_duplicate_instance_count += (
                    conversion.removed_duplicate_instance_count
                )

        prepared_payload = dict(payload)
        prepared_payload.update(prepared_split_paths)
        prepared_payload.pop("path", None)
        prepared_yaml_path = temporary_path / "data.yaml"
        prepared_yaml_path.write_text(
            yaml.safe_dump(prepared_payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        temporary_path.rename(output_path)
    except Exception:
        shutil.rmtree(temporary_path, ignore_errors=True)
        raise

    report = PreparedYoloDetectionDatasetReport(
        source_dataset_yaml=str(source_yaml_path),
        prepared_dataset_yaml=str(output_path / "data.yaml"),
        image_count=image_count,
        box_instance_count=box_instance_count,
        converted_polygon_instance_count=converted_polygon_instance_count,
        clipped_box_instance_count=clipped_box_instance_count,
        removed_non_intersecting_box_instance_count=(
            removed_non_intersecting_box_instance_count
        ),
        removed_duplicate_instance_count=removed_duplicate_instance_count,
    )
    audit_yolo_detection_dataset(output_path / "data.yaml")
    return report


@dataclass(frozen=True, slots=True)
class _LabelConversion:
    """Retain converted rows and source-annotation counts for one label file."""

    rows: tuple[str, ...]
    box_instance_count: int
    converted_polygon_instance_count: int
    clipped_box_instance_count: int
    removed_non_intersecting_box_instance_count: int
    removed_duplicate_instance_count: int


def _convert_label_file_to_boxes(label_path: Path) -> _LabelConversion:
    """Convert every unique label row to a normalized YOLO bounding box."""

    converted_rows: list[str] = []
    seen_source_annotations: set[tuple[float | int, ...]] = set()
    seen_converted_rows: set[str] = set()
    box_count = 0
    polygon_count = 0
    clipped_box_count = 0
    removed_non_intersecting_box_count = 0
    duplicate_count = 0
    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        columns = raw_line.split()
        if not columns:
            continue
        try:
            class_id = int(columns[0])
            coordinates = tuple(float(value) for value in columns[1:])
        except ValueError as error:
            raise ValueError(f"invalid label row: {label_path}:{line_number}") from error
        source_key: tuple[float | int, ...] = (class_id, *coordinates)
        if source_key in seen_source_annotations:
            duplicate_count += 1
            continue
        seen_source_annotations.add(source_key)

        if len(coordinates) == 4:
            center_x, center_y, width, height = coordinates
            requires_clipping = (
                center_x - width / 2.0 < 0.0
                or center_x + width / 2.0 > 1.0
                or center_y - height / 2.0 < 0.0
                or center_y + height / 2.0 > 1.0
            )
            does_not_intersect = (
                center_x + width / 2.0 <= 0.0
                or center_x - width / 2.0 >= 1.0
                or center_y + height / 2.0 <= 0.0
                or center_y - height / 2.0 >= 1.0
            )
            if does_not_intersect:
                removed_non_intersecting_box_count += 1
                continue
            center_x, center_y, width, height = _bound_box(coordinates)
            annotation_kind = "box"
        else:
            points = tuple(zip(coordinates[0::2], coordinates[1::2], strict=True))
            left = min(point[0] for point in points)
            right = max(point[0] for point in points)
            top = min(point[1] for point in points)
            bottom = max(point[1] for point in points)
            center_x, center_y, width, height = _bound_box(
                ((left + right) / 2.0, (top + bottom) / 2.0, right - left, bottom - top)
            )
            annotation_kind = "polygon"
        converted_row = " ".join(
            (
                str(class_id),
                *(
                    _format_coordinate(value)
                    for value in (
                    center_x,
                    center_y,
                    width,
                    height,
                    )
                ),
            )
        )
        if converted_row in seen_converted_rows:
            duplicate_count += 1
            continue
        seen_converted_rows.add(converted_row)
        converted_rows.append(converted_row)
        if annotation_kind == "box":
            box_count += 1
            if requires_clipping:
                clipped_box_count += 1
        else:
            polygon_count += 1
    return _LabelConversion(
        rows=tuple(converted_rows),
        box_instance_count=box_count,
        converted_polygon_instance_count=polygon_count,
        clipped_box_instance_count=clipped_box_count,
        removed_non_intersecting_box_instance_count=(
            removed_non_intersecting_box_count
        ),
        removed_duplicate_instance_count=duplicate_count,
    )


def _bound_box(coordinates: Sequence[float]) -> tuple[float, float, float, float]:
    """Clamp subpixel boundary overflow and return a valid normalized box."""

    center_x, center_y, width, height = coordinates
    left = max(0.0, center_x - width / 2.0)
    right = min(1.0, center_x + width / 2.0)
    top = max(0.0, center_y - height / 2.0)
    bottom = min(1.0, center_y + height / 2.0)
    return (
        (left + right) / 2.0,
        (top + bottom) / 2.0,
        right - left,
        bottom - top,
    )


def _format_coordinate(value: float) -> str:
    """Write a stable decimal coordinate without unnecessary trailing zeroes."""

    return f"{value:.10f}".rstrip("0").rstrip(".")


def _list_supported_images(image_directory: Path) -> list[Path]:
    """List supported source images in deterministic relative-path order."""

    supported_suffixes = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
    return sorted(
        path
        for path in image_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_suffixes
    )
