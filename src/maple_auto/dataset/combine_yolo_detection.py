"""Create one YOLO detection manifest from compatible prepared datasets.

The command writes only a YAML manifest containing absolute image-directory
lists. It does not copy images or labels, so the prepared source directories
must remain available while training uses the combined manifest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import yaml

from .yolo_detection_audit import (
    audit_yolo_detection_dataset,
    resolve_yolo_split_directories,
)


@dataclass(frozen=True, slots=True)
class CombinedYoloDetectionManifestReport:
    """Summarize compatible sources and aggregate split image counts."""

    source_dataset_yamls: tuple[str, ...]
    combined_dataset_yaml: str
    class_names: tuple[str, ...]
    image_count_by_split: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        """Convert the immutable report into JSON-serializable values."""

        return asdict(self)


def combine_yolo_detection_datasets(
    source_dataset_yamls: Sequence[Path],
    output_dataset_yaml: Path,
) -> CombinedYoloDetectionManifestReport:
    """Validate pure-box sources and write one non-overwriting training manifest.

    Every source must use the same ordered class names and contain no polygon
    rows. The function writes absolute split directories so nested Roboflow
    exports and prepared datasets can coexist without image duplication. It
    raises before writing when a source is invalid, incompatible, or the
    requested output already exists.
    """

    source_paths = tuple(Path(path).resolve() for path in source_dataset_yamls)
    if len(source_paths) < 2:
        raise ValueError("at least two source dataset YAML files are required")
    output_path = Path(output_dataset_yaml).resolve()
    if output_path.exists():
        raise FileExistsError(f"combined dataset YAML already exists: {output_path}")

    expected_class_names: tuple[str, ...] | None = None
    image_directories_by_split: dict[str, list[str]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    image_count_by_split = {"train": 0, "val": 0, "test": 0}
    for source_path in source_paths:
        report = audit_yolo_detection_dataset(source_path)
        if report.polygon_instance_count:
            raise ValueError(
                "combined detection sources must contain only boxes; prepare "
                f"polygons first: {source_path}"
            )
        if expected_class_names is None:
            expected_class_names = report.class_names
        elif report.class_names != expected_class_names:
            raise ValueError(
                "source class names or order do not match: "
                f"actual={report.class_names}, expected={expected_class_names}"
            )

        payload = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"source dataset YAML must contain a mapping: {source_path}")
        split_directories = resolve_yolo_split_directories(payload, source_path.parent)
        for split_name, split_directory in split_directories.items():
            image_directories_by_split[split_name].append(str(split_directory))
            image_count_by_split[split_name] += report.image_count_by_split[split_name]

    assert expected_class_names is not None
    combined_payload: dict[str, object] = {
        "train": image_directories_by_split["train"],
        "val": image_directories_by_split["val"],
    }
    if image_directories_by_split["test"]:
        combined_payload["test"] = image_directories_by_split["test"]
    combined_payload["nc"] = len(expected_class_names)
    combined_payload["names"] = list(expected_class_names)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(combined_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return CombinedYoloDetectionManifestReport(
        source_dataset_yamls=tuple(str(path) for path in source_paths),
        combined_dataset_yaml=str(output_path),
        class_names=expected_class_names,
        image_count_by_split={
            split_name: count
            for split_name, count in image_count_by_split.items()
            if image_directories_by_split[split_name]
        },
    )
