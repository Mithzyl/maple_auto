"""Audit an extracted YOLO detection dataset before starting training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maple_auto.dataset.yolo_detection_audit import audit_yolo_detection_dataset


def build_argument_parser() -> argparse.ArgumentParser:
    """Create bounded command-line arguments for downloaded dataset audits."""

    parser = argparse.ArgumentParser(
        description="Validate an extracted YOLO detection dataset before training."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--expected-class",
        action="append",
        default=[],
        help="Expected class name; repeat for every required class.",
    )
    parser.add_argument("--near-duplicate-distance", type=int, default=3)
    parser.add_argument(
        "--allow-box-edge-clipping",
        action="store_true",
        help="Count normalized boxes crossing image edges instead of rejecting them.",
    )
    parser.add_argument(
        "--allow-non-intersecting-box-removal",
        action="store_true",
        help="Count fully invisible boxes that a prepared copy will remove.",
    )
    return parser


def main() -> None:
    """Run the local audit and print its report as formatted JSON."""

    args = build_argument_parser().parse_args()
    expected_classes = (
        frozenset(args.expected_class) if args.expected_class else None
    )
    report = audit_yolo_detection_dataset(
        args.data,
        expected_class_names=expected_classes,
        perceptual_hash_distance_threshold=args.near_duplicate_distance,
        allow_box_edge_clipping=args.allow_box_edge_clipping,
        allow_non_intersecting_box_removal=(
            args.allow_non_intersecting_box_removal
        ),
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
