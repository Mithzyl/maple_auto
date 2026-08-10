"""Prepare a downloaded mixed-label YOLO export for detection training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maple_auto.dataset.prepare_yolo_detection import prepare_yolo_detection_dataset


def build_argument_parser() -> argparse.ArgumentParser:
    """Create source and non-overwriting output arguments for preparation."""

    parser = argparse.ArgumentParser(
        description="Convert YOLO polygons and boxes into a pure detection dataset."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    """Prepare the dataset and print conversion counts as JSON."""

    args = build_argument_parser().parse_args()
    report = prepare_yolo_detection_dataset(args.data, args.output)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
