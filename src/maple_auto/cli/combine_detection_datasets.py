"""Combine compatible prepared YOLO detection datasets by YAML manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maple_auto.dataset.combine_yolo_detection import (
    combine_yolo_detection_datasets,
)


def build_argument_parser() -> argparse.ArgumentParser:
    """Create repeated source and non-overwriting output arguments."""

    parser = argparse.ArgumentParser(
        description="Combine pure-box YOLO datasets without copying their images."
    )
    parser.add_argument(
        "--data",
        type=Path,
        action="append",
        required=True,
        help="Prepared dataset YAML; repeat for each compatible source.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    """Write the combined manifest and print aggregate counts as JSON."""

    args = build_argument_parser().parse_args()
    report = combine_yolo_detection_datasets(args.data, args.output)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
