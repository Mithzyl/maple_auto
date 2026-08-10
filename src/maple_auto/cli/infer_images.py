"""Run the trained entity model on saved screenshots."""

from __future__ import annotations

import argparse
from pathlib import Path

from maple_auto.inference import Yolo26EntityDetector
from maple_auto.offline_image_inference import run_offline_image_inference


def build_argument_parser() -> argparse.ArgumentParser:
    """Create arguments for bounded offline screenshot inference."""

    parser = argparse.ArgumentParser(
        description="Run entity detection on saved MapleStory screenshots."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        required=True,
        help="Input screenshot; repeat for multiple images.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/offline_image_inference"),
    )
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device")
    return parser


def run_requested_image_inference(args: argparse.Namespace) -> Path:
    """Load one model and write reports for all requested saved screenshots."""

    detector = Yolo26EntityDetector(
        args.model,
        confidence_threshold=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )
    return run_offline_image_inference(detector, args.image, args.output_root)


def main() -> None:
    """Run offline screenshot inference and print the generated report path."""

    report_path = run_requested_image_inference(build_argument_parser().parse_args())
    print(f"offline_inference_report={report_path.resolve()}")


if __name__ == "__main__":
    main()
