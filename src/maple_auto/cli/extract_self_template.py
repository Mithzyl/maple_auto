"""Extract a transparent own-player template from a saved screenshot."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from maple_auto.tracking import BoundingBox
from maple_auto.tracking.own_player_template import write_own_player_template


def parse_selection_box(selection_text: str) -> BoundingBox:
    """Parse ``left,top,right,bottom`` into a positive image rectangle."""

    try:
        left, top, right, bottom = (
            int(part.strip()) for part in selection_text.split(",")
        )
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "selection box must be left,top,right,bottom"
        ) from error
    selection_box = BoundingBox(left, top, right, bottom)
    if selection_box.width < 3 or selection_box.height < 3:
        raise argparse.ArgumentTypeError("selection box must have positive width and height")
    return selection_box


def build_argument_parser() -> argparse.ArgumentParser:
    """Create arguments for manual own-player template extraction."""

    parser = argparse.ArgumentParser(
        description="Extract a transparent own-player template from a screenshot."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--box",
        type=parse_selection_box,
        required=True,
        help="Character-body rectangle as left,top,right,bottom.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grabcut-iterations", type=int, default=5)
    return parser


def extract_requested_self_template(args: argparse.Namespace) -> Path:
    """Decode one screenshot and write the selected transparent player template."""

    if not args.image.is_file():
        raise FileNotFoundError(f"Input screenshot does not exist: {args.image}")
    frame_bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise ValueError(f"Could not decode input screenshot: {args.image}")
    return write_own_player_template(
        frame_bgr,
        args.box,
        args.output,
        grabcut_iterations=args.grabcut_iterations,
    )


def main() -> None:
    """Extract one own-player template and print its absolute path."""

    template_path = extract_requested_self_template(build_argument_parser().parse_args())
    print(f"own_player_template={template_path.resolve()}")


if __name__ == "__main__":
    main()
