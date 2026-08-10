"""Capture one visible MapleStory client frame without sending game input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from maple_auto.capture import capture_windows_game_client, find_windows_game_client


def build_argument_parser() -> argparse.ArgumentParser:
    """Create explicit window-selection and non-overwriting output arguments."""

    parser = argparse.ArgumentParser(
        description="Capture one visible MapleStory Windows client frame."
    )
    parser.add_argument("--window-title", default="冒险岛怀旧服")
    parser.add_argument("--process-name", default="Maplestory_Classic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def capture_window_to_image(args: argparse.Namespace) -> dict[str, object]:
    """Locate the requested game client, capture it, and save one encoded image."""

    output_path = args.output.resolve()
    image_suffix = output_path.suffix.lower()
    if image_suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("--output must use .png, .jpg, or .jpeg")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"capture output already exists: {output_path}")
    game_window = find_windows_game_client(
        title_contains=args.window_title,
        process_name_contains=args.process_name or None,
    )
    captured_frame = capture_windows_game_client(game_window)
    encoded_extension = ".jpg" if image_suffix in {".jpg", ".jpeg"} else ".png"
    encoded, encoded_image = cv2.imencode(encoded_extension, captured_frame.image_bgr)
    if not encoded:
        raise RuntimeError(f"OpenCV could not encode capture as {encoded_extension}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(encoded_image.tobytes())
    metadata = captured_frame.to_metadata_dict()
    metadata["output_image"] = str(output_path)
    return metadata


def main() -> None:
    """Capture one client image and print geometry metadata as JSON."""

    args = build_argument_parser().parse_args()
    print(json.dumps(capture_window_to_image(args), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
