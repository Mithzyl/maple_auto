"""Read HP, MP, and experience ratios from an image or foreground game client."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from maple_auto.capture import capture_windows_game_client, find_windows_game_client
from maple_auto.hud import detect_hud_resources, load_hud_layout_profile


def build_argument_parser() -> argparse.ArgumentParser:
    """Create shared profile input and mutually compatible image/window arguments."""

    parser = argparse.ArgumentParser(
        description="Read MapleStory HP, MP, and experience bars without game input."
    )
    parser.add_argument("--hud-profile", type=Path, required=True)
    parser.add_argument(
        "--image",
        type=Path,
        help="Saved client image; omit to capture the foreground Windows game client.",
    )
    parser.add_argument("--window-title", default="冒险岛怀旧服")
    parser.add_argument("--process-name", default="Maplestory_Classic")
    return parser


def read_resource_observation(args: argparse.Namespace) -> dict[str, object]:
    """Load or capture one client frame and return serializable resource evidence."""

    profile = load_hud_layout_profile(args.hud_profile)
    if args.image is not None:
        image_path = args.image.resolve()
        frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError(f"could not decode input image: {image_path}")
        source_metadata: dict[str, object] = {
            "source_kind": "saved_image",
            "input_image": str(image_path),
        }
    else:
        game_window = find_windows_game_client(
            title_contains=args.window_title,
            process_name_contains=args.process_name or None,
        )
        captured_frame = capture_windows_game_client(game_window)
        frame_bgr = captured_frame.image_bgr
        source_metadata = captured_frame.to_metadata_dict()
    return {
        "source": source_metadata,
        "resources": detect_hud_resources(frame_bgr, profile).to_dict(),
    }


def main() -> None:
    """Print one read-only resource observation as Unicode JSON."""

    args = build_argument_parser().parse_args()
    print(json.dumps(read_resource_observation(args), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
