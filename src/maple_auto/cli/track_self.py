"""Continuously track the user's character in a selected screen region."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import mss
import numpy as np

from maple_auto.tracking import OwnPlayerTracker, TrackerConfig
from maple_auto.tracking.own_player import draw_observation


def parse_screen_region(screen_region_text: str) -> dict[str, int]:
    """Parse ``left,top,width,height`` and reject non-positive capture sizes."""

    try:
        left, top, width, height = (
            int(part.strip()) for part in screen_region_text.split(",")
        )
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "screen region must be left,top,width,height"
        ) from error
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("screen region width and height must be positive")
    return {"left": left, "top": top, "width": width, "height": height}


def build_argument_parser() -> argparse.ArgumentParser:
    """Create arguments for template identity and real-time screen capture."""

    parser = argparse.ArgumentParser(description="Track own MapleStory character in real time.")
    parser.add_argument(
        "--template",
        type=Path,
        action="append",
        required=True,
        help="Own-character or nameplate template; repeat for pose variants.",
    )
    parser.add_argument(
        "--region",
        type=parse_screen_region,
        required=True,
        help="Capture rectangle as left,top,width,height.",
    )
    parser.add_argument("--match-threshold", type=float, default=0.72)
    parser.add_argument("--reacquire-threshold", type=float, default=0.82)
    parser.add_argument("--search-margin", type=int, default=100)
    parser.add_argument("--max-missed", type=int, default=12)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--maximum-frames", type=int, default=0)
    parser.add_argument("--print-interval-seconds", type=float, default=0.25)
    return parser


def run_tracking_loop(args: argparse.Namespace) -> None:
    """Capture frames, update identity state, and emit bounded-rate JSON coordinates."""

    if args.maximum_frames < 0:
        raise ValueError("--maximum-frames must be zero or positive")
    if args.print_interval_seconds <= 0:
        raise ValueError("--print-interval-seconds must be positive")
    config = TrackerConfig(
        match_threshold=args.match_threshold,
        reacquire_threshold=args.reacquire_threshold,
        search_margin_pixels=args.search_margin,
        maximum_missed_frames=args.max_missed,
    )
    tracker = OwnPlayerTracker.from_template_paths(args.template, config)
    frame_index = 0
    last_print_at = 0.0

    with mss.mss() as screen_capture:
        while args.maximum_frames == 0 or frame_index < args.maximum_frames:
            capture = np.asarray(screen_capture.grab(args.region), dtype=np.uint8)
            frame_bgr = capture[:, :, :3]
            observation = tracker.update(frame_bgr)
            now = time.monotonic()
            if now - last_print_at >= args.print_interval_seconds:
                tracking_output = {
                    "frame": frame_index,
                    "status": observation.status.value,
                    "confidence": round(observation.confidence, 4),
                    "missed_frames": observation.missed_frames,
                    "feet": observation.feet,
                }
                print(json.dumps(tracking_output, ensure_ascii=False), flush=True)
                last_print_at = now
            if args.preview:
                cv2.imshow("Maple own-player tracker", draw_observation(frame_bgr, observation))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            frame_index += 1
    if args.preview:
        cv2.destroyAllWindows()


def main() -> None:
    """Run continuous screen-region tracking until stopped or frame-limited."""

    parser = build_argument_parser()
    run_tracking_loop(parser.parse_args())


if __name__ == "__main__":
    main()
