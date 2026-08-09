"""Run YOLO26 entity detection and own-player tracking without game input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mss
import numpy as np

from maple_auto.cli.track_self import parse_screen_region
from maple_auto.inference import EntityDetection, Yolo26EntityDetector, find_nearest_monster
from maple_auto.tracking import OwnPlayerTracker, TrackerConfig
from maple_auto.tracking.own_player import draw_observation


def build_argument_parser() -> argparse.ArgumentParser:
    """Create arguments for the read-only combined vision monitor."""

    parser = argparse.ArgumentParser(
        description="Monitor MapleStory entities and own-player identity without sending input."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--template", type=Path, action="append", required=True)
    parser.add_argument("--region", type=parse_screen_region, required=True)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device")
    parser.add_argument("--detect-every-frames", type=int, default=2)
    parser.add_argument("--print-every-frames", type=int, default=10)
    parser.add_argument("--maximum-frames", type=int, default=0)
    parser.add_argument("--preview", action="store_true")
    return parser


def draw_entity_detections(
    frame_bgr: np.ndarray,
    detections: list[EntityDetection],
    target_detection: EntityDetection | None,
) -> np.ndarray:
    """Draw class boxes and visually distinguish the selected monster target."""

    rendered = frame_bgr.copy()
    for detection in detections:
        box = detection.bounding_box
        is_target = detection is target_detection
        color = (0, 0, 255) if is_target else (255, 120, 0)
        thickness = 3 if is_target else 1
        cv2.rectangle(
            rendered,
            (box.left, box.top),
            (box.right, box.bottom),
            color,
            thickness,
        )
        cv2.putText(
            rendered,
            f"{detection.class_name} {detection.confidence:.2f}",
            (box.left, max(16, box.top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )
    return rendered


def run_monitoring_loop(args: argparse.Namespace) -> None:
    """Capture frames, combine model and identity state, and emit target coordinates."""

    if args.detect_every_frames < 1 or args.detect_every_frames > 120:
        raise ValueError("--detect-every-frames must be between 1 and 120")
    if args.maximum_frames < 0:
        raise ValueError("--maximum-frames must be zero or positive")
    if args.print_every_frames < 1 or args.print_every_frames > 10_000:
        raise ValueError("--print-every-frames must be between 1 and 10000")
    detector = Yolo26EntityDetector(
        args.model,
        confidence_threshold=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )
    tracker = OwnPlayerTracker.from_template_paths(
        args.template,
        TrackerConfig(),
    )
    detections: list[EntityDetection] = []
    frame_index = 0

    with mss.mss() as screen_capture:
        while args.maximum_frames == 0 or frame_index < args.maximum_frames:
            capture = np.asarray(screen_capture.grab(args.region), dtype=np.uint8)
            frame_bgr = capture[:, :, :3]
            own_player = tracker.update(frame_bgr)
            if frame_index % args.detect_every_frames == 0:
                detections = detector.detect(frame_bgr)
            nearest_target = find_nearest_monster(detections, own_player)
            target_detection = nearest_target.detection if nearest_target is not None else None
            monitoring_output = {
                "frame": frame_index,
                "own_player_status": own_player.status.value,
                "own_player_feet": own_player.feet,
                "entity_count": len(detections),
                "target_class": target_detection.class_name if target_detection else None,
                "target_feet": target_detection.feet if target_detection else None,
                "target_weighted_distance_pixels": (
                    round(nearest_target.weighted_distance_pixels, 2)
                    if nearest_target is not None
                    else None
                ),
            }
            if frame_index % args.print_every_frames == 0:
                print(json.dumps(monitoring_output, ensure_ascii=False), flush=True)
            if args.preview:
                rendered = draw_entity_detections(frame_bgr, detections, target_detection)
                rendered = draw_observation(rendered, own_player)
                cv2.imshow("Maple entity monitor", rendered)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            frame_index += 1
    if args.preview:
        cv2.destroyAllWindows()


def main() -> None:
    """Run the combined read-only entity monitor until stopped or frame-limited."""

    parser = build_argument_parser()
    run_monitoring_loop(parser.parse_args())


if __name__ == "__main__":
    main()
