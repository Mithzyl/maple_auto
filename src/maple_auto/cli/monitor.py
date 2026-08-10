"""Run YOLO26 entity detection and own-player tracking without game input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mss
import numpy as np

from maple_auto.cli.track_self import parse_screen_region
from maple_auto.inference import (
    TargetDistance,
    Yolo26EntityDetector,
    calculate_monster_detection_distances,
    suppress_duplicate_entity_detections,
)
from maple_auto.tracking import (
    OwnPlayerObservation,
    OwnPlayerTracker,
    TrackerConfig,
)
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
    parser.add_argument("--detect-every-frames", type=int, default=1)
    parser.add_argument("--duplicate-iou-threshold", type=float, default=0.7)
    parser.add_argument(
        "--attack-range-pixels",
        type=float,
        help="Optional weighted pixel distance used only to report range state.",
    )
    parser.add_argument("--print-every-frames", type=int, default=10)
    parser.add_argument("--maximum-frames", type=int, default=0)
    parser.add_argument("--preview", action="store_true")
    return parser


def draw_monster_distances(
    frame_bgr: np.ndarray,
    monster_distances: list[TargetDistance],
) -> np.ndarray:
    """Draw only current-frame monster boxes, feet, and measured distances."""

    rendered = frame_bgr.copy()
    for index, distance in enumerate(monster_distances):
        detection = distance.detection
        box = detection.bounding_box
        is_target = index == 0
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
            f"{detection.class_name} d={distance.weighted_distance_pixels:.1f}px",
            (box.left, max(16, box.top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )
        feet_x, feet_y = detection.feet
        cv2.circle(
            rendered,
            (int(round(feet_x)), int(round(feet_y))),
            4,
            color,
            -1,
        )
    return rendered


def build_monitoring_output(
    *,
    frame_index: int,
    own_player: OwnPlayerObservation,
    monster_distances: list[TargetDistance],
    entity_detection_count: int,
    monster_detection_count: int,
    detector_ran: bool = True,
    attack_range_pixels: float | None = None,
) -> dict[str, object]:
    """Serialize only current-frame monster distances without persisted targets."""

    nearest_target = monster_distances[0] if monster_distances else None
    serialized_monsters: list[dict[str, object]] = []
    for distance in monster_distances:
        detection = distance.detection
        serialized_monsters.append(
            {
                "class_name": detection.class_name,
                "confidence": round(detection.confidence, 6),
                "feet": detection.feet,
                "horizontal_distance_pixels": round(
                    distance.horizontal_distance_pixels,
                    2,
                ),
                "vertical_distance_pixels": round(
                    distance.vertical_distance_pixels,
                    2,
                ),
                "weighted_distance_pixels": round(
                    distance.weighted_distance_pixels,
                    2,
                ),
            }
        )
    is_within_attack_range = (
        nearest_target.weighted_distance_pixels <= attack_range_pixels
        if nearest_target is not None and attack_range_pixels is not None
        else False
    )
    return {
        "frame": frame_index,
        "detector_ran": detector_ran,
        "own_player_status": own_player.status.value,
        "own_player_feet": own_player.feet,
        "entity_detection_count": entity_detection_count,
        "monster_count": monster_detection_count,
        "monsters_with_distance": serialized_monsters,
        "nearest_monster_class": (
            nearest_target.detection.class_name if nearest_target is not None else None
        ),
        "nearest_monster_confidence": (
            round(nearest_target.detection.confidence, 6)
            if nearest_target is not None
            else None
        ),
        "nearest_monster_feet": (
            nearest_target.detection.feet if nearest_target is not None else None
        ),
        "nearest_monster_horizontal_distance_pixels": (
            round(nearest_target.horizontal_distance_pixels, 2)
            if nearest_target is not None
            else None
        ),
        "nearest_monster_vertical_distance_pixels": (
            round(nearest_target.vertical_distance_pixels, 2)
            if nearest_target is not None
            else None
        ),
        "nearest_monster_weighted_distance_pixels": (
            round(nearest_target.weighted_distance_pixels, 2)
            if nearest_target is not None
            else None
        ),
        "attack_range_pixels": attack_range_pixels,
        "is_within_attack_range": is_within_attack_range,
    }


def run_monitoring_loop(args: argparse.Namespace) -> None:
    """Capture frames, combine model and identity state, and emit target coordinates."""

    if args.detect_every_frames < 1 or args.detect_every_frames > 120:
        raise ValueError("--detect-every-frames must be between 1 and 120")
    if args.maximum_frames < 0:
        raise ValueError("--maximum-frames must be zero or positive")
    if args.print_every_frames < 1 or args.print_every_frames > 10_000:
        raise ValueError("--print-every-frames must be between 1 and 10000")
    if not 0.0 < args.duplicate_iou_threshold <= 1.0:
        raise ValueError("--duplicate-iou-threshold must be in (0, 1]")
    if args.attack_range_pixels is not None and args.attack_range_pixels <= 0.0:
        raise ValueError("--attack-range-pixels must be positive")
    detector = Yolo26EntityDetector(
        args.model,
        confidence_threshold=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )
    own_player_tracker = OwnPlayerTracker.from_template_paths(
        args.template,
        TrackerConfig(),
    )
    frame_index = 0

    with mss.mss() as screen_capture:
        while args.maximum_frames == 0 or frame_index < args.maximum_frames:
            capture = np.asarray(screen_capture.grab(args.region), dtype=np.uint8)
            frame_bgr = capture[:, :, :3]
            own_player = own_player_tracker.update(frame_bgr)
            detector_ran = frame_index % args.detect_every_frames == 0
            if detector_ran:
                entity_detections = detector.detect(frame_bgr)
                entity_detection_count = len(entity_detections)
                deduplicated_detections = suppress_duplicate_entity_detections(
                    entity_detections,
                    iou_threshold=args.duplicate_iou_threshold,
                )
                monster_detection_count = sum(
                    detection.class_name not in {"player", "player_character"}
                    for detection in deduplicated_detections
                )
                monster_distances = calculate_monster_detection_distances(
                    deduplicated_detections,
                    own_player,
                )
            else:
                entity_detection_count = 0
                monster_detection_count = 0
                monster_distances = []
            monitoring_output = build_monitoring_output(
                frame_index=frame_index,
                own_player=own_player,
                monster_distances=monster_distances,
                entity_detection_count=entity_detection_count,
                monster_detection_count=monster_detection_count,
                detector_ran=detector_ran,
                attack_range_pixels=args.attack_range_pixels,
            )
            if frame_index % args.print_every_frames == 0:
                print(json.dumps(monitoring_output, ensure_ascii=False), flush=True)
            if args.preview:
                rendered = draw_monster_distances(
                    frame_bgr,
                    monster_distances,
                )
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
