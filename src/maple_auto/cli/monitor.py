"""Run YOLO26 entity detection and own-player tracking without game input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mss
import numpy as np

from maple_auto.cli.track_self import parse_screen_region
from maple_auto.inference import Yolo26EntityDetector
from maple_auto.tracking import (
    MonsterTrackObservation,
    MonsterTracker,
    OwnPlayerObservation,
    OwnPlayerTracker,
    TrackedMonsterDistance,
    TrackerConfig,
    calculate_monster_distances,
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
    parser.add_argument("--detect-every-frames", type=int, default=2)
    parser.add_argument("--print-every-frames", type=int, default=10)
    parser.add_argument("--maximum-frames", type=int, default=0)
    parser.add_argument("--preview", action="store_true")
    return parser


def draw_monster_tracks(
    frame_bgr: np.ndarray,
    monster_tracks: list[MonsterTrackObservation],
    target_track_id: int | None,
) -> np.ndarray:
    """Draw monster IDs, recent trajectories, and the nearest current target."""

    rendered = frame_bgr.copy()
    for track in monster_tracks:
        box = track.bounding_box
        is_target = track.track_id == target_track_id
        color = (0, 0, 255) if is_target else (255, 120, 0)
        thickness = 3 if is_target else 1
        trajectory_points = [
            (int(round(x)), int(round(y))) for x, y in track.trajectory_feet
        ]
        for start, end in zip(trajectory_points, trajectory_points[1:]):
            cv2.line(rendered, start, end, color, 1)
        cv2.rectangle(
            rendered,
            (box.left, box.top),
            (box.right, box.bottom),
            color,
            thickness,
        )
        cv2.putText(
            rendered,
            f"#{track.track_id} {track.class_name} {track.status.value}",
            (box.left, max(16, box.top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )
    return rendered


def build_monitoring_output(
    *,
    frame_index: int,
    own_player: OwnPlayerObservation,
    monster_tracks: list[MonsterTrackObservation],
    monster_distances: list[TrackedMonsterDistance],
    entity_detection_count: int,
    detector_ran: bool = True,
) -> dict[str, object]:
    """Serialize current identity, trajectory, and distance state for JSON output."""

    distance_by_track_id = {
        item.track.track_id: item for item in monster_distances
    }
    nearest_target = monster_distances[0] if monster_distances else None
    serialized_tracks: list[dict[str, object]] = []
    for track in monster_tracks:
        distance = distance_by_track_id.get(track.track_id)
        serialized_tracks.append(
            {
                "track_id": track.track_id,
                "class_name": track.class_name,
                "status": track.status.value,
                "missed_frames": track.missed_frames,
                "feet": track.feet,
                "horizontal_distance_pixels": (
                    round(distance.horizontal_distance_pixels, 2)
                    if distance is not None
                    else None
                ),
                "vertical_distance_pixels": (
                    round(distance.vertical_distance_pixels, 2)
                    if distance is not None
                    else None
                ),
                "weighted_distance_pixels": (
                    round(distance.weighted_distance_pixels, 2)
                    if distance is not None
                    else None
                ),
            }
        )
    return {
        "frame": frame_index,
        "detector_ran": detector_ran,
        "own_player_status": own_player.status.value,
        "own_player_feet": own_player.feet,
        "entity_detection_count": entity_detection_count,
        "monster_track_count": len(monster_tracks),
        "monster_tracks": serialized_tracks,
        "target_track_id": (
            nearest_target.track.track_id if nearest_target is not None else None
        ),
        "target_class": (
            nearest_target.track.class_name if nearest_target is not None else None
        ),
        "target_status": (
            nearest_target.track.status.value if nearest_target is not None else None
        ),
        "target_feet": (
            nearest_target.track.feet if nearest_target is not None else None
        ),
        "target_weighted_distance_pixels": (
            round(nearest_target.weighted_distance_pixels, 2)
            if nearest_target is not None
            else None
        ),
    }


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
    monster_tracker = MonsterTracker()
    entity_detection_count = 0
    monster_tracks: list[MonsterTrackObservation] = []
    frame_index = 0

    with mss.mss() as screen_capture:
        while args.maximum_frames == 0 or frame_index < args.maximum_frames:
            capture = np.asarray(screen_capture.grab(args.region), dtype=np.uint8)
            frame_bgr = capture[:, :, :3]
            own_player = tracker.update(frame_bgr)
            detector_ran = frame_index % args.detect_every_frames == 0
            if detector_ran:
                entity_detections = detector.detect(frame_bgr)
                entity_detection_count = len(entity_detections)
                monster_tracks = monster_tracker.update(
                    entity_detections,
                    frame_index=frame_index,
                )
            else:
                monster_tracks = monster_tracker.update(None, frame_index=frame_index)
            monster_distances = calculate_monster_distances(
                monster_tracks,
                own_player,
            )
            monitoring_output = build_monitoring_output(
                frame_index=frame_index,
                own_player=own_player,
                monster_tracks=monster_tracks,
                monster_distances=monster_distances,
                entity_detection_count=entity_detection_count,
                detector_ran=detector_ran,
            )
            if frame_index % args.print_every_frames == 0:
                print(json.dumps(monitoring_output, ensure_ascii=False), flush=True)
            if args.preview:
                target_track_id = monitoring_output["target_track_id"]
                rendered = draw_monster_tracks(
                    frame_bgr,
                    monster_tracks,
                    target_track_id if isinstance(target_track_id, int) else None,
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
