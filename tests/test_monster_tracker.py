"""Tests for stable monster identities, bounded prediction, and player distance."""

import numpy as np

from maple_auto.cli.monitor import build_monitoring_output
from maple_auto.inference import EntityDetection, calculate_monster_detection_distances
from maple_auto.tracking import BoundingBox, OwnPlayerObservation, TrackStatus
from maple_auto.tracking.monsters import (
    MonsterTracker,
    MonsterTrackerConfig,
    calculate_monster_distances,
)


def _detection(
    class_id: int,
    class_name: str,
    left: int,
    top: int = 40,
    right: int | None = None,
    bottom: int = 60,
) -> EntityDetection:
    """Create a deterministic entity detection for monster-tracking tests."""

    return EntityDetection(
        class_id,
        class_name,
        0.9,
        BoundingBox(left, top, right if right is not None else left + 20, bottom),
    )


def _own_player() -> OwnPlayerObservation:
    """Create a measured own-player observation with feet at (50, 60)."""

    return OwnPlayerObservation(
        status=TrackStatus.TRACKED,
        bounding_box=BoundingBox(40, 30, 60, 60),
        confidence=1.0,
        missed_frames=0,
        mask=None,
    )


def _tracker(maximum_missed_frames: int = 2) -> MonsterTracker:
    """Build a deterministic tracker with unsmoothed test velocities."""

    return MonsterTracker(
        MonsterTrackerConfig(
            maximum_association_distance_pixels=60.0,
            maximum_missed_frames=maximum_missed_frames,
            velocity_smoothing=0.0,
            trajectory_history_size=8,
        )
    )


def test_monster_tracker_keeps_identity_and_predicts_detection_gap() -> None:
    """A moving monster must keep its ID and advance during one detector gap."""

    tracker = _tracker()

    first = tracker.update([_detection(0, "axe_stump", 70)], frame_index=0)
    second = tracker.update([_detection(0, "axe_stump", 75)], frame_index=1)
    predicted = tracker.update(None, frame_index=2)

    assert len(first) == len(second) == len(predicted) == 1
    assert first[0].track_id == second[0].track_id == predicted[0].track_id
    assert second[0].status is TrackStatus.TRACKED
    assert predicted[0].status is TrackStatus.PREDICTED
    assert predicted[0].bounding_box.left == 80
    assert predicted[0].trajectory_feet[-1] == predicted[0].feet


def test_monster_tracker_does_not_swap_nearby_same_class_tracks() -> None:
    """Two same-class monsters must retain IDs under small independent motion."""

    tracker = _tracker()
    first = tracker.update(
        [_detection(0, "axe_stump", 20), _detection(0, "axe_stump", 120)],
        frame_index=0,
    )
    second = tracker.update(
        [_detection(0, "axe_stump", 25), _detection(0, "axe_stump", 115)],
        frame_index=1,
    )

    first_id_by_side = {"left": first[0].track_id, "right": first[1].track_id}
    second_id_by_side = {"left": second[0].track_id, "right": second[1].track_id}
    assert second_id_by_side == first_id_by_side


def test_monster_tracker_filters_players_and_expires_missing_monster() -> None:
    """Generic players must be ignored and an overlong missing track removed."""

    tracker = _tracker(maximum_missed_frames=1)
    tracked = tracker.update(
        [
            _detection(0, "axe_stump", 70),
            _detection(1, "player_character", 10),
        ],
        frame_index=0,
    )
    predicted = tracker.update([], frame_index=1)
    expired = tracker.update([], frame_index=2)

    assert len(tracked) == 1
    assert tracked[0].class_name == "axe_stump"
    assert len(predicted) == 1
    assert expired == []


def test_monster_distances_are_sorted_and_use_feet_points() -> None:
    """Distances must be measured from feet and sorted nearest first."""

    tracker = _tracker()
    tracks = tracker.update(
        [
            _detection(0, "axe_stump", 70),
            _detection(1, "green_mushroom", 100, top=20, bottom=40),
        ],
        frame_index=0,
    )

    distances = calculate_monster_distances(tracks, _own_player())

    assert [item.track.class_name for item in distances] == [
        "axe_stump",
        "green_mushroom",
    ]
    assert np.isclose(distances[0].horizontal_distance_pixels, 30.0)
    assert np.isclose(distances[0].vertical_distance_pixels, 0.0)
    assert np.isclose(distances[0].weighted_distance_pixels, 30.0)


def test_monster_distances_stop_without_own_player_identity() -> None:
    """No distance should be reported while the own-player identity is lost."""

    tracker = _tracker()
    tracks = tracker.update([_detection(0, "axe_stump", 70)], frame_index=0)
    lost_player = OwnPlayerObservation(
        status=TrackStatus.LOST,
        bounding_box=None,
        confidence=0.0,
        missed_frames=10,
        mask=None,
    )

    assert calculate_monster_distances(tracks, lost_player) == []


def test_monitoring_output_reports_current_detections_without_track_ids() -> None:
    """Monitor JSON must expose only current-frame monsters and nearest distance."""

    distances = calculate_monster_detection_distances(
        [
            _detection(0, "axe_stump", 70),
            _detection(1, "green_mushroom", 110),
        ],
        _own_player(),
    )

    output = build_monitoring_output(
        frame_index=0,
        own_player=_own_player(),
        monster_distances=distances,
        entity_detection_count=3,
        monster_detection_count=2,
        attack_range_pixels=35.0,
    )

    assert output["entity_detection_count"] == 3
    assert output["monster_count"] == 2
    assert output["nearest_monster_class"] == "axe_stump"
    assert output["nearest_monster_horizontal_distance_pixels"] == 30.0
    assert output["is_within_attack_range"] is True
    assert "target_track_id" not in output


def test_monitoring_output_has_no_stale_target_when_detector_did_not_run() -> None:
    """A skipped detection frame must never reuse a previous monster target."""

    output = build_monitoring_output(
        frame_index=1,
        own_player=_own_player(),
        monster_distances=[],
        entity_detection_count=0,
        monster_detection_count=0,
        detector_ran=False,
        attack_range_pixels=35.0,
    )

    assert output["detector_ran"] is False
    assert output["monster_count"] == 0
    assert output["nearest_monster_feet"] is None
    assert output["is_within_attack_range"] is False
