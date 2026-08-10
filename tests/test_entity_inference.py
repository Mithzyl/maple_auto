"""Tests for normalized entity coordinates and nearest-monster selection."""

import numpy as np

from maple_auto.inference.entities import (
    EntityDetection,
    calculate_monster_detection_distances,
    find_nearest_monster,
    suppress_duplicate_entity_detections,
)
from maple_auto.tracking import BoundingBox, OwnPlayerObservation, TrackStatus


def _own_player_at(left: int, top: int, right: int, bottom: int) -> OwnPlayerObservation:
    """Create a measured own-player observation for target-selection tests."""

    return OwnPlayerObservation(
        status=TrackStatus.TRACKED,
        bounding_box=BoundingBox(left, top, right, bottom),
        confidence=1.0,
        missed_frames=0,
        mask=None,
    )


def test_nearest_monster_uses_feet_and_excludes_generic_players() -> None:
    """A player candidate must not compete with actual monster targets."""

    detections = [
        EntityDetection(3, "player", 0.99, BoundingBox(50, 45, 60, 65)),
        EntityDetection(2, "player_character", 0.99, BoundingBox(51, 45, 61, 65)),
        EntityDetection(0, "green_mushroom", 0.9, BoundingBox(70, 50, 90, 70)),
        EntityDetection(1, "horny_mushroom", 0.9, BoundingBox(100, 20, 120, 40)),
    ]

    target = find_nearest_monster(detections, _own_player_at(40, 40, 60, 70))

    assert target is not None
    assert target.detection.class_name == "green_mushroom"
    assert np.isclose(target.weighted_distance_pixels, 30.0)


def test_detection_distances_report_components_without_track_identity() -> None:
    """Stateless distances must expose current-frame horizontal and vertical values."""

    detections = [
        EntityDetection(0, "monster", 0.8, BoundingBox(70, 40, 90, 70)),
        EntityDetection(1, "player", 0.99, BoundingBox(45, 40, 65, 70)),
    ]

    distances = calculate_monster_detection_distances(
        detections,
        _own_player_at(40, 40, 60, 70),
    )

    assert len(distances) == 1
    assert distances[0].detection.class_name == "monster"
    assert distances[0].horizontal_distance_pixels == 30.0
    assert distances[0].vertical_distance_pixels == 0.0
    assert distances[0].weighted_distance_pixels == 30.0


def test_duplicate_suppression_is_class_aware_and_keeps_highest_confidence() -> None:
    """Highly overlapping same-class boxes must not create duplicate distance targets."""

    detections = [
        EntityDetection(0, "monster", 0.9, BoundingBox(10, 10, 50, 50)),
        EntityDetection(0, "monster", 0.7, BoundingBox(11, 11, 51, 51)),
        EntityDetection(0, "monster", 0.8, BoundingBox(80, 10, 120, 50)),
        EntityDetection(1, "player", 0.95, BoundingBox(11, 11, 51, 51)),
    ]

    filtered = suppress_duplicate_entity_detections(detections, iou_threshold=0.7)

    assert [(item.class_name, item.confidence) for item in filtered] == [
        ("player", 0.95),
        ("monster", 0.9),
        ("monster", 0.8),
    ]


def test_nearest_monster_returns_none_without_own_player_identity() -> None:
    """Target selection must stop when the own-player identity is not available."""

    own_player = OwnPlayerObservation(
        status=TrackStatus.LOST,
        bounding_box=None,
        confidence=0.0,
        missed_frames=20,
        mask=None,
    )
    detection = EntityDetection(0, "green_mushroom", 0.8, BoundingBox(1, 1, 10, 10))

    assert find_nearest_monster([detection], own_player) is None


def test_vertical_distance_weight_penalizes_other_platforms() -> None:
    """A horizontally close but vertically distant monster should lose by default."""

    detections = [
        EntityDetection(0, "green_mushroom", 0.8, BoundingBox(42, 0, 58, 20)),
        EntityDetection(1, "horny_mushroom", 0.8, BoundingBox(75, 45, 91, 65)),
    ]

    target = find_nearest_monster(detections, _own_player_at(42, 45, 58, 65))

    assert target is not None
    assert target.detection.class_name == "horny_mushroom"
