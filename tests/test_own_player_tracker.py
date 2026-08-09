"""Tests for own-player identity locking, motion, and bounded occlusion handling."""

import cv2
import numpy as np

from maple_auto.tracking import OwnPlayerTracker, TrackStatus, TrackerConfig


def _make_template() -> np.ndarray:
    """Create a small BGRA player-like pattern with transparent corners."""

    template = np.zeros((14, 10, 4), dtype=np.uint8)
    cv2.circle(template, (5, 4), 3, (20, 170, 240, 255), -1)
    cv2.rectangle(template, (2, 7), (8, 13), (220, 60, 40, 255), -1)
    cv2.line(template, (2, 9), (8, 9), (255, 255, 255, 255), 1)
    return template


def _place_template(frame: np.ndarray, template: np.ndarray, left: int, top: int) -> None:
    """Alpha-composite the synthetic player template into a test frame."""

    height, width = template.shape[:2]
    destination = frame[top : top + height, left : left + width]
    alpha = template[:, :, 3:4].astype(np.float32) / 255.0
    destination[:] = (
        template[:, :, :3].astype(np.float32) * alpha + destination.astype(np.float32) * (1 - alpha)
    ).astype(np.uint8)


def _make_tracker(maximum_missed_frames: int = 1) -> OwnPlayerTracker:
    """Construct a deterministic single-scale tracker for synthetic frames."""

    return OwnPlayerTracker(
        [_make_template()],
        TrackerConfig(
            match_threshold=0.95,
            reacquire_threshold=0.98,
            search_margin_pixels=12,
            maximum_missed_frames=maximum_missed_frames,
            velocity_smoothing=0.0,
            template_scales=(1.0,),
            use_grabcut_segmentation=False,
        ),
    )


def test_tracker_follows_motion_and_returns_feet_point() -> None:
    """Exact template motion should remain measured and update the bottom-center point."""

    template = _make_template()
    tracker = _make_tracker()
    first_frame = np.full((80, 100, 3), 35, dtype=np.uint8)
    second_frame = first_frame.copy()
    _place_template(first_frame, template, 20, 30)
    _place_template(second_frame, template, 25, 32)

    first = tracker.update(first_frame)
    second = tracker.update(second_frame)

    assert first.status is TrackStatus.TRACKED
    assert second.status is TrackStatus.TRACKED
    assert second.bounding_box is not None
    assert second.bounding_box.left == 27
    assert second.feet == (30.5, 46.0)


def test_tracker_predicts_short_occlusion_then_marks_identity_lost() -> None:
    """One missed frame should predict motion, while a longer miss should clear identity."""

    template = _make_template()
    tracker = _make_tracker(maximum_missed_frames=1)
    visible_frame = np.full((80, 100, 3), 35, dtype=np.uint8)
    hidden_frame = np.full((80, 100, 3), 35, dtype=np.uint8)
    _place_template(visible_frame, template, 20, 30)

    tracked = tracker.update(visible_frame)
    predicted = tracker.update(hidden_frame)
    lost = tracker.update(hidden_frame)

    assert tracked.status is TrackStatus.TRACKED
    assert predicted.status is TrackStatus.PREDICTED
    assert predicted.bounding_box is not None
    assert lost.status is TrackStatus.LOST
    assert lost.bounding_box is None


def test_tracker_does_not_jump_to_identical_distant_player_during_local_search() -> None:
    """A distant look-alike outside the predicted search window must not steal identity."""

    template = _make_template()
    tracker = _make_tracker(maximum_missed_frames=2)
    first_frame = np.full((80, 140, 3), 35, dtype=np.uint8)
    overlap_frame = first_frame.copy()
    _place_template(first_frame, template, 20, 30)
    _place_template(overlap_frame, template, 24, 30)
    _place_template(overlap_frame, template, 110, 30)

    tracker.update(first_frame)
    observation = tracker.update(overlap_frame)

    assert observation.status is TrackStatus.TRACKED
    assert observation.bounding_box is not None
    assert observation.bounding_box.left == 26
