"""Maintain stable monster trajectories between intermittent detector results.

The entity detector produces independent boxes for each processed frame. This
module associates same-class boxes by predicted feet position, advances tracks
during skipped detector frames, and expires identities after a bounded gap. It
does not decide platform reachability or send game input.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from .own_player import BoundingBox, OwnPlayerObservation, TrackStatus


class MonsterDetection(Protocol):
    """Describe the detection fields required by the monster tracker."""

    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox
    mask: np.ndarray | None


@dataclass(frozen=True, slots=True)
class MonsterTrackerConfig:
    """Configure association distance, prediction lifetime, and trajectory history."""

    maximum_association_distance_pixels: float = 120.0
    maximum_missed_frames: int = 6
    velocity_smoothing: float = 0.65
    trajectory_history_size: int = 30
    excluded_class_names: frozenset[str] = frozenset(
        {"player", "player_character"}
    )

    def validate(self) -> None:
        """Reject values that would make association or expiry unbounded."""

        if not 0.0 < self.maximum_association_distance_pixels <= 4096.0:
            raise ValueError(
                "maximum_association_distance_pixels must be in (0, 4096]"
            )
        if self.maximum_missed_frames < 0 or self.maximum_missed_frames > 10_000:
            raise ValueError("maximum_missed_frames must be between 0 and 10000")
        if not 0.0 <= self.velocity_smoothing < 1.0:
            raise ValueError("velocity_smoothing must be in [0, 1)")
        if self.trajectory_history_size < 2 or self.trajectory_history_size > 10_000:
            raise ValueError("trajectory_history_size must be between 2 and 10000")


@dataclass(frozen=True, slots=True)
class MonsterTrackObservation:
    """Expose one monster identity, current position, and recent feet trajectory."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox
    status: TrackStatus
    missed_frames: int
    mask: np.ndarray | None
    trajectory_feet: tuple[tuple[float, float], ...]

    @property
    def feet(self) -> tuple[float, float]:
        """Return the tracked monster's current bottom-center point."""

        return self.bounding_box.feet


@dataclass(frozen=True, slots=True)
class TrackedMonsterDistance:
    """Pair one monster track with horizontal, vertical, and weighted distance."""

    track: MonsterTrackObservation
    horizontal_distance_pixels: float
    vertical_distance_pixels: float
    weighted_distance_pixels: float


@dataclass(slots=True)
class _MonsterTrackState:
    """Store mutable association and velocity state for one monster identity."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox
    mask: np.ndarray | None
    velocity_pixels_per_frame: np.ndarray
    last_measured_feet: np.ndarray
    last_measured_frame_index: int
    missed_frames: int
    status: TrackStatus
    trajectory_feet: deque[tuple[float, float]] = field(default_factory=deque)


class MonsterTracker:
    """Assign stable IDs to monster detections and predict bounded detection gaps."""

    def __init__(self, config: MonsterTrackerConfig | None = None) -> None:
        """Create an empty tracker and validate its association limits."""

        self.config = config or MonsterTrackerConfig()
        self.config.validate()
        self._tracks: dict[int, _MonsterTrackState] = {}
        self._next_track_id = 1
        self._last_frame_index: int | None = None

    def reset(self) -> None:
        """Clear all monster identities before processing a different scene."""

        self._tracks.clear()
        self._next_track_id = 1
        self._last_frame_index = None

    def update(
        self,
        detections: Sequence[MonsterDetection] | None,
        *,
        frame_index: int,
    ) -> list[MonsterTrackObservation]:
        """Associate a detector result or predict tracks for one frame.

        ``detections=None`` means the detector intentionally did not run on this
        frame. An empty sequence means it ran but found no entities; both advance
        existing tracks using velocity. Frame indices must be non-negative and
        strictly increasing so velocity and expiry remain well defined.
        """

        frame_delta = self._validate_and_measure_frame_delta(frame_index)
        self._predict_existing_boxes(frame_delta)
        monster_detections = (
            [] if detections is None else self._filter_monster_detections(detections)
        )
        matched_detection_by_track = self._associate_detections(monster_detections)
        matched_detection_indexes = set(matched_detection_by_track.values())

        for track_id, state in list(self._tracks.items()):
            detection_index = matched_detection_by_track.get(track_id)
            if detection_index is None:
                state.missed_frames += frame_delta
                state.status = TrackStatus.PREDICTED
                state.mask = None
                state.trajectory_feet.append(state.bounding_box.feet)
                if state.missed_frames > self.config.maximum_missed_frames:
                    del self._tracks[track_id]
                continue
            self._apply_detection(
                state,
                monster_detections[detection_index],
                frame_index,
            )

        for detection_index, detection in enumerate(monster_detections):
            if detection_index not in matched_detection_indexes:
                self._create_track(detection, frame_index)

        self._last_frame_index = frame_index
        return [
            self._observation_from_state(self._tracks[track_id])
            for track_id in sorted(self._tracks)
        ]

    def _validate_and_measure_frame_delta(self, frame_index: int) -> int:
        """Validate chronological input and return elapsed frames since update."""

        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if self._last_frame_index is None:
            return 1
        if frame_index <= self._last_frame_index:
            raise ValueError("frame_index must increase strictly")
        return frame_index - self._last_frame_index

    def _predict_existing_boxes(self, frame_delta: int) -> None:
        """Advance every live track using its smoothed per-frame velocity."""

        for state in self._tracks.values():
            offset = state.velocity_pixels_per_frame * frame_delta
            state.bounding_box = _shift_bounding_box(
                state.bounding_box,
                float(offset[0]),
                float(offset[1]),
            )

    def _filter_monster_detections(
        self,
        detections: Sequence[MonsterDetection],
    ) -> list[MonsterDetection]:
        """Remove generic player detections before monster association."""

        return [
            detection
            for detection in detections
            if detection.class_name not in self.config.excluded_class_names
        ]

    def _associate_detections(
        self,
        detections: Sequence[MonsterDetection],
    ) -> dict[int, int]:
        """Greedily pair nearest same-class tracks and detections one-to-one."""

        candidates: list[tuple[float, int, int]] = []
        for track_id, state in self._tracks.items():
            predicted_feet = np.asarray(state.bounding_box.feet, dtype=np.float32)
            for detection_index, detection in enumerate(detections):
                if detection.class_name != state.class_name:
                    continue
                distance = float(
                    np.linalg.norm(
                        np.asarray(detection.bounding_box.feet, dtype=np.float32)
                        - predicted_feet
                    )
                )
                if distance <= self.config.maximum_association_distance_pixels:
                    candidates.append((distance, track_id, detection_index))

        matched_detection_by_track: dict[int, int] = {}
        matched_detection_indexes: set[int] = set()
        for _, track_id, detection_index in sorted(candidates):
            if (
                track_id in matched_detection_by_track
                or detection_index in matched_detection_indexes
            ):
                continue
            matched_detection_by_track[track_id] = detection_index
            matched_detection_indexes.add(detection_index)
        return matched_detection_by_track

    def _apply_detection(
        self,
        state: _MonsterTrackState,
        detection: MonsterDetection,
        frame_index: int,
    ) -> None:
        """Update one matched track with measured position and velocity."""

        measured_feet = np.asarray(detection.bounding_box.feet, dtype=np.float32)
        measured_frame_delta = frame_index - state.last_measured_frame_index
        measured_velocity = (
            measured_feet - state.last_measured_feet
        ) / measured_frame_delta
        smoothing = self.config.velocity_smoothing
        state.velocity_pixels_per_frame = (
            smoothing * state.velocity_pixels_per_frame
            + (1.0 - smoothing) * measured_velocity
        )
        state.class_id = detection.class_id
        state.confidence = detection.confidence
        state.bounding_box = detection.bounding_box
        state.mask = detection.mask
        state.last_measured_feet = measured_feet
        state.last_measured_frame_index = frame_index
        state.missed_frames = 0
        state.status = TrackStatus.TRACKED
        state.trajectory_feet.append(detection.bounding_box.feet)

    def _create_track(
        self,
        detection: MonsterDetection,
        frame_index: int,
    ) -> None:
        """Start a new measured identity for one unmatched monster detection."""

        trajectory = deque(maxlen=self.config.trajectory_history_size)
        trajectory.append(detection.bounding_box.feet)
        state = _MonsterTrackState(
            track_id=self._next_track_id,
            class_id=detection.class_id,
            class_name=detection.class_name,
            confidence=detection.confidence,
            bounding_box=detection.bounding_box,
            mask=detection.mask,
            velocity_pixels_per_frame=np.zeros(2, dtype=np.float32),
            last_measured_feet=np.asarray(detection.bounding_box.feet, dtype=np.float32),
            last_measured_frame_index=frame_index,
            missed_frames=0,
            status=TrackStatus.TRACKED,
            trajectory_feet=trajectory,
        )
        self._tracks[state.track_id] = state
        self._next_track_id += 1

    @staticmethod
    def _observation_from_state(
        state: _MonsterTrackState,
    ) -> MonsterTrackObservation:
        """Freeze mutable internal track state for callers and output."""

        return MonsterTrackObservation(
            track_id=state.track_id,
            class_id=state.class_id,
            class_name=state.class_name,
            confidence=state.confidence,
            bounding_box=state.bounding_box,
            status=state.status,
            missed_frames=state.missed_frames,
            mask=state.mask,
            trajectory_feet=tuple(state.trajectory_feet),
        )


def calculate_monster_distances(
    monster_tracks: Sequence[MonsterTrackObservation],
    own_player: OwnPlayerObservation,
    *,
    vertical_distance_weight: float = 1.5,
) -> list[TrackedMonsterDistance]:
    """Return every tracked monster's feet-point distance from the own player.

    Results are sorted by weighted distance. Vertical displacement is weighted
    more heavily as a temporary heuristic; it does not prove that two entities
    occupy the same platform.
    """

    if vertical_distance_weight <= 0:
        raise ValueError("vertical_distance_weight must be positive")
    if own_player.feet is None:
        return []
    player_x, player_y = own_player.feet
    distances: list[TrackedMonsterDistance] = []
    for track in monster_tracks:
        monster_x, monster_y = track.feet
        horizontal_distance = abs(monster_x - player_x)
        vertical_distance = abs(monster_y - player_y)
        weighted_distance = float(
            np.hypot(
                horizontal_distance,
                vertical_distance * vertical_distance_weight,
            )
        )
        distances.append(
            TrackedMonsterDistance(
                track=track,
                horizontal_distance_pixels=float(horizontal_distance),
                vertical_distance_pixels=float(vertical_distance),
                weighted_distance_pixels=weighted_distance,
            )
        )
    return sorted(distances, key=lambda item: item.weighted_distance_pixels)


def _shift_bounding_box(
    bounding_box: BoundingBox,
    offset_x: float,
    offset_y: float,
) -> BoundingBox:
    """Translate a box by rounded pixel offsets for motion prediction."""

    rounded_x = int(round(offset_x))
    rounded_y = int(round(offset_y))
    return BoundingBox(
        bounding_box.left + rounded_x,
        bounding_box.top + rounded_y,
        bounding_box.right + rounded_x,
        bounding_box.bottom + rounded_y,
    )
