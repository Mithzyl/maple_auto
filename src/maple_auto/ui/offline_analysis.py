"""Run reusable offline entity analysis independently of the PyQt event loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from maple_auto.inference import (
    EntityDetection,
    Yolo26EntityDetector,
    suppress_duplicate_entity_detections,
)
from maple_auto.offline_image_inference import render_entity_detections
from maple_auto.tracking import OwnPlayerObservation, OwnPlayerTracker, TrackerConfig
from maple_auto.tracking.own_player import draw_observation
from maple_auto.ui.offline_media import OfflineMediaConfiguration, OfflineMediaReader


class EntityDetector(Protocol):
    """Describe the detector operation required by the offline UI runner."""

    def detect(self, frame_bgr: np.ndarray) -> list[EntityDetection]:
        """Return normalized entity detections for one BGR frame."""


@dataclass(frozen=True, slots=True)
class EntityModelConfiguration:
    """Configure model inference and optional own-player identity templates."""

    model_path: Path
    template_paths: tuple[Path, ...] = ()
    confidence_threshold: float = 0.35
    image_size: int = 640
    duplicate_iou_threshold: float = 0.7
    device: str | None = None

    def validate(self) -> None:
        """Reject missing files and invalid numeric values before model loading."""

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model weights do not exist: {self.model_path}")
        for template_path in self.template_paths:
            if not template_path.is_file():
                raise FileNotFoundError(
                    f"Own-player template does not exist: {template_path}"
                )
        if not 0.0 < self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0, 1]")
        if self.image_size < 128 or self.image_size > 2048:
            raise ValueError("image_size must be between 128 and 2048")
        if not 0.0 < self.duplicate_iou_threshold <= 1.0:
            raise ValueError("duplicate_iou_threshold must be in (0, 1]")
        if self.device is not None and not self.device.strip():
            raise ValueError("device must be omitted or contain a device name")


@dataclass(frozen=True, slots=True)
class OfflineAnalysisConfiguration:
    """Combine one media source with one entity and identity model setup."""

    media: OfflineMediaConfiguration
    model: EntityModelConfiguration

    def validate(self) -> None:
        """Validate every local input before constructing expensive model objects."""

        self.media.validate()
        self.model.validate()


@dataclass(frozen=True, slots=True)
class OfflineAnalysisResult:
    """Carry one current-frame analysis result ready for desktop presentation."""

    frame_index: int
    source_label: str
    detections: tuple[EntityDetection, ...]
    own_player: OwnPlayerObservation | None
    rendered_frame_bgr: np.ndarray


@dataclass(frozen=True, slots=True)
class OfflineAnalysisSummary:
    """Report how many frames completed and whether cancellation ended the run."""

    processed_frame_count: int
    estimated_frame_count: int | None
    cancelled: bool


DetectorFactory = Callable[[EntityModelConfiguration], EntityDetector]


class OfflineAnalysisRunner:
    """Analyze local frames sequentially while exposing progress and cancellation hooks."""

    def __init__(self, detector_factory: DetectorFactory | None = None) -> None:
        """Use an injected detector factory for tests or the project YOLO detector."""

        self.detector_factory = detector_factory or _build_yolo_detector

    def run(
        self,
        configuration: OfflineAnalysisConfiguration,
        *,
        on_result: Callable[[OfflineAnalysisResult], None],
        cancel_requested: Callable[[], bool] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> OfflineAnalysisSummary:
        """Emit current-frame results until input ends or cancellation is requested.

        Validation failures and detector errors propagate to the caller. No output
        files are written. The supplied result callback runs on the calling thread,
        allowing the Qt adapter to forward immutable result objects through signals.
        """

        configuration.validate()
        is_cancelled = cancel_requested or (lambda: False)
        report_status = on_status or (lambda _: None)
        media_reader = OfflineMediaReader(configuration.media)
        estimated_frame_count = media_reader.estimate_frame_count()
        if is_cancelled():
            return OfflineAnalysisSummary(0, estimated_frame_count, True)

        report_status("loading_model")
        own_player_tracker = self._build_own_player_tracker(configuration.model)
        detector = self.detector_factory(configuration.model)
        processed_frame_count = 0
        report_status("analysing")
        for offline_frame in media_reader.read_frames(cancel_requested=is_cancelled):
            if is_cancelled():
                break
            raw_detections = detector.detect(offline_frame.frame_bgr)
            detections = suppress_duplicate_entity_detections(
                raw_detections,
                iou_threshold=configuration.model.duplicate_iou_threshold,
            )
            own_player = (
                own_player_tracker.update(offline_frame.frame_bgr)
                if own_player_tracker is not None
                else None
            )
            rendered_frame = render_entity_detections(
                offline_frame.frame_bgr,
                detections,
            )
            if own_player is not None:
                rendered_frame = draw_observation(rendered_frame, own_player)
            on_result(
                OfflineAnalysisResult(
                    frame_index=offline_frame.frame_index,
                    source_label=offline_frame.source_label,
                    detections=tuple(detections),
                    own_player=own_player,
                    rendered_frame_bgr=rendered_frame,
                )
            )
            processed_frame_count += 1
        cancelled = is_cancelled()
        report_status("cancelled" if cancelled else "completed")
        return OfflineAnalysisSummary(
            processed_frame_count=processed_frame_count,
            estimated_frame_count=estimated_frame_count,
            cancelled=cancelled,
        )

    @staticmethod
    def _build_own_player_tracker(
        model_configuration: EntityModelConfiguration,
    ) -> OwnPlayerTracker | None:
        """Load optional templates only when own-player overlay was configured."""

        if not model_configuration.template_paths:
            return None
        return OwnPlayerTracker.from_template_paths(
            model_configuration.template_paths,
            TrackerConfig(),
        )


def _build_yolo_detector(
    model_configuration: EntityModelConfiguration,
) -> Yolo26EntityDetector:
    """Construct the project detector from a validated desktop configuration."""

    return Yolo26EntityDetector(
        model_configuration.model_path,
        confidence_threshold=model_configuration.confidence_threshold,
        image_size=model_configuration.image_size,
        device=model_configuration.device,
    )
