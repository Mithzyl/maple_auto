"""Read bounded saved images, image directories, and videos for desktop analysis."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np


MAXIMUM_OFFLINE_FRAMES = 10_000
SUPPORTED_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})


class OfflineMediaKind(str, Enum):
    """Identify the bounded media source selected in the phase 1 desktop UI."""

    IMAGE = "image"
    IMAGE_DIRECTORY = "image_directory"
    VIDEO = "video"


@dataclass(frozen=True, slots=True)
class OfflineMediaConfiguration:
    """Configure one local media source and its maximum decoded frame count."""

    kind: OfflineMediaKind
    source_path: Path
    maximum_frames: int = 0

    def validate(self) -> None:
        """Reject missing, mismatched, or unbounded media before worker startup."""

        if self.maximum_frames < 0 or self.maximum_frames > MAXIMUM_OFFLINE_FRAMES:
            raise ValueError(
                f"maximum_frames must be between 0 and {MAXIMUM_OFFLINE_FRAMES}"
            )
        if not self.source_path.exists():
            raise FileNotFoundError(
                f"Offline media source does not exist: {self.source_path}"
            )
        if self.kind is OfflineMediaKind.IMAGE_DIRECTORY:
            if not self.source_path.is_dir():
                raise ValueError(
                    f"Offline image directory is not a directory: {self.source_path}"
                )
            if not _list_image_paths(self.source_path):
                raise ValueError(
                    f"Offline image directory contains no supported images: "
                    f"{self.source_path}"
                )
        elif not self.source_path.is_file():
            raise ValueError(f"Offline media source is not a file: {self.source_path}")


@dataclass(frozen=True, slots=True)
class OfflineFrame:
    """Carry one decoded BGR frame and its deterministic source description."""

    frame_index: int
    source_label: str
    frame_bgr: np.ndarray


class OfflineMediaReader:
    """Decode a configured local source incrementally without buffering all frames."""

    def __init__(self, configuration: OfflineMediaConfiguration) -> None:
        """Store a validated-on-use configuration for repeatable frame iteration."""

        self.configuration = configuration

    def estimate_frame_count(self) -> int | None:
        """Return a bounded frame estimate, or ``None`` when video metadata is absent."""

        self.configuration.validate()
        if self.configuration.kind is OfflineMediaKind.IMAGE:
            return 1
        if self.configuration.kind is OfflineMediaKind.IMAGE_DIRECTORY:
            image_count = len(_list_image_paths(self.configuration.source_path))
            return self._apply_frame_limit(image_count)

        video_capture = cv2.VideoCapture(str(self.configuration.source_path))
        try:
            if not video_capture.isOpened():
                raise ValueError(
                    f"Could not open offline video: {self.configuration.source_path}"
                )
            reported_frame_count = int(
                round(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
            )
        finally:
            video_capture.release()
        if reported_frame_count <= 0:
            return None
        return self._apply_frame_limit(reported_frame_count)

    def read_frames(
        self,
        *,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> Iterator[OfflineFrame]:
        """Yield decoded frames until the source ends, its limit is reached, or cancelled."""

        self.configuration.validate()
        is_cancelled = cancel_requested or (lambda: False)
        if self.configuration.kind is OfflineMediaKind.IMAGE:
            if is_cancelled():
                return
            yield self._decode_image(self.configuration.source_path, 0)
            return
        if self.configuration.kind is OfflineMediaKind.IMAGE_DIRECTORY:
            image_paths = _list_image_paths(self.configuration.source_path)
            for frame_index, image_path in enumerate(image_paths):
                if self._frame_limit_reached(frame_index) or is_cancelled():
                    return
                yield self._decode_image(image_path, frame_index)
            return
        yield from self._read_video_frames(is_cancelled)

    def _read_video_frames(
        self,
        cancel_requested: Callable[[], bool],
    ) -> Iterator[OfflineFrame]:
        """Yield one video frame at a time and always release the OpenCV handle."""

        video_capture = cv2.VideoCapture(str(self.configuration.source_path))
        if not video_capture.isOpened():
            video_capture.release()
            raise ValueError(
                f"Could not open offline video: {self.configuration.source_path}"
            )
        frame_index = 0
        try:
            while not self._frame_limit_reached(frame_index) and not cancel_requested():
                decoded, frame_bgr = video_capture.read()
                if not decoded:
                    if frame_index == 0:
                        raise ValueError(
                            f"Could not decode any frames from offline video: "
                            f"{self.configuration.source_path}"
                        )
                    return
                yield OfflineFrame(
                    frame_index=frame_index,
                    source_label=(
                        f"{self.configuration.source_path.name}#{frame_index:06d}"
                    ),
                    frame_bgr=frame_bgr,
                )
                frame_index += 1
        finally:
            video_capture.release()

    def _decode_image(self, image_path: Path, frame_index: int) -> OfflineFrame:
        """Decode one image and report its path when OpenCV cannot read it."""

        frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError(f"Could not decode offline image: {image_path}")
        return OfflineFrame(
            frame_index=frame_index,
            source_label=image_path.name,
            frame_bgr=frame_bgr,
        )

    def _frame_limit_reached(self, frame_index: int) -> bool:
        """Return whether the configured or global safety limit has been reached."""

        effective_limit = (
            self.configuration.maximum_frames
            if self.configuration.maximum_frames > 0
            else MAXIMUM_OFFLINE_FRAMES
        )
        return frame_index >= effective_limit

    def _apply_frame_limit(self, available_frame_count: int) -> int:
        """Clamp a known source size to the configured nonzero frame limit."""

        if self.configuration.maximum_frames == 0:
            return min(available_frame_count, MAXIMUM_OFFLINE_FRAMES)
        return min(available_frame_count, self.configuration.maximum_frames)


def _list_image_paths(directory: Path) -> list[Path]:
    """Return supported direct child images in case-insensitive filename order."""

    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )
