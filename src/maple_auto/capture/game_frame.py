"""Platform-neutral frame metadata for game-image analysis."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass(frozen=True, slots=True)
class CapturedGameFrame:
    """Carry an owned BGR client image and the geometry used to capture it."""

    image_bgr: np.ndarray
    captured_at: datetime
    source_kind: str
    client_width_pixels: int
    client_height_pixels: int
    screen_origin_x_pixels: int | None
    screen_origin_y_pixels: int | None
    content_scale: float
    window_title: str | None = None
    process_id: int | None = None
    process_name: str | None = None
    is_foreground: bool | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous image layouts and inconsistent client metadata."""

        if not isinstance(self.image_bgr, np.ndarray):
            raise TypeError("image_bgr must be a NumPy array")
        if self.image_bgr.ndim != 3 or self.image_bgr.shape[2] != 3:
            raise ValueError("image_bgr must be a three-channel BGR image")
        if self.image_bgr.dtype != np.uint8:
            raise ValueError("image_bgr must use uint8 pixels")
        if self.client_width_pixels <= 0 or self.client_height_pixels <= 0:
            raise ValueError("client dimensions must be positive")
        if self.image_bgr.shape[:2] != (
            self.client_height_pixels,
            self.client_width_pixels,
        ):
            raise ValueError("image dimensions must match the captured client dimensions")
        if self.content_scale <= 0.0:
            raise ValueError("content_scale must be positive")
        if self.captured_at.tzinfo is None:
            raise ValueError("captured_at must include timezone information")

    def to_metadata_dict(self) -> dict[str, object]:
        """Serialize capture metadata without including desktop image pixels."""

        return {
            "captured_at": self.captured_at.isoformat(),
            "source_kind": self.source_kind,
            "client_width_pixels": self.client_width_pixels,
            "client_height_pixels": self.client_height_pixels,
            "screen_origin_x_pixels": self.screen_origin_x_pixels,
            "screen_origin_y_pixels": self.screen_origin_y_pixels,
            "content_scale": self.content_scale,
            "window_title": self.window_title,
            "process_id": self.process_id,
            "process_name": self.process_name,
            "is_foreground": self.is_foreground,
        }
