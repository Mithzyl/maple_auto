"""Extract transparent own-player templates from manually selected screenshots."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from maple_auto.tracking.own_player import BoundingBox


class OwnPlayerTemplateExtractionError(RuntimeError):
    """Report a selection that cannot produce a trustworthy visible template."""


def extract_own_player_template(
    frame_bgr: np.ndarray,
    selection_box: BoundingBox,
    *,
    grabcut_iterations: int = 5,
) -> np.ndarray:
    """Isolate a manually selected player and return a tight BGRA template.

    ``selection_box`` must contain only the character body and stay inside the
    screenshot. GrabCut estimates foreground within that box; failures and
    nearly empty/full masks raise ``OwnPlayerTemplateExtractionError`` rather
    than writing a template that would lock onto background pixels.
    """

    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must have shape HxWx3")
    if grabcut_iterations < 1 or grabcut_iterations > 20:
        raise ValueError("grabcut_iterations must be between 1 and 20")
    frame_height, frame_width = frame_bgr.shape[:2]
    if (
        selection_box.left < 0
        or selection_box.top < 0
        or selection_box.right > frame_width
        or selection_box.bottom > frame_height
        or selection_box.width < 3
        or selection_box.height < 3
    ):
        raise ValueError("selection_box must be a non-empty rectangle inside the frame")

    grabcut_mask = np.full(frame_bgr.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    selection_rectangle = (
        selection_box.left,
        selection_box.top,
        selection_box.width,
        selection_box.height,
    )
    try:
        cv2.grabCut(
            frame_bgr,
            grabcut_mask,
            selection_rectangle,
            background_model,
            foreground_model,
            grabcut_iterations,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error as error:
        raise OwnPlayerTemplateExtractionError(
            "GrabCut could not segment the selected own-player rectangle"
        ) from error

    foreground_mask = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    foreground_mask[: selection_box.top] = 0
    foreground_mask[selection_box.bottom :] = 0
    foreground_mask[:, : selection_box.left] = 0
    foreground_mask[:, selection_box.right :] = 0
    visible_pixel_count = int(np.count_nonzero(foreground_mask))
    selection_pixel_count = selection_box.width * selection_box.height
    visible_fraction = visible_pixel_count / selection_pixel_count
    if visible_pixel_count < 16 or not 0.01 <= visible_fraction <= 0.95:
        raise OwnPlayerTemplateExtractionError(
            "Selected own-player foreground is empty or still contains nearly all background"
        )

    foreground_points = cv2.findNonZero(foreground_mask)
    if foreground_points is None:
        raise OwnPlayerTemplateExtractionError("Selected own-player foreground is empty")
    left, top, width, height = cv2.boundingRect(foreground_points)
    cropped_bgr = frame_bgr[top : top + height, left : left + width]
    cropped_alpha = foreground_mask[top : top + height, left : left + width]
    return np.dstack((cropped_bgr, cropped_alpha))


def write_own_player_template(
    frame_bgr: np.ndarray,
    selection_box: BoundingBox,
    output_path: Path,
    *,
    grabcut_iterations: int = 5,
) -> Path:
    """Extract and write one BGRA own-player PNG, creating parent directories."""

    template = extract_own_player_template(
        frame_bgr,
        selection_box,
        grabcut_iterations=grabcut_iterations,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), template):
        raise OSError(f"Could not write own-player template: {output_path}")
    return output_path
