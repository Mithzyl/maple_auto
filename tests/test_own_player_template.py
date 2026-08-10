"""Tests for extracting transparent own-player templates from screenshots."""

import cv2
import numpy as np
import pytest

from maple_auto.tracking import BoundingBox
from maple_auto.tracking.own_player_template import extract_own_player_template


def test_extract_own_player_template_isolates_selected_foreground() -> None:
    """A contrasting player selection should become a tight BGRA template."""

    frame = np.full((80, 100, 3), (45, 55, 65), dtype=np.uint8)
    cv2.circle(frame, (50, 30), 8, (20, 180, 240), -1)
    cv2.rectangle(frame, (42, 38), (58, 62), (220, 60, 40), -1)

    template = extract_own_player_template(
        frame,
        BoundingBox(39, 20, 62, 65),
    )

    assert template.ndim == 3
    assert template.shape[2] == 4
    assert np.count_nonzero(template[:, :, 3]) > 100
    assert np.count_nonzero(template[:, :, 3] == 0) > 0
    assert template.shape[0] <= 45
    assert template.shape[1] <= 23


def test_extract_own_player_template_rejects_box_outside_frame() -> None:
    """Selection coordinates outside the screenshot must fail before segmentation."""

    frame = np.zeros((40, 50, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="inside the frame"):
        extract_own_player_template(
            frame,
            BoundingBox(-1, 0, 20, 20),
        )
