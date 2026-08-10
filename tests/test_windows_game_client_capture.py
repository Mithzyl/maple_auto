from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from maple_auto.capture.game_frame import CapturedGameFrame
from maple_auto.capture.windows_game_client import (
    ClientAreaGeometry,
    GameWindowLookupError,
    VisibleWindowCandidate,
    capture_windows_game_client,
    select_game_window_candidate,
)


def test_select_game_window_candidate_matches_title_and_process() -> None:
    candidates = (
        VisibleWindowCandidate(100, 10, "WeGame", "browser"),
        VisibleWindowCandidate(200, 20, "冒险岛怀旧服", "Maplestory_Classic"),
    )

    selected = select_game_window_candidate(
        candidates,
        title_contains="冒险岛",
        process_name_contains="maplestory_classic",
    )

    assert selected.window_handle == 200


def test_select_game_window_candidate_rejects_missing_or_ambiguous_match() -> None:
    candidates = (
        VisibleWindowCandidate(200, 20, "冒险岛怀旧服", "Maplestory_Classic"),
        VisibleWindowCandidate(300, 30, "冒险岛怀旧服 - 2", "Maplestory_Classic"),
    )

    with pytest.raises(GameWindowLookupError, match="multiple"):
        select_game_window_candidate(
            candidates,
            title_contains="冒险岛",
            process_name_contains="Maplestory_Classic",
        )
    with pytest.raises(GameWindowLookupError, match="no visible window"):
        select_game_window_candidate(
            candidates,
            title_contains="不存在",
            process_name_contains=None,
        )


def test_captured_game_frame_rejects_invalid_image_shape() -> None:
    with pytest.raises(ValueError, match="three-channel BGR"):
        CapturedGameFrame(
            image_bgr=np.zeros((10, 10), dtype=np.uint8),
            captured_at=datetime.now().astimezone(),
            source_kind="windows_client",
            client_width_pixels=10,
            client_height_pixels=10,
            screen_origin_x_pixels=0,
            screen_origin_y_pixels=0,
            content_scale=1.0,
        )


def test_capture_windows_game_client_returns_owned_bgr_frame(monkeypatch) -> None:
    geometry = ClientAreaGeometry(
        window_handle=200,
        process_id=20,
        window_title="冒险岛怀旧服",
        process_name="Maplestory_Classic",
        screen_left_pixels=100,
        screen_top_pixels=200,
        client_width_pixels=4,
        client_height_pixels=3,
        dpi=144,
        is_foreground=True,
        is_minimized=False,
    )
    source_bgra = np.zeros((3, 4, 4), dtype=np.uint8)
    source_bgra[:, :, 0] = 11
    source_bgra[:, :, 1] = 22
    source_bgra[:, :, 2] = 33
    source_bgra[:, :, 3] = 255

    class FakeScreenCapture:
        def grab(self, monitor: dict[str, int]) -> np.ndarray:
            assert monitor == {"left": 100, "top": 200, "width": 4, "height": 3}
            return source_bgra

    monkeypatch.setattr(
        "maple_auto.capture.windows_game_client.get_windows_client_geometry",
        lambda _candidate: geometry,
    )

    frame = capture_windows_game_client(
        VisibleWindowCandidate(200, 20, "冒险岛怀旧服", "Maplestory_Classic"),
        screen_capture=FakeScreenCapture(),
    )
    source_bgra[:, :, :3] = 0

    assert frame.image_bgr.shape == (3, 4, 3)
    assert frame.image_bgr[0, 0].tolist() == [11, 22, 33]
    assert frame.client_width_pixels == 4
    assert frame.client_height_pixels == 3
    assert frame.content_scale == pytest.approx(1.5)
    assert frame.window_title == "冒险岛怀旧服"


def test_capture_windows_game_client_rejects_minimized_window(monkeypatch) -> None:
    minimized_geometry = ClientAreaGeometry(
        window_handle=200,
        process_id=20,
        window_title="冒险岛怀旧服",
        process_name="Maplestory_Classic",
        screen_left_pixels=0,
        screen_top_pixels=0,
        client_width_pixels=1280,
        client_height_pixels=720,
        dpi=96,
        is_foreground=False,
        is_minimized=True,
    )
    monkeypatch.setattr(
        "maple_auto.capture.windows_game_client.get_windows_client_geometry",
        lambda _candidate: minimized_geometry,
    )

    with pytest.raises(RuntimeError, match="minimized"):
        capture_windows_game_client(
            VisibleWindowCandidate(200, 20, "冒险岛怀旧服", "Maplestory_Classic"),
            screen_capture=object(),
        )


def test_capture_windows_game_client_rejects_background_window(monkeypatch) -> None:
    background_geometry = ClientAreaGeometry(
        window_handle=200,
        process_id=20,
        window_title="冒险岛怀旧服",
        process_name="Maplestory_Classic",
        screen_left_pixels=0,
        screen_top_pixels=0,
        client_width_pixels=1280,
        client_height_pixels=720,
        dpi=96,
        is_foreground=False,
        is_minimized=False,
    )
    monkeypatch.setattr(
        "maple_auto.capture.windows_game_client.get_windows_client_geometry",
        lambda _candidate: background_geometry,
    )

    with pytest.raises(RuntimeError, match="foreground"):
        capture_windows_game_client(
            VisibleWindowCandidate(200, 20, "冒险岛怀旧服", "Maplestory_Classic"),
            screen_capture=object(),
        )
