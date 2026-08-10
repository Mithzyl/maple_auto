"""Capture game frames from saved images or platform-specific live sources."""

from .game_frame import CapturedGameFrame
from .windows_game_client import (
    ClientAreaGeometry,
    GameWindowLookupError,
    UnsupportedGameCapturePlatformError,
    VisibleWindowCandidate,
    capture_windows_game_client,
    enumerate_visible_windows,
    find_windows_game_client,
    get_windows_client_geometry,
    select_game_window_candidate,
)

__all__ = [
    "CapturedGameFrame",
    "ClientAreaGeometry",
    "GameWindowLookupError",
    "UnsupportedGameCapturePlatformError",
    "VisibleWindowCandidate",
    "capture_windows_game_client",
    "enumerate_visible_windows",
    "find_windows_game_client",
    "get_windows_client_geometry",
    "select_game_window_candidate",
]
