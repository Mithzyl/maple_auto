"""Locate and capture a Windows game client without sending any input.

The Windows API is loaded lazily so saved-image analysis and unit tests remain
portable. Live capture uses the project's existing ``mss`` dependency and
therefore reads visible desktop pixels inside the current client rectangle.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Iterable

import mss
import numpy as np

from .game_frame import CapturedGameFrame


class UnsupportedGameCapturePlatformError(RuntimeError):
    """Report that live game-window capture was requested outside Windows."""


class GameWindowLookupError(RuntimeError):
    """Report a missing, ambiguous, or invalid game-window selection."""


@dataclass(frozen=True, slots=True)
class VisibleWindowCandidate:
    """Describe one visible top-level window without retaining native resources."""

    window_handle: int
    process_id: int
    window_title: str
    process_name: str | None


@dataclass(frozen=True, slots=True)
class ClientAreaGeometry:
    """Describe the current physical-pixel geometry of a Windows client area."""

    window_handle: int
    process_id: int
    window_title: str
    process_name: str | None
    screen_left_pixels: int
    screen_top_pixels: int
    client_width_pixels: int
    client_height_pixels: int
    dpi: int
    is_foreground: bool
    is_minimized: bool


def select_game_window_candidate(
    candidates: Iterable[VisibleWindowCandidate],
    *,
    title_contains: str,
    process_name_contains: str | None,
) -> VisibleWindowCandidate:
    """Return exactly one case-insensitive title/process match or fail explicitly."""

    normalized_title = title_contains.strip().casefold()
    normalized_process_name = (
        process_name_contains.strip().casefold() if process_name_contains else None
    )
    if not normalized_title:
        raise ValueError("title_contains must not be empty")
    matches = [
        candidate
        for candidate in candidates
        if normalized_title in candidate.window_title.casefold()
        and (
            normalized_process_name is None
            or (
                candidate.process_name is not None
                and normalized_process_name in candidate.process_name.casefold()
            )
        )
    ]
    if not matches:
        raise GameWindowLookupError(
            "no visible window matches "
            f"title={title_contains!r}, process={process_name_contains!r}"
        )
    if len(matches) > 1:
        matched_handles = [candidate.window_handle for candidate in matches]
        raise GameWindowLookupError(
            "multiple visible windows match "
            f"title={title_contains!r}, process={process_name_contains!r}: "
            f"handles={matched_handles}"
        )
    return matches[0]


def enumerate_visible_windows() -> tuple[VisibleWindowCandidate, ...]:
    """Enumerate visible titled Windows and resolve their executable base names."""

    user32, kernel32 = _load_windows_libraries()
    candidates: list[VisibleWindowCandidate] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]

    @callback_type
    def collect_window(window_handle: int, _parameter: int) -> bool:
        if not user32.IsWindowVisible(window_handle):
            return True
        title_length = user32.GetWindowTextLengthW(window_handle)
        if title_length <= 0:
            return True
        title_buffer = ctypes.create_unicode_buffer(title_length + 1)
        if user32.GetWindowTextW(window_handle, title_buffer, len(title_buffer)) <= 0:
            return True
        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window_handle, ctypes.byref(process_id))
        candidates.append(
            VisibleWindowCandidate(
                window_handle=int(window_handle),
                process_id=int(process_id.value),
                window_title=title_buffer.value,
                process_name=_read_process_name(kernel32, int(process_id.value)),
            )
        )
        return True

    if not user32.EnumWindows(collect_window, 0):
        error_code = ctypes.get_last_error()
        raise OSError(error_code, "EnumWindows failed")
    return tuple(candidates)


def find_windows_game_client(
    *,
    title_contains: str = "冒险岛怀旧服",
    process_name_contains: str | None = "Maplestory_Classic",
) -> VisibleWindowCandidate:
    """Locate one visible MapleStory window using stable title/process constraints."""

    return select_game_window_candidate(
        enumerate_visible_windows(),
        title_contains=title_contains,
        process_name_contains=process_name_contains,
    )


def get_windows_client_geometry(
    candidate: VisibleWindowCandidate,
) -> ClientAreaGeometry:
    """Resolve a window's current physical client rectangle, DPI, and focus state."""

    user32, _kernel32 = _load_windows_libraries()
    _enable_process_dpi_awareness(user32)
    window_handle = wintypes.HWND(candidate.window_handle)
    if not user32.IsWindow(window_handle):
        raise GameWindowLookupError(
            f"window handle is no longer valid: {candidate.window_handle}"
        )
    client_rectangle = wintypes.RECT()
    if not user32.GetClientRect(window_handle, ctypes.byref(client_rectangle)):
        error_code = ctypes.get_last_error()
        raise OSError(error_code, "GetClientRect failed")
    client_origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(window_handle, ctypes.byref(client_origin)):
        error_code = ctypes.get_last_error()
        raise OSError(error_code, "ClientToScreen failed")
    dpi = 96
    get_dpi_for_window = getattr(user32, "GetDpiForWindow", None)
    if get_dpi_for_window is not None:
        resolved_dpi = int(get_dpi_for_window(window_handle))
        if resolved_dpi > 0:
            dpi = resolved_dpi
    return ClientAreaGeometry(
        window_handle=candidate.window_handle,
        process_id=candidate.process_id,
        window_title=candidate.window_title,
        process_name=candidate.process_name,
        screen_left_pixels=int(client_origin.x),
        screen_top_pixels=int(client_origin.y),
        client_width_pixels=int(client_rectangle.right - client_rectangle.left),
        client_height_pixels=int(client_rectangle.bottom - client_rectangle.top),
        dpi=dpi,
        is_foreground=int(user32.GetForegroundWindow() or 0) == candidate.window_handle,
        is_minimized=bool(user32.IsIconic(window_handle)),
    )


def capture_windows_game_client(
    candidate: VisibleWindowCandidate,
    *,
    screen_capture: object | None = None,
) -> CapturedGameFrame:
    """Capture one owned BGR frame from the candidate's current client rectangle.

    The function refreshes geometry for every call, rejects minimized or empty
    clients, and never sends focus or keyboard input. An injected capture object
    is supported for deterministic tests; production calls create and close one
    ``mss`` session locally.
    """

    geometry = get_windows_client_geometry(candidate)
    if geometry.is_minimized:
        raise RuntimeError("cannot capture a minimized game window")
    if not geometry.is_foreground:
        raise RuntimeError(
            "cannot safely capture a background game window with desktop capture; "
            "bring the game client to the foreground first"
        )
    if geometry.client_width_pixels <= 0 or geometry.client_height_pixels <= 0:
        raise RuntimeError("cannot capture an empty game client area")
    monitor = {
        "left": geometry.screen_left_pixels,
        "top": geometry.screen_top_pixels,
        "width": geometry.client_width_pixels,
        "height": geometry.client_height_pixels,
    }
    if screen_capture is None:
        with mss.mss() as owned_screen_capture:
            raw_frame = owned_screen_capture.grab(monitor)
    else:
        grab = getattr(screen_capture, "grab", None)
        if not callable(grab):
            raise TypeError("screen_capture must provide a callable grab method")
        raw_frame = grab(monitor)
    frame_array = np.asarray(raw_frame, dtype=np.uint8)
    if frame_array.ndim != 3 or frame_array.shape[2] not in (3, 4):
        raise RuntimeError("screen capture returned an unsupported pixel layout")
    frame_bgr = np.array(frame_array[:, :, :3], copy=True)
    if frame_bgr.shape[:2] != (
        geometry.client_height_pixels,
        geometry.client_width_pixels,
    ):
        raise RuntimeError(
            "captured image dimensions changed while resolving the client area"
        )
    return CapturedGameFrame(
        image_bgr=frame_bgr,
        captured_at=datetime.now(timezone.utc),
        source_kind="windows_client",
        client_width_pixels=geometry.client_width_pixels,
        client_height_pixels=geometry.client_height_pixels,
        screen_origin_x_pixels=geometry.screen_left_pixels,
        screen_origin_y_pixels=geometry.screen_top_pixels,
        content_scale=geometry.dpi / 96.0,
        window_title=geometry.window_title,
        process_id=geometry.process_id,
        process_name=geometry.process_name,
        is_foreground=geometry.is_foreground,
    )


def _load_windows_libraries() -> tuple[object, object]:
    """Load Win32 libraries lazily and configure signatures used by this module."""

    if os.name != "nt":
        raise UnsupportedGameCapturePlatformError(
            "live game-window capture is supported only on Windows"
        )
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    get_dpi_for_window = getattr(user32, "GetDpiForWindow", None)
    if get_dpi_for_window is not None:
        get_dpi_for_window.argtypes = [wintypes.HWND]
        get_dpi_for_window.restype = wintypes.UINT
    set_dpi_awareness_context = getattr(
        user32,
        "SetProcessDpiAwarenessContext",
        None,
    )
    if set_dpi_awareness_context is not None:
        set_dpi_awareness_context.argtypes = [ctypes.c_void_p]
        set_dpi_awareness_context.restype = wintypes.BOOL
    set_process_dpi_aware = getattr(user32, "SetProcessDPIAware", None)
    if set_process_dpi_aware is not None:
        set_process_dpi_aware.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return user32, kernel32


def _read_process_name(kernel32: object, process_id: int) -> str | None:
    """Read a process executable base name without retaining a process handle."""

    process_query_limited_information = 0x1000
    process_handle = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        process_id,
    )
    if not process_handle:
        return None
    try:
        path_buffer = ctypes.create_unicode_buffer(32768)
        path_length = wintypes.DWORD(len(path_buffer))
        if not kernel32.QueryFullProcessImageNameW(
            process_handle,
            0,
            path_buffer,
            ctypes.byref(path_length),
        ):
            return None
        return Path(path_buffer.value).stem
    finally:
        kernel32.CloseHandle(process_handle)


def _enable_process_dpi_awareness(user32: object) -> None:
    """Request per-monitor physical coordinates while tolerating an existing mode."""

    set_context = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if set_context is not None:
        per_monitor_v2_context = ctypes.c_void_p(-4)
        if set_context(per_monitor_v2_context):
            return
    set_dpi_aware = getattr(user32, "SetProcessDPIAware", None)
    if set_dpi_aware is not None:
        set_dpi_aware()
