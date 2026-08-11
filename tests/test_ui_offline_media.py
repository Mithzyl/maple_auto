"""Tests for bounded image, directory, and video sources used by the desktop UI."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from maple_auto.ui.offline_media import (
    OfflineMediaConfiguration,
    OfflineMediaKind,
    OfflineMediaReader,
)


def _write_image(path: Path, blue_value: int) -> None:
    """Write one deterministic image whose first channel identifies the frame."""

    image = np.full((24, 32, 3), (blue_value, 40, 60), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_image_directory_reader_orders_supported_files_and_honors_limit(
    tmp_path: Path,
) -> None:
    """Directory input must be deterministic, bounded, and ignore unrelated files."""

    _write_image(tmp_path / "b.png", 20)
    _write_image(tmp_path / "a.png", 10)
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    configuration = OfflineMediaConfiguration(
        kind=OfflineMediaKind.IMAGE_DIRECTORY,
        source_path=tmp_path,
        maximum_frames=1,
    )

    frames = list(OfflineMediaReader(configuration).read_frames())

    assert len(frames) == 1
    assert frames[0].frame_index == 0
    assert frames[0].source_label == "a.png"
    assert int(frames[0].frame_bgr[0, 0, 0]) == 10


def test_single_image_reader_rejects_undecodable_input(tmp_path: Path) -> None:
    """An invalid image must fail explicitly instead of displaying a blank preview."""

    invalid_image = tmp_path / "broken.png"
    invalid_image.write_text("not an image", encoding="utf-8")
    configuration = OfflineMediaConfiguration(
        kind=OfflineMediaKind.IMAGE,
        source_path=invalid_image,
    )

    with pytest.raises(ValueError, match="Could not decode offline image"):
        list(OfflineMediaReader(configuration).read_frames())


def test_media_reader_stops_before_decoding_when_cancelled(tmp_path: Path) -> None:
    """A queued UI cancellation must stop a directory run before its first frame."""

    _write_image(tmp_path / "frame.png", 25)
    configuration = OfflineMediaConfiguration(
        kind=OfflineMediaKind.IMAGE_DIRECTORY,
        source_path=tmp_path,
    )

    frames = list(
        OfflineMediaReader(configuration).read_frames(cancel_requested=lambda: True)
    )

    assert frames == []


def test_video_reader_decodes_frames_and_reports_estimated_count(tmp_path: Path) -> None:
    """Video input must expose sequential frames without loading the full file."""

    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (32, 24),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG writer is unavailable")
    for blue_value in (20, 60, 100):
        writer.write(np.full((24, 32, 3), (blue_value, 40, 60), dtype=np.uint8))
    writer.release()
    configuration = OfflineMediaConfiguration(
        kind=OfflineMediaKind.VIDEO,
        source_path=video_path,
    )
    reader = OfflineMediaReader(configuration)

    frames = list(reader.read_frames())

    assert len(frames) == 3
    assert [frame.frame_index for frame in frames] == [0, 1, 2]
    assert reader.estimate_frame_count() == 3


def test_media_configuration_rejects_unbounded_or_missing_sources(
    tmp_path: Path,
) -> None:
    """Invalid paths and excessive frame limits must fail before worker startup."""

    with pytest.raises(FileNotFoundError, match="Offline media source does not exist"):
        OfflineMediaConfiguration(
            kind=OfflineMediaKind.IMAGE,
            source_path=tmp_path / "missing.png",
        ).validate()

    _write_image(tmp_path / "frame.png", 10)
    with pytest.raises(ValueError, match="maximum_frames"):
        OfflineMediaConfiguration(
            kind=OfflineMediaKind.IMAGE,
            source_path=tmp_path / "frame.png",
            maximum_frames=10_001,
        ).validate()
