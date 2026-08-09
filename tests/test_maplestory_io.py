"""Tests for asset naming and archive path safety."""

from pathlib import Path, PurePosixPath
from typing import cast
from unittest.mock import Mock

import cv2
import json
import numpy as np
import pytest
import requests

from maple_auto.assets.maplestory_io import (
    AssetDownloadError,
    CharacterLoadout,
    MapleStoryIoClient,
    MobRecord,
    ensure_character_alpha,
    normalize_class_name,
)


def test_normalize_class_name_creates_stable_yolo_name() -> None:
    """Display punctuation and spacing should collapse into one underscore."""

    assert normalize_class_name("  Green-Mushroom!  ") == "green_mushroom"


def test_normalize_class_name_rejects_name_without_ascii_identifier() -> None:
    """A display name without a stable ASCII class identifier must fail clearly."""

    with pytest.raises(ValueError):
        normalize_class_name("蘑菇")


def test_safe_archive_member_rejects_parent_directory_escape() -> None:
    """ZIP members must not be able to write outside the asset directory."""

    with pytest.raises(AssetDownloadError):
        MapleStoryIoClient._safe_archive_member("../../outside.png")


def test_safe_archive_member_accepts_nested_relative_path() -> None:
    """A normal action/frame path should remain a relative POSIX path."""

    assert MapleStoryIoClient._safe_archive_member("stand/0.png") == PurePosixPath(
        "stand/0.png"
    )


def test_character_alpha_is_inferred_only_from_uniform_border() -> None:
    """A flattened solid border should be removed without labeling the full canvas."""

    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    image[5:15, 7:13] = (10, 20, 30)

    rgba_image = ensure_character_alpha(image, "test")

    assert rgba_image.shape == (20, 20, 4)
    assert rgba_image[0, 0, 3] == 0
    assert rgba_image[10, 10, 3] == 255


def test_character_alpha_rejects_nonuniform_border_without_transparency() -> None:
    """Complex border colors must fail instead of becoming an inaccurate mask."""

    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[0, 0] = (255, 0, 0)
    image[0, -1] = (0, 255, 0)
    image[-1, 0] = (0, 0, 255)

    with pytest.raises(AssetDownloadError):
        ensure_character_alpha(image, "test")


def test_bounded_download_converts_connection_failure_to_asset_error() -> None:
    """A network failure should expose a concise domain error rather than Requests internals."""

    class _FailingSession:
        """Provide the minimum session surface needed to reproduce a failed GET."""

        @staticmethod
        def get(*_args: object, **_kwargs: object) -> object:
            """Raise the same connection exception emitted by Requests."""

            raise requests.ConnectionError("network unavailable")

    client = MapleStoryIoClient()
    client.session = cast(requests.Session, _FailingSession())

    with pytest.raises(AssetDownloadError, match="Could not download"):
        client._download_bounded("https://example.invalid/test")


def test_mob_list_skips_placeholder_name_without_discarding_valid_records() -> None:
    """An API placeholder such as ??? must not prevent normal mob-name resolution."""

    client = MapleStoryIoClient()
    client._download_bounded = Mock(
        return_value=b'[{"id": 1, "name": "???"}, {"id": 1110100, "name": "Green Mushroom"}]'
    )

    mob_records = client.list_mobs()

    assert len(mob_records) == 1
    assert mob_records[0].class_name == "green_mushroom"


def test_find_mobs_prefers_lowest_id_when_api_contains_duplicate_names() -> None:
    """Classic mob IDs should win over higher event-copy IDs with identical names."""

    client = MapleStoryIoClient()
    client._download_bounded = Mock(
        return_value=(
            b'[{"id": 9500105, "name": "Green Mushroom"}, '
            b'{"id": 1110100, "name": "Green Mushroom"}]'
        )
    )

    resolved_mobs = client.find_mobs(["Green Mushroom"])

    assert resolved_mobs[0].mob_id == 1110100


def test_character_version_defaults_to_selected_mob_version() -> None:
    """A reproducible character archive should use the configured game data version."""

    client = MapleStoryIoClient(version="65")

    assert client.character_version == "65"


def test_character_loadout_rejects_missing_equipment(tmp_path: Path) -> None:
    """A character archive request without equipment IDs should fail before network access."""

    client = MapleStoryIoClient(version="65")

    with pytest.raises(ValueError, match="item IDs"):
        client.download_character_sprites(CharacterLoadout(2000, ()), tmp_path)


def test_asset_registry_preserves_existing_character_metadata_on_mob_only_update(
    tmp_path: Path,
) -> None:
    """Adding mobs with character download skipped must retain prior character metadata."""

    asset_root = tmp_path / "assets"
    character_path = asset_root / "characters" / "player_character" / "stand.png"
    character_path.parent.mkdir(parents=True)
    character_path.write_bytes(b"character")
    existing_mob_directory = asset_root / "mobs" / "1110100_green_mushroom"
    existing_mob_directory.mkdir(parents=True)
    (existing_mob_directory / "stand.png").write_bytes(b"mob")
    existing_registry = {
        "mobs": [
            {
                "mob_id": 1110100,
                "name": "Green Mushroom",
                "class_name": "green_mushroom",
            }
        ],
        "character_loadouts": [
            {"skin_id": 2000, "item_ids": [1040002, 1060002]}
        ],
    }
    (asset_root / "asset_registry.json").write_text(
        json.dumps(existing_registry),
        encoding="utf-8",
    )
    new_mob = MobRecord(2110200, "Horny Mushroom", "horny_mushroom")
    (asset_root / "mobs" / "2110200_horny_mushroom").mkdir()
    client = MapleStoryIoClient()

    registry_path = client.write_asset_registry(asset_root, [new_mob], [])

    merged_registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert [mob["mob_id"] for mob in merged_registry["mobs"]] == [1110100, 2110200]
    assert merged_registry["character_loadouts"] == [
        {"skin_id": 2000, "item_ids": [1040002, 1060002]}
    ]
    assert merged_registry["characters"] == [
        str(Path("characters") / "player_character" / "stand.png")
    ]
