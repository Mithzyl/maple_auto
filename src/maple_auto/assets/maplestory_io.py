"""Download transparent mob and character sprites from MapleStory.io.

The original ``mob_maker.py`` example converts transparent pixels to green.
This implementation deliberately preserves the alpha channel so each sprite can
produce an exact synthetic bounding box and an initial segmentation mask.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from typing import Iterable
import zipfile

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class AssetDownloadError(RuntimeError):
    """Report a remote response, archive, or image that cannot be used safely."""


@dataclass(frozen=True, slots=True)
class MobRecord:
    """Describe one mob returned by MapleStory.io."""

    mob_id: int
    name: str
    class_name: str


@dataclass(frozen=True, slots=True)
class CharacterLoadout:
    """Describe one reproducible rendered-character skin and equipment set."""

    skin_id: int
    item_ids: tuple[int, ...]


def normalize_class_name(display_name: str) -> str:
    """Convert a display name into a stable lowercase YOLO class name."""

    normalized = re.sub(r"[^a-z0-9]+", "_", display_name.lower()).strip("_")
    if not normalized:
        raise ValueError(f"Cannot derive a class name from {display_name!r}")
    return normalized


def ensure_character_alpha(image: np.ndarray, source_description: str) -> np.ndarray:
    """Return BGRA character pixels, inferring alpha only from a uniform border.

    MapleStory.io normally returns transparent PNG data. If an intermediary has
    flattened it onto a single-color background, all four corner colors must agree
    before transparency is inferred. Complex or fully foreground images are
    rejected because their masks would label the whole canvas incorrectly.
    """

    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise AssetDownloadError(f"Character endpoint returned unsupported pixels: {source_description}")
    if image.shape[2] == 4 and 0 < np.count_nonzero(image[:, :, 3]) < image.shape[0] * image.shape[1]:
        return image

    bgr_image = image[:, :, :3]
    corner_colors = np.asarray(
        [
            bgr_image[0, 0],
            bgr_image[0, -1],
            bgr_image[-1, 0],
            bgr_image[-1, -1],
        ],
        dtype=np.int16,
    )
    background_color = np.median(corner_colors, axis=0)
    if np.max(np.abs(corner_colors - background_color)) > 4:
        raise AssetDownloadError(
            f"Character image has no alpha and no uniform border: {source_description}"
        )
    color_difference = np.max(
        np.abs(bgr_image.astype(np.int16) - background_color),
        axis=2,
    )
    inferred_alpha = np.clip((color_difference - 2) * 32, 0, 255).astype(np.uint8)
    visible_fraction = float(np.count_nonzero(inferred_alpha)) / inferred_alpha.size
    if not 0.001 <= visible_fraction <= 0.95:
        raise AssetDownloadError(
            f"Character foreground could not be isolated safely: {source_description}"
        )
    return np.dstack((bgr_image, inferred_alpha))


class MapleStoryIoClient:
    """Fetch bounded, validated MapleStory.io sprite assets.

    Parameters:
        region: MapleStory data region, such as ``GMS``.
        version: Game data version, such as ``65`` for the example project.
        timeout_seconds: Connect/read timeout for each HTTP request.
        maximum_download_bytes: Hard response limit used to prevent accidental
            unbounded archive downloads.

    Safe GET requests are retried for temporary server failures. ZIP members are
    validated before extraction so a malicious archive cannot escape the chosen
    output directory.
    """

    def __init__(
        self,
        region: str = "GMS",
        version: str = "65",
        *,
        character_version: str | None = None,
        base_url: str = "https://maplestory.io",
        timeout_seconds: float = 30.0,
        maximum_download_bytes: int = 100 * 1024 * 1024,
    ) -> None:
        """Create a bounded client with separate mob and character data versions."""

        self.region = region
        self.version = version
        self.character_version = character_version or version
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.maximum_download_bytes = maximum_download_bytes
        retry_policy = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
        )
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=retry_policy))

    def list_mobs(self) -> list[MobRecord]:
        """Return all named mobs available for the configured region/version."""

        url = f"{self.base_url}/api/{self.region}/{self.version}/mob"
        response_bytes = self._download_bounded(url)
        try:
            mob_list_payload = json.loads(response_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AssetDownloadError(f"Mob list did not contain valid JSON: {url}") from error
        if not isinstance(mob_list_payload, list):
            raise AssetDownloadError(f"Mob list must be an array: {url}")

        records: list[MobRecord] = []
        for mob_payload_entry in mob_list_payload:
            if not isinstance(mob_payload_entry, dict):
                continue
            mob_id = mob_payload_entry.get("id")
            name = mob_payload_entry.get("name")
            if isinstance(mob_id, int) and isinstance(name, str) and name.strip():
                try:
                    class_name = normalize_class_name(name)
                except ValueError:
                    continue
                records.append(
                    MobRecord(
                        mob_id=mob_id,
                        name=name.strip(),
                        class_name=class_name,
                    )
                )
        if not records:
            raise AssetDownloadError(f"Mob list contained no usable names: {url}")
        return records

    def find_mobs(self, requested_names: Iterable[str]) -> list[MobRecord]:
        """Resolve case-insensitive display or class names to unique mob records."""

        records = self.list_mobs()
        record_by_key: dict[str, MobRecord] = {}
        for mob_record in records:
            for record_key in (mob_record.name.casefold(), mob_record.class_name.casefold()):
                existing_record = record_by_key.get(record_key)
                if existing_record is None or mob_record.mob_id < existing_record.mob_id:
                    record_by_key[record_key] = mob_record

        resolved: list[MobRecord] = []
        missing: list[str] = []
        seen_ids: set[int] = set()
        for requested_name in requested_names:
            key = requested_name.strip().casefold()
            mob_record = record_by_key.get(key)
            if mob_record is None:
                missing.append(requested_name)
            elif mob_record.mob_id not in seen_ids:
                resolved.append(mob_record)
                seen_ids.add(mob_record.mob_id)
        if missing:
            raise AssetDownloadError(
                "These mob names were not present in MapleStory.io: " + ", ".join(missing)
            )
        return resolved

    def download_mob_sprites(
        self,
        mob: MobRecord,
        asset_root: Path,
        *,
        excluded_actions: tuple[str, ...] = ("die",),
    ) -> list[Path]:
        """Download one mob archive and write validated, alpha-preserving PNG frames.

        Death frames are excluded by default because they should not teach the
        detector to target a monster that has already been defeated.
        """

        url = (
            f"{self.base_url}/api/{self.region}/{self.version}/mob/"
            f"{mob.mob_id}/download"
        )
        archive_bytes = self._download_bounded(url)
        output_directory = asset_root / "mobs" / f"{mob.mob_id}_{mob.class_name}"
        return self._extract_rgba_sprite_archive(
            archive_bytes,
            output_directory,
            url,
            excluded_actions=excluded_actions,
            filename_prefix="",
            allow_uniform_background_inference=False,
        )

    def download_character_sprites(
        self,
        loadout: CharacterLoadout,
        asset_root: Path,
    ) -> list[Path]:
        """Download all rendered action frames for one reproducible character loadout."""

        if loadout.skin_id <= 0 or not loadout.item_ids:
            raise ValueError("Character loadout requires a positive skin ID and item IDs")
        item_text = ",".join(str(item_id) for item_id in loadout.item_ids)
        url = (
            f"{self.base_url}/api/{self.region}/{self.character_version}/"
            f"Character/download/{loadout.skin_id}/{item_text}"
        )
        archive_bytes = self._download_bounded(url)
        output_directory = asset_root / "characters" / "player_character"
        filename_prefix = (
            f"skin_{loadout.skin_id}_items_"
            + "_".join(str(item_id) for item_id in loadout.item_ids)
            + "_"
        )
        return self._extract_rgba_sprite_archive(
            archive_bytes,
            output_directory,
            url,
            excluded_actions=(),
            filename_prefix=filename_prefix,
            allow_uniform_background_inference=True,
        )

    def write_asset_registry(
        self,
        asset_root: Path,
        mobs: Iterable[MobRecord],
        character_paths: Iterable[Path],
        character_loadouts: Iterable[CharacterLoadout] = (),
    ) -> Path:
        """Merge and write reproducible metadata for all assets currently on disk."""

        registry_path = asset_root / "asset_registry.json"
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        existing_registry: dict[str, object] = {}
        if registry_path.exists():
            try:
                loaded_registry = json.loads(registry_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise AssetDownloadError(f"Existing asset registry is invalid: {registry_path}") from error
            if not isinstance(loaded_registry, dict):
                raise AssetDownloadError(f"Existing asset registry must be an object: {registry_path}")
            existing_registry = loaded_registry

        mob_by_id: dict[int, MobRecord] = {}
        existing_mobs = existing_registry.get("mobs", [])
        if isinstance(existing_mobs, list):
            for mob_entry in existing_mobs:
                if not isinstance(mob_entry, dict):
                    continue
                try:
                    existing_mob = MobRecord(
                        mob_id=int(mob_entry["mob_id"]),
                        name=str(mob_entry["name"]),
                        class_name=str(mob_entry["class_name"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if any((asset_root / "mobs").glob(f"{existing_mob.mob_id}_*")):
                    mob_by_id[existing_mob.mob_id] = existing_mob
        for mob in mobs:
            mob_by_id[mob.mob_id] = mob

        loadout_by_key: dict[tuple[int, tuple[int, ...]], CharacterLoadout] = {}
        existing_loadouts = existing_registry.get("character_loadouts", [])
        if isinstance(existing_loadouts, list):
            for loadout_entry in existing_loadouts:
                if not isinstance(loadout_entry, dict):
                    continue
                try:
                    existing_loadout = CharacterLoadout(
                        skin_id=int(loadout_entry["skin_id"]),
                        item_ids=tuple(int(item_id) for item_id in loadout_entry["item_ids"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                loadout_by_key[(existing_loadout.skin_id, existing_loadout.item_ids)] = existing_loadout
        for loadout in character_loadouts:
            loadout_by_key[(loadout.skin_id, loadout.item_ids)] = loadout

        sprite_paths = sorted(
            path
            for path in asset_root.rglob("*.png")
            if path.is_file()
        )
        all_character_paths = sorted(
            set(character_paths)
            | {
                path
                for path in sprite_paths
                if (asset_root / "characters") in path.parents
            }
        )
        registry = {
            "schema_version": 2,
            "source": self.base_url,
            "region": self.region,
            "version": self.version,
            "character_version": self.character_version,
            "mobs": [asdict(mob) for mob in sorted(mob_by_id.values(), key=lambda mob: mob.mob_id)],
            "character_loadouts": [
                asdict(loadout)
                for loadout in sorted(
                    loadout_by_key.values(),
                    key=lambda loadout: (loadout.skin_id, loadout.item_ids),
                )
            ],
            "characters": [str(path.relative_to(asset_root)) for path in all_character_paths],
            "files": [
                {
                    "path": str(path.relative_to(asset_root)),
                    "size_bytes": path.stat().st_size,
                    "sha256": calculate_file_sha256(path),
                }
                for path in sprite_paths
            ],
        }
        registry_path.write_text(
            json.dumps(registry, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return registry_path

    def _extract_rgba_sprite_archive(
        self,
        archive_bytes: bytes,
        output_directory: Path,
        source_url: str,
        *,
        excluded_actions: tuple[str, ...],
        filename_prefix: str,
        allow_uniform_background_inference: bool,
    ) -> list[Path]:
        """Safely extract validated sprite PNGs from one downloaded ZIP archive."""

        output_directory.mkdir(parents=True, exist_ok=True)
        written_paths: list[Path] = []
        total_uncompressed_bytes = 0
        try:
            archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
        except zipfile.BadZipFile as error:
            raise AssetDownloadError(
                f"Sprite download was not a valid ZIP archive: {source_url}"
            ) from error

        with archive:
            for member_index, member in enumerate(archive.infolist()):
                if member.is_dir() or not member.filename.lower().endswith(".png"):
                    continue
                safe_member_path = self._safe_archive_member(member.filename)
                action_text = safe_member_path.as_posix().casefold()
                if any(action.casefold() in action_text for action in excluded_actions):
                    continue
                if member.file_size > self.maximum_download_bytes:
                    raise AssetDownloadError(
                        f"Sprite member exceeds size limit: {member.filename}"
                    )
                total_uncompressed_bytes += member.file_size
                if total_uncompressed_bytes > self.maximum_download_bytes:
                    raise AssetDownloadError("Uncompressed sprite archive exceeds size limit")
                image_bytes = archive.read(member)
                image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_UNCHANGED)
                if image is None or image.ndim != 3:
                    continue
                if allow_uniform_background_inference:
                    try:
                        image = ensure_character_alpha(image, source_url)
                    except AssetDownloadError:
                        continue
                elif image.shape[2] != 4 or not np.any(image[:, :, 3] > 0):
                    continue
                flattened_name = re.sub(
                    r"[^A-Za-z0-9._-]+",
                    "_",
                    "__".join(safe_member_path.parts),
                ).strip("._")
                flattened_name = (
                    f"{filename_prefix}frame_{member_index:05d}_"
                    f"{flattened_name or 'sprite.png'}"
                )
                destination = output_directory / flattened_name
                if not cv2.imwrite(str(destination), image):
                    raise AssetDownloadError(f"Failed to write sprite: {destination}")
                written_paths.append(destination)

        if not written_paths:
            raise AssetDownloadError(
                f"Archive contained no usable transparent sprites: {source_url}"
            )
        return sorted(written_paths)

    def _download_bounded(self, url: str) -> bytes:
        """Download one response while enforcing status and byte limits."""

        try:
            with self.session.get(
                url,
                stream=True,
                timeout=self.timeout_seconds,
            ) as response:
                self._raise_for_status(response, url)
                declared_size = response.headers.get("Content-Length")
                if declared_size:
                    try:
                        if int(declared_size) > self.maximum_download_bytes:
                            raise AssetDownloadError(f"Response exceeds size limit: {url}")
                    except ValueError as error:
                        raise AssetDownloadError(
                            f"Response contained an invalid size header: {url}"
                        ) from error
                chunks: list[bytes] = []
                received_bytes = 0
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    received_bytes += len(chunk)
                    if received_bytes > self.maximum_download_bytes:
                        raise AssetDownloadError(
                            f"Response exceeded size limit while reading: {url}"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        except AssetDownloadError:
            raise
        except requests.RequestException as error:
            raise AssetDownloadError(f"Could not download MapleStory.io resource: {url}") from error

    @staticmethod
    def _safe_archive_member(member_name: str) -> PurePosixPath:
        """Validate a ZIP member and return a normalized relative path."""

        member_path = PurePosixPath(member_name.replace("\\", "/"))
        if member_path.is_absolute() or ".." in member_path.parts:
            raise AssetDownloadError(f"Unsafe ZIP member path: {member_name}")
        return member_path

    @staticmethod
    def _raise_for_status(response: requests.Response, url: str) -> None:
        """Convert HTTP errors to a domain-specific exception without response bodies."""

        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            raise AssetDownloadError(
                f"MapleStory.io returned HTTP {response.status_code}: {url}"
            ) from error


def calculate_file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one downloaded asset file."""

    digest = hashlib.sha256()
    with path.open("rb") as asset_file:
        while file_chunk := asset_file.read(64 * 1024):
            digest.update(file_chunk)
    return digest.hexdigest()
