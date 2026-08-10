"""Read HP, MP, and experience fill widths from configured HUD regions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
import yaml


class ResourceKind(str, Enum):
    """Identify one supported horizontal MapleStory HUD resource bar."""

    HP = "hp"
    MP = "mp"
    EXPERIENCE = "experience"


class ResourceObservationStatus(str, Enum):
    """Explain whether a resource ratio is safe for downstream decisions."""

    DETECTED = "detected"
    INVALID_FRAME = "invalid_frame"
    INVALID_REGION = "invalid_region"
    PROFILE_MISMATCH = "profile_mismatch"


@dataclass(frozen=True, slots=True)
class NormalizedRegion:
    """Represent a left/top/width/height rectangle relative to a client image."""

    left: float
    top: float
    width: float
    height: float

    def __post_init__(self) -> None:
        """Reject zero-area or out-of-client normalized rectangles."""

        values = (self.left, self.top, self.width, self.height)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("normalized region values must be finite")
        if self.left < 0.0 or self.top < 0.0:
            raise ValueError("normalized region origin must be non-negative")
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("normalized region dimensions must be positive")
        if self.left + self.width > 1.0 + 1e-9:
            raise ValueError("normalized region leaves the client horizontally")
        if self.top + self.height > 1.0 + 1e-9:
            raise ValueError("normalized region leaves the client vertically")

    def to_pixel_bounds(
        self,
        image_width_pixels: int,
        image_height_pixels: int,
    ) -> tuple[int, int, int, int]:
        """Convert this region into bounded integer left/top/right/bottom pixels."""

        if image_width_pixels <= 0 or image_height_pixels <= 0:
            raise ValueError("image dimensions must be positive")
        left = int(round(self.left * image_width_pixels))
        top = int(round(self.top * image_height_pixels))
        right = int(round((self.left + self.width) * image_width_pixels))
        bottom = int(round((self.top + self.height) * image_height_pixels))
        left = min(max(left, 0), image_width_pixels)
        top = min(max(top, 0), image_height_pixels)
        right = min(max(right, 0), image_width_pixels)
        bottom = min(max(bottom, 0), image_height_pixels)
        if right <= left or bottom <= top:
            raise ValueError("normalized region maps to an empty pixel rectangle")
        return left, top, right, bottom


@dataclass(frozen=True, slots=True)
class HudLayoutProfile:
    """Constrain one client size and its normalized HP, MP, and EXP interiors."""

    profile_name: str
    expected_client_aspect_ratio: float
    expected_client_width_range: tuple[int, int]
    expected_client_height_range: tuple[int, int]
    hp_bar_region: NormalizedRegion
    mp_bar_region: NormalizedRegion
    experience_bar_region: NormalizedRegion
    aspect_ratio_tolerance: float = 0.03

    def __post_init__(self) -> None:
        """Validate profile identity, size bounds, and aspect-ratio tolerance."""

        if not self.profile_name.strip():
            raise ValueError("profile_name must not be empty")
        if self.expected_client_aspect_ratio <= 0.0:
            raise ValueError("expected_client_aspect_ratio must be positive")
        if not 0.0 <= self.aspect_ratio_tolerance <= 0.25:
            raise ValueError("aspect_ratio_tolerance must be between 0 and 0.25")
        for range_name, dimension_range in (
            ("expected_client_width_range", self.expected_client_width_range),
            ("expected_client_height_range", self.expected_client_height_range),
        ):
            if (
                len(dimension_range) != 2
                or dimension_range[0] <= 0
                or dimension_range[1] < dimension_range[0]
            ):
                raise ValueError(f"{range_name} must contain positive minimum/maximum")

    def matches_dimensions(self, width_pixels: int, height_pixels: int) -> bool:
        """Return whether dimensions satisfy both configured ranges and aspect ratio."""

        if width_pixels <= 0 or height_pixels <= 0:
            return False
        width_matches = (
            self.expected_client_width_range[0]
            <= width_pixels
            <= self.expected_client_width_range[1]
        )
        height_matches = (
            self.expected_client_height_range[0]
            <= height_pixels
            <= self.expected_client_height_range[1]
        )
        actual_aspect_ratio = width_pixels / height_pixels
        aspect_ratio_error = abs(
            actual_aspect_ratio - self.expected_client_aspect_ratio
        ) / self.expected_client_aspect_ratio
        return width_matches and height_matches and (
            aspect_ratio_error <= self.aspect_ratio_tolerance
        )


@dataclass(frozen=True, slots=True)
class ResourceBarObservation:
    """Report one fill ratio, pixel evidence, confidence, and validity status."""

    resource_kind: ResourceKind
    status: ResourceObservationStatus
    fill_ratio: float | None
    confidence: float
    filled_width_pixels: int | None
    usable_width_pixels: int | None
    pixel_region: tuple[int, int, int, int] | None

    def to_dict(self) -> dict[str, object]:
        """Serialize the immutable resource observation into JSON-compatible values."""

        payload = asdict(self)
        payload["resource_kind"] = self.resource_kind.value
        payload["status"] = self.status.value
        return payload


@dataclass(frozen=True, slots=True)
class HudResourceObservation:
    """Combine profile validity with HP, MP, and experience observations."""

    profile_name: str
    hud_status: ResourceObservationStatus
    hud_confidence: float
    client_width_pixels: int
    client_height_pixels: int
    hp: ResourceBarObservation
    mp: ResourceBarObservation
    experience: ResourceBarObservation

    def to_dict(self) -> dict[str, object]:
        """Serialize the complete HUD observation without image pixels."""

        return {
            "profile_name": self.profile_name,
            "hud_status": self.hud_status.value,
            "hud_confidence": self.hud_confidence,
            "client_width_pixels": self.client_width_pixels,
            "client_height_pixels": self.client_height_pixels,
            "hp": self.hp.to_dict(),
            "mp": self.mp.to_dict(),
            "experience": self.experience.to_dict(),
        }


def detect_resource_bar(
    frame_bgr: np.ndarray,
    normalized_region: NormalizedRegion,
    resource_kind: ResourceKind,
    *,
    minimum_column_coverage: float = 0.35,
    maximum_gap_columns: int = 2,
) -> ResourceBarObservation:
    """Measure a left-aligned colored prefix inside one configured bar interior."""

    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        return _failed_bar_observation(
            resource_kind,
            ResourceObservationStatus.INVALID_FRAME,
        )
    if frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        return _failed_bar_observation(
            resource_kind,
            ResourceObservationStatus.INVALID_FRAME,
        )
    if not 0.0 < minimum_column_coverage <= 1.0:
        raise ValueError("minimum_column_coverage must be in (0, 1]")
    if maximum_gap_columns < 0 or maximum_gap_columns > 20:
        raise ValueError("maximum_gap_columns must be between 0 and 20")
    image_height, image_width = frame_bgr.shape[:2]
    try:
        left, top, right, bottom = normalized_region.to_pixel_bounds(
            image_width,
            image_height,
        )
    except ValueError:
        return _failed_bar_observation(
            resource_kind,
            ResourceObservationStatus.INVALID_REGION,
        )
    bar_bgr = frame_bgr[top:bottom, left:right]
    bar_hsv = cv2.cvtColor(bar_bgr, cv2.COLOR_BGR2HSV)
    color_mask = _build_resource_color_mask(bar_hsv, resource_kind)
    column_coverage = np.count_nonzero(color_mask, axis=0) / color_mask.shape[0]
    active_columns = column_coverage >= minimum_column_coverage
    usable_width = int(active_columns.size)
    active_indices = np.flatnonzero(active_columns)
    if active_indices.size == 0 or int(active_indices[0]) > maximum_gap_columns:
        return ResourceBarObservation(
            resource_kind=resource_kind,
            status=ResourceObservationStatus.DETECTED,
            fill_ratio=0.0,
            confidence=0.75,
            filled_width_pixels=0,
            usable_width_pixels=usable_width,
            pixel_region=(left, top, right, bottom),
        )

    last_active_column = int(active_indices[0])
    current_gap = 0
    for column_index in range(last_active_column + 1, usable_width):
        if active_columns[column_index]:
            last_active_column = column_index
            current_gap = 0
        else:
            current_gap += 1
            if current_gap > maximum_gap_columns:
                break
    filled_width = last_active_column + 1
    fill_ratio = min(1.0, max(0.0, filled_width / usable_width))
    filled_column_coverage = column_coverage[:filled_width]
    confidence = float(
        np.clip(0.55 + 0.45 * float(np.mean(filled_column_coverage)), 0.0, 1.0)
    )
    return ResourceBarObservation(
        resource_kind=resource_kind,
        status=ResourceObservationStatus.DETECTED,
        fill_ratio=fill_ratio,
        confidence=confidence,
        filled_width_pixels=filled_width,
        usable_width_pixels=usable_width,
        pixel_region=(left, top, right, bottom),
    )


def detect_hud_resources(
    frame_bgr: np.ndarray,
    profile: HudLayoutProfile,
) -> HudResourceObservation:
    """Validate a HUD profile against the frame and read all three resource bars."""

    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.dtype != np.uint8
    ):
        return _failed_hud_observation(
            profile,
            ResourceObservationStatus.INVALID_FRAME,
            width_pixels=0,
            height_pixels=0,
        )
    height_pixels, width_pixels = frame_bgr.shape[:2]
    if not profile.matches_dimensions(width_pixels, height_pixels):
        return _failed_hud_observation(
            profile,
            ResourceObservationStatus.PROFILE_MISMATCH,
            width_pixels=width_pixels,
            height_pixels=height_pixels,
        )
    hp = detect_resource_bar(frame_bgr, profile.hp_bar_region, ResourceKind.HP)
    mp = detect_resource_bar(frame_bgr, profile.mp_bar_region, ResourceKind.MP)
    experience = detect_resource_bar(
        frame_bgr,
        profile.experience_bar_region,
        ResourceKind.EXPERIENCE,
    )
    observations = (hp, mp, experience)
    hud_status = (
        ResourceObservationStatus.DETECTED
        if all(
            observation.status is ResourceObservationStatus.DETECTED
            for observation in observations
        )
        else ResourceObservationStatus.INVALID_REGION
    )
    hud_confidence = (
        min(observation.confidence for observation in observations)
        if hud_status is ResourceObservationStatus.DETECTED
        else 0.0
    )
    return HudResourceObservation(
        profile_name=profile.profile_name,
        hud_status=hud_status,
        hud_confidence=hud_confidence,
        client_width_pixels=width_pixels,
        client_height_pixels=height_pixels,
        hp=hp,
        mp=mp,
        experience=experience,
    )


def load_hud_layout_profile(profile_yaml: Path) -> HudLayoutProfile:
    """Load and validate one explicit normalized HUD layout from YAML."""

    profile_path = Path(profile_yaml).resolve()
    if not profile_path.is_file():
        raise FileNotFoundError(f"HUD profile does not exist: {profile_path}")
    payload = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("HUD profile YAML must contain a mapping")
    return HudLayoutProfile(
        profile_name=_required_string(payload, "profile_name"),
        expected_client_aspect_ratio=float(payload["expected_client_aspect_ratio"]),
        expected_client_width_range=_read_integer_range(
            payload,
            "expected_client_width_range",
        ),
        expected_client_height_range=_read_integer_range(
            payload,
            "expected_client_height_range",
        ),
        hp_bar_region=_read_normalized_region(payload, "hp_bar_region"),
        mp_bar_region=_read_normalized_region(payload, "mp_bar_region"),
        experience_bar_region=_read_normalized_region(
            payload,
            "experience_bar_region",
        ),
        aspect_ratio_tolerance=float(payload.get("aspect_ratio_tolerance", 0.03)),
    )


def _build_resource_color_mask(
    bar_hsv: np.ndarray,
    resource_kind: ResourceKind,
) -> np.ndarray:
    """Build a robust HSV mask for one resource color family."""

    if resource_kind is ResourceKind.HP:
        low_red = cv2.inRange(bar_hsv, (0, 80, 70), (14, 255, 255))
        high_red = cv2.inRange(bar_hsv, (168, 80, 70), (179, 255, 255))
        return cv2.bitwise_or(low_red, high_red)
    if resource_kind is ResourceKind.MP:
        return cv2.inRange(bar_hsv, (88, 70, 60), (138, 255, 255))
    if resource_kind is ResourceKind.EXPERIENCE:
        return cv2.inRange(bar_hsv, (18, 65, 60), (78, 255, 255))
    raise ValueError(f"unsupported resource kind: {resource_kind}")


def _failed_bar_observation(
    resource_kind: ResourceKind,
    status: ResourceObservationStatus,
) -> ResourceBarObservation:
    """Create a non-actionable resource result without guessed ratio values."""

    return ResourceBarObservation(
        resource_kind=resource_kind,
        status=status,
        fill_ratio=None,
        confidence=0.0,
        filled_width_pixels=None,
        usable_width_pixels=None,
        pixel_region=None,
    )


def _failed_hud_observation(
    profile: HudLayoutProfile,
    status: ResourceObservationStatus,
    *,
    width_pixels: int,
    height_pixels: int,
) -> HudResourceObservation:
    """Create a complete non-actionable HUD result for a shared failure reason."""

    return HudResourceObservation(
        profile_name=profile.profile_name,
        hud_status=status,
        hud_confidence=0.0,
        client_width_pixels=width_pixels,
        client_height_pixels=height_pixels,
        hp=_failed_bar_observation(ResourceKind.HP, status),
        mp=_failed_bar_observation(ResourceKind.MP, status),
        experience=_failed_bar_observation(ResourceKind.EXPERIENCE, status),
    )


def _required_string(payload: Mapping[object, object], key: str) -> str:
    """Read one required non-empty string from a profile mapping."""

    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"HUD profile field must be a non-empty string: {key}")
    return value.strip()


def _read_integer_range(
    payload: Mapping[object, object],
    key: str,
) -> tuple[int, int]:
    """Read one two-value integer size range from a profile mapping."""

    value = payload.get(key)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise ValueError(f"HUD profile field must contain two integers: {key}")
    return int(value[0]), int(value[1])


def _read_normalized_region(
    payload: Mapping[object, object],
    key: str,
) -> NormalizedRegion:
    """Read one normalized region mapping from a HUD profile."""

    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"HUD profile field must contain a region mapping: {key}")
    return NormalizedRegion(
        left=float(value["left"]),
        top=float(value["top"]),
        width=float(value["width"]),
        height=float(value["height"]),
    )
