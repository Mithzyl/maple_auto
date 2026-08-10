from __future__ import annotations

import cv2
import numpy as np
import pytest
import yaml

from maple_auto.cli.read_resources import build_argument_parser, read_resource_observation
from maple_auto.hud.resource_bars import (
    HudLayoutProfile,
    NormalizedRegion,
    ResourceKind,
    ResourceObservationStatus,
    detect_hud_resources,
    detect_resource_bar,
)


@pytest.mark.parametrize("fill_ratio", [0.0, 0.25, 0.49, 0.50, 0.51, 0.75, 1.0])
@pytest.mark.parametrize(
    ("resource_kind", "fill_bgr"),
    [
        (ResourceKind.HP, (0, 0, 255)),
        (ResourceKind.MP, (255, 0, 0)),
        (ResourceKind.EXPERIENCE, (0, 220, 180)),
    ],
)
def test_detect_resource_bar_reports_synthetic_fill_ratio(
    resource_kind: ResourceKind,
    fill_bgr: tuple[int, int, int],
    fill_ratio: float,
) -> None:
    image = np.zeros((20, 100, 3), dtype=np.uint8)
    filled_width = int(round(image.shape[1] * fill_ratio))
    image[:, :filled_width] = fill_bgr

    observation = detect_resource_bar(
        image,
        NormalizedRegion(0.0, 0.0, 1.0, 1.0),
        resource_kind,
    )

    assert observation.status is ResourceObservationStatus.DETECTED
    assert observation.fill_ratio == pytest.approx(fill_ratio, abs=0.011)
    assert observation.filled_width_pixels == filled_width
    assert observation.usable_width_pixels == 100


def test_detect_resource_bar_bridges_two_pixel_highlight_gap() -> None:
    image = np.zeros((20, 100, 3), dtype=np.uint8)
    image[:, :75] = (0, 0, 255)
    image[:, 30:32] = 0

    observation = detect_resource_bar(
        image,
        NormalizedRegion(0.0, 0.0, 1.0, 1.0),
        ResourceKind.HP,
    )

    assert observation.fill_ratio == pytest.approx(0.75, abs=0.011)


def test_detect_resource_bar_does_not_accept_another_resource_color() -> None:
    blue_bar = np.zeros((20, 100, 3), dtype=np.uint8)
    blue_bar[:, :80] = (255, 0, 0)

    hp_observation = detect_resource_bar(
        blue_bar,
        NormalizedRegion(0.0, 0.0, 1.0, 1.0),
        ResourceKind.HP,
    )

    assert hp_observation.fill_ratio == 0.0


def test_detect_hud_resources_rejects_profile_size_mismatch() -> None:
    profile = HudLayoutProfile(
        profile_name="exact-1280x720",
        expected_client_aspect_ratio=16 / 9,
        expected_client_width_range=(1200, 1300),
        expected_client_height_range=(700, 740),
        hp_bar_region=NormalizedRegion(0.1, 0.9, 0.1, 0.02),
        mp_bar_region=NormalizedRegion(0.2, 0.9, 0.1, 0.02),
        experience_bar_region=NormalizedRegion(0.3, 0.9, 0.1, 0.02),
    )

    observation = detect_hud_resources(
        np.zeros((1080, 1920, 3), dtype=np.uint8),
        profile,
    )

    assert observation.hud_status is ResourceObservationStatus.PROFILE_MISMATCH
    assert observation.hp.fill_ratio is None
    assert observation.mp.fill_ratio is None
    assert observation.experience.fill_ratio is None


def test_read_resource_observation_supports_saved_image(tmp_path) -> None:
    image = np.zeros((20, 100, 3), dtype=np.uint8)
    image[:, :50] = (0, 0, 255)
    image_path = tmp_path / "client.png"
    assert cv2.imwrite(str(image_path), image)
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "profile_name": "test-100x20",
                "expected_client_aspect_ratio": 5.0,
                "expected_client_width_range": [100, 100],
                "expected_client_height_range": [20, 20],
                "hp_bar_region": {"left": 0.0, "top": 0.0, "width": 1.0, "height": 1.0},
                "mp_bar_region": {"left": 0.0, "top": 0.0, "width": 1.0, "height": 1.0},
                "experience_bar_region": {
                    "left": 0.0,
                    "top": 0.0,
                    "width": 1.0,
                    "height": 1.0,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    args = build_argument_parser().parse_args(
        ["--hud-profile", str(profile_path), "--image", str(image_path)]
    )

    result = read_resource_observation(args)

    assert result["source"]["source_kind"] == "saved_image"
    assert result["resources"]["hp"]["fill_ratio"] == pytest.approx(0.5)
