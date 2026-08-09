"""Track the user's character with template identity, segmentation, and motion.

The detector's generic ``player_character`` class cannot distinguish the user
from passers-by. This tracker therefore keeps a separate identity lock based on
one or more user-specific templates and limits matching to the predicted motion
neighbourhood. A short miss is represented as a prediction instead of switching
immediately to an overlapping player or monster.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


class TrackStatus(str, Enum):
    """Describe whether the current player position is measured or predicted."""

    SEARCHING = "searching"
    TRACKED = "tracked"
    PREDICTED = "predicted"
    LOST = "lost"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Represent an integer image rectangle using left/top/right/bottom edges."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        """Return the non-negative rectangle width in pixels."""

        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        """Return the non-negative rectangle height in pixels."""

        return max(0, self.bottom - self.top)

    @property
    def center(self) -> tuple[float, float]:
        """Return the rectangle center as floating-point image coordinates."""

        return ((self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0)

    @property
    def feet(self) -> tuple[float, float]:
        """Return the bottom-center point used for platform and distance logic."""

        return ((self.left + self.right) / 2.0, float(self.bottom))

    def clamped(self, frame_width: int, frame_height: int) -> BoundingBox:
        """Clamp this rectangle to frame bounds while keeping edge order valid."""

        left = min(max(self.left, 0), frame_width)
        top = min(max(self.top, 0), frame_height)
        right = min(max(self.right, left), frame_width)
        bottom = min(max(self.bottom, top), frame_height)
        return BoundingBox(left, top, right, bottom)


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Configure template confidence, motion smoothing, and occlusion tolerance."""

    match_threshold: float = 0.72
    reacquire_threshold: float = 0.82
    search_margin_pixels: int = 100
    maximum_missed_frames: int = 12
    velocity_smoothing: float = 0.65
    template_scales: tuple[float, ...] = (0.9, 1.0, 1.1)
    use_grabcut_segmentation: bool = True

    def validate(self) -> None:
        """Reject thresholds and ranges that make the tracking state ambiguous."""

        if not 0.0 < self.match_threshold <= 1.0:
            raise ValueError("match_threshold must be in (0, 1]")
        if not self.match_threshold <= self.reacquire_threshold <= 1.0:
            raise ValueError("reacquire_threshold must be >= match_threshold and <= 1")
        if self.search_margin_pixels < 0 or self.search_margin_pixels > 4096:
            raise ValueError("search_margin_pixels must be between 0 and 4096")
        if self.maximum_missed_frames < 0 or self.maximum_missed_frames > 10_000:
            raise ValueError("maximum_missed_frames must be between 0 and 10000")
        if not 0.0 <= self.velocity_smoothing < 1.0:
            raise ValueError("velocity_smoothing must be in [0, 1)")
        if not self.template_scales or any(scale <= 0 for scale in self.template_scales):
            raise ValueError("template_scales must contain positive values")


@dataclass(frozen=True, slots=True)
class OwnPlayerObservation:
    """Return the current own-player identity state and optional visible mask."""

    status: TrackStatus
    bounding_box: BoundingBox | None
    confidence: float
    missed_frames: int
    mask: np.ndarray | None

    @property
    def feet(self) -> tuple[float, float] | None:
        """Return the player's bottom-center point when a box is available."""

        return self.bounding_box.feet if self.bounding_box is not None else None


@dataclass(frozen=True, slots=True)
class _TemplateVariant:
    """Store a resized BGR template and its foreground seed mask."""

    image: np.ndarray
    alpha_mask: np.ndarray


class OwnPlayerTracker:
    """Maintain own-player identity through matches, masks, and motion prediction."""

    def __init__(
        self,
        template_images: Sequence[np.ndarray],
        config: TrackerConfig | None = None,
    ) -> None:
        """Prepare multi-scale identity templates and an initially empty track."""

        if not template_images:
            raise ValueError("At least one own-player template image is required")
        self.config = config or TrackerConfig()
        self.config.validate()
        self.template_variants = self._prepare_template_variants(template_images)
        self.current_box: BoundingBox | None = None
        self.velocity = np.zeros(2, dtype=np.float32)
        self.missed_frames = 0
        self.status = TrackStatus.SEARCHING

    @classmethod
    def from_template_paths(
        cls,
        template_paths: Sequence[Path],
        config: TrackerConfig | None = None,
    ) -> OwnPlayerTracker:
        """Load one or more template PNGs and construct an own-player tracker."""

        template_images: list[np.ndarray] = []
        for path in template_paths:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise FileNotFoundError(f"Could not decode own-player template: {path}")
            template_images.append(image)
        return cls(template_images, config)

    def reset(self) -> None:
        """Clear identity and motion state before tracking a new scene or character."""

        self.current_box = None
        self.velocity[:] = 0
        self.missed_frames = 0
        self.status = TrackStatus.SEARCHING

    def update(self, frame_bgr: np.ndarray) -> OwnPlayerObservation:
        """Match, segment, and update own-player state for one BGR frame.

        Invalid frame shapes raise ``ValueError``. A failed local match produces a
        bounded motion prediction until ``maximum_missed_frames`` is exceeded;
        after that, the identity is marked lost and the next frame searches the
        complete image using the stricter reacquisition threshold.
        """

        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape HxWx3")
        frame_height, frame_width = frame_bgr.shape[:2]
        predicted_box = self._predicted_box(frame_width, frame_height)
        search_box = self._search_box(predicted_box, frame_width, frame_height)
        matched_box, score, alpha_mask = self._find_best_match(frame_bgr, search_box)
        required_score = (
            self.config.reacquire_threshold
            if self.current_box is None or self.status is TrackStatus.LOST
            else self.config.match_threshold
        )

        if matched_box is not None and score >= required_score:
            previous_center = self.current_box.center if self.current_box is not None else None
            visible_mask = self._segment_match(frame_bgr, matched_box, alpha_mask)
            refined_box = self._box_from_mask(visible_mask) or matched_box
            if previous_center is not None:
                new_center = np.asarray(refined_box.center, dtype=np.float32)
                measured_velocity = new_center - np.asarray(previous_center, dtype=np.float32)
                smoothing = self.config.velocity_smoothing
                self.velocity = smoothing * self.velocity + (1.0 - smoothing) * measured_velocity
            else:
                self.velocity[:] = 0
            self.current_box = refined_box
            self.missed_frames = 0
            self.status = TrackStatus.TRACKED
            return OwnPlayerObservation(
                status=self.status,
                bounding_box=self.current_box,
                confidence=score,
                missed_frames=0,
                mask=visible_mask,
            )

        if predicted_box is not None and self.missed_frames < self.config.maximum_missed_frames:
            self.missed_frames += 1
            self.current_box = predicted_box
            self.status = TrackStatus.PREDICTED
            return OwnPlayerObservation(
                status=self.status,
                bounding_box=predicted_box,
                confidence=max(0.0, score),
                missed_frames=self.missed_frames,
                mask=None,
            )

        self.current_box = None
        self.velocity[:] = 0
        self.missed_frames += 1
        self.status = TrackStatus.LOST
        return OwnPlayerObservation(
            status=self.status,
            bounding_box=None,
            confidence=max(0.0, score),
            missed_frames=self.missed_frames,
            mask=None,
        )

    def _prepare_template_variants(
        self,
        template_images: Sequence[np.ndarray],
    ) -> list[_TemplateVariant]:
        """Normalize input channels and create configured multi-scale variants."""

        variants: list[_TemplateVariant] = []
        for template in template_images:
            if template.ndim == 2:
                bgr = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
                alpha = np.full(template.shape, 255, dtype=np.uint8)
            elif template.ndim == 3 and template.shape[2] == 3:
                bgr = template.copy()
                alpha = np.full(template.shape[:2], 255, dtype=np.uint8)
            elif template.ndim == 3 and template.shape[2] == 4:
                bgr = template[:, :, :3].copy()
                alpha = template[:, :, 3].copy()
            else:
                raise ValueError("template image must be grayscale, BGR, or BGRA")
            if not np.any(alpha > 0):
                raise ValueError("template image contains no visible pixels")

            for scale in self.config.template_scales:
                width = max(3, round(bgr.shape[1] * scale))
                height = max(3, round(bgr.shape[0] * scale))
                interpolation = cv2.INTER_NEAREST if scale >= 1 else cv2.INTER_AREA
                resized_bgr = cv2.resize(bgr, (width, height), interpolation=interpolation)
                resized_alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_NEAREST)
                variants.append(_TemplateVariant(resized_bgr, resized_alpha))
        return variants

    def _predicted_box(self, frame_width: int, frame_height: int) -> BoundingBox | None:
        """Advance the current rectangle by the smoothed velocity estimate."""

        if self.current_box is None:
            return None
        offset_x = int(round(float(self.velocity[0])))
        offset_y = int(round(float(self.velocity[1])))
        return BoundingBox(
            self.current_box.left + offset_x,
            self.current_box.top + offset_y,
            self.current_box.right + offset_x,
            self.current_box.bottom + offset_y,
        ).clamped(frame_width, frame_height)

    def _search_box(
        self,
        predicted_box: BoundingBox | None,
        frame_width: int,
        frame_height: int,
    ) -> BoundingBox:
        """Limit established tracks to a motion neighbourhood; lost tracks search globally."""

        if predicted_box is None:
            return BoundingBox(0, 0, frame_width, frame_height)
        margin = self.config.search_margin_pixels
        return BoundingBox(
            predicted_box.left - margin,
            predicted_box.top - margin,
            predicted_box.right + margin,
            predicted_box.bottom + margin,
        ).clamped(frame_width, frame_height)

    def _find_best_match(
        self,
        frame_bgr: np.ndarray,
        search_box: BoundingBox,
    ) -> tuple[BoundingBox | None, float, np.ndarray | None]:
        """Return the highest finite masked template match within a search rectangle."""

        search_image = frame_bgr[
            search_box.top : search_box.bottom,
            search_box.left : search_box.right,
        ]
        best_box: BoundingBox | None = None
        best_score = -1.0
        best_alpha: np.ndarray | None = None
        for variant in self.template_variants:
            template_height, template_width = variant.image.shape[:2]
            if template_height > search_image.shape[0] or template_width > search_image.shape[1]:
                continue
            try:
                template_similarity_map = cv2.matchTemplate(
                    search_image,
                    variant.image,
                    cv2.TM_CCORR_NORMED,
                    mask=variant.alpha_mask,
                )
            except cv2.error:
                template_similarity_map = cv2.matchTemplate(
                    search_image,
                    variant.image,
                    cv2.TM_CCOEFF_NORMED,
                )
            finite_similarity_map = np.where(
                np.isfinite(template_similarity_map),
                template_similarity_map,
                -1.0,
            )
            _, score, _, location = cv2.minMaxLoc(finite_similarity_map)
            if score <= best_score:
                continue
            left = search_box.left + location[0]
            top = search_box.top + location[1]
            best_box = BoundingBox(
                left,
                top,
                left + template_width,
                top + template_height,
            )
            best_score = float(score)
            best_alpha = variant.alpha_mask
        return best_box, best_score, best_alpha

    def _segment_match(
        self,
        frame_bgr: np.ndarray,
        matched_box: BoundingBox,
        template_alpha: np.ndarray | None,
    ) -> np.ndarray:
        """Refine a template match with alpha seeds and a local GrabCut mask."""

        frame_height, frame_width = frame_bgr.shape[:2]
        full_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
        if template_alpha is None:
            full_mask[matched_box.top : matched_box.bottom, matched_box.left : matched_box.right] = 255
            return full_mask

        seed_alpha = cv2.resize(
            template_alpha,
            (matched_box.width, matched_box.height),
            interpolation=cv2.INTER_NEAREST,
        )
        if not self.config.use_grabcut_segmentation:
            full_mask[matched_box.top : matched_box.bottom, matched_box.left : matched_box.right] = seed_alpha
            return full_mask

        expansion = max(3, round(max(matched_box.width, matched_box.height) * 0.15))
        roi_box = BoundingBox(
            matched_box.left - expansion,
            matched_box.top - expansion,
            matched_box.right + expansion,
            matched_box.bottom + expansion,
        ).clamped(frame_width, frame_height)
        roi = frame_bgr[roi_box.top : roi_box.bottom, roi_box.left : roi_box.right]
        if roi.size == 0:
            return full_mask

        grabcut_mask = np.full(roi.shape[:2], cv2.GC_BGD, dtype=np.uint8)
        relative_left = matched_box.left - roi_box.left
        relative_top = matched_box.top - roi_box.top
        matched_slice = grabcut_mask[
            relative_top : relative_top + matched_box.height,
            relative_left : relative_left + matched_box.width,
        ]
        matched_slice[:] = cv2.GC_PR_FGD
        alpha_coverage = float(np.count_nonzero(seed_alpha)) / seed_alpha.size
        if alpha_coverage < 0.92:
            definite_foreground = cv2.erode(
                (seed_alpha > 32).astype(np.uint8),
                np.ones((3, 3), dtype=np.uint8),
                iterations=1,
            )
            matched_slice[definite_foreground > 0] = cv2.GC_FGD
        background_model = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(
                roi,
                grabcut_mask,
                None,
                background_model,
                foreground_model,
                1,
                cv2.GC_INIT_WITH_MASK,
            )
            segmented_roi = np.where(
                (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
                255,
                0,
            ).astype(np.uint8)
        except cv2.error:
            segmented_roi = np.zeros(roi.shape[:2], dtype=np.uint8)
            segmented_roi[
                relative_top : relative_top + matched_box.height,
                relative_left : relative_left + matched_box.width,
            ] = seed_alpha

        minimum_pixels = max(4, int(np.count_nonzero(seed_alpha) * 0.15))
        if np.count_nonzero(segmented_roi) < minimum_pixels:
            segmented_roi[:] = 0
            segmented_roi[
                relative_top : relative_top + matched_box.height,
                relative_left : relative_left + matched_box.width,
            ] = seed_alpha
        full_mask[roi_box.top : roi_box.bottom, roi_box.left : roi_box.right] = segmented_roi
        return full_mask

    @staticmethod
    def _box_from_mask(mask: np.ndarray) -> BoundingBox | None:
        """Return the smallest non-empty rectangle enclosing a segmentation mask."""

        points = cv2.findNonZero((mask > 0).astype(np.uint8))
        if points is None:
            return None
        left, top, width, height = cv2.boundingRect(points)
        return BoundingBox(left, top, left + width, top + height)


def draw_observation(frame_bgr: np.ndarray, observation: OwnPlayerObservation) -> np.ndarray:
    """Draw an own-player box, feet point, and state on a copied frame."""

    rendered = frame_bgr.copy()
    if observation.mask is not None:
        overlay = np.zeros_like(rendered)
        overlay[:, :, 1] = 180
        visible = observation.mask > 0
        rendered[visible] = np.clip(
            rendered[visible].astype(np.float32) * 0.55
            + overlay[visible].astype(np.float32) * 0.45,
            0,
            255,
        ).astype(np.uint8)
    if observation.bounding_box is not None:
        box = observation.bounding_box
        color = (0, 220, 0) if observation.status is TrackStatus.TRACKED else (0, 180, 255)
        cv2.rectangle(rendered, (box.left, box.top), (box.right, box.bottom), color, 2)
        feet_x, feet_y = box.feet
        cv2.circle(rendered, (round(feet_x), round(feet_y)), 4, (255, 255, 0), -1)
    label = (
        f"self {observation.status.value} "
        f"score={observation.confidence:.3f} missed={observation.missed_frames}"
    )
    cv2.putText(rendered, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    return rendered
