from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology, segmentation

from arb.models.processing import (
    BackgroundMethod,
    BrightnessContinuityConfig,
    BrightnessContinuityResult,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]


class BrightnessContinuityDetectionService:
    """Simplified brightness-and-continuity axon detection.

    Pipeline:
      1. Optional light Gaussian denoising
      2. Local background estimation (Gaussian or morphological opening)
      3. Noise estimation via MAD inside anatomical mask
      4. Dual-threshold detection (strong seeds + faint connected)
      5. Conservative cleanup
    """

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def process_single(
        self,
        record_id: str,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        config: BrightnessContinuityConfig,
    ) -> BrightnessContinuityResult:
        try:
            if image.ndim != 2:
                raise ValueError(
                    f"Brightness-continuity detection requires a 2D image; "
                    f"got shape {image.shape}"
                )
            if not np.issubdtype(image.dtype, np.floating):
                raise ValueError(
                    f"Input image must be float; got dtype {image.dtype}"
                )
            if mask is not None:
                if mask.ndim != 2:
                    raise ValueError(f"Mask must be 2D; got shape {mask.shape}")
                if image.shape != mask.shape:
                    raise ValueError(
                        f"Image and mask dimensions differ: "
                        f"image={image.shape}, mask={mask.shape}"
                    )
                if not np.any(mask):
                    return BrightnessContinuityResult(
                        record_id=record_id,
                        config=config,
                        status="failed",
                        error="Anatomical mask is empty",
                    )

            mask_bool = (
                mask.astype(bool, copy=False)
                if mask is not None
                else np.ones_like(image, dtype=bool)
            )
            masked_pixels = image[mask_bool]

            if len(masked_pixels) == 0 or not np.all(np.isfinite(masked_pixels)):
                return BrightnessContinuityResult(
                    record_id=record_id,
                    config=config,
                    status="failed",
                    error="No valid finite pixels in the masked region",
                )

            warnings: list[str] = []

            # ---- 1. Optional denoising ----
            working = self._denoise(image, config.denoise_sigma)

            # ---- 2. Local background estimation ----
            local_background = self._estimate_background(working, config)
            corrected_signal = working - local_background

            # ---- 3. Noise estimation (residual-based, robust to large signal) ----
            noise = self._estimate_noise(working, mask_bool)

            # ---- 4. Dual-threshold detection ----
            strong_threshold = noise * config.strong_multiplier
            faint_threshold = noise * config.faint_multiplier

            strong_mask = corrected_signal > strong_threshold
            strong_mask = strong_mask & mask_bool

            faint_raw = corrected_signal > faint_threshold
            faint_raw = faint_raw & mask_bool

            # Hysteresis: faint pixels connected to strong seeds
            if np.any(strong_mask):
                labeled_faint, n_faint = ndi.label(faint_raw)
                connected = np.zeros_like(faint_raw, dtype=bool)
                for i in range(1, n_faint + 1):
                    component_mask = labeled_faint == i
                    if np.any(strong_mask[component_mask]):
                        connected[component_mask] = True
                faint_connected = connected & ~strong_mask
                observed = strong_mask | connected
            else:
                faint_connected = np.zeros_like(faint_raw, dtype=bool)
                observed = np.zeros_like(faint_raw, dtype=bool)
                warnings.append("No strong seeds detected — try lowering Strong Axon Sensitivity")

            if not np.any(strong_mask) and not np.any(faint_connected):
                warnings.append("No axons detected")

            # ---- 5. Cleanup ----
            cleaned = self._apply_cleanup(observed, config)

            # ---- Overlay ----
            final_overlay = self._make_overlay(
                working, strong_mask, faint_connected, cleaned
            )

            combined_raw = observed.copy()

            return BrightnessContinuityResult(
                record_id=record_id,
                config=config,
                local_background=local_background.astype(np.float32),
                corrected_signal=corrected_signal.astype(np.float32),
                noise_estimate=noise,
                strong_mask=strong_mask.astype(np.uint8),
                faint_mask=faint_raw.astype(np.uint8),
                observed_axon_mask=observed.astype(np.uint8),
                faint_connected_mask=faint_connected.astype(np.uint8),
                combined_raw_mask=combined_raw.astype(np.uint8),
                cleaned_mask=cleaned.astype(np.uint8),
                final_overlay=final_overlay.astype(np.uint8),
                status="completed",
                warnings=warnings,
            )

        except Exception as exc:
            logger.exception("Brightness-continuity detection failed for %s", record_id)
            return BrightnessContinuityResult(
                record_id=record_id,
                config=config,
                status="failed",
                error=str(exc),
            )

    def process_batch(
        self,
        records: list[tuple[str, np.ndarray, Optional[np.ndarray]]],
        config: BrightnessContinuityConfig,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> list[BrightnessContinuityResult]:
        self._cancelled = False
        results: list[BrightnessContinuityResult] = []
        total = len(records)

        for i, (record_id, image, mask) in enumerate(records):
            if self._cancelled:
                break
            if progress_callback:
                progress_callback(i, total, record_id)
            result = self.process_single(record_id, image, mask, config)
            results.append(result)

        return results

    @staticmethod
    def _denoise(image: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0:
            return image.copy()
        return ndi.gaussian_filter(image, sigma)

    @staticmethod
    def _estimate_noise(image: np.ndarray, mask: np.ndarray) -> float:
        smoothed = ndi.gaussian_filter(image, 1.0)
        residual = image - smoothed
        pixels = residual[mask]
        if len(pixels) == 0:
            return 1e-10
        mad = np.median(np.abs(pixels - np.median(pixels)))
        return max(float(1.4826 * mad), 1e-10)

    @staticmethod
    def _estimate_background(
        image: np.ndarray,
        config: BrightnessContinuityConfig,
    ) -> np.ndarray:
        if config.background_method == BackgroundMethod.GAUSSIAN:
            return ndi.gaussian_filter(image, config.gaussian_sigma)
        elif config.background_method == BackgroundMethod.MORPHOLOGICAL_OPENING:
            radius = max(1, config.morph_radius)
            se = morphology.disk(radius)
            return morphology.opening(image, se)
        else:
            return np.zeros_like(image)

    @staticmethod
    def _apply_cleanup(
        mask: np.ndarray,
        config: BrightnessContinuityConfig,
    ) -> np.ndarray:
        cleaned = mask.copy()

        if config.remove_isolated_pixels:
            cleaned = ndi.binary_opening(
                cleaned, structure=np.ones((3, 3))
            ).astype(bool)

        if config.min_object_area > 0:
            labeled, n_labels = ndi.label(cleaned)
            for i in range(1, n_labels + 1):
                if np.sum(labeled == i) < config.min_object_area:
                    cleaned[labeled == i] = False

        if config.fill_holes:
            cleaned = ndi.binary_fill_holes(cleaned)

        return cleaned

    @staticmethod
    def _make_overlay(
        image: np.ndarray,
        strong_mask: np.ndarray,
        faint_connected: np.ndarray,
        cleaned_mask: np.ndarray,
    ) -> np.ndarray:
        h, w = image.shape
        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        # Normalized grayscale base
        vmin, vmax = np.percentile(image[image > 0], (1, 99.5)) if np.any(image > 0) else (0, 1)
        if vmax > vmin:
            norm = np.clip((image - vmin) / (vmax - vmin), 0, 1)
        else:
            norm = np.zeros_like(image)
        gray = (norm * 0.3 * 255).astype(np.uint8)
        overlay[..., 0] = gray
        overlay[..., 1] = gray
        overlay[..., 2] = gray

        # Observed axon signal in green
        if np.any(cleaned_mask):
            overlay[..., 1] = np.where(cleaned_mask, 200, overlay[..., 1])
            overlay[..., 0] = np.where(cleaned_mask, overlay[..., 0] // 3, overlay[..., 0])
            overlay[..., 2] = np.where(cleaned_mask, overlay[..., 2] // 3, overlay[..., 2])

        # Faint connected signal in cyan
        if np.any(faint_connected):
            overlay[..., 1] = np.where(faint_connected, 220, overlay[..., 1])
            overlay[..., 2] = np.where(faint_connected, 220, overlay[..., 2])

        # Strong seeds in bright green
        if np.any(strong_mask):
            overlay[..., 1] = np.where(strong_mask, 255, overlay[..., 1])
            overlay[..., 0] = np.where(strong_mask, overlay[..., 0] // 2, overlay[..., 0])

        return overlay
