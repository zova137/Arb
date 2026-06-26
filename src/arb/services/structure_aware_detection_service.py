from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation

from arb.models.processing import (
    RidgeMethod,
    StructureAwareConfig,
    StructureAwareResult,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]


class StructureAwareDetectionService:
    """Structure-aware axon detection — ridge enhancement + orientation/coherence
    + observed-score map in a single pipeline.

    Run order per record:
      1. Denoise (Gaussian)
      2. Multi-scale ridge enhancement (Meijering / Frangi / Sato)
      3. Structure-tensor orientation & coherence
      4. Observed-score map = ridge_response × coherence
      5. Observed-fragment mask (threshold score map + min-area cleanup)
      6. Shared cleanup (min area, fill holes, etc.)
    """

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_single(
        self,
        record_id: str,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        config: StructureAwareConfig,
    ) -> StructureAwareResult:
        try:
            if image.ndim != 2:
                raise ValueError(
                    f"Structure-aware detection requires a 2D image; "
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
                    return StructureAwareResult(
                        record_id=record_id,
                        config=config,
                        status="failed",
                        error="Anatomical mask is empty — no region to process",
                    )

            mask_bool = (
                mask.astype(bool, copy=False)
                if mask is not None
                else np.ones_like(image, dtype=bool)
            )
            masked_pixels = image[mask_bool]

            if len(masked_pixels) == 0 or not np.all(np.isfinite(masked_pixels)):
                return StructureAwareResult(
                    record_id=record_id,
                    config=config,
                    status="failed",
                    error="No valid finite pixels in the masked region",
                )

            warnings: list[str] = []

            # ---- 1. Denoise ----
            denoised = self._denoise(image, config.denoise_sigma)

            # ---- 2. Ridge enhancement ----
            ridge_response = self._ridge_enhance(denoised, mask_bool, config)

            # ---- 3. Orientation & Coherence ----
            orientation_map, coherence_map = self._structure_tensor(
                denoised, mask_bool, config
            )

            # ---- 4. Observed-score map ----
            observed_score = self._observed_score(
                ridge_response, coherence_map, mask_bool
            )

            # ---- 5. Observed-fragment mask ----
            fragment_mask = self._threshold_score(
                observed_score, config.observed_score_threshold, mask_bool
            )
            # Remove tiny fragments below observed_min_area
            if config.observed_min_area > 0:
                labeled, n_labels = ndi.label(fragment_mask)
                for i in range(1, n_labels + 1):
                    if np.sum(labeled == i) < config.observed_min_area:
                        fragment_mask[labeled == i] = False

            if not np.any(fragment_mask):
                warnings.append("No observed fragments detected — score may be too low")

            # ---- 6. Cleanup (shared legacy) ----
            cleaned = self._apply_cleanup(fragment_mask, config)

            if not np.any(cleaned):
                warnings.append("All fragments removed by cleanup")

            return StructureAwareResult(
                record_id=record_id,
                config=config,
                denoised=denoised.astype(np.float32),
                ridge_response=ridge_response.astype(np.float32),
                orientation_map=orientation_map.astype(np.float32),
                coherence_map=coherence_map.astype(np.float32),
                observed_score_map=observed_score.astype(np.float32),
                observed_fragment_mask=fragment_mask.astype(np.uint8),
                cleaned_mask=cleaned.astype(np.uint8),
                status="completed",
                warnings=warnings,
            )

        except Exception as exc:
            logger.exception("Structure-aware detection failed for %s", record_id)
            return StructureAwareResult(
                record_id=record_id,
                config=config,
                status="failed",
                error=str(exc),
            )

    def process_batch(
        self,
        records: list[tuple[str, np.ndarray, Optional[np.ndarray]]],
        config: StructureAwareConfig,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> list[StructureAwareResult]:
        self._cancelled = False
        results: list[StructureAwareResult] = []
        total = len(records)

        for i, (record_id, image, mask) in enumerate(records):
            if self._cancelled:
                break
            if progress_callback:
                progress_callback(i, total, record_id)

            result = self.process_single(record_id, image, mask, config)
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------

    @staticmethod
    def _denoise(image: np.ndarray, sigma: float) -> np.ndarray:
        """Gaussian denoising."""
        if sigma <= 0:
            return image.copy()
        return ndi.gaussian_filter(image, sigma)

    @staticmethod
    def _ridge_enhance(
        image: np.ndarray,
        mask: np.ndarray,
        config: StructureAwareConfig,
    ) -> np.ndarray:
        """Multi-scale ridge filter response.

        Returns a float array with the same shape as *image* where
        bright tubular structures have high positive values.
        """
        if config.ridge_method == RidgeMethod.FRANGI:
            result = filters.frangi(
                image,
                sigmas=config.ridge_scales,
                alpha=config.ridge_alpha,
                beta=0.5,
                gamma=15.0,
                black_ridges=False,
            )
        elif config.ridge_method == RidgeMethod.SATO:
            result = filters.sato(
                image,
                sigmas=config.ridge_scales,
                black_ridges=False,
            )
        else:  # MEIJERING (default)
            result = filters.meijering(
                image,
                sigmas=config.ridge_scales,
                alpha=config.ridge_alpha,
                black_ridges=False,
            )

        # Zero outside mask
        result[~mask] = 0.0
        return result

    @staticmethod
    def _structure_tensor(
        image: np.ndarray,
        mask: np.ndarray,
        config: StructureAwareConfig,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute orientation and coherence from the structure tensor.

        Returns (orientation_map, coherence_map) where:
          - orientation: angle in radians in [0, π)
          - coherence: scalar in [0, 1]
        """
        sigma_grad = config.tensor_sigma
        sigma_int = config.coherence_sigma

        # Gradients (derivative of Gaussian)
        Ix = ndi.gaussian_filter(image, sigma_grad, order=(1, 0))
        Iy = ndi.gaussian_filter(image, sigma_grad, order=(0, 1))

        # Structure tensor components (integrated)
        Jxx = ndi.gaussian_filter(Ix * Ix, sigma_int)
        Jyy = ndi.gaussian_filter(Iy * Iy, sigma_int)
        Jxy = ndi.gaussian_filter(Ix * Iy, sigma_int)

        # Orientation:  θ = ½ arctan2(2Jxy, Jxx - Jyy)  in [0, π)
        orientation = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
        orientation = np.where(orientation < 0, orientation + np.pi, orientation)

        # Coherence:  C = sqrt((Jxx-Jyy)² + 4Jxy²) / (Jxx+Jyy)
        numerator = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy ** 2)
        denominator = Jxx + Jyy + 1e-10
        coherence = numerator / denominator
        coherence = np.clip(coherence, 0.0, 1.0)

        # Zero outside mask
        orientation[~mask] = 0.0
        coherence[~mask] = 0.0

        return orientation, coherence

    @staticmethod
    def _observed_score(
        ridge_response: np.ndarray,
        coherence: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Combine ridge response and coherence into a single score map."""
        score = ridge_response * coherence
        score[~mask] = 0.0
        return score

    @staticmethod
    def _threshold_score(
        score_map: np.ndarray,
        threshold: float,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Threshold the observed-score map to obtain fragment mask."""
        fragments = score_map > threshold
        fragments = fragments & mask
        return fragments

    # ------------------------------------------------------------------
    # Cleanup (shared with legacy thresholding)
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_cleanup(
        mask: np.ndarray,
        config: StructureAwareConfig,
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

        if config.morph_opening > 0:
            se = morphology.disk(config.morph_opening)
            cleaned = morphology.binary_opening(cleaned, se)

        if config.morph_closing > 0:
            se = morphology.disk(config.morph_closing)
            cleaned = morphology.binary_closing(cleaned, se)

        if config.exclude_border_objects:
            cleaned = segmentation.clear_border(cleaned)

        return cleaned
