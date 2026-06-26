from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation

from arb.models.processing import (
    NoiseEstimate,
    ThresholdConfig,
    ThresholdMethod,
    ThresholdResult,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]
MAD_SCALE = 1.4826


class AxonThresholdingService:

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
        config: ThresholdConfig,
    ) -> ThresholdResult:
        try:
            if image.ndim != 2:
                raise ValueError(f"Thresholding requires a 2D image; got shape {image.shape}")
            if mask is not None:
                if mask.ndim != 2:
                    raise ValueError(f"Mask must be 2D; got shape {mask.shape}")
                if image.shape != mask.shape:
                    raise ValueError(
                        f"Image and mask dimensions differ: "
                        f"image={image.shape}, mask={mask.shape}"
                    )
                if not np.any(mask):
                    return ThresholdResult(
                        record_id=record_id,
                        method=config.method,
                        parameters=_config_to_params(config),
                        status="failed",
                        error="Anatomical mask is empty - no region to threshold",
                    )

            mask_bool = mask.astype(bool, copy=False) if mask is not None else np.ones_like(image, dtype=bool)
            masked_pixels = image[mask_bool]

            if len(masked_pixels) == 0 or not np.all(np.isfinite(masked_pixels)):
                return ThresholdResult(
                    record_id=record_id,
                    method=config.method,
                    parameters=_config_to_params(config),
                    status="failed",
                    error="No valid finite pixels in the masked region",
                )

            # Noise estimation
            bg_median = float(np.median(masked_pixels))
            mad = float(np.median(np.abs(masked_pixels - bg_median)))
            noise = mad * MAD_SCALE if mad > 0 else 0.0
            noise_est = NoiseEstimate(background_median=bg_median, mad=mad, robust_noise=noise)

            # Dispatch to hybrid method
            if config.method == ThresholdMethod.AXON_PUNCTA_HYBRID:
                return self._process_axon_puncta_hybrid(
                    record_id, image, mask_bool, noise_est, config,
                )

            # Compute threshold values
            if config.method == ThresholdMethod.MANUAL:
                low = high = config.manual_threshold
            elif config.method == ThresholdMethod.OTSU:
                low = high = float(filters.threshold_otsu(masked_pixels))
            elif config.method == ThresholdMethod.TRIANGLE:
                low = high = float(filters.threshold_triangle(masked_pixels))
            elif config.method == ThresholdMethod.YEN:
                low = high = float(filters.threshold_yen(masked_pixels))
            elif config.method == ThresholdMethod.LI:
                low = high = float(filters.threshold_li(masked_pixels))
            elif config.method == ThresholdMethod.LOCAL_ADAPTIVE:
                if config.local_window_size % 2 == 0:
                    raise ValueError(f"Local window size must be odd; got {config.local_window_size}")
                thresh = filters.threshold_local(
                    image, block_size=config.local_window_size,
                    method="gaussian" if config.local_gaussian_weight else "mean",
                    offset=config.local_offset,
                )
                raw = image > thresh
                if mask_bool is not None:
                    raw = raw & mask_bool
                return self._finish_result(record_id, config, raw, mask_bool, noise_est,
                                           low_used=None, high_used=None)
            elif config.method == ThresholdMethod.BACKGROUND_MEDIAN:
                low = high = bg_median + config.bg_noise_multiplier * noise
            elif config.method == ThresholdMethod.HYSTERESIS:
                low = bg_median + config.low_threshold * noise
                high = bg_median + config.high_threshold * noise
                if high < low:
                    return ThresholdResult(
                        record_id=record_id,
                        method=config.method,
                        parameters=_config_to_params(config),
                        status="failed",
                        error=f"High threshold ({high:.4f}) must be >= low threshold ({low:.4f})",
                    )
                if high == low:
                    raw = image > low
                else:
                    raw = filters.apply_hysteresis_threshold(image, low, high)
                if mask_bool is not None:
                    raw = raw & mask_bool
                return self._finish_result(record_id, config, raw, mask_bool, noise_est,
                                           low_used=low, high_used=high)
            else:
                raise ValueError(f"Unknown threshold method: {config.method}")

            # Single-threshold methods
            raw = image >= low if config.method == ThresholdMethod.MANUAL else image > low
            if mask_bool is not None:
                raw = raw & mask_bool
            return self._finish_result(record_id, config, raw, mask_bool, noise_est,
                                       low_used=low, high_used=high)

        except Exception as exc:
            logger.exception("Thresholding failed for %s", record_id)
            return ThresholdResult(
                record_id=record_id,
                method=config.method,
                parameters=_config_to_params(config),
                status="failed",
                error=str(exc),
            )

    def process_batch(
        self,
        records: list[tuple[str, np.ndarray, Optional[np.ndarray]]],
        config: ThresholdConfig,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> list[ThresholdResult]:
        self._cancelled = False
        results: list[ThresholdResult] = []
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
    # Axon + Puncta Hybrid
    # ------------------------------------------------------------------

    def _process_axon_puncta_hybrid(
        self,
        record_id: str,
        image: np.ndarray,
        mask_bool: np.ndarray,
        noise_est: NoiseEstimate,
        config: ThresholdConfig,
    ) -> ThresholdResult:
        bg = noise_est.background_median
        noise = noise_est.robust_noise

        # Thresholds
        low = bg + config.low_noise_multiplier * noise
        high = bg + config.high_noise_multiplier * noise
        puncta_th = bg + config.puncta_noise_multiplier * noise

        warnings: list[str] = []

        if high < low:
            return ThresholdResult(
                record_id=record_id, method=config.method,
                parameters=_config_to_params(config),
                status="failed",
                error=f"High threshold ({high:.4f}) must be >= low threshold ({low:.4f})",
            )
        if config.puncta_min_area > config.puncta_max_area:
            return ThresholdResult(
                record_id=record_id, method=config.method,
                parameters=_config_to_params(config),
                status="failed",
                error=f"Min punctum area ({config.puncta_min_area}) exceeds max ({config.puncta_max_area})",
            )

        # Branch 1: Hysteresis axon detection
        if high == low:
            hyst_raw = image > low
        else:
            hyst_raw = filters.apply_hysteresis_threshold(image, low, high)
        hyst_raw = hyst_raw & mask_bool
        hyst_cleaned, _ = self._apply_hybrid_cleanup(hyst_raw, config, is_axon=True)
        hyst_labeled, hyst_n = ndi.label(hyst_cleaned)
        hyst_pixels = int(np.sum(hyst_cleaned))

        # Branch 2: Puncta detection
        puncta_candidates, candidate_labels = ndi.label(
            (image > puncta_th) & mask_bool & ~hyst_cleaned
        )
        candidate_count = candidate_labels
        properties = measure.regionprops(puncta_candidates, intensity_image=image)

        accepted_mask = np.zeros_like(mask_bool, dtype=bool)
        rejected_mask = np.zeros_like(mask_bool, dtype=bool)

        for prop in properties:
            coords = prop.coords
            area = prop.area
            if area < config.puncta_min_area or area > config.puncta_max_area:
                rejected_mask[coords[:, 0], coords[:, 1]] = True
                continue
            mean_intensity = prop.intensity_mean
            contrast_ok = self._check_local_contrast(
                image, coords, mean_intensity, mask_bool, config.puncta_min_contrast,
            )
            if not contrast_ok:
                rejected_mask[coords[:, 0], coords[:, 1]] = True
                continue
            if config.use_circularity_filter:
                circ = 4 * np.pi * area / (prop.perimeter ** 2) if prop.perimeter > 0 else 0
                if circ < config.puncta_circularity_min:
                    rejected_mask[coords[:, 0], coords[:, 1]] = True
                    continue
            if config.use_solidity_filter:
                if prop.solidity < config.puncta_solidity_min:
                    rejected_mask[coords[:, 0], coords[:, 1]] = True
                    continue
            accepted_mask[coords[:, 0], coords[:, 1]] = True

        accepted_count = int(np.sum(accepted_mask))
        rejected_count = int(np.sum(rejected_mask))

        # Combined mask
        combined_raw = hyst_cleaned | accepted_mask

        # Conservative cleanup on combined mask
        cleaned_combined, removed_count = self._apply_hybrid_cleanup(
            combined_raw, config, is_axon=False,
        )

        labeled_combined, n_combined = ndi.label(cleaned_combined)
        combined_pixels = int(np.sum(cleaned_combined))
        total_masked = int(np.sum(mask_bool))
        coverage = (combined_pixels / total_masked * 100) if total_masked > 0 else 0.0

        if n_combined > 0:
            areas = [np.sum(labeled_combined == i) for i in range(1, n_combined + 1)]
            median_area = float(np.median(areas))
        else:
            median_area = 0.0

        if hyst_pixels == 0:
            warnings.append("No axon signal detected")
        if accepted_count == 0 and candidate_count > 0:
            warnings.append("No puncta accepted")
        if candidate_count == 0:
            warnings.append("No puncta candidates found")
        if coverage > 90:
            warnings.append(f"Combined mask coverage is high ({coverage:.1f}%)")
        if accepted_count > 500:
            warnings.append(f"Large number of accepted puncta ({accepted_count})")
        if noise_est.mad == 0:
            warnings.append("Zero MAD — noise estimate is zero")

        return ThresholdResult(
            record_id=record_id,
            method=config.method,
            parameters=_config_to_params(config),
            raw_mask=combined_raw.astype(np.uint8) * 255,
            cleaned_mask=cleaned_combined.astype(np.uint8) * 255,
            noise_estimate=noise_est,
            low_threshold_used=low,
            high_threshold_used=high,
            puncta_threshold_used=puncta_th,
            signal_pixel_count=combined_pixels,
            mask_coverage_percent=coverage,
            connected_component_count=n_combined,
            median_object_area=median_area,
            removed_object_count=removed_count,
            status="completed",
            warnings=warnings,
            hysteresis_axon_mask=hyst_cleaned.astype(np.uint8) * 255,
            puncta_candidate_mask=(puncta_candidates > 0).astype(np.uint8) * 255,
            accepted_puncta_mask=accepted_mask.astype(np.uint8) * 255,
            rejected_puncta_mask=rejected_mask.astype(np.uint8) * 255,
            combined_raw_mask=combined_raw.astype(np.uint8) * 255,
            hysteresis_signal_pixels=hyst_pixels,
            puncta_candidate_count=candidate_count,
            accepted_puncta_count=accepted_count,
            rejected_puncta_count=rejected_count,
        )

    def _check_local_contrast(
        self,
        image: np.ndarray,
        coords: np.ndarray,
        candidate_mean: float,
        mask_bool: np.ndarray,
        min_contrast: float,
    ) -> bool:
        ys, xs = coords[:, 0], coords[:, 1]
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        h, w = image.shape
        r = int(np.ceil(np.sqrt(len(coords)))) + 2
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        local_region = image[y0:y1, x0:x1]
        local_mask = mask_bool[y0:y1, x0:x1]
        # Exclude the candidate coords from local background
        bg_mask = np.ones_like(local_region, dtype=bool)
        for y, x in zip(ys, xs):
            dy, dx = y - y0, x - x0
            if 0 <= dy < bg_mask.shape[0] and 0 <= dx < bg_mask.shape[1]:
                bg_mask[dy, dx] = False
        bg_mask = bg_mask & local_mask
        if np.any(bg_mask):
            local_bg = float(np.median(local_region[bg_mask]))
        else:
            local_bg = float(np.median(image[mask_bool]))
        return (candidate_mean - local_bg) >= min_contrast

    def _apply_hybrid_cleanup(
        self,
        mask: np.ndarray,
        config: ThresholdConfig,
        is_axon: bool,
    ) -> tuple[np.ndarray, int]:
        cleaned = mask.copy()
        removed = 0

        if config.remove_isolated_pixels:
            cleaned = ndi.binary_opening(cleaned, structure=np.ones((3, 3))).astype(bool)

        if config.min_object_area > 0:
            labeled, n_labels = ndi.label(cleaned)
            for i in range(1, n_labels + 1):
                area = np.sum(labeled == i)
                if area < config.min_object_area:
                    cleaned[labeled == i] = False
                    removed += 1

        if not is_axon:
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

        return cleaned.astype(bool), removed

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _finish_result(
        self,
        record_id: str,
        config: ThresholdConfig,
        raw: np.ndarray,
        mask_bool: Optional[np.ndarray],
        noise_est: NoiseEstimate,
        low_used: Optional[float] = None,
        high_used: Optional[float] = None,
    ) -> ThresholdResult:
        cleaned, removed_count = self._apply_cleanup(raw, config)

        labeled, n_labels = ndi.label(cleaned)
        signal_pixels = int(np.sum(cleaned))
        total_masked = int(np.sum(mask_bool)) if mask_bool is not None else cleaned.size
        coverage = (signal_pixels / total_masked * 100) if total_masked > 0 else 0.0

        if n_labels > 0:
            areas = [np.sum(labeled == i) for i in range(1, n_labels + 1)]
            median_area = float(np.median(areas))
        else:
            median_area = 0.0

        warnings: list[str] = []
        if signal_pixels == 0:
            warnings.append("No signal detected")
        if coverage > 90:
            warnings.append(f"Mask coverage is unusually high ({coverage:.1f}%)")
        if n_labels > 500:
            warnings.append(f"Large number of isolated components ({n_labels})")
        if low_used is not None and low_used < noise_est.background_median:
            warnings.append(f"Low threshold ({low_used:.4f}) is below background median ({noise_est.background_median:.4f})")
        if low_used is not None and high_used is not None and high_used <= low_used:
            warnings.append(f"High threshold ({high_used:.4f}) is not greater than low threshold ({low_used:.4f})")

        return ThresholdResult(
            record_id=record_id,
            method=config.method,
            parameters=_config_to_params(config),
            raw_mask=raw.astype(np.uint8) * 255,
            cleaned_mask=cleaned.astype(np.uint8) * 255,
            noise_estimate=noise_est,
            low_threshold_used=low_used,
            high_threshold_used=high_used,
            signal_pixel_count=signal_pixels,
            mask_coverage_percent=coverage,
            connected_component_count=n_labels,
            median_object_area=median_area,
            removed_object_count=removed_count,
            status="completed",
            warnings=warnings,
        )

    def _apply_cleanup(
        self, raw: np.ndarray, config: ThresholdConfig
    ) -> tuple[np.ndarray, int]:
        cleaned = raw.copy()
        removed = 0

        if config.remove_isolated_pixels:
            cleaned = ndi.binary_opening(cleaned, structure=np.ones((3, 3))).astype(bool)

        if config.min_object_area > 0:
            labeled, n_labels = ndi.label(cleaned)
            for i in range(1, n_labels + 1):
                area = np.sum(labeled == i)
                if area < config.min_object_area:
                    cleaned[labeled == i] = False
                    removed += 1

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

        return cleaned.astype(bool), removed


def _config_to_params(config: ThresholdConfig) -> dict:
    return {
        "method": config.method.value,
        "manual_threshold": config.manual_threshold,
        "low_threshold": config.low_threshold,
        "high_threshold": config.high_threshold,
        "local_window_size": config.local_window_size,
        "local_offset": config.local_offset,
        "local_gaussian_weight": config.local_gaussian_weight,
        "bg_noise_multiplier": config.bg_noise_multiplier,
        "min_object_area": config.min_object_area,
        "fill_holes": config.fill_holes,
        "remove_isolated_pixels": config.remove_isolated_pixels,
        "morph_opening": config.morph_opening,
        "morph_closing": config.morph_closing,
        "exclude_border_objects": config.exclude_border_objects,
        "low_noise_multiplier": config.low_noise_multiplier,
        "high_noise_multiplier": config.high_noise_multiplier,
        "puncta_noise_multiplier": config.puncta_noise_multiplier,
        "puncta_min_area": config.puncta_min_area,
        "puncta_max_area": config.puncta_max_area,
        "puncta_min_contrast": config.puncta_min_contrast,
        "use_circularity_filter": config.use_circularity_filter,
        "puncta_circularity_min": config.puncta_circularity_min,
        "use_solidity_filter": config.use_solidity_filter,
        "puncta_solidity_min": config.puncta_solidity_min,
    }
