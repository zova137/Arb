from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from arb.models.processing import (
    NormalizationConfig,
    NormalizationMethod,
    NormalizationResult,
)

ProgressCallback = Callable[[int, int, str], None]

ROBUST_SCALE_FACTOR = 1.4826


class IntensityNormalizationError(Exception):
    pass


@dataclass
class DatasetReferences:
    center: float
    scale: float
    robust_scale: Optional[float]
    total_valid_pixels: int
    method: NormalizationMethod
    """Dataset-wide Z-score references (only used by Z-score method)."""


class IntensityNormalizationService:

    def __init__(self) -> None:
        self._cancelled = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def results(self) -> dict[str, NormalizationResult]:
        import copy
        return copy.copy(self._results) if hasattr(self, "_results") else {}

    def reset(self) -> None:
        self._results: dict[str, NormalizationResult] = {}

    def compute_dataset_references(
        self,
        records: list[tuple[str, np.ndarray, Optional[np.ndarray]]],
        config: NormalizationConfig,
    ) -> DatasetReferences:
        all_pixels = self._collect_masked_pixels(records)
        if len(all_pixels) == 0:
            raise IntensityNormalizationError(
                "No valid finite pixels across the dataset. Check that masks overlap image regions."
            )

        median = float(np.median(all_pixels))
        mean = float(np.mean(all_pixels))

        if config.method == NormalizationMethod.Z_SCORE and config.z_score_center == "median":
            center = median
        else:
            center = mean

        if config.method == NormalizationMethod.Z_SCORE and config.z_score_scale == "mad":
            mad = float(np.median(np.abs(all_pixels - median)))
            if mad == 0:
                raise IntensityNormalizationError(
                    "Dataset MAD is zero. Cannot compute robust Z-score. "
                    "All valid pixels have the same intensity value."
                )
            scale = mad * ROBUST_SCALE_FACTOR
            robust_scale = scale
        else:
            std = float(np.std(all_pixels))
            if std == 0:
                raise IntensityNormalizationError(
                    "Dataset standard deviation is zero. Cannot compute Z-score. "
                    "All valid pixels have the same intensity value."
                )
            scale = std
            robust_scale = None

        return DatasetReferences(
            center=center,
            scale=scale,
            robust_scale=robust_scale,
            total_valid_pixels=len(all_pixels),
            method=config.method,
        )

    def _compute_group_references(
        self,
        records: list[tuple[str, np.ndarray, Optional[np.ndarray]]],
        config: NormalizationConfig,
        reference_images: Optional[dict[str, tuple[np.ndarray, Optional[np.ndarray]]]] = None,
    ) -> tuple[Optional[float], Optional[float], Optional[float], Optional[tuple[np.ndarray, np.ndarray]]]:
        lower_ref: Optional[float] = None
        upper_ref: Optional[float] = None
        ref_median: Optional[float] = None
        ref_hist: Optional[tuple[np.ndarray, np.ndarray]] = None

        if config.method == NormalizationMethod.ROBUST_PERCENTILE:
            all_pixels = self._collect_masked_pixels(records)
            if len(all_pixels) > 0:
                lower_ref = float(np.percentile(all_pixels, config.lower_percentile))
                upper_ref = float(np.percentile(all_pixels, config.upper_percentile))

        elif config.method in (NormalizationMethod.REFERENCE_MEDIAN, NormalizationMethod.REFERENCE_PERCENTILES, NormalizationMethod.HISTOGRAM_MATCHING):
            if reference_images and config.reference_record_id in reference_images:
                ref_img, ref_mask = reference_images[config.reference_record_id]
                ref_pixels = self._collect_masked_pixels([("ref", ref_img, ref_mask)])
                if len(ref_pixels) > 0:
                    if config.method == NormalizationMethod.REFERENCE_MEDIAN:
                        ref_median = float(np.median(ref_pixels))
                    elif config.method == NormalizationMethod.REFERENCE_PERCENTILES:
                        lower_ref = float(np.percentile(ref_pixels, config.lower_percentile))
                        upper_ref = float(np.percentile(ref_pixels, config.upper_percentile))
                    elif config.method == NormalizationMethod.HISTOGRAM_MATCHING:
                        hist, bins = np.histogram(ref_pixels, bins=256, density=True)
                        cdf = np.cumsum(hist)
                        cdf = cdf / cdf[-1]
                        ref_hist = (cdf, bins)

        return lower_ref, upper_ref, ref_median, ref_hist

    def process_single(
        self,
        record_id: str,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        config: NormalizationConfig,
        lower_ref: Optional[float] = None,
        upper_ref: Optional[float] = None,
        ref_median: Optional[float] = None,
        ref_histogram: Optional[tuple[np.ndarray, np.ndarray]] = None,
        dataset_refs: Optional[DatasetReferences] = None,
    ) -> NormalizationResult:
        try:
            if image.ndim != 2:
                raise ValueError(
                    f"Normalization requires a 2D scientific intensity image; "
                    f"received shape {image.shape}. "
                    f"Extract the scientific channel before normalization."
                )
            if mask is not None:
                if mask.ndim != 2:
                    raise ValueError(f"Anatomical mask must be 2D; received shape {mask.shape}")
                if image.shape != mask.shape:
                    raise ValueError(
                        f"Image and mask dimensions differ: "
                        f"image={image.shape}, mask={mask.shape}"
                    )

            inp = image.astype(np.float64, copy=False)

            if config.method == NormalizationMethod.NONE:
                out = inp.astype(np.float32, copy=False)
                result = self._build_result(record_id, config, out, inp, mask)
                result.status = "completed"
                return result

            if config.method == NormalizationMethod.ROBUST_PERCENTILE:
                return self._robust_percentile(record_id, inp, mask, config, lower_ref, upper_ref)

            if config.method == NormalizationMethod.REFERENCE_MEDIAN:
                return self._reference_median(record_id, inp, mask, config, ref_median)

            if config.method == NormalizationMethod.REFERENCE_PERCENTILES:
                return self._reference_percentiles(record_id, inp, mask, config, lower_ref, upper_ref)

            if config.method == NormalizationMethod.HISTOGRAM_MATCHING:
                return self._histogram_matching(record_id, inp, mask, config, ref_histogram)

            if config.method == NormalizationMethod.Z_SCORE:
                return self._z_score(record_id, inp, mask, config, dataset_refs)

            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error=f"Unknown normalization method: {config.method}",
            )

        except Exception as exc:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error=str(exc),
            )

    def process_batch(
        self,
        groups: list[tuple[str, list[tuple[str, np.ndarray, Optional[np.ndarray]]]]],
        config: NormalizationConfig,
        progress_callback: Optional[ProgressCallback] = None,
        reference_images: Optional[dict[str, tuple[np.ndarray, Optional[np.ndarray]]]] = None,
    ) -> list[NormalizationResult]:
        self._cancelled = False
        all_results: list[NormalizationResult] = []
        total = sum(len(recs) for _, recs in groups)

        done = 0
        for group_key, records in groups:
            if self._cancelled:
                break

            lower_ref, upper_ref, ref_median, ref_hist = self._compute_group_references(
                records, config, reference_images
            )

            dataset_refs: Optional[DatasetReferences] = None
            if config.method == NormalizationMethod.Z_SCORE:
                try:
                    dataset_refs = self.compute_dataset_references(records, config)
                except IntensityNormalizationError as exc:
                    for rid, _, _ in records:
                        all_results.append(NormalizationResult(
                            record_id=rid,
                            method=config.method,
                            channel=config.channel,
                            parameters=_config_to_params(config),
                            status="failed",
                            error=str(exc),
                        ))
                        done += 1
                        if progress_callback:
                            progress_callback(done, total, rid)
                    continue

            for record_id, image, mask in records:
                if self._cancelled:
                    break
                if progress_callback:
                    progress_callback(done, total, record_id)

                result = self.process_single(
                    record_id, image, mask, config,
                    lower_ref=lower_ref,
                    upper_ref=upper_ref,
                    ref_median=ref_median,
                    ref_histogram=ref_hist,
                    dataset_refs=dataset_refs,
                )
                all_results.append(result)
                done += 1

        return all_results

    # ------------------------------------------------------------------
    # Per-method implementations
    # ------------------------------------------------------------------

    def _robust_percentile(
        self,
        record_id: str,
        inp: np.ndarray,
        mask: Optional[np.ndarray],
        config: NormalizationConfig,
        lower_ref: Optional[float],
        upper_ref: Optional[float],
    ) -> NormalizationResult:
        mask_bool, masked_inp = self._apply_mask(inp, mask)
        if len(masked_inp) == 0:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="No valid masked pixels for percentile normalization",
            )
        if lower_ref is None or upper_ref is None:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="Group reference percentiles not computed (empty group?)",
            )
        if upper_ref <= lower_ref:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error=(
                    f"Reference upper percentile ({upper_ref}) must exceed "
                    f"lower percentile ({lower_ref}). "
                    f"All masked pixels may have identical values."
                ),
            )

        out_float64 = np.clip(inp, lower_ref, upper_ref)
        out_float64 = (out_float64 - lower_ref) / (upper_ref - lower_ref)
        out_float64 = out_float64 * (config.output_max - config.output_min) + config.output_min
        out = out_float64.astype(np.float32, copy=False)

        if mask_bool is not None:
            out[~mask_bool] = inp[~mask_bool].astype(np.float32, copy=False)

        result = self._build_result(record_id, config, out, inp, mask)
        output_range = config.output_max - config.output_min
        clipped_low = float(np.sum(masked_inp < lower_ref)) / max(len(masked_inp), 1) * 100
        clipped_high = float(np.sum(masked_inp > upper_ref)) / max(len(masked_inp), 1) * 100
        result.lower_reference = lower_ref
        result.upper_reference = upper_ref
        result.pct_clipped_low = clipped_low
        result.pct_clipped_high = clipped_high
        result.status = "completed"
        return result

    def _reference_median(
        self,
        record_id: str,
        inp: np.ndarray,
        mask: Optional[np.ndarray],
        config: NormalizationConfig,
        ref_median: Optional[float],
    ) -> NormalizationResult:
        mask_bool, masked_inp = self._apply_mask(inp, mask)
        if len(masked_inp) == 0:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="No valid masked pixels for reference median normalization",
            )
        if ref_median is None:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="Reference median is required for reference_median method but was not provided",
            )

        source_median = float(np.median(masked_inp))
        if source_median == 0:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="Source median is zero; cannot compute scaling factor",
            )

        scale = ref_median / source_median
        out = (inp * scale).astype(np.float32, copy=False)
        result = self._build_result(record_id, config, out, inp, mask)
        result.status = "completed"
        return result

    def _reference_percentiles(
        self,
        record_id: str,
        inp: np.ndarray,
        mask: Optional[np.ndarray],
        config: NormalizationConfig,
        lower_ref: Optional[float],
        upper_ref: Optional[float],
    ) -> NormalizationResult:
        mask_bool, masked_inp = self._apply_mask(inp, mask)
        if len(masked_inp) == 0:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="No valid masked pixels for reference percentile normalization",
            )
        if lower_ref is None or upper_ref is None:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="Reference percentiles not computed for reference_percentiles method",
            )
        if upper_ref <= lower_ref:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error=f"Reference upper percentile ({upper_ref}) must exceed lower ({lower_ref})",
            )

        out_float64 = np.clip(inp, lower_ref, upper_ref)
        out_float64 = (out_float64 - lower_ref) / (upper_ref - lower_ref)
        out_float64 = out_float64 * (config.output_max - config.output_min) + config.output_min
        out = out_float64.astype(np.float32, copy=False)

        if mask_bool is not None:
            out[~mask_bool] = inp[~mask_bool].astype(np.float32, copy=False)

        result = self._build_result(record_id, config, out, inp, mask)
        result.lower_reference = lower_ref
        result.upper_reference = upper_ref
        result.status = "completed"
        return result

    def _histogram_matching(
        self,
        record_id: str,
        inp: np.ndarray,
        mask: Optional[np.ndarray],
        config: NormalizationConfig,
        ref_histogram: Optional[tuple[np.ndarray, np.ndarray]],
    ) -> NormalizationResult:
        mask_bool, masked_inp = self._apply_mask(inp, mask)
        if len(masked_inp) == 0:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="No valid masked pixels for histogram matching",
            )
        if ref_histogram is None:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="Reference histogram is required for histogram_matching method",
            )

        ref_cdf, ref_bins = ref_histogram
        source_hist, source_bins = np.histogram(masked_inp, bins=256, density=True)
        source_cdf = np.cumsum(source_hist)
        source_cdf = source_cdf / source_cdf[-1]

        mapping = np.interp(source_cdf, ref_cdf, ref_bins[:-1])
        flat = inp.astype(np.float64, copy=True)
        if mask_bool is not None:
            flat[mask_bool] = np.interp(inp[mask_bool], source_bins[:-1], mapping)
        else:
            flat[:] = np.interp(inp.ravel(), source_bins[:-1], mapping)

        out = flat.astype(np.float32, copy=False)
        result = self._build_result(record_id, config, out, inp, mask)
        result.status = "completed"
        return result

    def _z_score(
        self,
        record_id: str,
        inp: np.ndarray,
        mask: Optional[np.ndarray],
        config: NormalizationConfig,
        dataset_refs: Optional[DatasetReferences],
    ) -> NormalizationResult:
        mask_bool, masked_inp = self._apply_mask(inp, mask)
        if len(masked_inp) == 0:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="No valid masked pixels for Z-score normalization",
            )
        if dataset_refs is None:
            return NormalizationResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                status="failed",
                error="Dataset references are required for Z-score normalization",
            )

        center = dataset_refs.center
        scale = dataset_refs.scale
        out_float64 = (inp - center) / scale
        if mask_bool is not None:
            out_float64[~mask_bool] = 0.0
        out = out_float64.astype(np.float32, copy=False)

        result = self._build_result(record_id, config, out, inp, mask)
        result.center = dataset_refs.center
        result.scale = dataset_refs.scale
        result.robust_scale = dataset_refs.robust_scale
        result.status = "completed"
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _apply_mask(
        self,
        inp: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> tuple[Optional[np.ndarray], np.ndarray]:
        if mask is not None:
            mask_bool = mask.astype(bool, copy=False)
            masked = inp[mask_bool]
        else:
            mask_bool = None
            masked = inp.ravel()
        return mask_bool, masked

    @staticmethod
    def _collect_masked_pixels(
        records: list[tuple[str, np.ndarray, Optional[np.ndarray]]],
    ) -> np.ndarray:
        pixels: list[np.ndarray] = []
        for _, image, mask in records:
            if image.ndim != 2:
                raise ValueError(
                    f"Normalization requires a 2D scientific intensity image; "
                    f"received shape {image.shape}"
                )
            if mask is not None:
                if mask.ndim != 2:
                    raise ValueError(f"Anatomical mask must be 2D; received shape {mask.shape}")
                if image.shape != mask.shape:
                    raise ValueError(
                        f"Image and mask dimensions differ: "
                        f"image={image.shape}, mask={mask.shape}"
                    )
                mask_bool = mask.astype(bool, copy=False)
                masked = image.astype(np.float64, copy=False)[mask_bool]
            else:
                masked = image.astype(np.float64, copy=False).ravel()
            masked = masked[np.isfinite(masked)]
            pixels.append(masked)
        if not pixels:
            return np.array([], dtype=np.float64)
        combined = np.concatenate(pixels)
        return combined

    def _build_result(
        self,
        record_id: str,
        config: NormalizationConfig,
        out: np.ndarray,
        inp: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> NormalizationResult:
        mask_bool = mask.astype(bool, copy=False) if mask is not None else None
        masked_out = out[mask_bool] if mask_bool is not None else out.ravel()
        masked_inp = inp[mask_bool] if mask_bool is not None else inp.ravel()

        return NormalizationResult(
            record_id=record_id,
            method=config.method,
            channel=config.channel,
            parameters=_config_to_params(config),
            normalized_array=out,
            median_before=float(np.median(masked_inp)) if len(masked_inp) > 0 else None,
            median_after=float(np.median(masked_out)) if len(masked_out) > 0 else None,
            min_before=float(masked_inp.min()) if len(masked_inp) > 0 else None,
            max_before=float(masked_inp.max()) if len(masked_inp) > 0 else None,
            min_after=float(masked_out.min()) if len(masked_out) > 0 else None,
            max_after=float(masked_out.max()) if len(masked_out) > 0 else None,
            valid_pixel_count=len(masked_out) if len(masked_out) > 0 else 0,
        )


def _config_to_params(config: NormalizationConfig) -> dict:
    params: dict = {
        "method": config.method.value,
        "channel": config.channel.value,
    }
    params["scope"] = config.scope.value
    params["lower_percentile"] = config.lower_percentile
    params["upper_percentile"] = config.upper_percentile
    params["output_min"] = config.output_min
    params["output_max"] = config.output_max
    if config.method in (
        NormalizationMethod.REFERENCE_MEDIAN,
        NormalizationMethod.REFERENCE_PERCENTILES,
        NormalizationMethod.HISTOGRAM_MATCHING,
    ):
        params["reference_record_id"] = config.reference_record_id
    if config.method == NormalizationMethod.Z_SCORE:
        params["z_score_center"] = config.z_score_center
        params["z_score_scale"] = config.z_score_scale
    return params
