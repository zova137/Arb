from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from arb.models.processing import (
    BackgroundMethod,
    ChannelSelection,
    CorrectionResult,
    ProcessingConfig,
)
from arb.services.background_estimation_service import (
    BackgroundEstimationService,
)
from arb.services.channel_extraction_service import (
    ChannelExtractionService,
)


class BackgroundCorrectionError(Exception):
    pass


ProgressCallback = Callable[[int, int, str], None]


class BackgroundCorrectionService:

    def __init__(self) -> None:
        self._cancelled = False
        self._results: dict[str, CorrectionResult] = {}

    @property
    def results(self) -> dict[str, CorrectionResult]:
        return dict(self._results)

    def cancel(self) -> None:
        self._cancelled = True

    def reset(self) -> None:
        self._cancelled = False
        self._results.clear()

    def process_single(
        self,
        record_id: str,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        config: ProcessingConfig,
    ) -> CorrectionResult:
        original_dtype = str(image.dtype)

        try:
            channel_img = ChannelExtractionService.extract(
                image, config.channel
            )
        except Exception as exc:
            result = CorrectionResult(
                record_id=record_id,
                method=config.method,
                channel=config.channel,
                parameters=_config_to_params(config),
                original_dtype=original_dtype,
                status="failed",
                error=str(exc),
            )
            self._results[record_id] = result
            return result

        mask_bool: Optional[np.ndarray] = None
        if mask is not None:
            mask_bool = mask.astype(bool, copy=False)

        est_bg, bg_value = BackgroundEstimationService.estimate(
            channel_img,
            mask_bool,
            config.method,
            config.morph_radius,
            config.gaussian_sigma,
            config.percentile,
        )

        warnings: list[str] = []
        corrected = channel_img.copy()

        if config.method == BackgroundMethod.NONE:
            pass

        elif config.method == BackgroundMethod.MORPHOLOGICAL_OPENING:
            if est_bg is not None:
                corrected = channel_img - est_bg
                if config.clip_negative:
                    corrected = np.clip(corrected, 0, None)

        elif config.method == BackgroundMethod.GAUSSIAN:
            if est_bg is not None:
                corrected = channel_img - est_bg
                if config.clip_negative:
                    corrected = np.clip(corrected, 0, None)

        elif config.method == BackgroundMethod.PERCENTILE:
            if bg_value is not None:
                corrected = channel_img - bg_value
                if config.clip_negative:
                    corrected = np.clip(corrected, 0, None)

        if config.method != BackgroundMethod.NONE and mask_bool is not None:
            outside = ~mask_bool
            corrected[outside] = channel_img[outside]

        bg_for_return: Optional[np.ndarray] = None
        if est_bg is not None:
            bg_for_return = est_bg.copy()

        result = CorrectionResult(
            record_id=record_id,
            method=config.method,
            channel=config.channel,
            parameters=_config_to_params(config),
            original_dtype=original_dtype,
            estimated_background=bg_for_return,
            background_value=bg_value,
            corrected_array=corrected.astype(np.float64),
            status="completed",
            warnings=warnings,
        )
        self._results[record_id] = result
        return result

    def process_batch(
        self,
        records: list[tuple[str, np.ndarray, Optional[np.ndarray]]],
        config: ProcessingConfig,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> list[CorrectionResult]:
        self._cancelled = False
        results: list[CorrectionResult] = []
        total = len(records)

        for i, (record_id, image, mask) in enumerate(records):
            if self._cancelled:
                break
            if progress_callback:
                progress_callback(i, total, record_id)

            result = self.process_single(
                record_id, image, mask, config
            )
            results.append(result)

        return results


def _config_to_params(config: ProcessingConfig) -> dict:
    return {
        "method": config.method.value,
        "channel": config.channel.value,
        "morph_radius": config.morph_radius,
        "gaussian_sigma": config.gaussian_sigma,
        "percentile": config.percentile,
        "clip_negative": config.clip_negative,
    }
