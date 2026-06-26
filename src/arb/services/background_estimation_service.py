from __future__ import annotations

from typing import Optional

import numpy as np

from arb.models.processing import BackgroundMethod, ChannelSelection


class BackgroundEstimationError(Exception):
    pass


class BackgroundEstimationService:

    @staticmethod
    def estimate(
        image: np.ndarray,
        mask: Optional[np.ndarray],
        method: BackgroundMethod,
        morph_radius: int = 30,
        gaussian_sigma: float = 30.0,
        percentile: float = 10.0,
    ) -> tuple[np.ndarray | None, float | None]:
        if method == BackgroundMethod.NONE:
            return None, None

        if method == BackgroundMethod.MORPHOLOGICAL_OPENING:
            bg = BackgroundEstimationService._morphological_opening(
                image, morph_radius
            )
            return bg, None

        if method == BackgroundMethod.GAUSSIAN:
            bg = BackgroundEstimationService._gaussian_background(
                image, gaussian_sigma
            )
            return bg, None

        if method == BackgroundMethod.PERCENTILE:
            bg_value = BackgroundEstimationService._percentile_background(
                image, mask, percentile
            )
            return None, bg_value

        raise BackgroundEstimationError(f"Unknown method: {method}")

    @staticmethod
    def _morphological_opening(
        image: np.ndarray, radius: int
    ) -> np.ndarray:
        from scipy.ndimage import grey_dilation, grey_erosion

        if radius < 1:
            raise BackgroundEstimationError(
                "Morphological radius must be >= 1"
            )
        size = 2 * radius + 1
        y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        se = x * x + y * y <= radius * radius

        eroded = grey_erosion(image, footprint=se)
        opened = grey_dilation(eroded, footprint=se)
        return opened

    @staticmethod
    def _gaussian_background(
        image: np.ndarray, sigma: float
    ) -> np.ndarray:
        from scipy.ndimage import gaussian_filter

        if sigma <= 0:
            raise BackgroundEstimationError(
                "Gaussian sigma must be > 0"
            )
        return gaussian_filter(image.astype(np.float64), sigma=sigma)

    @staticmethod
    def _percentile_background(
        image: np.ndarray,
        mask: Optional[np.ndarray],
        percentile: float,
    ) -> float:
        if not 0 <= percentile <= 100:
            raise BackgroundEstimationError(
                "Percentile must be between 0 and 100"
            )
        if mask is not None:
            mask_bool = mask.astype(bool, copy=False)
            if not mask_bool.any():
                raise BackgroundEstimationError(
                    "Empty mask — no valid pixels for percentile estimation"
                )
            values = image[mask_bool]
        else:
            values = image.ravel()
        if values.size == 0:
            raise BackgroundEstimationError(
                "No valid pixels for percentile estimation"
            )
        return float(np.percentile(values, percentile))
