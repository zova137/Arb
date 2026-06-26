from __future__ import annotations

import numpy as np

from arb.models.processing import ChannelSelection


class ChannelExtractionError(Exception):
    pass


class ChannelExtractionService:

    @staticmethod
    def get_channel_count(image: np.ndarray) -> int:
        if image.ndim == 2:
            return 1
        if image.ndim == 3:
            return image.shape[2]
        raise ChannelExtractionError(
            f"Unexpected array dimensions: {image.ndim}"
        )

    @staticmethod
    def extract(
        image: np.ndarray,
        channel: ChannelSelection,
    ) -> np.ndarray:
        if image.ndim == 2:
            if channel != ChannelSelection.GRAYSCALE:
                raise ChannelExtractionError(
                    f"Cannot extract '{channel.value}' from "
                    f"single-channel (grayscale) image"
                )
            return image.astype(np.float64, copy=False)

        if image.ndim != 3:
            raise ChannelExtractionError(
                f"Cannot extract channel from {image.ndim}D array"
            )

        nc = image.shape[2]
        float_img = image.astype(np.float64, copy=False)

        if channel == ChannelSelection.GRAYSCALE:
            if nc >= 3:
                return (
                    0.299 * float_img[:, :, 0]
                    + 0.587 * float_img[:, :, 1]
                    + 0.114 * float_img[:, :, 2]
                )
            return float_img[:, :, 0]

        if channel == ChannelSelection.RED:
            if nc < 1:
                raise ChannelExtractionError("No red channel (channel 0)")
            return float_img[:, :, 0]

        if channel == ChannelSelection.GREEN:
            if nc < 2:
                raise ChannelExtractionError("No green channel (channel 1)")
            return float_img[:, :, 1]

        if channel == ChannelSelection.BLUE:
            if nc < 3:
                raise ChannelExtractionError("No blue channel (channel 2)")
            return float_img[:, :, 2]

        if channel == ChannelSelection.MAX_PROJECTION:
            if nc < 2:
                return float_img[:, :, 0]
            return float_img.max(axis=2)

        if channel == ChannelSelection.MEAN:
            if nc < 2:
                return float_img[:, :, 0]
            return float_img.mean(axis=2)

        raise ChannelExtractionError(f"Unknown channel: {channel}")

    @staticmethod
    def validate_channel(
        image: np.ndarray, channel: ChannelSelection
    ) -> None:
        nc = ChannelExtractionService.get_channel_count(image)
        if nc == 1 and channel != ChannelSelection.GRAYSCALE:
            raise ChannelExtractionError(
                f"Single-channel image cannot use "
                f"'{channel.value}' selection"
            )
        if nc == 2 and channel in (
            ChannelSelection.BLUE,
            ChannelSelection.RED,
            ChannelSelection.GREEN,
        ):
            raise ChannelExtractionError(
                f"2-channel image cannot use "
                f"'{channel.value}' selection"
            )
