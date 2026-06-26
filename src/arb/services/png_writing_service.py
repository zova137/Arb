from __future__ import annotations

import numpy as np
from PIL import Image

from arb.services.atomic_write_service import AtomicWriteService


class PngWritingService:

    @staticmethod
    def write_preview(path: str, data: np.ndarray) -> str:
        display = PngWritingService._normalize_for_preview(data)

        def writer(tmp: str) -> None:
            img = Image.fromarray(display)
            img.save(tmp, "PNG")

        return AtomicWriteService.write(path, writer)

    @staticmethod
    def _normalize_for_preview(data: np.ndarray) -> np.ndarray:
        arr = data.astype(np.float32)
        if arr.ndim == 2:
            pass
        elif arr.ndim == 3:
            if arr.shape[2] > 1:
                arr = arr.mean(axis=2)
            else:
                arr = arr[:, :, 0]
        else:
            arr = arr.astype(np.float32)
        lo, hi = arr.min(), arr.max()
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255
        else:
            arr = np.zeros_like(arr)
        return arr.astype(np.uint8)
