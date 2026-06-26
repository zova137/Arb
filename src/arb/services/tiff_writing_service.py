from __future__ import annotations

import numpy as np

from arb.services.atomic_write_service import AtomicWriteService


class TiffWritingService:

    @staticmethod
    def write_float32_tiff(path: str, data: np.ndarray) -> str:
        import tifffile

        def writer(tmp: str) -> None:
            arr = np.ascontiguousarray(data.astype(np.float32, copy=False))
            tifffile.imwrite(tmp, arr)

        return AtomicWriteService.write(path, writer)

    @staticmethod
    def write_mask_tiff(path: str, mask: np.ndarray) -> str:
        import tifffile

        def writer(tmp: str) -> None:
            binary = (mask > 0).astype(np.uint8)
            tifffile.imwrite(tmp, binary)

        return AtomicWriteService.write(path, writer)

    @staticmethod
    def verify_tiff(path: str, expected_dtype: str, expected_shape: tuple[int, ...]) -> bool:
        import tifffile

        try:
            arr = tifffile.imread(path)
            if str(arr.dtype) != expected_dtype:
                return False
            if arr.shape != expected_shape:
                return False
            return True
        except Exception:
            return False
