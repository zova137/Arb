from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap

logger = logging.getLogger(__name__)


class PreviewError(Exception):
    pass


class PreviewService:

    @staticmethod
    def load_array(path: str) -> np.ndarray:
        ext = os.path.splitext(path)[1].lower()
        if ext in (".tif", ".tiff"):
            import tifffile

            return tifffile.imread(path)
        elif ext == ".png":
            with Image.open(path) as img:
                return np.array(img)
        raise ValueError(f"Unsupported file extension: {ext}")

    @staticmethod
    def normalize_for_display(array: np.ndarray) -> np.ndarray:
        arr = array.astype(np.float32)
        lo, hi = arr.min(), arr.max()
        if hi > lo:
            arr = (arr - lo) / (hi - lo)
        else:
            arr = np.zeros_like(arr)
        return (arr * 255).astype(np.uint8)

    @staticmethod
    def normalized_to_preview(
        normalized: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if normalized.size == 0:
            raise PreviewError("normalized array is empty")
        arr = normalized.astype(np.float32, copy=False)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        if mask is not None:
            mask_bool = mask.astype(bool, copy=False)
            valid = arr[mask_bool]
            if valid.size == 0:
                raise PreviewError("no valid masked pixels for display limits")
            lo = float(valid.min())
            hi = float(valid.max())
        else:
            valid = arr[np.isfinite(arr)]
            if valid.size == 0:
                raise PreviewError("no finite values for display limits")
            lo = float(valid.min())
            hi = float(valid.max())
        if hi > lo:
            display = np.clip(arr, lo, hi)
            display = ((display - lo) / (hi - lo) * 255).astype(np.uint8)
        else:
            display = np.zeros_like(arr, dtype=np.uint8)
        return np.ascontiguousarray(display)

    @staticmethod
    def array_to_qimage(array: np.ndarray) -> QImage:
        arr = np.ascontiguousarray(array)
        if arr.ndim == 2:
            h, w = arr.shape
            return QImage(
                arr.data, w, h, w, QImage.Format_Grayscale8
            )
        elif arr.ndim == 3 and arr.shape[2] == 3:
            h, w = arr.shape[:2]
            rgb = np.ascontiguousarray(arr[:, :, ::-1])
            return QImage(
                rgb.data, w, h, w * 3, QImage.Format_RGB888
            )
        elif arr.ndim == 3 and arr.shape[2] == 4:
            h, w = arr.shape[:2]
            rgba = np.ascontiguousarray(arr[:, :, [2, 1, 0, 3]])
            return QImage(
                rgba.data, w, h, w * 4, QImage.Format_RGBA8888
            )
        raise PreviewError(
            f"Cannot convert array shape {arr.shape} to QImage"
        )

    @staticmethod
    def array_to_pixmap(array: np.ndarray) -> QPixmap:
        display = PreviewService.normalize_for_display(array)
        qimage = PreviewService.array_to_qimage(display)
        return QPixmap.fromImage(qimage)
