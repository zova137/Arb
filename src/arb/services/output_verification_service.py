from __future__ import annotations

from typing import Optional

import numpy as np

from arb.models.processed_segment import ProcessedSegmentRecord


class OutputVerificationService:

    @staticmethod
    def verify_saved_tiff(
        path: str,
        expected_height: int,
        expected_width: int,
        expected_dtype: str = "float32",
    ) -> tuple[bool, Optional[str]]:
        import tifffile

        try:
            arr = tifffile.imread(path)
            h, w = arr.shape[:2]
            if h != expected_height or w != expected_width:
                return False, (
                    f"Dimension mismatch: expected {expected_height}x{expected_width}, "
                    f"got {h}x{w}"
                )
            if str(arr.dtype) != expected_dtype:
                return False, (
                    f"dtype mismatch: expected {expected_dtype}, "
                    f"got {arr.dtype}"
                )
            return True, None
        except Exception as exc:
            return False, str(exc)

    @staticmethod
    def verify_saved_mask(
        path: str,
        expected_height: int,
        expected_width: int,
    ) -> tuple[bool, Optional[str]]:
        return OutputVerificationService.verify_saved_tiff(
            path, expected_height, expected_width, "uint8"
        )

    @staticmethod
    def verify_preview_png(path: str) -> tuple[bool, Optional[str]]:
        from PIL import Image

        try:
            with Image.open(path) as img:
                if img.format != "PNG":
                    return False, f"Not a PNG file: {img.format}"
                img.verify()
            return True, None
        except Exception as exc:
            return False, str(exc)

    @staticmethod
    def verify_record_outputs(
        record: ProcessedSegmentRecord,
        original_tiff_path: Optional[str] = None,
        original_mask_path: Optional[str] = None,
        corrected_path: Optional[str] = None,
        normalized_path: Optional[str] = None,
        preview_path: Optional[str] = None,
    ) -> dict[str, tuple[bool, Optional[str]]]:
        import os

        results: dict[str, tuple[bool, Optional[str]]] = {}

        if original_tiff_path and os.path.isfile(original_tiff_path):
            ok, err = OutputVerificationService.verify_saved_tiff(
                original_tiff_path, record.height, record.width, record.dtype
            )
            results["original_tiff"] = (ok, err)

        if original_mask_path and os.path.isfile(original_mask_path):
            ok, err = OutputVerificationService.verify_saved_mask(
                original_mask_path, record.height, record.width
            )
            results["original_mask"] = (ok, err)

        if corrected_path and os.path.isfile(corrected_path):
            ok, err = OutputVerificationService.verify_saved_tiff(
                corrected_path, record.height, record.width, "float32"
            )
            results["background_corrected"] = (ok, err)

        if normalized_path and os.path.isfile(normalized_path):
            ok, err = OutputVerificationService.verify_saved_tiff(
                normalized_path, record.height, record.width, "float32"
            )
            results["normalized"] = (ok, err)

        if preview_path and os.path.isfile(preview_path):
            ok, err = OutputVerificationService.verify_preview_png(preview_path)
            results["normalized_preview"] = (ok, err)

        return results
