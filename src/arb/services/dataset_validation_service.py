from __future__ import annotations

import os

import numpy as np

from arb.models.processed_segment import ProcessedSegmentRecord


class DatasetValidationService:

    @staticmethod
    def validate_record(
        record: ProcessedSegmentRecord,
    ) -> list[str]:
        warnings: list[str] = []
        if not record.image_path or not os.path.isfile(record.image_path):
            warnings.append("Image file not found")
        if record.mask_path and not os.path.isfile(record.mask_path):
            warnings.append("Mask file not found")
            record.mask_path = None
        if record.image_path and record.mask_path:
            if os.path.isfile(record.image_path) and os.path.isfile(
                record.mask_path
            ):
                try:
                    img = _load_dims(record.image_path)
                    mask = _load_dims(record.mask_path)
                    if img.shape != mask.shape:
                        warnings.append(
                            f"Image dimensions {img.shape} do not match "
                            f"mask dimensions {mask.shape}"
                        )
                except Exception:
                    warnings.append("Could not read image or mask dimensions")
        return warnings

    @staticmethod
    def check_metadata_complete(
        record: ProcessedSegmentRecord,
    ) -> list[str]:
        issues: list[str] = []
        if not record.rat_id:
            issues.append("Missing Rat ID")
        if not record.atlas_coordinate:
            issues.append("Missing atlas coordinate")
        if not record.slice_id:
            issues.append("Missing slice ID")
        if not record.segment_name:
            issues.append("Missing segment name")
        return issues


def _load_dims(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            return np.zeros(
                (page.shape[0], page.shape[1]), dtype=np.uint8
            )
    elif ext == ".png":
        from PIL import Image

        with Image.open(path) as img:
            return np.zeros((img.height, img.width), dtype=np.uint8)
    raise ValueError(f"Unsupported file extension: {ext}")
