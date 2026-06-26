from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from arb.models.alignment import AlignmentTransform
from arb.models.export import ExportMetadata, ExportResult, ExportSettings, OutsideMode
from arb.models.segment import ManualSegment
from arb.services.filename_service import FilenameService
from arb.services.segment_service import SegmentService


class ExportService:

    @staticmethod
    def crop_segment(
        tiff_data: np.ndarray,
        mask: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> np.ndarray:
        x, y, w, h = bbox
        return tiff_data[y : y + h, x : x + w]

    @staticmethod
    def apply_outside_mode(
        crop: np.ndarray, mask_crop: np.ndarray, mode: OutsideMode
    ) -> np.ndarray:
        if mode == OutsideMode.KEEP:
            return crop.copy()
        result = crop.copy()
        if mode == OutsideMode.BLACK:
            mask_bool = mask_crop.astype(bool, copy=False)
            if result.ndim == 2:
                result[~mask_bool] = 0
            else:
                for c in range(result.shape[2]):
                    result[~mask_bool, c] = 0
        elif mode == OutsideMode.TRANSPARENT:
            mask_bool = mask_crop.astype(bool, copy=False)
            h, w = crop.shape[:2]
            if crop.ndim == 2:
                rgb = np.stack([crop] * 3, axis=-1)
            else:
                channels = crop.shape[2]
                if channels == 3:
                    rgb = crop
                elif channels == 1:
                    rgb = np.repeat(crop, 3, axis=-1)
                else:
                    rgb = crop[:, :, :3]
            if np.issubdtype(crop.dtype, np.floating):
                alpha_max = 1.0
            elif np.issubdtype(crop.dtype, np.integer):
                alpha_max = np.iinfo(crop.dtype).max
            else:
                alpha_max = 255
            alpha = np.full((h, w, 1), alpha_max, dtype=crop.dtype)
            alpha[~mask_bool] = 0
            result = np.concatenate([rgb, alpha], axis=-1)
        return result

    @staticmethod
    def crop_mask(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = bbox
        return mask[y : y + h, x : x + w].copy()

    @staticmethod
    def save_tiff(path: str, data: np.ndarray) -> None:
        import tifffile

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(path), data)

    @staticmethod
    def save_mask(path: str, mask: np.ndarray) -> None:
        import tifffile

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        binary = (mask > 0).astype(np.uint8)
        tifffile.imwrite(str(path), binary)

    @staticmethod
    def save_preview(
        path: str,
        crop: np.ndarray,
        mask_crop: np.ndarray,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if crop.ndim == 2:
            display = crop.astype(np.float32)
        elif crop.ndim == 3:
            display = (
                crop.astype(np.float32).mean(axis=2)
                if crop.shape[2] > 1
                else crop[:, :, 0].astype(np.float32)
            )
        else:
            display = crop.astype(np.float32)

        lo, hi = display.min(), display.max()
        if hi > lo:
            display = ((display - lo) / (hi - lo) * 255).astype(np.uint8)
        else:
            display = np.zeros_like(display, dtype=np.uint8)

        rgb = np.stack([display] * 3, axis=-1)

        boundary = ExportService._detect_boundary(mask_crop)
        rgb[boundary] = [0, 255, 0]

        img = Image.fromarray(rgb)
        img.save(str(path), "PNG")

    @staticmethod
    def _detect_boundary(mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        result = np.zeros_like(mask, dtype=bool)
        result[1:, :] |= (mask[1:, :] & ~mask[:-1, :]).astype(bool)
        result[:-1, :] |= (mask[:-1, :] & ~mask[1:, :]).astype(bool)
        result[:, 1:] |= (mask[:, 1:] & ~mask[:, :-1]).astype(bool)
        result[:, :-1] |= (mask[:, :-1] & ~mask[:, 1:]).astype(bool)
        return result

    @staticmethod
    def export_segment(
        segment: ManualSegment,
        tiff_data: np.ndarray,
        tiff_filename: str,
        atlas_filename: str,
        transform: AlignmentTransform,
        metadata: ExportMetadata,
        settings: ExportSettings,
    ) -> ExportResult:
        crop_path = mask_path = preview_path = None
        try:
            if segment.mask_bytes is None:
                raise ValueError("Segment has no mask data")
            mask = SegmentService.deserialize_mask(segment.mask_bytes)
            crop = ExportService.crop_segment(
                tiff_data, mask, segment.bounding_box
            )
            mask_crop = ExportService.crop_mask(mask, segment.bounding_box)

            name = FilenameService.sanitize(segment.name)
            if not name:
                raise ValueError("Invalid segment name after sanitization")

            seg_dir = Path(settings.output_dir) / name
            seg_dir.mkdir(parents=True, exist_ok=True)

            crop_arr = ExportService.apply_outside_mode(
                crop, mask_crop, settings.outside_mode
            )

            crop_path = str(seg_dir / f"{name}.tif")
            ExportService.save_tiff(crop_path, crop_arr)

            if settings.save_binary_mask:
                mask_path = str(seg_dir / f"{name}_mask.tif")
                ExportService.save_mask(mask_path, mask_crop)

            if settings.save_png_preview:
                preview_path = str(seg_dir / f"{name}_preview.png")
                ExportService.save_preview(preview_path, crop, mask_crop)

            return ExportResult(
                segment_id=segment.segment_id,
                segment_name=segment.name,
                success=True,
                crop_path=crop_path,
                mask_path=mask_path,
                preview_path=preview_path,
            )
        except Exception as exc:
            return ExportResult(
                segment_id=segment.segment_id,
                segment_name=segment.name,
                success=False,
                error=str(exc),
            )

    @staticmethod
    def save_alignment_json(
        output_dir: str,
        tiff_filename: str,
        atlas_filename: str,
        transform: AlignmentTransform,
    ) -> str:
        path = Path(output_dir) / "alignment.json"
        data = {
            "source_tiff": tiff_filename,
            "atlas_file": atlas_filename,
            "translation_x": transform.translate_x,
            "translation_y": transform.translate_y,
            "rotation_degrees": transform.rotation_deg,
            "scale_x": transform.scale_x,
            "scale_y": transform.scale_y,
            "transform_matrix": [
                [transform.translate_x, transform.translate_y],
                [transform.rotation_deg],
                [transform.scale_x, transform.scale_y],
            ],
            "alignment_timestamp": datetime.now(timezone.utc).isoformat(),
            "application_version": "0.1.0",
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(path), "w") as f:
            json.dump(data, f, indent=2)
        return str(path)

    @staticmethod
    def save_segments_json(
        output_dir: str,
        results: list[ExportResult],
        tiff_data: np.ndarray,
        metadata: ExportMetadata,
        tiff_filename: str,
        atlas_filename: str,
    ) -> str:
        path = Path(output_dir) / "segments.json"
        segs = []
        for r in results:
            seg_data = {
                "segment_id": r.segment_id,
                "segment_name": r.segment_name,
                "export_success": r.success,
                "rat_id": metadata.rat_id,
                "atlas_coordinate": metadata.atlas_coordinate,
                "slice_id": metadata.slice_id,
                "hemisphere": metadata.hemisphere,
                "experimental_group": metadata.experimental_group,
                "sex": metadata.sex,
                "source_tiff": tiff_filename,
                "atlas_file": atlas_filename,
                "crop_file": os.path.basename(r.crop_path) if r.crop_path else None,
                "mask_file": os.path.basename(r.mask_path) if r.mask_path else None,
                "preview_file": os.path.basename(r.preview_path) if r.preview_path else None,
                "error": r.error,
            }
            segs.append(seg_data)
        data = {
            "rat_id": metadata.rat_id,
            "atlas_coordinate": metadata.atlas_coordinate,
            "slice_id": metadata.slice_id,
            "hemisphere": metadata.hemisphere,
            "experimental_group": metadata.experimental_group,
            "sex": metadata.sex,
            "source_tiff": tiff_filename,
            "atlas_file": atlas_filename,
            "segments": segs,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(path), "w") as f:
            json.dump(data, f, indent=2)
        return str(path)

    @staticmethod
    def export_all(
        segments: list[ManualSegment],
        tiff_data: np.ndarray,
        tiff_filename: str,
        atlas_filename: str,
        transform: AlignmentTransform,
        metadata: ExportMetadata,
        settings: ExportSettings,
    ) -> list[ExportResult]:
        results = []
        for seg in segments:
            result = ExportService.export_segment(
                seg, tiff_data, tiff_filename, atlas_filename,
                transform, metadata, settings,
            )
            results.append(result)
        return results
