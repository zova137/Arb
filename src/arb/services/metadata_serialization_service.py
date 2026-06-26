from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

import numpy as np

from arb.models.processed_segment import ProcessedSegmentRecord
from arb.models.processing import (
    CorrectionResult,
    NormalizationResult,
    ProcessingConfig,
)

if TYPE_CHECKING:
    from arb.models.processing import NormalizationConfig


class MetadataSerializationService:

    APPLICATION_VERSION = "0.1.0"

    @staticmethod
    def _new_run_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def build_bc_metadata(
        record: ProcessedSegmentRecord,
        config: ProcessingConfig,
        result: CorrectionResult,
        bc_output_path: Optional[str],
    ) -> dict:
        bg_stats: dict = {}
        if result.estimated_background is not None:
            bg = result.estimated_background
            bg_stats["min"] = float(bg.min()) if bg.size > 0 else None
            bg_stats["max"] = float(bg.max()) if bg.size > 0 else None
            bg_stats["mean"] = float(bg.mean()) if bg.size > 0 else None
        if result.background_value is not None:
            bg_stats["scalar_value"] = result.background_value

        return {
            "processing_run_id": MetadataSerializationService._new_run_id(),
            "source_image": record.image_path,
            "source_mask": record.mask_path,
            "rat_id": record.rat_id,
            "atlas_coordinate": record.atlas_coordinate,
            "slice_id": record.slice_id,
            "segment_name": record.segment_name,
            "correction_method": config.method.value,
            "correction_parameters": {
                "channel": config.channel.value,
                "morph_radius": config.morph_radius,
                "gaussian_sigma": config.gaussian_sigma,
                "percentile": config.percentile,
                "clip_negative": config.clip_negative,
            },
            "selected_channel": config.channel.value,
            "estimated_background_statistics": bg_stats,
            "output_dtype": "float32",
            "output_path": bc_output_path,
            "warnings": result.warnings,
            "processing_status": result.status,
            "timestamp": MetadataSerializationService._timestamp(),
            "application_version": MetadataSerializationService.APPLICATION_VERSION,
        }

    @staticmethod
    def build_norm_metadata(
        record: ProcessedSegmentRecord,
        bc_run_id: Optional[str],
        config: NormalizationConfig,
        result: NormalizationResult,
        norm_output_path: Optional[str],
    ) -> dict:
        return {
            "processing_run_id": MetadataSerializationService._new_run_id(),
            "input_background_run_id": bc_run_id,
            "source_image": record.image_path,
            "source_mask": record.mask_path,
            "rat_id": record.rat_id,
            "atlas_coordinate": record.atlas_coordinate,
            "slice_id": record.slice_id,
            "segment_name": record.segment_name,
            "normalization_method": config.method.value,
            "dataset_channel": config.channel.value,
            "center_value": result.center,
            "scale_value": result.scale,
            "robust_scale_value": result.robust_scale,
            "center_and_scale": {
                "center": result.center,
                "scale": result.scale,
                "robust_scale": result.robust_scale,
                "valid_pixel_count": result.valid_pixel_count,
            },
            "statistics": {
                "median_before": result.median_before,
                "median_after": result.median_after,
                "min_before": result.min_before,
                "max_before": result.max_before,
            },
            "output_dtype": "float32",
            "output_path": norm_output_path,
            "warnings": result.warnings,
            "processing_status": result.status,
            "timestamp": MetadataSerializationService._timestamp(),
            "application_version": MetadataSerializationService.APPLICATION_VERSION,
        }

    @staticmethod
    def write_json(path: str, data: dict) -> str:
        import os

        from arb.services.atomic_write_service import AtomicWriteService

        def writer(tmp: str) -> None:
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)

        return AtomicWriteService.write(path, writer)

    @staticmethod
    def read_json(path: str) -> Optional[dict]:
        try:
            with open(path) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None



