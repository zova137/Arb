from __future__ import annotations

from typing import Optional

from arb.models.processed_segment import ProcessedSegmentRecord


class ProcessingStateService:

    @staticmethod
    def build_record_state(
        record: ProcessedSegmentRecord,
        bc_status: str = "pending",
        norm_status: str = "pending",
        bc_run_id: Optional[str] = None,
        norm_run_id: Optional[str] = None,
        corrected_path: Optional[str] = None,
        normalized_path: Optional[str] = None,
        preview_path: Optional[str] = None,
        bc_config: Optional[dict] = None,
        norm_config: Optional[dict] = None,
        original_tiff_saved: bool = False,
        original_mask_saved: bool = False,
        warnings: Optional[list[str]] = None,
    ) -> dict:
        return {
            "record_id": record.record_id,
            "source_image": record.image_path,
            "source_mask": record.mask_path,
            "rat_id": record.rat_id,
            "atlas_coordinate": record.atlas_coordinate,
            "slice_id": record.slice_id,
            "segment_name": record.segment_name,
            "background_correction": {
                "status": bc_status,
                "processing_run_id": bc_run_id,
                "output_path": corrected_path,
                "config": bc_config or {},
            },
            "normalization": {
                "status": norm_status,
                "processing_run_id": norm_run_id,
                "output_path": normalized_path,
                "preview_path": preview_path,
                "config": norm_config or {},
            },
            "saved_outputs": {
                "original_tiff": original_tiff_saved,
                "original_mask": original_mask_saved,
                "background_corrected": corrected_path is not None,
                "normalized": normalized_path is not None,
                "normalized_preview": preview_path is not None,
            },
            "warnings": warnings or [],
        }

    @staticmethod
    def write_processing_state(path: str, state: dict) -> str:
        from arb.services.metadata_serialization_service import (
            MetadataSerializationService,
        )

        return MetadataSerializationService.write_json(path, state)

    @staticmethod
    def read_processing_state(path: str) -> Optional[dict]:
        from arb.services.metadata_serialization_service import (
            MetadataSerializationService,
        )

        return MetadataSerializationService.read_json(path)

    @staticmethod
    def find_processing_state(output_root: str, record: ProcessedSegmentRecord) -> Optional[str]:
        from arb.services.output_path_service import OutputPathService

        path = OutputPathService.processing_state_path(output_root, record)
        import os

        if os.path.isfile(path):
            return path
        return None

    @staticmethod
    def load_record_state(output_root: str, record: ProcessedSegmentRecord) -> Optional[dict]:
        path = ProcessingStateService.find_processing_state(output_root, record)
        if path is None:
            return None
        return ProcessingStateService.read_processing_state(path)
