from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np

from arb.models.processed_segment import ProcessedSegmentRecord
from arb.models.processing import (
    CorrectionResult,
    NormalizationConfig,
    NormalizationResult,
    ProcessingConfig,
)
from arb.services.metadata_serialization_service import (
    MetadataSerializationService,
)
from arb.services.output_path_service import OutputPathService
from arb.services.output_verification_service import OutputVerificationService
from arb.services.png_writing_service import PngWritingService
from arb.services.processing_state_service import ProcessingStateService
from arb.services.tiff_writing_service import TiffWritingService


class SaveRecordResult:

    def __init__(self) -> None:
        self.record_id: str = ""
        self.success: bool = False
        self.saved_files: list[str] = []
        self.error: Optional[str] = None


class ProcessingSaveService:

    @staticmethod
    def save_single(
        record: ProcessedSegmentRecord,
        output_root: str,
        save_png: bool,
        overwrite: bool,
        original_image: Optional[np.ndarray] = None,
        original_mask: Optional[np.ndarray] = None,
        bc_result: Optional[CorrectionResult] = None,
        bc_config: Optional[ProcessingConfig] = None,
        norm_result: Optional[NormalizationResult] = None,
        norm_config: Optional[NormalizationConfig] = None,
    ) -> SaveRecordResult:
        result = SaveRecordResult()
        result.record_id = record.record_id

        try:
            saved: list[str] = []

            raw_dir = OutputPathService.get_raw_dir(output_root, record)
            proc_dir = OutputPathService.get_processed_dir(output_root, record)

            os.makedirs(raw_dir, exist_ok=True)
            os.makedirs(proc_dir, exist_ok=True)

            bc_run_id: Optional[str] = None
            norm_run_id: Optional[str] = None
            corrected_path: Optional[str] = None
            normalized_path: Optional[str] = None
            preview_path: Optional[str] = None

            # Original image and mask
            if original_image is not None:
                orig_tiff = OutputPathService.original_tiff_path(
                    output_root, record
                )
                if overwrite or not os.path.isfile(orig_tiff):
                    TiffWritingService.write_float32_tiff(
                        orig_tiff, original_image
                    )
                    saved.append(orig_tiff)

            if original_mask is not None:
                orig_mask = OutputPathService.original_mask_path(
                    output_root, record
                )
                if overwrite or not os.path.isfile(orig_mask):
                    TiffWritingService.write_mask_tiff(orig_mask, original_mask)
                    saved.append(orig_mask)

            # Background correction
            if bc_result is not None and bc_config is not None:
                method = bc_config.method
                corrected_path = OutputPathService.bc_corrected_path(
                    output_root, record, method
                )
                bc_array = bc_result.corrected_array
                if bc_array is not None:
                    if overwrite or not os.path.isfile(corrected_path):
                        TiffWritingService.write_float32_tiff(
                            corrected_path, bc_array
                        )
                        saved.append(corrected_path)

                bc_meta = MetadataSerializationService.build_bc_metadata(
                    record, bc_config, bc_result, corrected_path
                )
                bc_run_id = bc_meta["processing_run_id"]
                bc_meta_path = OutputPathService.bc_metadata_path(
                    output_root, record
                )
                MetadataSerializationService.write_json(bc_meta_path, bc_meta)
                saved.append(bc_meta_path)

            # Normalization
            if norm_result is not None and norm_config is not None:
                normalized_path = OutputPathService.normalized_tiff_path(
                    output_root, record, norm_config, bc_config
                )
                norm_array = norm_result.normalized_array
                if norm_array is not None:
                    if overwrite or not os.path.isfile(normalized_path):
                        TiffWritingService.write_float32_tiff(
                            normalized_path, norm_array
                        )
                        saved.append(normalized_path)

                if save_png and norm_array is not None:
                    preview_path = OutputPathService.normalized_preview_path(
                        output_root, record
                    )
                    if overwrite or not os.path.isfile(preview_path):
                        PngWritingService.write_preview(
                            preview_path, norm_array
                        )
                        saved.append(preview_path)

                norm_meta = MetadataSerializationService.build_norm_metadata(
                    record, bc_run_id, norm_config, norm_result, normalized_path
                )
                norm_run_id = norm_meta["processing_run_id"]
                norm_meta_path = OutputPathService.norm_metadata_path(
                    output_root, record
                )
                MetadataSerializationService.write_json(
                    norm_meta_path, norm_meta
                )
                saved.append(norm_meta_path)

            # Processing state
            state = ProcessingStateService.build_record_state(
                record,
                bc_status=(
                    bc_result.status if bc_result else "pending"
                ),
                norm_status=(
                    norm_result.status if norm_result else "pending"
                ),
                bc_run_id=bc_run_id,
                norm_run_id=norm_run_id,
                corrected_path=corrected_path,
                normalized_path=normalized_path,
                preview_path=preview_path,
                bc_config=(
                    _bc_config_to_dict(bc_config) if bc_config else None
                ),
                norm_config=(
                    _norm_config_to_dict(norm_config) if norm_config else None
                ),
                original_tiff_saved=original_image is not None,
                original_mask_saved=original_mask is not None,
                warnings=(
                    bc_result.warnings + norm_result.warnings
                    if bc_result and norm_result
                    else (
                        bc_result.warnings if bc_result
                        else (norm_result.warnings if norm_result else [])
                    )
                ),
            )
            state_path = OutputPathService.processing_state_path(
                output_root, record
            )
            ProcessingStateService.write_processing_state(state_path, state)
            saved.append(state_path)

            result.success = True
            result.saved_files = saved

            # Verify outputs
            verify_results = OutputVerificationService.verify_record_outputs(
                record,
                original_tiff_path=(
                    OutputPathService.original_tiff_path(output_root, record)
                    if original_image is not None
                    else None
                ),
                original_mask_path=(
                    OutputPathService.original_mask_path(output_root, record)
                    if original_mask is not None
                    else None
                ),
                corrected_path=corrected_path,
                normalized_path=normalized_path,
                preview_path=preview_path,
            )
            for key, (ok, err) in verify_results.items():
                if not ok:
                    result.saved_files = saved
                    result.error = (
                        f"Verification failed for {key}: {err}"
                    )

        except Exception as exc:
            result.success = False
            result.error = str(exc)

        return result


def _bc_config_to_dict(config: ProcessingConfig) -> dict:
    return {
        "method": config.method.value,
        "channel": config.channel.value,
        "morph_radius": config.morph_radius,
        "gaussian_sigma": config.gaussian_sigma,
        "percentile": config.percentile,
        "clip_negative": config.clip_negative,
    }


def _norm_config_to_dict(config: NormalizationConfig) -> dict:
    return {
        "method": config.method.value,
        "channel": config.channel.value,
    }
