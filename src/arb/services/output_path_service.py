from __future__ import annotations

import os

from arb.models.processed_segment import ProcessedSegmentRecord
from arb.models.processing import BackgroundMethod, NormalizationConfig, NormalizationMethod, ProcessingConfig


class OutputPathService:

    @staticmethod
    def get_segment_dir(output_root: str, record: ProcessedSegmentRecord) -> str:
        rat_label = f"{record.rat_id or '__unknown__'}_{record.sex or 'X'}"
        seg = record.segment_name or "__unknown__"
        return os.path.join(output_root, rat_label, seg)

    @staticmethod
    def get_raw_dir(output_root: str, record: ProcessedSegmentRecord) -> str:
        return os.path.join(
            OutputPathService.get_segment_dir(output_root, record), "Raw"
        )

    @staticmethod
    def get_processed_dir(output_root: str, record: ProcessedSegmentRecord) -> str:
        return os.path.join(
            OutputPathService.get_segment_dir(output_root, record), "Processed"
        )

    @staticmethod
    def _coord_hemi(record: ProcessedSegmentRecord) -> str:
        coord = record.atlas_coordinate or "unknown"
        hemi = record.hemisphere or "X"
        return f"{coord}_{hemi}"

    @staticmethod
    def _bc_method_suffix(method: BackgroundMethod) -> str:
        if method == BackgroundMethod.MORPHOLOGICAL_OPENING:
            return "Morph"
        return "Gaussian"

    @staticmethod
    def _norm_method_label(config: NormalizationConfig) -> str:
        if config.method == NormalizationMethod.Z_SCORE:
            if config.z_score_scale == "mad":
                return "RobustZScore"
            return "ZScore"
        if config.method == NormalizationMethod.ROBUST_PERCENTILE:
            return "RobustPercentile"
        return config.method.value

    # --- Raw file paths ---

    @staticmethod
    def original_tiff_path(output_root: str, record: ProcessedSegmentRecord) -> str:
        d = OutputPathService.get_raw_dir(output_root, record)
        name = f"{OutputPathService._coord_hemi(record)}.tif"
        return os.path.join(d, name)

    @staticmethod
    def original_mask_path(output_root: str, record: ProcessedSegmentRecord) -> str:
        d = OutputPathService.get_raw_dir(output_root, record)
        name = f"{OutputPathService._coord_hemi(record)}_mask.tif"
        return os.path.join(d, name)

    # --- Processed file paths ---

    @staticmethod
    def corrected_tiff_path(output_root: str, record: ProcessedSegmentRecord) -> str:
        d = OutputPathService.get_processed_dir(output_root, record)
        name = f"{OutputPathService._coord_hemi(record)}_corrected_float32.tif"
        return os.path.join(d, name)

    @staticmethod
    def bc_corrected_path(
        output_root: str, record: ProcessedSegmentRecord, method: BackgroundMethod
    ) -> str:
        d = OutputPathService.get_processed_dir(output_root, record)
        suffix = OutputPathService._bc_method_suffix(method)
        name = f"{OutputPathService._coord_hemi(record)}_BGCorrected_{suffix}.tif"
        return os.path.join(d, name)

    @staticmethod
    def normalized_tiff_path(
        output_root: str,
        record: ProcessedSegmentRecord,
        norm_config: NormalizationConfig,
        bc_config: ProcessingConfig | None = None,
    ) -> str:
        d = OutputPathService.get_processed_dir(output_root, record)
        coord_hemi = OutputPathService._coord_hemi(record)
        norm_label = OutputPathService._norm_method_label(norm_config)
        if bc_config and bc_config.method != BackgroundMethod.NONE:
            bc_suffix = OutputPathService._bc_method_suffix(bc_config.method)
            name = f"{coord_hemi}_BGCorrected_{bc_suffix}_Normalized_{norm_label}.tif"
        else:
            name = f"{coord_hemi}_Normalized_{norm_label}.tif"
        return os.path.join(d, name)

    @staticmethod
    def normalized_preview_path(output_root: str, record: ProcessedSegmentRecord) -> str:
        d = OutputPathService.get_processed_dir(output_root, record)
        name = f"{OutputPathService._coord_hemi(record)}_preview.png"
        return os.path.join(d, name)

    # --- Metadata paths (beside processed files) ---

    @staticmethod
    def bc_metadata_path(output_root: str, record: ProcessedSegmentRecord) -> str:
        d = OutputPathService.get_processed_dir(output_root, record)
        return os.path.join(d, f"background_correction_{record.record_id}.json")

    @staticmethod
    def norm_metadata_path(output_root: str, record: ProcessedSegmentRecord) -> str:
        d = OutputPathService.get_processed_dir(output_root, record)
        return os.path.join(d, f"normalization_{record.record_id}.json")

    @staticmethod
    def processing_state_path(output_root: str, record: ProcessedSegmentRecord) -> str:
        d = OutputPathService.get_processed_dir(output_root, record)
        return os.path.join(d, f"processing_state_{record.record_id}.json")

    @staticmethod
    def batch_config_path(output_root: str) -> str:
        return os.path.join(output_root, "processing_config.json")
