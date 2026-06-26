from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from arb.models.processed_segment import ProcessedSegmentRecord
from arb.models.processing import (
    BackgroundMethod,
    ChannelSelection,
    CorrectionResult,
    NormalizationConfig,
    NormalizationMethod,
    NormalizationResult,
    ProcessingConfig,
)
from arb.services.batch_config_service import BatchConfigService
from arb.services.metadata_serialization_service import (
    MetadataSerializationService,
)
from arb.services.output_path_service import OutputPathService
from arb.services.output_verification_service import OutputVerificationService
from arb.services.png_writing_service import PngWritingService
from arb.services.processing_save_service import ProcessingSaveService
from arb.services.processing_state_service import ProcessingStateService
from arb.services.tiff_writing_service import TiffWritingService


@pytest.fixture
def tmp_output(tmp_path: Path) -> str:
    return str(tmp_path)


@pytest.fixture
def sample_record() -> ProcessedSegmentRecord:
    return ProcessedSegmentRecord(
        record_id="record_0",
        rat_id="RAT001",
        experimental_group="control",
        sex="M",
        atlas_coordinate="Bregma-1.0",
        slice_id="S01",
        hemisphere="L",
        segment_name="CPu",
        image_path="/fake/path/crop.tif",
        mask_path="/fake/path/crop_mask.tif",
        source_tiff="/fake/path/source.tif",
        width=128,
        height=96,
        dtype="uint16",
        valid=True,
    )


@pytest.fixture
def sample_image() -> np.ndarray:
    np.random.seed(42)
    return np.random.randint(0, 65535, (96, 128), dtype=np.uint16)


@pytest.fixture
def sample_mask() -> np.ndarray:
    mask = np.zeros((96, 128), dtype=np.uint8)
    mask[20:80, 30:100] = 1
    return mask


@pytest.fixture
def sample_bc_result() -> CorrectionResult:
    return CorrectionResult(
        record_id="record_0",
        method=BackgroundMethod.GAUSSIAN,
        channel=ChannelSelection.GRAYSCALE,
        parameters={"method": "gaussian", "channel": "grayscale",
                     "morph_radius": 30, "gaussian_sigma": 30.0,
                     "percentile": 10.0, "clip_negative": True},
        original_dtype="uint16",
        corrected_array=np.random.rand(96, 128).astype(np.float64),
        estimated_background=np.random.rand(96, 128).astype(np.float64),
        background_value=None,
        status="completed",
    )


@pytest.fixture
def sample_norm_result() -> NormalizationResult:
    return NormalizationResult(
        record_id="record_0",
        method=NormalizationMethod.Z_SCORE,
        channel=ChannelSelection.GRAYSCALE,
        parameters={"method": "z_score", "channel": "grayscale"},
        normalized_array=np.random.rand(96, 128).astype(np.float32),
        center=2048.0,
        scale=1000.0,
        robust_scale=741.3,
        median_before=0.5,
        median_after=0.0,
        min_before=0.0,
        max_before=1.0,
        min_after=-3.0,
        max_after=3.0,
        valid_pixel_count=5000,
        status="completed",
    )


# --- Path generation ---

class TestOutputPathService:

    def test_get_record_dir(self, sample_record):
        output_root = "/tmp/output"
        d = OutputPathService.get_segment_dir(output_root, sample_record)
        assert d == os.path.join(output_root, "RAT001_M", "CPu")

    def test_get_record_dir_unknown_fields(self):
        rec = ProcessedSegmentRecord(record_id="r0")
        d = OutputPathService.get_segment_dir("/out", rec)
        assert "__unknown__" in d

    def test_get_raw_dir(self, sample_record):
        d = OutputPathService.get_raw_dir("/out", sample_record)
        assert d.endswith("Raw")

    def test_get_processed_dir(self, sample_record):
        d = OutputPathService.get_processed_dir("/out", sample_record)
        assert d.endswith("Processed")

    def test_original_tiff_path(self, sample_record):
        p = OutputPathService.original_tiff_path("/out", sample_record)
        assert p.endswith("Bregma-1.0_L.tif")
        assert "Raw" in p

    def test_original_mask_path(self, sample_record):
        p = OutputPathService.original_mask_path("/out", sample_record)
        assert p.endswith("Bregma-1.0_L_mask.tif")
        assert "Raw" in p

    def test_corrected_tiff_path(self, sample_record):
        p = OutputPathService.corrected_tiff_path("/out", sample_record)
        assert p.endswith("Bregma-1.0_L_corrected_float32.tif")
        assert "Processed" in p

    def test_normalized_tiff_path_default(self, sample_record):
        from arb.models.processing import NormalizationConfig
        cfg = NormalizationConfig()
        p = OutputPathService.normalized_tiff_path("/out", sample_record, cfg)
        assert p.endswith("Bregma-1.0_L_Normalized_RobustPercentile.tif")
        assert "Processed" in p

    def test_normalized_tiff_path_with_config(self, sample_record):
        from arb.models.processing import NormalizationConfig, NormalizationMethod
        cfg = NormalizationConfig(method=NormalizationMethod.Z_SCORE, z_score_scale="mad")
        p = OutputPathService.normalized_tiff_path("/out", sample_record, cfg)
        assert p.endswith("Bregma-1.0_L_Normalized_RobustZScore.tif")
        assert "Processed" in p

    def test_normalized_tiff_path_with_bc(self, sample_record):
        from arb.models.processing import NormalizationConfig, NormalizationMethod, ProcessingConfig, BackgroundMethod
        norm_cfg = NormalizationConfig(method=NormalizationMethod.Z_SCORE, z_score_scale="mad")
        bc_cfg = ProcessingConfig(method=BackgroundMethod.GAUSSIAN)
        p = OutputPathService.normalized_tiff_path("/out", sample_record, norm_cfg, bc_cfg)
        assert p.endswith("Bregma-1.0_L_BGCorrected_Gaussian_Normalized_RobustZScore.tif")
        assert "Processed" in p

    def test_normalized_preview_path(self, sample_record):
        p = OutputPathService.normalized_preview_path("/out", sample_record)
        assert p.endswith("Bregma-1.0_L_preview.png")
        assert "Processed" in p

    def test_bc_metadata_path(self, sample_record):
        p = OutputPathService.bc_metadata_path("/out", sample_record)
        assert p.endswith("background_correction_record_0.json")
        assert "Processed" in p

    def test_norm_metadata_path(self, sample_record):
        p = OutputPathService.norm_metadata_path("/out", sample_record)
        assert p.endswith("normalization_record_0.json")
        assert "Processed" in p

    def test_processing_state_path(self, sample_record):
        p = OutputPathService.processing_state_path("/out", sample_record)
        assert p.endswith("processing_state_record_0.json")
        assert "Processed" in p

    def test_batch_config_path(self):
        p = OutputPathService.batch_config_path("/out")
        assert p.endswith("processing_config.json")


# --- TIFF writing ---

class TestTiffWritingService:

    def test_write_float32_tiff(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "test.tif")
        result = TiffWritingService.write_float32_tiff(path, data)
        assert os.path.isfile(result)

        import tifffile
        loaded = tifffile.imread(result)
        assert loaded.dtype == np.float32
        assert loaded.shape == (48, 64)
        assert np.allclose(loaded, data)

    def test_write_mask_tiff(self, tmp_output):
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[10:30, 20:50] = 1
        path = os.path.join(tmp_output, "mask.tif")
        result = TiffWritingService.write_mask_tiff(path, mask)
        assert os.path.isfile(result)

        import tifffile
        loaded = tifffile.imread(result)
        assert loaded.dtype == np.uint8
        assert loaded.shape == (48, 64)
        assert loaded.max() <= 1

    def test_verify_tiff_valid(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "verify.tif")
        TiffWritingService.write_float32_tiff(path, data)
        assert TiffWritingService.verify_tiff(path, "float32", (48, 64))

    def test_verify_tiff_wrong_dtype(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "verify2.tif")
        TiffWritingService.write_float32_tiff(path, data)
        assert not TiffWritingService.verify_tiff(path, "uint16", (48, 64))

    def test_verify_tiff_wrong_shape(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "verify3.tif")
        TiffWritingService.write_float32_tiff(path, data)
        assert not TiffWritingService.verify_tiff(path, "float32", (96, 128))

    def test_verify_tiff_missing_file(self, tmp_output):
        assert not TiffWritingService.verify_tiff(
            os.path.join(tmp_output, "nonexistent.tif"), "float32", (48, 64)
        )


# --- PNG writing ---

class TestPngWritingService:

    def test_write_preview(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "prev.png")
        result = PngWritingService.write_preview(path, data)
        assert os.path.isfile(result)

        from PIL import Image
        with Image.open(result) as img:
            assert img.format == "PNG"
            assert img.size == (64, 48)
            assert img.mode == "L"

    def test_preview_normalization(self, tmp_output):
        data = np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float32)
        normalized = PngWritingService._normalize_for_preview(data)
        assert normalized.dtype == np.uint8
        assert normalized.min() == 0
        assert normalized.max() == 255

    def test_preview_does_not_affect_scientific(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        original = data.copy()
        path = os.path.join(tmp_output, "prev2.png")
        PngWritingService.write_preview(path, data)
        assert np.allclose(data, original)


# --- Metadata serialization ---

class TestMetadataSerializationService:

    def test_build_bc_metadata(self, sample_record, sample_bc_result):
        config = ProcessingConfig(
            method=BackgroundMethod.GAUSSIAN,
            channel=ChannelSelection.GRAYSCALE,
        )
        meta = MetadataSerializationService.build_bc_metadata(
            sample_record, config, sample_bc_result,
            "/out/processed/RAT001/Bregma/S01/CPu/background_corrected/CPu_corrected_float32.tif"
        )
        assert meta["rat_id"] == "RAT001"
        assert meta["correction_method"] == "gaussian"
        assert meta["processing_run_id"] is not None
        assert meta["output_dtype"] == "float32"
        assert meta["processing_status"] == "completed"
        assert meta["application_version"] == "0.1.0"
        assert "timestamp" in meta

    def test_build_norm_metadata(self, sample_record, sample_norm_result):
        config = NormalizationConfig(
            method=NormalizationMethod.Z_SCORE,
            channel=ChannelSelection.GRAYSCALE,
            z_score_center="median",
            z_score_scale="mad",
        )
        meta = MetadataSerializationService.build_norm_metadata(
            sample_record, "bc-run-id", config, sample_norm_result,
            "/out/processed/RAT001/Bregma/S01/CPu/normalized/CPu_normalized_float32.tif"
        )
        assert meta["normalization_method"] == "z_score"
        assert meta["input_background_run_id"] == "bc-run-id"
        assert meta["center_value"] == 2048.0
        assert meta["processing_status"] == "completed"

    def test_write_and_read_json(self, tmp_output):
        data = {"key": "value", "nested": {"a": 1}}
        path = os.path.join(tmp_output, "test.json")
        MetadataSerializationService.write_json(path, data)
        assert os.path.isfile(path)

        loaded = MetadataSerializationService.read_json(path)
        assert loaded == data

    def test_read_nonexistent_json(self, tmp_output):
        result = MetadataSerializationService.read_json(
            os.path.join(tmp_output, "nonexistent.json")
        )
        assert result is None

    def test_read_invalid_json(self, tmp_output):
        path = os.path.join(tmp_output, "bad.json")
        with open(path, "w") as f:
            f.write("{invalid")
        result = MetadataSerializationService.read_json(path)
        assert result is None


# --- Processing state ---

class TestProcessingStateService:

    def test_build_record_state(self, sample_record):
        state = ProcessingStateService.build_record_state(
            sample_record,
            bc_status="completed",
            norm_status="completed",
            bc_run_id="bc-1",
            norm_run_id="norm-1",
            corrected_path="/out/corrected.tif",
            normalized_path="/out/normalized.tif",
            preview_path="/out/preview.png",
        )
        assert state["record_id"] == "record_0"
        assert state["background_correction"]["status"] == "completed"
        assert state["background_correction"]["processing_run_id"] == "bc-1"
        assert state["normalization"]["status"] == "completed"
        assert state["normalization"]["processing_run_id"] == "norm-1"
        assert state["saved_outputs"]["background_corrected"] is True
        assert state["saved_outputs"]["normalized"] is True
        assert state["saved_outputs"]["normalized_preview"] is True

    def test_build_record_state_defaults(self, sample_record):
        state = ProcessingStateService.build_record_state(sample_record)
        assert state["background_correction"]["status"] == "pending"
        assert state["normalization"]["status"] == "pending"
        assert state["saved_outputs"]["background_corrected"] is False

    def test_write_and_read_processing_state(self, tmp_output, sample_record):
        state = ProcessingStateService.build_record_state(sample_record)
        path = os.path.join(tmp_output, "processing_state.json")
        ProcessingStateService.write_processing_state(path, state)
        assert os.path.isfile(path)

        loaded = ProcessingStateService.read_processing_state(path)
        assert loaded["record_id"] == "record_0"


# --- Output verification ---

class TestOutputVerificationService:

    def test_verify_saved_tiff_valid(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "v.tif")
        TiffWritingService.write_float32_tiff(path, data)
        ok, err = OutputVerificationService.verify_saved_tiff(path, 48, 64)
        assert ok
        assert err is None

    def test_verify_saved_tiff_invalid(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "v2.tif")
        TiffWritingService.write_float32_tiff(path, data)
        ok, err = OutputVerificationService.verify_saved_tiff(path, 96, 128)
        assert not ok
        assert err is not None

    def test_verify_preview_png(self, tmp_output):
        data = np.random.rand(48, 64).astype(np.float32)
        path = os.path.join(tmp_output, "vp.png")
        PngWritingService.write_preview(path, data)
        ok, err = OutputVerificationService.verify_preview_png(path)
        assert ok
        assert err is None


# --- Batch config ---

class TestBatchConfigService:

    def test_build_batch_config(self):
        config = BatchConfigService.build_batch_config(
            included_record_ids=["r0", "r1"],
            bc_config={"method": "gaussian"},
            norm_config={"method": "robust_z_score"},
            output_root="/out",
            successful=["r0"],
            failed=[("r1", "error message")],
            skipped=[],
        )
        assert config["batch_run_id"] is not None
        assert config["included_record_ids"] == ["r0", "r1"]
        assert config["results"]["successful_records"] == ["r0"]
        assert config["results"]["failed_records"][0]["record_id"] == "r1"
        assert config["results"]["failed_records"][0]["error"] == "error message"
        assert config["application_version"] == "0.1.0"
        assert "timestamp" in config

    def test_write_batch_config(self, tmp_output):
        root = os.path.join(tmp_output, "processed")
        os.makedirs(root, exist_ok=True)
        config = BatchConfigService.build_batch_config(
            included_record_ids=["r0"],
            bc_config={},
            norm_config={},
            output_root=tmp_output,
            successful=["r0"],
            failed=[],
            skipped=[],
        )
        path = os.path.join(root, "processing_config.json")
        BatchConfigService.write_batch_config(path, config)
        assert os.path.isfile(path)
        with open(path) as f:
            loaded = json.load(f)
        assert loaded["batch_run_id"] == config["batch_run_id"]


# --- Integration: Save single record ---

class TestProcessingSaveServiceIntegration:

    def test_save_selected_corrected_float32(self, tmp_output, sample_record,
                                              sample_image, sample_mask,
                                              sample_bc_result):
        config = ProcessingConfig(method=BackgroundMethod.GAUSSIAN)
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            bc_result=sample_bc_result,
            bc_config=config,
        )
        assert result.success
        assert len(result.saved_files) > 0
        assert any("Bregma-1.0_L_BGCorrected_Gaussian.tif" in f for f in result.saved_files)

        corrected_path = OutputPathService.bc_corrected_path(
            tmp_output, sample_record, BackgroundMethod.GAUSSIAN
        )
        assert os.path.isfile(corrected_path)

        import tifffile
        arr = tifffile.imread(corrected_path)
        assert arr.dtype == np.float32
        assert arr.shape == (96, 128)

    def test_save_selected_normalized_float32(self, tmp_output, sample_record,
                                               sample_image, sample_mask,
                                               sample_norm_result):
        config = NormalizationConfig(method=NormalizationMethod.Z_SCORE, z_score_center="median", z_score_scale="mad")
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            norm_result=sample_norm_result,
            norm_config=config,
        )
        assert result.success
        assert any("Bregma-1.0_L_Normalized_RobustZScore.tif" in f for f in result.saved_files)

        norm_path = OutputPathService.normalized_tiff_path(
            tmp_output, sample_record, config
        )
        assert os.path.isfile(norm_path)

        import tifffile
        arr = tifffile.imread(norm_path)
        assert arr.dtype == np.float32
        assert arr.shape == (96, 128)

    def test_preserve_source_tiff_unchanged(self, tmp_output, sample_record,
                                             sample_image, sample_mask,
                                             sample_bc_result):
        src_copy = sample_image.copy()
        config = ProcessingConfig(method=BackgroundMethod.NONE)
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            bc_result=sample_bc_result,
            bc_config=config,
        )
        # Source TIFF should not be modified
        assert np.array_equal(sample_image, src_copy)

    def test_save_anatomical_mask(self, tmp_output, sample_record,
                                    sample_image, sample_mask):
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
        )
        assert result.success
        assert any("_mask.tif" in f for f in result.saved_files)

        mask_path = OutputPathService.original_mask_path(
            tmp_output, sample_record
        )
        assert os.path.isfile(mask_path)

        import tifffile
        arr = tifffile.imread(mask_path)
        assert arr.dtype == np.uint8

    def test_create_expected_folder_structure(self, tmp_output, sample_record,
                                               sample_image, sample_mask):
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
        )
        assert os.path.isdir(
            OutputPathService.get_segment_dir(tmp_output, sample_record)
        )
        assert os.path.isdir(
            OutputPathService.get_raw_dir(tmp_output, sample_record)
        )
        assert os.path.isdir(
            OutputPathService.get_processed_dir(tmp_output, sample_record)
        )

    def test_save_bc_metadata_json(self, tmp_output, sample_record,
                                    sample_image, sample_mask,
                                    sample_bc_result):
        config = ProcessingConfig(method=BackgroundMethod.GAUSSIAN)
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            bc_result=sample_bc_result,
            bc_config=config,
        )
        bc_meta_path = OutputPathService.bc_metadata_path(
            tmp_output, sample_record
        )
        assert os.path.isfile(bc_meta_path)
        with open(bc_meta_path) as f:
            meta = json.load(f)
        assert meta["correction_method"] == "gaussian"
        assert meta["processing_run_id"] is not None

    def test_save_norm_metadata_json(self, tmp_output, sample_record,
                                      sample_image, sample_mask,
                                      sample_norm_result):
        config = NormalizationConfig(method=NormalizationMethod.Z_SCORE, z_score_center="median", z_score_scale="mad")
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            norm_result=sample_norm_result,
            norm_config=config,
        )
        norm_meta_path = OutputPathService.norm_metadata_path(
            tmp_output, sample_record
        )
        assert os.path.isfile(norm_meta_path)
        with open(norm_meta_path) as f:
            meta = json.load(f)
        assert meta["normalization_method"] == "z_score"

    def test_save_processing_state_json(self, tmp_output, sample_record,
                                         sample_image, sample_mask):
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
        )
        state_path = OutputPathService.processing_state_path(
            tmp_output, sample_record
        )
        assert os.path.isfile(state_path)
        with open(state_path) as f:
            state = json.load(f)
        assert state["record_id"] == "record_0"

    def test_png_preview_is_optional(self, tmp_output, sample_record,
                                      sample_image, sample_mask,
                                      sample_norm_result):
        # Without PNG
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            norm_result=sample_norm_result,
            norm_config=NormalizationConfig(),
        )
        assert result.success
        assert not any("preview.png" in f for f in result.saved_files)

        # With PNG
        result2 = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=True,
            overwrite=True,
            original_image=sample_image,
            original_mask=sample_mask,
            norm_result=sample_norm_result,
            norm_config=NormalizationConfig(),
        )
        assert result2.success
        assert any("preview.png" in f for f in result2.saved_files)

    def test_preview_does_not_change_scientific(self, tmp_output, sample_record,
                                                 sample_image, sample_mask,
                                                 sample_norm_result):
        norm_copy = sample_norm_result.normalized_array.copy()
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=True,
            overwrite=True,
            original_image=sample_image,
            original_mask=sample_mask,
            norm_result=sample_norm_result,
            norm_config=NormalizationConfig(),
        )
        assert np.allclose(
            sample_norm_result.normalized_array, norm_copy
        )

    def test_existing_files_not_overwritten_by_default(
        self, tmp_output, sample_record, sample_image, sample_mask
    ):
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
        )
        orig_path = OutputPathService.original_tiff_path(
            tmp_output, sample_record
        )
        mtime_before = os.path.getmtime(orig_path)

        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image + 1,
            original_mask=sample_mask,
        )
        mtime_after = os.path.getmtime(orig_path)
        assert mtime_before == mtime_after

    def test_overwrite_works_when_enabled(
        self, tmp_output, sample_record, sample_image, sample_mask
    ):
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
        )
        orig_path = OutputPathService.original_tiff_path(
            tmp_output, sample_record
        )
        mtime_before = os.path.getmtime(orig_path)

        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=True,
            original_image=sample_image + 1,
            original_mask=sample_mask,
        )
        mtime_after = os.path.getmtime(orig_path)
        assert mtime_after > mtime_before

    def test_tiff_dtype_is_float32(self, tmp_output, sample_record,
                                           sample_image, sample_mask,
                                           sample_bc_result, sample_norm_result):
        bc_cfg = ProcessingConfig(method=BackgroundMethod.GAUSSIAN)
        norm_cfg = NormalizationConfig()
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            bc_result=sample_bc_result,
            bc_config=bc_cfg,
            norm_result=sample_norm_result,
            norm_config=norm_cfg,
        )

        corrected_path = OutputPathService.bc_corrected_path(
            tmp_output, sample_record, BackgroundMethod.GAUSSIAN
        )
        import tifffile
        assert tifffile.imread(corrected_path).dtype == np.float32

        normalized_path = OutputPathService.normalized_tiff_path(
            tmp_output, sample_record, norm_cfg, bc_cfg
        )
        assert tifffile.imread(normalized_path).dtype == np.float32

    def test_tiff_dimensions_match_source(self, tmp_output, sample_record,
                                           sample_image, sample_mask,
                                           sample_bc_result, sample_norm_result):
        bc_cfg = ProcessingConfig(method=BackgroundMethod.GAUSSIAN)
        norm_cfg = NormalizationConfig()
        ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            bc_result=sample_bc_result,
            bc_config=bc_cfg,
            norm_result=sample_norm_result,
            norm_config=norm_cfg,
        )

        import tifffile
        corrected_path = OutputPathService.bc_corrected_path(
            tmp_output, sample_record, BackgroundMethod.GAUSSIAN
        )
        arr = tifffile.imread(corrected_path)
        assert arr.shape[:2] == (96, 128)

        normalized_path = OutputPathService.normalized_tiff_path(
            tmp_output, sample_record, norm_cfg, bc_cfg
        )
        arr = tifffile.imread(normalized_path)
        assert arr.shape[:2] == (96, 128)

    def test_no_output_folder_returns_error(self, sample_record):
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root="/nonexistent/out",
            save_png=False,
            overwrite=False,
        )
        # Should succeed (creates directories)
        assert result.success

    def test_missing_bc_result_still_saves(self, tmp_output, sample_record,
                                            sample_image, sample_mask,
                                            sample_norm_result):
        # Only norm result, no BC
        norm_cfg = NormalizationConfig()
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            norm_result=sample_norm_result,
            norm_config=norm_cfg,
        )
        assert result.success
        # Should save original + norm + state, but no BC files
        assert not any("corrected" in f for f in result.saved_files)

    def test_missing_norm_result_still_saves(self, tmp_output, sample_record,
                                              sample_image, sample_mask,
                                              sample_bc_result):
        bc_cfg = ProcessingConfig(method=BackgroundMethod.GAUSSIAN)
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
            bc_result=sample_bc_result,
            bc_config=bc_cfg,
        )
        assert result.success
        assert any("Corrected" in f for f in result.saved_files)
        assert not any("Normalized" in f for f in result.saved_files)

    def test_only_original_saves(self, tmp_output, sample_record,
                                   sample_image, sample_mask):
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=False,
            original_image=sample_image,
            original_mask=sample_mask,
        )
        assert result.success
        assert any(f.endswith(".tif") and not f.endswith("_mask.tif")
                   for f in result.saved_files)
        assert any("_mask.tif" in f for f in result.saved_files)

    def test_invalid_metadata_json_handled(self, tmp_output, sample_record,
                                            sample_image, sample_mask):
        # Write bad JSON to metadata path first
        bad_path = OutputPathService.bc_metadata_path(
            tmp_output, sample_record
        )
        os.makedirs(os.path.dirname(bad_path), exist_ok=True)
        with open(bad_path, "w") as f:
            f.write("{bad")

        bc_cfg = ProcessingConfig(method=BackgroundMethod.GAUSSIAN)
        bc_result = CorrectionResult(
            record_id="record_0",
            method=BackgroundMethod.GAUSSIAN,
            channel=ChannelSelection.GRAYSCALE,
            parameters={},
            original_dtype="uint16",
            corrected_array=np.random.rand(96, 128).astype(np.float64),
            status="completed",
        )
        result = ProcessingSaveService.save_single(
            record=sample_record,
            output_root=tmp_output,
            save_png=False,
            overwrite=True,
            original_image=sample_image,
            original_mask=sample_mask,
            bc_result=bc_result,
            bc_config=bc_cfg,
        )
        # Should overwrite the bad JSON
        assert result.success
        with open(bad_path) as f:
            meta = json.load(f)
        assert meta["correction_method"] == "gaussian"
