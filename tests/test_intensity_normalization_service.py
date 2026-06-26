from __future__ import annotations

import numpy as np
import pytest

from arb.models.processing import (
    ChannelSelection,
    NormalizationConfig,
    NormalizationMethod,
    NormalizationResult,
)
from arb.services.intensity_normalization_service import (
    DatasetReferences,
    IntensityNormalizationError,
    IntensityNormalizationService,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def service() -> IntensityNormalizationService:
    return IntensityNormalizationService()


@pytest.fixture
def config_standard() -> NormalizationConfig:
    return NormalizationConfig(
        method=NormalizationMethod.Z_SCORE,
        channel=ChannelSelection.GRAYSCALE,
        z_score_center="mean",
        z_score_scale="std",
    )


@pytest.fixture
def config_robust() -> NormalizationConfig:
    return NormalizationConfig(
        method=NormalizationMethod.Z_SCORE,
        channel=ChannelSelection.GRAYSCALE,
        z_score_center="median",
        z_score_scale="mad",
    )


@pytest.fixture
def image_small() -> np.ndarray:
    """8x8 uint16 ramp 0..4032"""
    return (np.arange(64, dtype=np.uint16).reshape(8, 8) * 64)


@pytest.fixture
def image_constant() -> np.ndarray:
    return np.full((8, 8), 2048, dtype=np.uint16)


@pytest.fixture
def image_variable() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 4096, size=(16, 16), dtype=np.uint16)


@pytest.fixture
def mask_full_8() -> np.ndarray:
    return np.ones((8, 8), dtype=bool)


@pytest.fixture
def mask_half_8() -> np.ndarray:
    m = np.zeros((8, 8), dtype=bool)
    m[:4, :] = True
    return m


@pytest.fixture
def mask_full_16() -> np.ndarray:
    return np.ones((16, 16), dtype=bool)


# ------------------------------------------------------------------
# DatasetReferences / compute_dataset_references
# ------------------------------------------------------------------

class TestComputeDatasetReferences:

    def test_standard_z_score(self, service, image_small, mask_full_8, config_standard):
        records = [("r1", image_small, mask_full_8)]
        refs = service.compute_dataset_references(records, config_standard)
        assert isinstance(refs, DatasetReferences)
        assert refs.method == NormalizationMethod.Z_SCORE
        assert refs.scale > 0
        assert refs.robust_scale is None
        assert refs.total_valid_pixels > 0

    def test_robust_z_score(self, service, image_small, mask_full_8, config_robust):
        records = [("r1", image_small, mask_full_8)]
        refs = service.compute_dataset_references(records, config_robust)
        assert isinstance(refs, DatasetReferences)
        assert refs.method == NormalizationMethod.Z_SCORE
        assert refs.scale > 0
        assert refs.robust_scale is not None
        assert refs.robust_scale > 0

    def test_constant_image_standard_fails(self, service, image_constant, mask_full_8, config_standard):
        records = [("r1", image_constant, mask_full_8)]
        with pytest.raises(IntensityNormalizationError, match="standard deviation is zero"):
            service.compute_dataset_references(records, config_standard)

    def test_constant_image_robust_fails(self, service, image_constant, mask_full_8, config_robust):
        records = [("r1", image_constant, mask_full_8)]
        with pytest.raises(IntensityNormalizationError, match="MAD is zero"):
            service.compute_dataset_references(records, config_robust)

    def test_multi_record_pooling(self, service, image_small, image_variable, mask_full_8, mask_full_16, config_standard):
        records = [
            ("r1", image_small, mask_full_8),
            ("r2", image_variable, mask_full_16),
        ]
        refs = service.compute_dataset_references(records, config_standard)
        assert refs.total_valid_pixels == 64 + 256

    def test_empty_record_list_fails(self, service, config_standard):
        with pytest.raises(IntensityNormalizationError, match="No valid finite pixels"):
            service.compute_dataset_references([], config_standard)


# ------------------------------------------------------------------
# process_single — Standard Z-score
# ------------------------------------------------------------------

class TestStandardZScore:

    def test_basic_normalization(self, service, image_variable, mask_full_16, config_standard):
        records = [("r1", image_variable, mask_full_16)]
        refs = service.compute_dataset_references(records, config_standard)
        result = service.process_single("r1", image_variable, mask_full_16, config_standard, dataset_refs=refs)
        assert result.status == "completed"
        assert result.normalized_array is not None
        assert result.normalized_array.dtype == np.float32
        assert result.center is not None
        assert result.scale is not None
        # mean of masked output should be ~0
        out_masked = result.normalized_array[mask_full_16]
        assert abs(float(np.mean(out_masked))) < 1e-6

    def test_outside_mask_is_zero(self, service, image_variable, mask_half_8, config_standard, mask_full_8):
        records = [("r1", image_variable[:8, :8], mask_half_8)]
        refs = service.compute_dataset_references(records, config_standard)
        result = service.process_single("r1", image_variable[:8, :8], mask_half_8, config_standard, dataset_refs=refs)
        outside = ~mask_half_8
        assert np.all(result.normalized_array[outside] == 0.0)

    def test_2d_validation(self, service, image_variable, mask_full_16, config_standard):
        """Non-2D input should fail."""
        records = [("r1", image_variable, mask_full_16)]
        refs = service.compute_dataset_references(records, config_standard)
        bad_image = image_variable.reshape(1, 16, 16, 1)
        result = service.process_single("r1", bad_image, mask_full_16, config_standard, dataset_refs=refs)
        assert result.status == "failed"
        assert "2D" in (result.error or "")

    def test_shape_mismatch_fails_at_collection(self, service, image_small, mask_full_16, config_standard):
        records = [("r1", image_small, mask_full_16)]
        with pytest.raises(ValueError, match="dimensions differ"):
            service.compute_dataset_references(records, config_standard)

    def test_constant_image_succeeds_zeros(self, service, image_constant, mask_full_8, config_standard):
        """With dataset refs computed from variable data, constant image should produce z-score output."""
        variable = (np.arange(64, dtype=np.uint16).reshape(8, 8) * 64)
        records = [("r1", variable, mask_full_8)]
        refs = service.compute_dataset_references(records, config_standard)
        result = service.process_single("r2", image_constant, mask_full_8, config_standard, dataset_refs=refs)
        # constant image z-scored by variable refs = same value everywhere
        assert result.status == "completed"
        out_masked = result.normalized_array[mask_full_8]
        assert np.allclose(out_masked, out_masked[0])

    def test_nan_inf_filtered(self, service, image_small, mask_full_8, config_standard):
        """NaN/Inf pixels in mask should be excluded from reference computation."""
        img = image_small.astype(np.float64)
        img[0, 0] = np.nan
        img[1, 1] = np.inf
        records = [("r1", img, mask_full_8)]
        refs = service.compute_dataset_references(records, config_standard)
        assert np.isfinite(refs.center)
        assert np.isfinite(refs.scale)


# ------------------------------------------------------------------
# process_single — Robust Z-score
# ------------------------------------------------------------------

class TestRobustZScore:

    def test_basic_normalization(self, service, image_variable, mask_full_16, config_robust):
        records = [("r1", image_variable, mask_full_16)]
        refs = service.compute_dataset_references(records, config_robust)
        result = service.process_single("r1", image_variable, mask_full_16, config_robust, dataset_refs=refs)
        assert result.status == "completed"
        assert result.normalized_array is not None
        assert result.normalized_array.dtype == np.float32
        assert result.center is not None
        assert result.scale is not None
        assert result.robust_scale is not None

    def test_robust_scale_vs_standard(self, service, image_variable, mask_full_16):
        records = [("r1", image_variable, mask_full_16)]
        std_refs = service.compute_dataset_references(
            records,
            NormalizationConfig(method=NormalizationMethod.Z_SCORE, channel=ChannelSelection.GRAYSCALE,
                                z_score_center="mean", z_score_scale="std"),
        )
        robust_refs = service.compute_dataset_references(
            records,
            NormalizationConfig(method=NormalizationMethod.Z_SCORE, channel=ChannelSelection.GRAYSCALE,
                                z_score_center="median", z_score_scale="mad"),
        )
        # Robust scale should typically be smaller for normal-like data
        assert robust_refs.scale != std_refs.scale
        assert robust_refs.robust_scale == robust_refs.scale


# ------------------------------------------------------------------
# process_batch
# ------------------------------------------------------------------

class TestBatchProcessing:

    def test_process_batch_standard(self, service, image_small, image_constant, mask_full_8, config_standard):
        records = [
            ("r1", image_small, mask_full_8),
            ("r2", image_constant, mask_full_8),
        ]
        groups = [("all", records)]
        results = service.process_batch(groups, config_standard)
        assert len(results) == 2
        assert all(r.status == "completed" if True else r.status == "failed"
                   for r in results)

    def test_batch_cancellation(self, service, image_small, mask_full_8, config_standard):
        records = [(f"r{i}", image_small, mask_full_8) for i in range(100)]

        cancel_after_first = [False]

        def cb(cur: int, tot: int, rid: str) -> None:
            if not cancel_after_first[0]:
                cancel_after_first[0] = True
                service.cancel()

        groups = [("all", records)]
        results = service.process_batch(groups, config_standard, progress_callback=cb)
        assert len(results) == 1

    def test_batch_progress_callback(self, service, image_small, mask_full_8, config_standard):
        records = [
            ("r1", image_small, mask_full_8),
            ("r2", image_small, mask_full_8),
        ]
        progress_log: list[tuple[int, int, str]] = []

        def cb(cur: int, tot: int, rid: str) -> None:
            progress_log.append((cur, tot, rid))

        groups = [("all", records)]
        results = service.process_batch(groups, config_standard, progress_callback=cb)
        assert len(results) == 2
        assert len(progress_log) == 2
        assert progress_log[0][2] == "r1"
        assert progress_log[1][2] == "r2"

    def test_batch_empty_records(self, service, config_standard):
        results = service.process_batch([], config_standard)
        assert len(results) == 0


# ------------------------------------------------------------------
# _collect_masked_pixels
# ------------------------------------------------------------------

class TestCollectMaskedPixels:

    def test_basic_collection(self, service, image_small, mask_half_8):
        pixels = service._collect_masked_pixels([
            ("r1", image_small, mask_half_8),
        ])
        assert len(pixels) == np.sum(mask_half_8)

    def test_multiple_records(self, service, image_small, mask_half_8):
        pixels = service._collect_masked_pixels([
            ("r1", image_small, mask_half_8),
            ("r2", image_small, mask_half_8),
        ])
        assert len(pixels) == 2 * np.sum(mask_half_8)

    def test_no_mask(self, service, image_small):
        pixels = service._collect_masked_pixels([
            ("r1", image_small, None),
        ])
        assert len(pixels) == image_small.size

    def test_empty_group(self, service):
        pixels = service._collect_masked_pixels([])
        assert len(pixels) == 0

    def test_nan_inf_filtered(self, service, image_small, mask_full_8):
        img = image_small.astype(np.float64)
        img[0, 0] = np.nan
        img[1, 1] = np.inf
        pixels = service._collect_masked_pixels([("r1", img, mask_full_8)])
        assert len(pixels) == 62
        assert np.all(np.isfinite(pixels))

    def test_2d_validation_raises(self, service, image_small, mask_full_8):
        bad = image_small.reshape(1, 8, 8)
        with pytest.raises(ValueError, match="2D"):
            service._collect_masked_pixels([("r1", bad, mask_full_8)])

    def test_mask_2d_validation_raises(self, service, image_small):
        bad_mask = np.ones((1, 8, 8), dtype=bool)
        with pytest.raises(ValueError, match="2D"):
            service._collect_masked_pixels([("r1", image_small, bad_mask)])


# ------------------------------------------------------------------
# Edge cases
# ------------------------------------------------------------------

class TestEdgeCases:

    def test_empty_mask_fails(self, service, image_small, config_standard):
        empty_mask = np.zeros((8, 8), dtype=bool)
        records = [("r1", image_small, empty_mask)]
        with pytest.raises(IntensityNormalizationError, match="No valid finite pixels"):
            service.compute_dataset_references(records, config_standard)

    def test_unused_reference_fields_default(self, service, image_small, mask_full_8, config_robust):
        records = [("r1", image_small, mask_full_8)]
        refs = service.compute_dataset_references(records, config_robust)
        result = service.process_single("r1", image_small, mask_full_8, config_robust, dataset_refs=refs)
        assert result.channel == ChannelSelection.GRAYSCALE
        assert result.parameters["method"] == NormalizationMethod.Z_SCORE.value
        assert result.parameters["channel"] == ChannelSelection.GRAYSCALE.value

    def test_empty_all_pixels_nan(self, service, config_standard):
        img = np.full((8, 8), np.nan, dtype=np.float64)
        mask = np.ones((8, 8), dtype=bool)
        records = [("r1", img, mask)]
        with pytest.raises(IntensityNormalizationError, match="No valid finite pixels"):
            service.compute_dataset_references(records, config_standard)
