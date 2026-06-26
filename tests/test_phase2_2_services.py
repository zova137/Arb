import numpy as np
import pytest

from arb.models.processing import (
    BackgroundMethod,
    ChannelSelection,
    CorrectionResult,
    ProcessingConfig,
)
from arb.services.background_correction_service import (
    BackgroundCorrectionService,
)
from arb.services.background_estimation_service import (
    BackgroundEstimationError,
    BackgroundEstimationService,
)
from arb.services.channel_extraction_service import (
    ChannelExtractionError,
    ChannelExtractionService,
)


# ---------------------------------------------------------------------------
# ProcessingConfig
# ---------------------------------------------------------------------------


class TestProcessingConfig:
    def test_default_config(self):
        cfg = ProcessingConfig()
        assert cfg.method == BackgroundMethod.NONE
        assert cfg.channel == ChannelSelection.GRAYSCALE
        assert cfg.morph_radius == 30
        assert cfg.gaussian_sigma == 30.0
        assert cfg.percentile == 10.0
        assert cfg.clip_negative is True


# ---------------------------------------------------------------------------
# ChannelExtractionService
# ---------------------------------------------------------------------------


class TestChannelExtractionService:
    def test_get_channel_count_2d(self):
        img = np.zeros((10, 10), dtype=np.uint16)
        assert ChannelExtractionService.get_channel_count(img) == 1

    def test_get_channel_count_3d(self):
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        assert ChannelExtractionService.get_channel_count(img) == 3

    def test_get_channel_count_4d_raises(self):
        img = np.zeros((10, 10, 3, 2), dtype=np.uint16)
        with pytest.raises(ChannelExtractionError):
            ChannelExtractionService.get_channel_count(img)

    def test_extract_grayscale_2d(self):
        img = np.arange(100, dtype=np.uint16).reshape(10, 10)
        result = ChannelExtractionService.extract(
            img, ChannelSelection.GRAYSCALE
        )
        assert result.shape == (10, 10)
        assert np.allclose(result, img.astype(np.float64))

    def test_extract_grayscale_3d(self):
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        img[:, :, 0] = 100
        img[:, :, 1] = 50
        img[:, :, 2] = 25
        result = ChannelExtractionService.extract(
            img, ChannelSelection.GRAYSCALE
        )
        expected = 0.299 * 100 + 0.587 * 50 + 0.114 * 25
        assert np.allclose(result[0, 0], expected)

    def test_extract_red(self):
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        img[:, :, 0] = 200
        result = ChannelExtractionService.extract(
            img, ChannelSelection.RED
        )
        assert np.allclose(result, 200.0)

    def test_extract_green(self):
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        img[:, :, 1] = 150
        result = ChannelExtractionService.extract(
            img, ChannelSelection.GREEN
        )
        assert np.allclose(result, 150.0)

    def test_extract_blue(self):
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        img[:, :, 2] = 100
        result = ChannelExtractionService.extract(
            img, ChannelSelection.BLUE
        )
        assert np.allclose(result, 100.0)

    def test_extract_max_projection(self):
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        img[:, :, 0] = 10
        img[:, :, 1] = 50
        img[:, :, 2] = 30
        result = ChannelExtractionService.extract(
            img, ChannelSelection.MAX_PROJECTION
        )
        assert np.allclose(result, 50.0)

    def test_extract_mean(self):
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        img[:, :, 0] = 10
        img[:, :, 1] = 20
        img[:, :, 2] = 30
        result = ChannelExtractionService.extract(
            img, ChannelSelection.MEAN
        )
        assert np.allclose(result, 20.0)

    def test_validate_channel_grayscale_ok(self):
        img = np.zeros((10, 10), dtype=np.uint16)
        ChannelExtractionService.validate_channel(
            img, ChannelSelection.GRAYSCALE
        )

    def test_validate_channel_single_blocks_rgb(self):
        img = np.zeros((10, 10), dtype=np.uint16)
        with pytest.raises(ChannelExtractionError):
            ChannelExtractionService.validate_channel(
                img, ChannelSelection.RED
            )

    def test_validate_channel_2channel_blocks_rgb(self):
        img = np.zeros((10, 10, 2), dtype=np.uint16)
        with pytest.raises(ChannelExtractionError):
            ChannelExtractionService.validate_channel(
                img, ChannelSelection.BLUE
            )

    def test_extract_1channel_with_red_raises(self):
        img = np.zeros((10, 10), dtype=np.uint16)
        with pytest.raises(ChannelExtractionError):
            ChannelExtractionService.extract(img, ChannelSelection.RED)


# ---------------------------------------------------------------------------
# BackgroundEstimationService
# ---------------------------------------------------------------------------


class TestBackgroundEstimationService:
    def test_none_returns_none(self):
        img = np.ones((10, 10), dtype=np.uint16)
        bg, val = BackgroundEstimationService.estimate(
            img, None, BackgroundMethod.NONE
        )
        assert bg is None
        assert val is None

    def test_morphological_opening_removes_smooth_background(self):
        # Create a smooth gradient background + a bright spot
        y, x = np.ogrid[:50, :50]
        bg_true = (x + y).astype(np.float64)
        spot = np.zeros((50, 50), dtype=np.float64)
        spot[20:30, 20:30] = 100.0
        img = bg_true + spot
        result = BackgroundEstimationService._morphological_opening(
            img, 5
        )
        # The estimated background should be close to the true gradient
        # (opening removes bright spots but preserves large-scale bg)
        assert result.shape == (50, 50)
        assert np.mean(np.abs(result - bg_true)) < 15

    def test_morphological_opening_preserves_thin_lines(self):
        # Thin line on a flat background
        img = np.zeros((50, 50), dtype=np.float64)
        img[25, 10:40] = 100.0  # thin horizontal line
        opened = BackgroundEstimationService._morphological_opening(
            img, 3
        )
        # Opening with small radius should estimate bg near 0
        assert opened.max() < 10

    def test_gaussian_background_deterministic(self):
        img = np.random.default_rng(42).random((20, 20)).astype(np.float64)
        bg1 = BackgroundEstimationService._gaussian_background(img, 5.0)
        bg2 = BackgroundEstimationService._gaussian_background(img, 5.0)
        assert np.allclose(bg1, bg2)

    def test_percentile_uses_masked_pixels_only(self):
        img = np.ones((10, 10), dtype=np.float64) * 100
        img[2:8, 2:8] = 50  # lower values inside mask
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:8, 2:8] = 1
        val = BackgroundEstimationService._percentile_background(
            img, mask, 50.0
        )
        assert val == pytest.approx(50.0, abs=0.5)

    def test_percentile_outside_mask_not_affect(self):
        # High values outside mask should not affect percentile
        img = np.ones((10, 10), dtype=np.float64) * 1000
        img[3:7, 3:7] = 50
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[3:7, 3:7] = 1
        val = BackgroundEstimationService._percentile_background(
            img, mask, 50.0
        )
        assert val == pytest.approx(50.0, abs=0.5)

    def test_percentile_no_mask_uses_all(self):
        img = np.ones((10, 10), dtype=np.float64) * 100
        img[0, 0] = 0
        img[9, 9] = 200
        val = BackgroundEstimationService._percentile_background(
            img, None, 50.0
        )
        assert val == pytest.approx(100.0, abs=1.0)

    def test_empty_mask_raises(self):
        img = np.ones((10, 10), dtype=np.float64)
        mask = np.zeros((10, 10), dtype=np.uint8)
        with pytest.raises(BackgroundEstimationError):
            BackgroundEstimationService._percentile_background(
                img, mask, 50.0
            )

    def test_constant_image_safe(self):
        img = np.ones((10, 10), dtype=np.uint16) * 100
        bg, val = BackgroundEstimationService.estimate(
            img, None, BackgroundMethod.PERCENTILE, percentile=10.0
        )
        assert bg is None
        assert val is not None
        assert val == pytest.approx(100.0, abs=0.5)

    def test_invalid_radius_raises(self):
        img = np.ones((10, 10), dtype=np.uint16)
        with pytest.raises(BackgroundEstimationError):
            BackgroundEstimationService._morphological_opening(img, 0)

    def test_invalid_sigma_raises(self):
        img = np.ones((10, 10), dtype=np.uint16)
        with pytest.raises(BackgroundEstimationError):
            BackgroundEstimationService._gaussian_background(img, 0)

    def test_invalid_percentile_raises(self):
        img = np.ones((10, 10), dtype=np.uint16)
        with pytest.raises(BackgroundEstimationError):
            BackgroundEstimationService._percentile_background(
                img, None, -1
            )


# ---------------------------------------------------------------------------
# BackgroundCorrectionService
# ---------------------------------------------------------------------------


class TestBackgroundCorrectionService:
    def test_none_returns_float_copy(self):
        service = BackgroundCorrectionService()
        img = np.ones((10, 10), dtype=np.uint16) * 100
        config = ProcessingConfig(method=BackgroundMethod.NONE)
        result = service.process_single("r1", img, None, config)
        assert result.status == "completed"
        assert result.corrected_array is not None
        assert result.corrected_array.dtype == np.float64
        assert np.allclose(result.corrected_array, 100.0)

    def test_morphological_subtracts_background(self):
        service = BackgroundCorrectionService()
        img = np.ones((50, 50), dtype=np.uint16) * 200
        img[20:30, 20:30] = 255  # bright region
        config = ProcessingConfig(
            method=BackgroundMethod.MORPHOLOGICAL_OPENING,
            morph_radius=5,
            clip_negative=True,
        )
        result = service.process_single("r1", img, None, config)
        assert result.status == "completed"
        assert result.corrected_array is not None
        # Background should be ~200, so corrected bright region ~55
        assert result.corrected_array[25, 25] > 10

    def test_clip_negative_works(self):
        service = BackgroundCorrectionService()
        img = np.ones((10, 10), dtype=np.uint16) * 100
        img[5, 5] = 50
        # Use percentile subtraction with high percentile so some
        # pixels go negative
        config = ProcessingConfig(
            method=BackgroundMethod.PERCENTILE,
            percentile=99.0,
            clip_negative=True,
        )
        result = service.process_single("r1", img, None, config)
        assert result.corrected_array is not None
        assert result.corrected_array.min() >= 0

    def test_no_clip_negative(self):
        service = BackgroundCorrectionService()
        img = np.ones((10, 10), dtype=np.uint16) * 100
        img[5, 5] = 50
        config = ProcessingConfig(
            method=BackgroundMethod.PERCENTILE,
            percentile=99.0,
            clip_negative=False,
        )
        result = service.process_single("r1", img, None, config)
        assert result.corrected_array is not None
        # Without clipping, some pixels should be negative
        # since we subtract the 99th percentile (~100) from 50
        assert result.corrected_array.min() < 0

    def test_corrected_output_is_float64(self):
        service = BackgroundCorrectionService()
        img = np.ones((10, 10), dtype=np.uint16) * 100
        config = ProcessingConfig(
            method=BackgroundMethod.MORPHOLOGICAL_OPENING,
            morph_radius=3,
        )
        result = service.process_single("r1", img, None, config)
        assert result.corrected_array is not None
        assert result.corrected_array.dtype == np.float64

    def test_mask_restores_outside_pixels(self):
        service = BackgroundCorrectionService()
        img = np.ones((10, 10), dtype=np.uint16) * 200
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[3:7, 3:7] = 1
        config = ProcessingConfig(
            method=BackgroundMethod.PERCENTILE,
            percentile=50.0,
        )
        result = service.process_single("r1", img, mask, config)
        assert result.corrected_array is not None
        # Outside mask pixels should be unchanged (~200)
        assert result.corrected_array[0, 0] == pytest.approx(200.0, abs=1.0)
        # Inside mask pixels should be corrected (~0)
        assert result.corrected_array[5, 5] < 5

    def test_percentile_subtracts_value(self):
        service = BackgroundCorrectionService()
        img = np.ones((10, 10), dtype=np.uint16) * 200
        config = ProcessingConfig(
            method=BackgroundMethod.PERCENTILE,
            percentile=50.0,
        )
        result = service.process_single("r1", img, None, config)
        assert result.corrected_array is not None
        assert result.background_value is not None
        assert result.background_value == pytest.approx(200.0, abs=1.0)
        assert np.allclose(
            result.corrected_array, 0.0, atol=1.0
        )

    def test_process_batch(self):
        service = BackgroundCorrectionService()
        batch = [
            ("r1", np.ones((5, 5), dtype=np.uint16) * 100, None),
            ("r2", np.ones((5, 5), dtype=np.uint16) * 200, None),
        ]
        config = ProcessingConfig(
            method=BackgroundMethod.PERCENTILE,
            percentile=50.0,
        )
        results = service.process_batch(batch, config)
        assert len(results) == 2
        assert results[0].status == "completed"
        assert results[1].status == "completed"

    def test_cancellation_stops(self):
        service = BackgroundCorrectionService()
        batch = [
            ("r1", np.ones((5, 5), dtype=np.uint16) * 100, None),
            ("r2", np.ones((5, 5), dtype=np.uint16) * 100, None),
            ("r3", np.ones((5, 5), dtype=np.uint16) * 100, None),
        ]
        config = ProcessingConfig(method=BackgroundMethod.NONE)
        progress_count = [0]

        def progress(current, total, rid):
            progress_count[0] += 1
            if current == 1:
                service.cancel()

        results = service.process_batch(
            batch, config, progress_callback=progress
        )
        assert len(results) < len(batch)
        assert progress_count[0] < len(batch)

    def test_rgb_channel_selection(self):
        service = BackgroundCorrectionService()
        img = np.zeros((10, 10, 3), dtype=np.uint16)
        img[:, :, 0] = 100  # red channel
        img[:, :, 1] = 50  # green
        img[:, :, 2] = 25  # blue
        config = ProcessingConfig(
            method=BackgroundMethod.NONE,
            channel=ChannelSelection.RED,
        )
        result = service.process_single("r1", img, None, config)
        assert result.status == "completed"
        assert result.corrected_array is not None
        # After NONE correction, corrected should equal channel value
        assert np.allclose(result.corrected_array, 100.0)

    def test_missing_channel_blocks_processing(self):
        service = BackgroundCorrectionService()
        img = np.zeros((10, 10), dtype=np.uint16)
        config = ProcessingConfig(
            method=BackgroundMethod.NONE,
            channel=ChannelSelection.RED,
        )
        result = service.process_single("r1", img, None, config)
        assert result.status == "failed"
        assert result.error is not None

    def test_reset_service(self):
        service = BackgroundCorrectionService()
        config = ProcessingConfig(method=BackgroundMethod.NONE)
        service.process_single("r1", np.ones((3, 3)), None, config)
        assert len(service.results) == 1
        service.reset()
        assert len(service.results) == 0

    def test_partial_failure(self):
        service = BackgroundCorrectionService()
        batch = [
            ("r1", np.ones((5, 5), dtype=np.uint16), None),
            # r2 will fail because it's 1D
            ("r2", np.zeros(5), None),
        ]
        config = ProcessingConfig(method=BackgroundMethod.NONE)
        results = service.process_batch(batch, config)
        assert len(results) == 2
        assert results[0].status == "completed"
        assert results[1].status == "failed"


# ---------------------------------------------------------------------------
# CorrectionResult model
# ---------------------------------------------------------------------------


class TestCorrectionResult:
    def test_default_status(self):
        result = CorrectionResult(
            record_id="r1",
            method=BackgroundMethod.NONE,
            channel=ChannelSelection.GRAYSCALE,
            parameters={},
            original_dtype="uint16",
        )
        assert result.status == "pending"
        assert result.error is None
        assert result.warnings == []

    def test_stores_estimated_background(self):
        bg = np.ones((10, 10), dtype=np.float64) * 50
        result = CorrectionResult(
            record_id="r1",
            method=BackgroundMethod.MORPHOLOGICAL_OPENING,
            channel=ChannelSelection.GRAYSCALE,
            parameters={"radius": 10},
            original_dtype="uint16",
            estimated_background=bg,
        )
        assert result.estimated_background is not None
        assert np.allclose(result.estimated_background, 50.0)
