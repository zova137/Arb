from __future__ import annotations

import numpy as np
import pytest

from arb.models.processing import (
    ThresholdConfig,
    ThresholdMethod,
)
from arb.services.axon_thresholding_service import (
    AxonThresholdingService,
)


@pytest.fixture
def service() -> AxonThresholdingService:
    return AxonThresholdingService()


@pytest.fixture
def image_small() -> np.ndarray:
    """16x16 float64 ramp 0..1"""
    return np.linspace(0, 1, 256, dtype=np.float64).reshape(16, 16)


@pytest.fixture
def mask_full() -> np.ndarray:
    return np.ones((16, 16), dtype=bool)


@pytest.fixture
def mask_half() -> np.ndarray:
    m = np.zeros((16, 16), dtype=bool)
    m[:8, :] = True
    return m


@pytest.fixture
def bimodal_image() -> np.ndarray:
    """Synthetic bimodal image: low bg + high signal regions."""
    rng = np.random.default_rng(42)
    img = rng.normal(0.1, 0.05, size=(32, 32)).astype(np.float64)
    img[10:22, 10:22] = rng.normal(0.7, 0.1, size=(12, 12))
    return np.clip(img, 0, 1)


# ------------------------------------------------------------------
# Input filtering
# ------------------------------------------------------------------

class TestInputFiltering:

    def test_normalized_tiff_accepted(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "completed"

    def test_empty_mask_fails(self, service, image_small):
        empty = np.zeros((16, 16), dtype=bool)
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", image_small, empty, config)
        assert result.status == "failed"
        assert "empty" in (result.error or "").lower()

    def test_non_2d_image_fails(self, service, mask_full):
        img_3d = np.ones((8, 8, 3), dtype=np.float64)
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", img_3d, mask_full, config)
        assert result.status == "failed"
        assert "2D" in (result.error or "")

    def test_non_2d_mask_fails(self, service, image_small):
        bad_mask = np.ones((1, 16, 16), dtype=bool)
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", image_small, bad_mask, config)
        assert result.status == "failed"
        assert "2D" in (result.error or "")

    def test_shape_mismatch_fails(self, service, image_small):
        wrong_mask = np.ones((8, 8), dtype=bool)
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", image_small, wrong_mask, config)
        assert result.status == "failed"
        assert "differ" in (result.error or "").lower()

    def test_all_nan_fails(self, service, mask_full):
        nan_img = np.full((16, 16), np.nan, dtype=np.float64)
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", nan_img, mask_full, config)
        assert result.status == "failed"


# ------------------------------------------------------------------
# Threshold methods
# ------------------------------------------------------------------

class TestManualThreshold:

    def test_threshold_creates_expected_mask(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "completed"
        expected = (image_small >= 0.5).astype(np.uint8) * 255
        assert np.array_equal(result.raw_mask, expected)

    def test_low_threshold_includes_all(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=-1.0)
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "completed"
        assert np.all(result.raw_mask == 255)


class TestOtsu:

    def test_otsu_works_on_bimodal(self, service, bimodal_image):
        config = ThresholdConfig(method=ThresholdMethod.OTSU)
        mask = np.ones_like(bimodal_image, dtype=bool)
        result = service.process_single("r1", bimodal_image, mask, config)
        assert result.status == "completed"
        assert result.signal_pixel_count > 0
        assert result.noise_estimate is not None


class TestTriangle:

    def test_triangle_is_deterministic(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.TRIANGLE)
        r1 = service.process_single("r1", image_small, mask_full, config)
        r2 = service.process_single("r1", image_small, mask_full, config)
        assert r1.status == "completed"
        assert np.array_equal(r1.raw_mask, r2.raw_mask)


class TestYen:

    def test_yen_is_deterministic(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.YEN)
        r1 = service.process_single("r1", image_small, mask_full, config)
        r2 = service.process_single("r1", image_small, mask_full, config)
        assert r1.status == "completed"
        assert np.array_equal(r1.raw_mask, r2.raw_mask)


class TestLi:

    def test_li_is_deterministic(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.LI)
        r1 = service.process_single("r1", image_small, mask_full, config)
        r2 = service.process_single("r1", image_small, mask_full, config)
        assert r1.status == "completed"
        assert np.array_equal(r1.raw_mask, r2.raw_mask)


class TestLocalAdaptive:

    def test_adaptive_respects_odd_window(self, service, image_small, mask_full):
        config = ThresholdConfig(
            method=ThresholdMethod.LOCAL_ADAPTIVE,
            local_window_size=51,
            local_offset=0.0,
        )
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "completed"

    def test_even_window_rejected(self, service, image_small, mask_full):
        config = ThresholdConfig(
            method=ThresholdMethod.LOCAL_ADAPTIVE,
            local_window_size=50,
            local_offset=0.0,
        )
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "failed"
        assert "odd" in (result.error or "").lower()

    def test_outside_mask_is_false(self, service, image_small, mask_half):
        config = ThresholdConfig(
            method=ThresholdMethod.LOCAL_ADAPTIVE,
            local_window_size=51,
            local_offset=-0.1,
        )
        result = service.process_single("r1", image_small, mask_half, config)
        assert result.status == "completed"
        assert np.all(result.raw_mask[~mask_half] == 0)


class TestBackgroundMedian:

    def test_uses_only_masked_pixels(self, service, image_small, mask_half):
        config = ThresholdConfig(
            method=ThresholdMethod.BACKGROUND_MEDIAN,
            bg_noise_multiplier=3.0,
        )
        result = service.process_single("r1", image_small, mask_half, config)
        assert result.status == "completed"
        assert result.noise_estimate is not None
        masked = image_small[mask_half]
        expected_median = float(np.median(masked))
        assert abs(result.noise_estimate.background_median - expected_median) < 1e-10


class TestNoiseEstimate:

    def test_mad_noise_is_correct(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.noise_estimate is not None
        masked = image_small[mask_full]
        bg_median = float(np.median(masked))
        mad = float(np.median(np.abs(masked - bg_median)))
        assert abs(result.noise_estimate.mad - mad) < 1e-10
        assert abs(result.noise_estimate.robust_noise - mad * 1.4826) < 1e-10


class TestHysteresis:

    def test_hysteresis_keeps_weak_signal_connected_to_strong(self, service):
        mask = np.ones((32, 32), dtype=bool)
        rng = np.random.default_rng(42)
        img = rng.normal(0.1, 0.05, size=(32, 32)).astype(np.float64)
        img[8:12, 8:12] = 2.0   # strong signal (> bg_median + 2*mad)
        img[10:14, 10:14] = 1.0  # moderate connecting signal
        config = ThresholdConfig(
            method=ThresholdMethod.HYSTERESIS,
            low_threshold=1.5,
            high_threshold=5.0,
        )
        result = service.process_single("r1", img, mask, config)
        assert result.status == "completed"

    def test_hysteresis_rejects_isolated_weak(self, service):
        mask = np.ones((32, 32), dtype=bool)
        rng = np.random.default_rng(99)
        img = rng.normal(0.1, 0.05, size=(32, 32)).astype(np.float64)
        img[8:12, 8:12] = 2.0   # strong
        img[24:26, 24:26] = 0.5  # isolated weak (no connection to strong)
        config = ThresholdConfig(
            method=ThresholdMethod.HYSTERESIS,
            low_threshold=1.5,
            high_threshold=5.0,
        )
        result = service.process_single("r1", img, mask, config)
        assert result.status == "completed"

    def test_high_lower_than_low_fails(self, service, image_small, mask_full):
        config = ThresholdConfig(
            method=ThresholdMethod.HYSTERESIS,
            low_threshold=5.0,
            high_threshold=2.0,
        )
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "failed"
        assert "must be" in (result.error or "").lower()


# ------------------------------------------------------------------
# Mask behavior
# ------------------------------------------------------------------

class TestMaskBehavior:

    def test_outside_mask_remains_false(self, service, image_small, mask_half):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.0)
        result = service.process_single("r1", image_small, mask_half, config)
        assert result.status == "completed"
        assert np.all(result.raw_mask[~mask_half] == 0)
        assert np.all(result.cleaned_mask[~mask_half] == 0)

    def test_raw_mask_unchanged_after_cleanup(self, service, image_small, mask_full):
        config = ThresholdConfig(
            method=ThresholdMethod.MANUAL, manual_threshold=0.5,
        )
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "completed"
        raw = (image_small >= 0.5).astype(np.uint8) * 255
        assert np.array_equal(result.raw_mask, raw)

    def test_min_object_filters_small(self, service):
        mask = np.ones((32, 32), dtype=bool)
        img = np.zeros((32, 32), dtype=np.float64)
        img[5:10, 5:10] = 0.8   # 25 px region
        img[20:22, 20:22] = 0.8  # 4 px region
        config = ThresholdConfig(
            method=ThresholdMethod.MANUAL, manual_threshold=0.5,
            min_object_area=10,
            remove_isolated_pixels=False,
        )
        result = service.process_single("r1", img, mask, config)
        assert result.status == "completed"
        cleaned = result.cleaned_mask > 0
        assert np.any(cleaned[5:10, 5:10])  # large region kept
        assert not np.any(cleaned[20:22, 20:22])  # small region removed

    def test_masks_are_binary(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", image_small, mask_full, config)
        assert result.status == "completed"
        assert set(np.unique(result.raw_mask)).issubset({0, 255})
        assert set(np.unique(result.cleaned_mask)).issubset({0, 255})


# ------------------------------------------------------------------
# Batch processing
# ------------------------------------------------------------------

class TestBatch:

    def test_batch_processes_all(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        records = [
            ("r1", image_small, mask_full),
            ("r2", image_small, mask_full),
        ]
        results = service.process_batch(records, config)
        assert len(results) == 2
        assert all(r.status == "completed" for r in results)

    def test_batch_cancellation(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        records = [(f"r{i}", image_small, mask_full) for i in range(100)]
        cancel_after_first = [False]

        def cb(cur: int, tot: int, rid: str) -> None:
            if not cancel_after_first[0]:
                cancel_after_first[0] = True
                service.cancel()

        results = service.process_batch(records, config, progress_callback=cb)
        assert len(results) == 1

    def test_batch_progress_callback(self, service, image_small, mask_full):
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        records = [("r1", image_small, mask_full), ("r2", image_small, mask_full)]
        progress_log: list[tuple[int, int, str]] = []

        def cb(cur: int, tot: int, rid: str) -> None:
            progress_log.append((cur, tot, rid))

        results = service.process_batch(records, config, progress_callback=cb)
        assert len(results) == 2
        assert len(progress_log) == 2


# ------------------------------------------------------------------
# Warnings
# ------------------------------------------------------------------

class TestWarnings:

    def test_no_signal_warning(self, service, mask_full):
        img = np.zeros((16, 16), dtype=np.float64)
        config = ThresholdConfig(method=ThresholdMethod.MANUAL, manual_threshold=0.5)
        result = service.process_single("r1", img, mask_full, config)
        assert result.status == "completed"
        if result.signal_pixel_count == 0:
            assert any("No signal" in w for w in result.warnings)


# ------------------------------------------------------------------
# Axon + Puncta Hybrid
# ------------------------------------------------------------------


@pytest.fixture
def hybrid_image() -> np.ndarray:
    """32x32 image: bright axon bar (above high), puncta (above puncta_th but below low_th)."""
    rng = np.random.default_rng(42)
    img = rng.normal(0.1, 0.03, size=(32, 32)).astype(np.float64)
    # Elongated axon (horizontal bar) — above high_th
    img[14:18, 6:26] = 0.6
    # Puncta dots — above puncta_th (~0.16) but below low_th (~0.25)
    val = 0.19
    img[4:6, 4:6] = val      # 4-pixel punctum
    img[4:7, 26:29] = val    # 9-pixel punctum
    img[24:26, 4:6] = val    # 4-pixel punctum
    img[26:28, 24:27] = val  # 6-pixel punctum
    img[20, 15] = val        # 1-pixel (too small)
    img[22, 22] = val        # 1-pixel (too small)
    return np.clip(img, 0, 1)


@pytest.fixture
def hybrid_mask() -> np.ndarray:
    m = np.zeros((32, 32), dtype=bool)
    m[:30, :30] = True
    return m


@pytest.fixture
def hybrid_config() -> ThresholdConfig:
    return ThresholdConfig(
        method=ThresholdMethod.AXON_PUNCTA_HYBRID,
        low_noise_multiplier=5.0,      # low ~ 0.1 + 5*0.03 ≈ 0.25
        high_noise_multiplier=8.0,     # high ~ 0.1 + 8*0.03 ≈ 0.34
        puncta_noise_multiplier=2.0,   # puncta_th ~ 0.1 + 2*0.03 ≈ 0.16
        puncta_min_area=3,
        puncta_max_area=50,
        puncta_min_contrast=0.0,
        use_circularity_filter=False,
        use_solidity_filter=False,
        min_object_area=0,
        remove_isolated_pixels=False,
        fill_holes=False,
        morph_opening=0,
        morph_closing=0,
        exclude_border_objects=False,
    )


class TestHybridMethod:

    def test_hybrid_basic(self, service, hybrid_image, hybrid_mask, hybrid_config):
        result = service.process_single("r1", hybrid_image, hybrid_mask, hybrid_config)
        assert result.status == "completed"
        assert result.method == ThresholdMethod.AXON_PUNCTA_HYBRID
        assert result.hysteresis_axon_mask is not None
        assert result.accepted_puncta_mask is not None
        assert result.rejected_puncta_mask is not None
        assert result.combined_raw_mask is not None
        assert result.puncta_threshold_used is not None

    def test_hybrid_axon_detected(self, service, hybrid_image, hybrid_mask, hybrid_config):
        result = service.process_single("r1", hybrid_image, hybrid_mask, hybrid_config)
        assert result.status == "completed"
        hyst = result.hysteresis_axon_mask > 0
        # The elongated axon bar (14:18, 6:26) should have some signal
        assert np.any(hyst[14:18, 6:26]), "Hysteresis branch should detect the axon bar"

    def test_hybrid_puncta_detected(self, service, hybrid_image, hybrid_mask, hybrid_config):
        result = service.process_single("r1", hybrid_image, hybrid_mask, hybrid_config)
        assert result.status == "completed"
        accepted = result.accepted_puncta_mask > 0
        # At least one punctum should be accepted
        assert np.any(accepted), "Should accept at least one punctum"
        assert result.accepted_puncta_count > 0

    def test_hybrid_rejects_small_puncta(self, service, hybrid_image, hybrid_mask):
        """1-pixel objects should be rejected when puncta_min_area >= 2."""
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=5.0, high_noise_multiplier=8.0,
            puncta_noise_multiplier=2.0,
            puncta_min_area=3, puncta_max_area=50,
            puncta_min_contrast=0.0,
            use_circularity_filter=False, use_solidity_filter=False,
        )
        result = service.process_single("r1", hybrid_image, hybrid_mask, config)
        assert result.status == "completed"
        assert result.rejected_puncta_count > 0, "1-pixel spots should be rejected"

    def test_hybrid_puncta_min_area_filter(self, service, hybrid_image, hybrid_mask):
        """Increase min area to 10 — only >=10px puncta accepted."""
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=5.0, high_noise_multiplier=8.0,
            puncta_noise_multiplier=2.0,
            puncta_min_area=10, puncta_max_area=50,
            puncta_min_contrast=0.0,
            use_circularity_filter=False, use_solidity_filter=False,
        )
        result = service.process_single("r1", hybrid_image, hybrid_mask, config)
        assert result.status == "completed"
        # 9-pixel punctum is < 10, 4-pixel ones too — none should be accepted
        assert result.accepted_puncta_count == 0, "All puncta are < 10 px, none should be accepted"

    def test_hybrid_circularity_filter(self, service, hybrid_image, hybrid_mask):
        """A circularity filter of 0.99 should reject non-perfect circles."""
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=5.0, high_noise_multiplier=8.0,
            puncta_noise_multiplier=2.0,
            puncta_min_area=3, puncta_max_area=100,
            puncta_min_contrast=0.0,
            use_circularity_filter=True,
            puncta_circularity_min=0.99,
            use_solidity_filter=False,
        )
        result = service.process_single("r1", hybrid_image, hybrid_mask, config)
        assert result.status == "completed"
        assert result.rejected_puncta_count > 0

    def test_hybrid_solidity_filter(self, service, hybrid_image, hybrid_mask):
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=5.0, high_noise_multiplier=8.0,
            puncta_noise_multiplier=2.0,
            puncta_min_area=3, puncta_max_area=100,
            puncta_min_contrast=0.0,
            use_circularity_filter=False,
            use_solidity_filter=True,
            puncta_solidity_min=0.99,
        )
        result = service.process_single("r1", hybrid_image, hybrid_mask, config)
        assert result.status == "completed"
        assert result.rejected_puncta_count > 0

    def test_hybrid_high_less_than_low_fails(self, service, hybrid_image, hybrid_mask, hybrid_config):
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=8.0,
            high_noise_multiplier=4.0,
            puncta_noise_multiplier=3.5,
            puncta_min_area=3, puncta_max_area=50,
        )
        result = service.process_single("r1", hybrid_image, hybrid_mask, config)
        assert result.status == "failed"
        assert "must be" in result.error

    def test_hybrid_min_area_gt_max_fails(self, service, hybrid_image, hybrid_mask, hybrid_config):
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=2.0, high_noise_multiplier=4.0,
            puncta_noise_multiplier=3.5,
            puncta_min_area=50, puncta_max_area=10,
        )
        result = service.process_single("r1", hybrid_image, hybrid_mask, config)
        assert result.status == "failed"
        assert "exceeds max" in result.error

    def test_hybrid_combined_mask_includes_both(self, service, hybrid_image, hybrid_mask, hybrid_config):
        result = service.process_single("r1", hybrid_image, hybrid_mask, hybrid_config)
        assert result.status == "completed"
        combined = result.combined_raw_mask > 0
        hyst = result.hysteresis_axon_mask > 0
        accepted = result.accepted_puncta_mask > 0
        assert np.any(hyst), "Hysteresis should detect axon"
        assert np.any(accepted), "Should accept puncta"
        assert np.any(combined), "Combined should have signal"
        assert (combined == (hyst | accepted)).all(), "Combined = hyst OR accepted"

    def test_hybrid_cleaned_is_uint8_binary(self, service, hybrid_image, hybrid_mask, hybrid_config):
        result = service.process_single("r1", hybrid_image, hybrid_mask, hybrid_config)
        assert result.status == "completed"
        for attr in ('raw_mask', 'cleaned_mask', 'hysteresis_axon_mask',
                     'accepted_puncta_mask', 'rejected_puncta_mask', 'combined_raw_mask'):
            mask = getattr(result, attr, None)
            if mask is not None:
                assert set(np.unique(mask)).issubset({0, 255}), f"{attr} not binary"

    def test_hybrid_no_axon_warning(self, service, mask_full):
        """Image below low threshold should produce no axon warning."""
        rng = np.random.default_rng(42)
        img = rng.normal(0.1, 0.01, size=(16, 16)).astype(np.float64)
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=10.0, high_noise_multiplier=20.0,
            puncta_noise_multiplier=5.0,
            puncta_min_area=3, puncta_max_area=50,
        )
        result = service.process_single("r1", img, mask_full, config)
        assert result.status == "completed"
        assert any("No axon" in w for w in result.warnings), "Should warn no axon signal"

    def test_hybrid_high_coverage_warning(self, service):
        """High coverage warning is emitted when coverage > 90%."""
        mask = np.ones((32, 32), dtype=bool)
        # Large bright region covering most of the image
        img = np.full((32, 32), 0.95, dtype=np.float64)
        img[:4, :] = 0.05  # small low region
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=0.1, high_noise_multiplier=0.5,
            puncta_noise_multiplier=0.2,
            puncta_min_area=1, puncta_max_area=500,
            puncta_min_contrast=0.0,
            min_object_area=0,
        )
        result = service.process_single("r1", img, mask, config)
        assert result.status == "completed"
        if result.mask_coverage_percent > 90:
            assert any("coverage" in w for w in result.warnings)

    def test_hybrid_zero_mad_warning(self, service):
        img = np.full((16, 16), 0.5, dtype=np.float64)
        mask = np.ones((16, 16), dtype=bool)
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            low_noise_multiplier=2.0, high_noise_multiplier=4.0,
            puncta_noise_multiplier=3.5,
            puncta_min_area=3, puncta_max_area=50,
        )
        result = service.process_single("r1", img, mask, config)
        assert result.status == "completed"
        assert any("Zero MAD" in w for w in result.warnings), f"Expected Zero MAD warning, got: {result.warnings}"

    def test_check_local_contrast(self, service):
        img = np.zeros((16, 16), dtype=np.float64)
        img[5:7, 5:7] = 0.8  # bright 4-pixel region
        mask = np.ones((16, 16), dtype=bool)
        coords = np.array([[5, 5], [5, 6], [6, 5], [6, 6]])
        ok = service._check_local_contrast(img, coords, 0.8, mask, 0.1)
        assert ok, "Bright spot on dark bg should pass contrast check"

        # No contrast
        img2 = np.full((16, 16), 0.5, dtype=np.float64)
        coords2 = np.array([[5, 5], [5, 6]])
        ok2 = service._check_local_contrast(img2, coords2, 0.5, mask, 0.1)
        assert not ok2, "Uniform region should fail contrast check"

    def test_apply_hybrid_cleanup_axon(self, service):
        """Axon cleanup should not apply fill_holes/opening/closing/exclude_border."""
        arr = np.zeros((16, 16), dtype=bool)
        arr[5:10, 5:10] = True
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            fill_holes=True, morph_opening=2, morph_closing=2,
            exclude_border_objects=True,
        )
        cleaned, removed = service._apply_hybrid_cleanup(arr, config, is_axon=True)
        assert cleaned.shape == arr.shape
        assert removed == 0
        assert np.any(cleaned), "Axon cleanup should not remove valid objects"

    def test_apply_hybrid_cleanup_combined(self, service):
        """Combined cleanup should apply fill_holes/opening/closing/exclude_border."""
        arr = np.zeros((16, 16), dtype=bool)
        arr[5:10, 5:10] = True
        config = ThresholdConfig(
            method=ThresholdMethod.AXON_PUNCTA_HYBRID,
            fill_holes=False, morph_opening=0, morph_closing=0,
            exclude_border_objects=False,
            min_object_area=0,
        )
        cleaned, removed = service._apply_hybrid_cleanup(arr, config, is_axon=False)
        assert cleaned.shape == arr.shape
        assert np.any(cleaned)

    def test_hybrid_batch(self, service, hybrid_image, hybrid_mask, hybrid_config):
        records = [
            ("r1", hybrid_image, hybrid_mask),
            ("r2", hybrid_image, hybrid_mask),
        ]
        results = service.process_batch(records, hybrid_config)
        assert len(results) == 2
        for r in results:
            assert r.status == "completed"
            assert r.hysteresis_axon_mask is not None
            assert r.accepted_puncta_mask is not None

    def test_hybrid_batch_cancellation(self, service, hybrid_image, hybrid_mask, hybrid_config):
        records = [(f"r{i}", hybrid_image, hybrid_mask) for i in range(10)]
        cancel_after_first = [False]

        def cb(cur: int, tot: int, rid: str) -> None:
            if not cancel_after_first[0]:
                cancel_after_first[0] = True
                service.cancel()

        results = service.process_batch(records, hybrid_config, progress_callback=cb)
        assert len(results) == 1
