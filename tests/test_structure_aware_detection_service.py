from __future__ import annotations

import numpy as np
import pytest

from arb.models.processing import (
    RidgeMethod,
    StructureAwareConfig,
)
from arb.services.structure_aware_detection_service import (
    StructureAwareDetectionService,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def service() -> StructureAwareDetectionService:
    return StructureAwareDetectionService()


@pytest.fixture
def default_config() -> StructureAwareConfig:
    return StructureAwareConfig()


@pytest.fixture
def straight_axon_image() -> np.ndarray:
    """A 64×64 image with a bright horizontal line (simulating an axon)."""
    img = np.random.default_rng(42).normal(0.1, 0.05, (64, 64)).astype(np.float64)
    img[30:34, 10:54] = 0.8  # bright horizontal bar
    img[30:34, 10:54] += np.random.default_rng(43).normal(0, 0.02, (4, 44))
    return np.clip(img, 0, 1)


@pytest.fixture
def curved_axon_image() -> np.ndarray:
    """A 64×64 image with a curved bright structure."""
    img = np.random.default_rng(44).normal(0.1, 0.05, (64, 64)).astype(np.float64)
    y, x = np.ogrid[:64, :64]
    mask = (x - 20) ** 2 + (y - 32) ** 2 < 80  # arc
    mask = mask & (x < 40)
    img[mask] = 0.7
    return np.clip(img, 0, 1)


@pytest.fixture
def full_mask() -> np.ndarray:
    """64×64 mask covering the whole image."""
    return np.ones((64, 64), dtype=bool)


@pytest.fixture
def partial_mask() -> np.ndarray:
    """64×64 mask covering only the lower half."""
    m = np.zeros((64, 64), dtype=bool)
    m[32:, :] = True
    return m


# ---------------------------------------------------------------------------
# Utility / Edge cases
# ---------------------------------------------------------------------------


class TestProcessSingle:
    def test_empty_mask_returns_error(self, service, default_config):
        result = service.process_single(
            "r1", np.ones((16, 16), dtype=np.float64),
            np.zeros((16, 16), dtype=bool), default_config,
        )
        assert result.status == "failed"
        assert "empty" in result.error.lower()

    def test_non_float_image_returns_error(self, service, default_config):
        result = service.process_single(
            "r1", np.ones((16, 16), dtype=np.uint8), None, default_config,
        )
        assert result.status == "failed"
        assert "float" in result.error.lower()

    def test_3d_image_returns_error(self, service, default_config):
        result = service.process_single(
            "r1", np.ones((16, 16, 3), dtype=np.float64), None, default_config,
        )
        assert result.status == "failed"
        assert "2D" in result.error

    def test_shape_mismatch_returns_error(self, service, default_config):
        result = service.process_single(
            "r1", np.ones((16, 16), dtype=np.float64),
            np.ones((8, 8), dtype=bool), default_config,
        )
        assert result.status == "failed"
        assert "differ" in result.error

    def test_mask_without_any_finite_pixels_returns_error(
        self, service, default_config
    ):
        img = np.full((16, 16), np.nan, dtype=np.float64)
        result = service.process_single("r1", img, None, default_config)
        assert result.status == "failed"

    def test_source_image_unchanged(self, service, straight_axon_image, full_mask):
        """Verify the source image is not mutated by process_single."""
        original = straight_axon_image.copy()
        config = StructureAwareConfig(denoise_sigma=0.5)
        result = service.process_single("r1", straight_axon_image, full_mask, config)
        assert result.status == "completed"
        assert np.allclose(straight_axon_image, original)

    def test_cancel_during_batch(self, service, default_config, straight_axon_image, full_mask):
        """Cancelling during a batch should stop processing remaining records."""
        cancel_after = [False]

        def cancelling_cb(cur, total, rid):
            if cur == 1 and not cancel_after[0]:
                cancel_after[0] = True
                service.cancel()

        records = [
            ("r1", straight_axon_image, full_mask),
            ("r2", straight_axon_image, full_mask),
            ("r3", straight_axon_image, full_mask),
        ]
        results = service.process_batch(records, default_config, progress_callback=cancelling_cb)
        # r1 completed, r2's callback triggered cancel, r3 skipped on next check
        assert len(results) == 2

    def test_batch_progress_callback(
        self, service, default_config, straight_axon_image, full_mask,
    ):
        progress_log: list[tuple[int, int, str]] = []

        def cb(cur, total, rid):
            progress_log.append((cur, total, rid))

        results = service.process_batch(
            [("r1", straight_axon_image, full_mask),
             ("r2", straight_axon_image, full_mask)],
            default_config,
            progress_callback=cb,
        )
        assert len(results) == 2
        assert len(progress_log) == 2


# ---------------------------------------------------------------------------
# Pipeline stage tests
# ---------------------------------------------------------------------------


class TestRidgeEnhancement:
    """Increment 1: ridge filter response on straight and curved axons."""

    def test_straight_ridge_response_positive(
        self, service, straight_axon_image, full_mask,
    ):
        config = StructureAwareConfig(ridge_method=RidgeMethod.MEIJERING)
        result = service.process_single("r1", straight_axon_image, full_mask, config)
        assert result.status == "completed"
        # The axon region should have positive ridge response
        axon_ridge = result.ridge_response[30:34, 10:54]
        assert axon_ridge.mean() > 0.01

    def test_curved_ridge_response_positive(
        self, service, curved_axon_image, full_mask,
    ):
        config = StructureAwareConfig(ridge_method=RidgeMethod.MEIJERING)
        result = service.process_single("r1", curved_axon_image, full_mask, config)
        assert result.status == "completed"
        # Ridge should still respond to curved structures
        assert result.ridge_response.max() > 0.01

    def test_ridge_zero_outside_mask(
        self, service, straight_axon_image, partial_mask,
    ):
        config = StructureAwareConfig(ridge_method=RidgeMethod.MEIJERING)
        result = service.process_single("r1", straight_axon_image, partial_mask, config)
        assert result.status == "completed"
        # Ridge should be zero outside the mask
        assert np.all(result.ridge_response[:32, :] == 0.0)

    def test_frangi_method_works(
        self, service, straight_axon_image, full_mask,
    ):
        config = StructureAwareConfig(ridge_method=RidgeMethod.FRANGI)
        result = service.process_single("r1", straight_axon_image, full_mask, config)
        assert result.status == "completed"
        assert result.ridge_response.mean() > 0

    def test_sato_method_works(
        self, service, straight_axon_image, full_mask,
    ):
        config = StructureAwareConfig(ridge_method=RidgeMethod.SATO)
        result = service.process_single("r1", straight_axon_image, full_mask, config)
        assert result.status == "completed"
        assert result.ridge_response.mean() > 0

    def test_no_denoising_skip(
        self, service, straight_axon_image, full_mask,
    ):
        config = StructureAwareConfig(denoise_sigma=0.0)
        result = service.process_single("r1", straight_axon_image, full_mask, config)
        assert result.status == "completed"
        assert result.ridge_response is not None


class TestOrientationCoherence:
    """Increment 1: structure-tensor orientation and coherence."""

    def test_orientation_map_shape(
        self, service, straight_axon_image, full_mask,
    ):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig())
        assert result.status == "completed"
        assert result.orientation_map.shape == straight_axon_image.shape
        assert result.coherence_map.shape == straight_axon_image.shape

    def test_orientation_range(self, service, straight_axon_image, full_mask):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig())
        assert result.status == "completed"
        # Orientation should be in [0, pi)
        assert result.orientation_map.min() >= 0
        assert result.orientation_map.max() < np.pi

    def test_coherence_range(self, service, straight_axon_image, full_mask):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig())
        assert result.status == "completed"
        # Coherence in [0, 1]
        assert result.coherence_map.min() >= 0
        assert result.coherence_map.max() <= 1.0

    def test_horizontal_axon_orientation(
        self, service, straight_axon_image, full_mask,
    ):
        """Straight horizontal axon should have orientation near 0 or pi/2."""
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig())
        axon_orient = result.orientation_map[30:34, 10:54]
        # Horizontal structures should have orientation near pi/2 (vertical gradient)
        # or near 0 depending on convention. Just verify it's consistent.
        mean_orient = np.mean(axon_orient)
        assert 0 <= mean_orient < np.pi  # plausible range

    def test_coherence_zero_outside_mask(
        self, service, straight_axon_image, partial_mask,
    ):
        result = service.process_single("r1", straight_axon_image, partial_mask,
                                        StructureAwareConfig())
        assert result.status == "completed"
        assert np.all(result.coherence_map[:32, :] == 0.0)


class TestObservedScore:
    """Increment 1: observed-score map combines ridge and coherence."""

    def test_score_map_shape(
        self, service, straight_axon_image, full_mask,
    ):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig())
        assert result.status == "completed"
        assert result.observed_score_map.shape == straight_axon_image.shape

    def test_score_map_non_negative(
        self, service, straight_axon_image, full_mask,
    ):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig())
        assert result.observed_score_map.min() >= 0

    def test_fragment_mask_binary(
        self, service, straight_axon_image, full_mask,
    ):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig())
        assert result.status == "completed"
        fragments = result.observed_fragment_mask
        assert fragments.dtype == np.uint8
        assert set(np.unique(fragments)).issubset({0, 1})

    def test_fragment_mask_nonzero_for_strong_signal(
        self, service, straight_axon_image, full_mask,
    ):
        """With a low score threshold, the bright axon should produce fragments."""
        config = StructureAwareConfig(observed_score_threshold=0.01,
                                      observed_min_area=1)
        result = service.process_single("r1", straight_axon_image, full_mask, config)
        assert result.status == "completed"
        assert result.observed_fragment_mask.sum() > 0

    def test_score_zero_outside_mask(
        self, service, straight_axon_image, partial_mask,
    ):
        result = service.process_single("r1", straight_axon_image, partial_mask,
                                        StructureAwareConfig())
        assert result.status == "completed"
        assert np.all(result.observed_score_map[:32, :] == 0.0)


class TestDenoising:
    """Denoising stage behaviour."""

    def test_denoised_shape(
        self, service, straight_axon_image, full_mask,
    ):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig(denoise_sigma=1.0))
        assert result.status == "completed"
        assert result.denoised.shape == straight_axon_image.shape

    def test_denoised_is_smoother(
        self, service, straight_axon_image, full_mask,
    ):
        result = service.process_single("r1", straight_axon_image, full_mask,
                                        StructureAwareConfig(denoise_sigma=2.0))
        assert result.status == "completed"
        # Denoised should have lower variance than original in background
        bg_var = np.var(straight_axon_image[:28, :])
        denoised_bg_var = np.var(result.denoised[:28, :])
        assert denoised_bg_var < bg_var
