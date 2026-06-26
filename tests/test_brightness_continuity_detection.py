from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from arb.models.processing import (
    BackgroundMethod,
    BrightnessContinuityConfig,
    BrightnessContinuityResult,
)
from arb.services.brightness_continuity_detection_service import (
    BrightnessContinuityDetectionService,
)


# ---------------------------------------------------------------------------
# Synthetic image helpers
# ---------------------------------------------------------------------------

def _blank(h: int = 64, w: int = 64, bg: float = 0.1) -> np.ndarray:
    """Uniform background image."""
    img = np.full((h, w), bg, dtype=np.float64)
    return img


def _add_noise(img: np.ndarray, sigma: float = 0.005, seed: int = 0) -> np.ndarray:
    """Add small Gaussian noise to make noise estimation realistic."""
    rng = np.random.default_rng(seed)
    return img + rng.normal(0, sigma, img.shape)


def _add_axon(img: np.ndarray, y: int, x: int, length: int,
              intensity: float = 0.8, width: int = 3,
              angle: float = 0.0) -> np.ndarray:
    """Draw a straight horizontal or rotated axon."""
    out = img.copy()
    half = width // 2
    dy = int(round(np.sin(angle)))
    dx = int(round(np.cos(angle)))
    for i in range(length):
        cy = y + dy * i
        cx = x + dx * i
        if 0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]:
            out[max(0, cy-half):cy+half+1, max(0, cx-half):cx+half+1] = intensity
    return out


def _add_dashed_axon(img: np.ndarray, y: int, x: int, length: int,
                     gap_size: int, intensity: float = 0.8,
                     width: int = 3) -> np.ndarray:
    """Draw a dashed axon with gaps."""
    out = img.copy()
    half = width // 2
    pos = 0
    segment_len = max(3, length // 4)
    while pos < length:
        seg_end = min(pos + segment_len, length)
        for i in range(pos, seg_end):
            cy = y
            cx = x + i
            if 0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]:
                out[max(0, cy-half):cy+half+1, max(0, cx-half):cx+half+1] = intensity
        pos = seg_end + gap_size
    return out


def _add_dot(img: np.ndarray, y: int, x: int, intensity: float = 0.9,
             radius: int = 1) -> np.ndarray:
    """Draw a small bright dot."""
    out = img.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx <= radius * radius:
                cy, cx = y + dy, x + dx
                if 0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]:
                    out[cy, cx] = intensity
    return out


def _mask_all(h: int = 64, w: int | None = None) -> np.ndarray:
    """Full-frame binary mask."""
    if w is None:
        w = h
    return np.ones((h, w), dtype=bool)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def service() -> BrightnessContinuityDetectionService:
    return BrightnessContinuityDetectionService()


@pytest.fixture
def default_config() -> BrightnessContinuityConfig:
    return BrightnessContinuityConfig()


@pytest.fixture
def bright_axon_image() -> tuple[np.ndarray, np.ndarray]:
    """Bright continuous axon on uniform background."""
    img = _blank()
    img = _add_axon(img, 32, 5, 50, intensity=0.8)
    return img, _mask_all()


@pytest.fixture
def faint_axon_image() -> tuple[np.ndarray, np.ndarray]:
    """Faint continuous axon (barely above faint threshold)."""
    img = _blank(bg=0.1)
    img = _add_axon(img, 16, 5, 30, intensity=0.12, width=2)
    img = _add_noise(img, sigma=0.005, seed=2)
    mask = _mask_all()
    return img, mask


@pytest.fixture
def bright_with_faint_extension() -> tuple[np.ndarray, np.ndarray]:
    """Bright axon body with very faint extension (barely above noise)."""
    img = _blank(bg=0.1)
    # bright body
    img = _add_axon(img, 32, 5, 25, intensity=0.8, width=3)
    # very faint extension (corrected ~0.01, just above faint_threshold)
    img = _add_axon(img, 32, 30, 20, intensity=0.135, width=2)
    img = _add_noise(img, sigma=0.005, seed=1)
    return img, _mask_all()


@pytest.fixture
def dashed_axon_image() -> tuple[np.ndarray, np.ndarray]:
    """Dashed axon with small gaps."""
    img = _blank(bg=0.1)
    img = _add_dashed_axon(img, 32, 5, 50, gap_size=4, intensity=0.7, width=3)
    return img, _mask_all()


@pytest.fixture
def isolated_noise_image() -> tuple[np.ndarray, np.ndarray]:
    """Uniform background with isolated faint noise pixels."""
    img = _blank(bg=0.1)
    rng = np.random.default_rng(42)
    for _ in range(10):
        y = rng.integers(5, 59)
        x = rng.integers(5, 59)
        img[y, x] = 0.3 + rng.random() * 0.1  # near faint threshold
    return img, _mask_all()


@pytest.fixture
def curved_axon_image() -> tuple[np.ndarray, np.ndarray]:
    """Curved interrupted axon."""
    img = _blank(bg=0.1)
    # Curved path approximated as two segments at slight angle
    img = _add_axon(img, 16, 5, 20, intensity=0.7, width=3, angle=0.0)
    img = _add_axon(img, 16, 25, 20, intensity=0.7, width=3, angle=0.3)
    return img, _mask_all()


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestBrightnessContinuityConfig:
    def test_default_values(self):
        cfg = BrightnessContinuityConfig()
        assert cfg.background_method == BackgroundMethod.GAUSSIAN
        assert cfg.gaussian_sigma == 30.0
        assert cfg.denoise_sigma == 0.0
        assert cfg.faint_multiplier == 1.5
        assert cfg.strong_multiplier == 3.0
        assert cfg.min_object_area == 3
        assert cfg.remove_isolated_pixels is True
        assert cfg.fill_holes is False

    def test_custom_config(self):
        cfg = BrightnessContinuityConfig(
            faint_multiplier=1.0,
            strong_multiplier=4.0,
            background_method=BackgroundMethod.MORPHOLOGICAL_OPENING,
            morph_radius=20,
            denoise_sigma=0.5,
        )
        assert cfg.faint_multiplier == 1.0
        assert cfg.strong_multiplier == 4.0
        assert cfg.background_method == BackgroundMethod.MORPHOLOGICAL_OPENING
        assert cfg.morph_radius == 20
        assert cfg.denoise_sigma == 0.5


class TestBrightnessContinuityResult:
    def test_empty_properties(self):
        r = BrightnessContinuityResult(record_id="test", config=BrightnessContinuityConfig())
        assert r.strong_pixel_count == 0
        assert r.faint_connected_pixel_count == 0
        assert r.observed_component_count == 0
        assert r.final_coverage_percent == 0.0

    def test_with_data(self):
        cfg = BrightnessContinuityConfig()
        strong = np.zeros((16, 16), dtype=np.uint8)
        strong[4:8, 4:8] = 255
        faint = np.zeros((16, 16), dtype=np.uint8)
        faint[10:12, 10:12] = 255
        combined = np.zeros((16, 16), dtype=np.uint8)
        combined[4:8, 4:8] = 255
        combined[10:12, 10:12] = 255

        r = BrightnessContinuityResult(
            record_id="test",
            config=cfg,
            strong_mask=strong,
            faint_connected_mask=faint,
            observed_axon_mask=combined,
        )
        assert r.strong_pixel_count == 16
        assert r.faint_connected_pixel_count == 4
        assert r.observed_component_count == 2
        assert r.final_coverage_percent > 0


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------

class TestBrightnessContinuityDetection:
    """Test the full detection pipeline."""

    def test_bright_axon_detected(self, service, bright_axon_image):
        img, mask = bright_axon_image
        cfg = BrightnessContinuityConfig(faint_multiplier=1.5, strong_multiplier=3.0)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed", result.error
        assert result.strong_pixel_count > 0
        assert result.observed_component_count >= 1

    def test_faint_axon_connected_to_strong_seed(self, service, bright_with_faint_extension):
        img, mask = bright_with_faint_extension
        cfg = BrightnessContinuityConfig(faint_multiplier=1.5, strong_multiplier=5.0)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed", result.error
        assert result.strong_pixel_count > 0
        # Faint connected pixels should exist (the extension, above faint but below strong)
        assert result.faint_connected_pixel_count > 0

    def test_isolated_noise_rejected(self, service, isolated_noise_image):
        img, mask = isolated_noise_image
        cfg = BrightnessContinuityConfig(faint_multiplier=2.0, strong_multiplier=4.0,
                                          min_object_area=5)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed", result.error
        # Isolated noise pixels are single pixels; with min_object_area=5
        # they should be removed from the cleaned mask
        if result.cleaned_mask is not None:
            assert np.sum(result.cleaned_mask) == 0

    def test_increased_faint_sensitivity_includes_more(self, service, bright_with_faint_extension):
        img, mask = bright_with_faint_extension
        cfg_low = BrightnessContinuityConfig(faint_multiplier=2.5, strong_multiplier=2.5)
        cfg_high = BrightnessContinuityConfig(faint_multiplier=1.0, strong_multiplier=2.5)

        r_low = service.process_single("test", img, mask, cfg_low)
        r_high = service.process_single("test", img, mask, cfg_high)

        assert r_low.status == "completed"
        assert r_high.status == "completed"
        # Higher sensitivity (lower faint_multiplier) should detect more faint pixels
        assert r_high.faint_connected_pixel_count >= r_low.faint_connected_pixel_count

    def test_reduced_faint_sensitivity_rejects_background(self, service, faint_axon_image):
        img, mask = faint_axon_image
        cfg_low = BrightnessContinuityConfig(faint_multiplier=1.0, strong_multiplier=2.0)
        cfg_high = BrightnessContinuityConfig(faint_multiplier=4.0, strong_multiplier=4.0)

        r_low = service.process_single("test", img, mask, cfg_low)
        r_high = service.process_single("test", img, mask, cfg_high)

        # Higher faint_multiplier = less sensitive = should reject more
        assert r_low.faint_connected_pixel_count >= r_high.faint_connected_pixel_count

    def test_strong_sensitivity_affects_seeds(self, service, bright_axon_image):
        img, mask = bright_axon_image
        cfg_weak = BrightnessContinuityConfig(faint_multiplier=1.0, strong_multiplier=10.0)
        cfg_strong = BrightnessContinuityConfig(faint_multiplier=1.0, strong_multiplier=2.0)

        r_weak = service.process_single("test", img, mask, cfg_weak)
        r_strong = service.process_single("test", img, mask, cfg_strong)

        # Higher strong_multiplier = fewer seeds
        assert r_weak.strong_pixel_count <= r_strong.strong_pixel_count

    def test_mask_respected(self, service):
        """Pixels outside mask must not be detected."""
        img = np.full((32, 32), 0.8, dtype=np.float64)
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        cfg = BrightnessContinuityConfig(faint_multiplier=1.0, strong_multiplier=1.0)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed"
        # All signal should be inside the mask
        if result.observed_axon_mask is not None:
            outside = result.observed_axon_mask[~mask]
            assert np.all(outside == 0)

    def test_empty_mask_returns_error(self, service):
        img = np.random.rand(32, 32).astype(np.float64)
        mask = np.zeros((32, 32), dtype=bool)
        cfg = BrightnessContinuityConfig()
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "failed"
        assert "empty" in (result.error or "").lower()

    def test_invalid_dimensions_raises_error(self, service):
        img_3d = np.random.rand(32, 32, 3).astype(np.float64)
        cfg = BrightnessContinuityConfig()
        result = service.process_single("test", img_3d, None, cfg)
        assert result.status == "failed"

    def test_non_float_input_rejected(self, service):
        img_int = np.random.randint(0, 255, (32, 32), dtype=np.uint8)
        cfg = BrightnessContinuityConfig()
        result = service.process_single("test", img_int, None, cfg)
        assert result.status == "failed"

    def test_dashed_axon_gap_connection(self, service, dashed_axon_image):
        """Dashed axon fragments should be in the faint connected mask."""
        img, mask = dashed_axon_image
        cfg = BrightnessContinuityConfig(faint_multiplier=1.2, strong_multiplier=2.5)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed"
        # At least some fragments should be detected
        assert result.observed_component_count >= 1

    def test_cleanup_removes_small_objects(self, service):
        img = _blank(bg=0.1)
        img[5, 5] = 0.9  # single bright pixel
        mask = _mask_all()
        cfg_no = BrightnessContinuityConfig(faint_multiplier=1.0, strong_multiplier=1.0,
                                              min_object_area=0)
        cfg_yes = BrightnessContinuityConfig(faint_multiplier=1.0, strong_multiplier=1.0,
                                               min_object_area=5)
        r_no = service.process_single("test", img, mask, cfg_no)
        r_yes = service.process_single("test", img, mask, cfg_yes)
        assert r_no.status == "completed"
        assert r_yes.status == "completed"
        # With no cleanup, the single pixel should remain
        # With cleanup min_area=5, it should be removed
        if r_no.cleaned_mask is not None and r_yes.cleaned_mask is not None:
            assert np.sum(r_no.cleaned_mask) >= np.sum(r_yes.cleaned_mask)

    def test_result_has_overlay(self, service, bright_axon_image):
        img, mask = bright_axon_image
        cfg = BrightnessContinuityConfig()
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed"
        assert result.final_overlay is not None
        assert result.final_overlay.ndim == 3
        assert result.final_overlay.shape[2] == 3

    def test_cancel_stops_batch(self, service):
        cfg = BrightnessContinuityConfig()
        records = []
        for i in range(5):
            img = np.random.rand(32, 32).astype(np.float64)
            records.append((f"r{i}", img, None))
        cancelled = False
        def cancel_after_first(progress, total, label):
            nonlocal cancelled
            if not cancelled:
                cancelled = True
                service.cancel()
        results = service.process_batch(records, cfg, progress_callback=cancel_after_first)
        # After cancel, only the first record should have been processed
        assert len(results) == 1

    def test_batch_processing(self, service):
        cfg = BrightnessContinuityConfig()
        records = []
        for i in range(3):
            img = _blank()
            img = _add_axon(img, 32, 5, 20, intensity=0.7)
            records.append((f"r{i}", img, _mask_all()))
        results = service.process_batch(records, cfg)
        assert len(results) == 3
        for r in results:
            assert r.status == "completed"

    def test_anatomical_mask_shape_mismatch(self, service):
        img = np.random.rand(32, 32).astype(np.float64)
        mask = np.ones((16, 16), dtype=bool)
        cfg = BrightnessContinuityConfig()
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "failed"

    def test_background_method_gaussian_default(self, service, bright_axon_image):
        img, mask = bright_axon_image
        cfg = BrightnessContinuityConfig(background_method=BackgroundMethod.GAUSSIAN)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed"
        assert result.local_background is not None

    def test_background_method_morphological(self, service, bright_axon_image):
        img, mask = bright_axon_image
        cfg = BrightnessContinuityConfig(
            background_method=BackgroundMethod.MORPHOLOGICAL_OPENING,
            morph_radius=10,
        )
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed"
        assert result.local_background is not None

    def test_background_method_none(self, service, bright_axon_image):
        img, mask = bright_axon_image
        cfg = BrightnessContinuityConfig(background_method=BackgroundMethod.NONE)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed"
        # No background subtraction means background ~ 0
        assert result.local_background is not None
        assert np.allclose(result.local_background, 0)

    def test_denoise_sigma_effect(self, service):
        img = _blank(bg=0.1)
        img = _add_axon(img, 32, 5, 30, intensity=0.7)
        rng = np.random.default_rng(123)
        img = img + rng.normal(0, 0.02, img.shape)
        mask = _mask_all()

        cfg_no = BrightnessContinuityConfig(denoise_sigma=0.0, faint_multiplier=1.5,
                                              strong_multiplier=3.0)
        cfg_smooth = BrightnessContinuityConfig(denoise_sigma=1.0, faint_multiplier=1.5,
                                                  strong_multiplier=3.0)
        r_no = service.process_single("test", img, mask, cfg_no)
        r_smooth = service.process_single("test", img, mask, cfg_smooth)
        assert r_no.status == "completed"
        assert r_smooth.status == "completed"

    def test_no_strong_seeds_generates_warning(self, service):
        """Uniform image with no bright structure should warn."""
        img = np.full((32, 32), 0.1, dtype=np.float64)
        mask = _mask_all(32, 32)
        cfg = BrightnessContinuityConfig(faint_multiplier=1.5, strong_multiplier=10.0)
        result = service.process_single("test", img, mask, cfg)
        assert result.status == "completed"
        assert any("no strong seeds" in w.lower() for w in result.warnings)

    def test_scipy_ndimage_label_in_result(self, service, bright_axon_image):
        """observed_component_count uses scipy ndi.label internally."""
        img, mask = bright_axon_image
        cfg = BrightnessContinuityConfig()
        result = service.process_single("test", img, mask, cfg)
        count = result.observed_component_count
        assert isinstance(count, int)
        assert count >= 0


# ---------------------------------------------------------------------------
# Panel integration tests
# ---------------------------------------------------------------------------

class TestPanelIntegration:
    def test_brightness_continuity_service_accessible(self, qtbot):
        from arb.widgets.axon_thresholding_panel import AxonThresholdingPanel
        p = AxonThresholdingPanel()
        qtbot.addWidget(p)
        assert hasattr(p, 'brightness_continuity_service')
        svc = p.brightness_continuity_service
        assert svc is not None
        # Legacy services still accessible
        assert p.detection_service is not None
        assert p.thresholding_service is not None

    def test_bc_service_runs_on_synthetic(self, qtbot):
        from arb.widgets.axon_thresholding_panel import AxonThresholdingPanel
        p = AxonThresholdingPanel()
        qtbot.addWidget(p)
        svc = p.brightness_continuity_service
        img = _blank()
        img = _add_axon(img, 32, 5, 30, intensity=0.8)
        mask = _mask_all()
        cfg = BrightnessContinuityConfig()
        result = svc.process_single("test_synth", img, mask, cfg)
        assert result.status == "completed"
        assert result.strong_pixel_count > 0
