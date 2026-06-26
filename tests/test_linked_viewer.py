from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap

from arb.services.preview_service import PreviewService
from arb.widgets.image_viewer import ImageViewer
from arb.widgets.linked_viewer_controller import LinkedViewerController
from arb.widgets.shared_preview import SharedBeforeAfterPreview


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def checkerboard() -> np.ndarray:
    """Return a small 2D uint8 checkerboard image."""
    arr = np.zeros((100, 200), dtype=np.uint8)
    arr[::2, ::2] = 255
    arr[1::2, 1::2] = 128
    return arr


@pytest.fixture
def preview(qtbot) -> SharedBeforeAfterPreview:
    p = SharedBeforeAfterPreview()
    qtbot.addWidget(p)
    p.resize(600, 400)
    p.show()
    return p


@pytest.fixture
def controller() -> LinkedViewerController:
    return LinkedViewerController()


# ---------------------------------------------------------------------------
# LinkedViewerController unit tests
# ---------------------------------------------------------------------------

class TestLinkedViewerController:

    def test_create(self, controller):
        assert controller.linked is True

    def test_set_linked(self, controller):
        controller.linked = False
        assert controller.linked is False
        controller.linked = True
        assert controller.linked is True

    def test_set_viewers_stores_refs(self, controller, qtbot):
        before = ImageViewer()
        qtbot.addWidget(before)
        after = ImageViewer()
        qtbot.addWidget(after)
        controller.set_viewers(before, after)
        assert controller._before is before
        assert controller._after is after

    def test_sync_now_no_viewers(self, controller):
        controller.sync_now()

    def test_reentry_guard(self, controller, qtbot):
        before = ImageViewer()
        qtbot.addWidget(before)
        after = ImageViewer()
        qtbot.addWidget(after)
        controller.set_viewers(before, after)

        zoom_emits = []

        def on_zoom(z):
            zoom_emits.append(z)

        controller.zoom_changed.connect(on_zoom)
        controller._updating = True
        controller._sync_zoom_from(before, after)
        assert len(zoom_emits) == 0

    def test_center_changed_signal(self, controller, qtbot):
        before = ImageViewer()
        qtbot.addWidget(before)
        after = ImageViewer()
        qtbot.addWidget(after)
        controller.set_viewers(before, after)

        # Set pixmap so normalised center computation works
        pix = QPixmap(200, 100)
        before.set_pixmap(pix)
        after.set_pixmap(pix)

        centers = []

        def on_center(cx, cy):
            centers.append((cx, cy))

        controller.center_changed.connect(on_center)
        controller._linked = False
        controller._set_normalised_center(after, 0.3, 0.7)
        assert len(centers) >= 1
        cx, cy = centers[-1]
        assert isinstance(cx, float)
        assert isinstance(cy, float)

    def test_normalised_center_no_pixmap(self, controller, qtbot):
        viewer = ImageViewer()
        qtbot.addWidget(viewer)
        cx, cy = controller._normalised_center(viewer)
        assert cx == 0.5
        assert cy == 0.5


# ---------------------------------------------------------------------------
# SharedBeforeAfterPreview integration tests
# ---------------------------------------------------------------------------

class TestSharedPreview:

    def test_diagnostic_combo_exists(self, preview):
        assert preview.cmb_diagnostic is not None
        assert preview.cmb_diagnostic.count() > 0

    def test_diagnostic_combo_default_overlay(self, preview):
        idx = preview.cmb_diagnostic.findData("overlay")
        assert preview.cmb_diagnostic.currentIndex() == idx

    def test_preview_panel_exists(self, preview):
        assert preview.preview_panel is not None
        assert preview.preview_panel.viewer is not None

    def test_set_before_after(self, preview):
        arr = np.zeros((50, 100), dtype=np.uint8)
        preview.set_before(arr, "Before")
        preview.set_after(arr, "After")

    def test_clear(self, preview):
        arr = np.zeros((50, 100), dtype=np.uint8)
        preview.set_before(arr)
        preview.set_after(arr)
        preview.clear()
        assert preview.preview_panel.viewer._pixmap is None or preview.preview_panel.viewer._pixmap.isNull()

    def test_zoom_toolbar_present(self, preview):
        assert preview.preview_panel.toolbar is not None
        assert preview.preview_panel.toolbar.lbl_zoom_pct is not None

    def test_diagnostic_mode_changed_signal(self, preview, qtbot):
        signals = []

        def on_mode(mode):
            signals.append(mode)

        preview.diagnostic_mode_changed.connect(on_mode)
        preview.cmb_diagnostic.setCurrentIndex(0)
        assert len(signals) >= 1
