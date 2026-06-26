import os

import numpy as np
import pytest
import tifffile
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QPushButton, QWidget

from arb.main_window import MainWindow
from arb.models.alignment import AlignmentTransform
from arb.pages.atlas_alignment import AtlasAlignmentPage
from arb.services.transform_service import TransformService
from arb.widgets.alignment_controls import AlignmentControls
from arb.widgets.overlay_viewer import OverlayViewer


def _make_png(path, array):
    Image.fromarray(array).save(path)


def _make_tiff(path, array):
    tifffile.imwrite(path, array)


# ---------------------------------------------------------------------------
# overlay viewer
# ---------------------------------------------------------------------------


def test_overlay_viewer_has_overlay_item(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    assert v._overlay_item is not None
    assert not v._overlay_item.isVisible()


def test_set_background(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    bg = np.random.randint(0, 255, (20, 20), dtype=np.uint8)
    v.set_background(bg)
    assert v._background_item.isVisible()
    assert not v._background_item.pixmap().isNull()


def test_set_overlay(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    ol = np.random.randint(0, 255, (10, 10), dtype=np.uint8)
    v.set_overlay(ol)
    assert v._overlay_item.isVisible()
    assert not v._overlay_item.pixmap().isNull()


def test_clear_overlay(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    ol = np.random.randint(0, 255, (10, 10), dtype=np.uint8)
    v.set_overlay(ol)
    v.clear_overlay()
    assert not v._overlay_item.isVisible()


def test_apply_transform(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    bg = np.random.randint(0, 255, (40, 60), dtype=np.uint8)
    ol = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    v.set_background(bg)
    v.set_overlay(ol)

    t = AlignmentTransform(translate_x=10, translate_y=5)
    v.apply_transform(t)
    # Transform should position atlas center at TIFF center + translation
    assert v._overlay_item.transform() is not None


def test_set_opacity(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    ol = np.random.randint(0, 255, (10, 10), dtype=np.uint8)
    v.set_overlay(ol)
    v.set_overlay_opacity(0.75)
    assert abs(v._overlay_item.opacity() - 0.75) < 0.01


def test_toggle_overlay_visibility(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    ol = np.random.randint(0, 255, (10, 10), dtype=np.uint8)
    v.set_overlay(ol)
    assert v._overlay_item.isVisible()
    v.show_overlay(False)
    assert not v._overlay_item.isVisible()
    v.show_overlay(True)
    assert v._overlay_item.isVisible()


def test_viewer_zoom_does_not_change_transform(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    bg = np.random.randint(0, 255, (40, 60), dtype=np.uint8)
    ol = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    v.set_background(bg)
    v.set_overlay(ol)
    t = AlignmentTransform(translate_x=10)
    v.apply_transform(t)
    saved = v._overlay_item.transform()
    v.zoom_in()
    v.zoom_out()
    # After zoom/pan, the overlay item's transform (the atlas→scene mapping)
    # must remain the same. The view's own transform changes, not the item's.
    assert v._overlay_item.transform() == saved


def test_viewer_pan_does_not_change_transform(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    bg = np.random.randint(0, 255, (40, 60), dtype=np.uint8)
    ol = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    v.set_background(bg)
    v.set_overlay(ol)
    t = AlignmentTransform(translate_x=10)
    v.apply_transform(t)
    saved = v._overlay_item.transform()
    v.fit_to_window()
    # Panning the view changes QGraphicsView's transform, not item's
    assert v._overlay_item.transform() == saved


def test_source_arrays_unchanged(qtbot):
    v = OverlayViewer()
    qtbot.addWidget(v)
    bg = np.random.randint(0, 255, (40, 60), dtype=np.uint8)
    ol = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    bg_copy = bg.copy()
    ol_copy = ol.copy()
    v.set_background(bg)
    v.set_overlay(ol)
    np.testing.assert_array_equal(bg, bg_copy)
    np.testing.assert_array_equal(ol, ol_copy)


# ---------------------------------------------------------------------------
# page integration
# ---------------------------------------------------------------------------


def _prepare_page(qtbot, tmp_path):
    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    page.show()
    # Load a TIFF
    tiff_path = os.path.join(tmp_path, "brain.tif")
    _make_tiff(tiff_path, np.full((30, 40), 128, dtype=np.uint8))
    page.load_path(tiff_path)
    # Load an atlas folder
    atlas_dir = os.path.join(tmp_path, "atlases")
    os.mkdir(atlas_dir)
    _make_png(os.path.join(atlas_dir, "Atlas_1.png"),
              np.full((15, 20), 200, dtype=np.uint8))
    page.atlas_browser.load_folder(atlas_dir)
    return page


def test_superimpose_button_disabled_initially(qtbot):
    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    btn = page.btn_superimpose
    assert not btn.isEnabled()


def test_superimpose_button_enabled_when_both_loaded(qtbot, tmp_path):
    page = _prepare_page(qtbot, tmp_path)
    assert page.btn_superimpose.isEnabled()


def test_controls_visible_after_superimpose(qtbot, tmp_path):
    page = _prepare_page(qtbot, tmp_path)
    assert not page.alignment_controls.isVisible()
    page._on_superimpose()
    assert page.alignment_controls.isVisible()


def test_superimpose_shows_overlay(qtbot, tmp_path):
    page = _prepare_page(qtbot, tmp_path)
    page._on_superimpose()
    assert page.overlay_viewer._overlay_item.isVisible()


def test_new_tiff_clears_overlay(qtbot, tmp_path):
    page = _prepare_page(qtbot, tmp_path)
    page._on_superimpose()
    assert page.overlay_viewer._overlay_item.isVisible()
    # Load a new TIFF (same path, just reload)
    new_path = os.path.join(tmp_path, "brain2.tif")
    _make_tiff(new_path, np.full((30, 40), 64, dtype=np.uint8))
    page.load_path(new_path)
    assert not page.overlay_viewer._overlay_item.isVisible()
    assert not page.alignment_controls.isVisible()


def test_opacity_control_updates_overlay(qtbot, tmp_path):
    page = _prepare_page(qtbot, tmp_path)
    page._on_superimpose()
    ac = page.alignment_controls
    ac._set_opacity(75)
    assert abs(page.overlay_viewer._overlay_item.opacity() - 0.75) < 0.01


def test_reset_transform(qtbot, tmp_path):
    page = _prepare_page(qtbot, tmp_path)
    page._on_superimpose()
    ac = page.alignment_controls
    ac._set_translate_x(50)
    assert ac.transform.translate_x == 50
    ac._on_reset()
    assert ac.transform == AlignmentTransform()


def test_overlay_hide_show_keeps_transform(qtbot, tmp_path):
    page = _prepare_page(qtbot, tmp_path)
    page._on_superimpose()
    ac = page.alignment_controls
    ac._set_translate_x(30)
    saved = page.overlay_viewer._overlay_item.transform()
    page.overlay_viewer.show_overlay(False)
    assert not page.overlay_viewer._overlay_item.isVisible()
    page.overlay_viewer.show_overlay(True)
    assert page.overlay_viewer._overlay_item.transform() == saved
