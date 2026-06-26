import os
import tempfile

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QListWidget,
    QPushButton,
    QSpinBox,
    QStackedWidget,
)

from arb.main_window import MainWindow
from arb.pages.atlas_alignment import AtlasAlignmentPage


def test_atlas_alignment_page_is_accessible_via_navigation(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    nav = window.findChild(QListWidget)
    stack = window.findChild(QStackedWidget)
    nav.setCurrentRow(0)
    assert nav.currentRow() == 0
    assert stack.currentIndex() == 0
    page = stack.currentWidget()
    assert isinstance(page, AtlasAlignmentPage)


def test_atlas_alignment_has_load_tiff_button(qtbot):
    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    btn = page.findChild(QPushButton, "")
    assert btn is not None
    assert btn.text() == "Load TIFF"


def test_load_tiff_updates_filename(qtbot, tmp_path):
    data = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    path = os.path.join(tmp_path, "test.tif")
    tifffile.imwrite(path, data)

    page = AtlasAlignmentPage()
    qtbot.addWidget(page)

    # Use the programmatic load path
    page.load_path(path)
    assert page.loaded_image is not None
    assert page.loaded_image.metadata.filename == "test.tif"


def test_load_tiff_shows_metadata(qtbot, tmp_path):
    data = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    path = os.path.join(tmp_path, "meta.tif")
    tifffile.imwrite(path, data)

    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    page.load_path(path)

    m = page.loaded_image.metadata
    assert m.width == 30
    assert m.height == 20
    assert m.pixel_type == "uint8"
    assert m.num_pages == 1


def test_multipage_shows_page_selector(qtbot, tmp_path):
    data_3d = np.random.randint(0, 255, (3, 10, 15), dtype=np.uint8)
    path = os.path.join(tmp_path, "multi.tif")
    tifffile.imwrite(path, data_3d, photometric="minisblack")

    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    page.load_path(path)

    spin = page.findChild(QSpinBox)
    assert spin is not None
    assert spin.isEnabled()
    assert spin.minimum() == 1
    assert spin.maximum() == 3


def test_load_tiff_rejects_invalid_file(qtbot, tmp_path):
    path = os.path.join(tmp_path, "bad.txt")
    with open(path, "w") as f:
        f.write("not a tiff")

    page = AtlasAlignmentPage()
    qtbot.addWidget(page)

    with pytest.raises(Exception):
        page.load_path(path)
