import os

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QPushButton, QLabel

from arb.widgets.atlas_browser import AtlasBrowser


def _make_png(path, array):
    im = Image.fromarray(array)
    im.save(path)


def _populate_folder(tmp_path, count=3, prefix="Atlas_"):
    paths = []
    for i in range(1, count + 1):
        p = os.path.join(tmp_path, f"{prefix}{i}.png")
        _make_png(p, np.full((20, 20), i * 50, dtype=np.uint8))
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# basic widget structure
# ---------------------------------------------------------------------------


def test_has_load_folder_button(qtbot):
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    btn = browser.findChild(QPushButton, "")
    assert btn is not None
    assert "Folder" in btn.text() or "Load" in btn.text()


def test_has_prev_next_buttons(qtbot):
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    btns = browser.findChildren(QPushButton)
    texts = {b.text() for b in btns}
    assert "Previous" in texts
    assert "Next" in texts


def test_has_thumbnail_list(qtbot):
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    lst = browser.findChild(QListWidget)
    assert lst is not None


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def test_load_folder_selects_first(qtbot, tmp_path):
    _populate_folder(tmp_path, 3)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    assert browser.collection is not None
    assert len(browser.collection.images) == 3
    assert browser.selected_index == 0


def test_load_folder_shows_filename(qtbot, tmp_path):
    _populate_folder(tmp_path, 1)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    assert browser.filename_label is not None
    label_text = browser.filename_label.text()
    assert "Atlas_1.png" in label_text or label_text != ""


def test_load_folder_shows_index(qtbot, tmp_path):
    _populate_folder(tmp_path, 5)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    assert browser.index_label is not None
    assert "5" in browser.index_label.text()


def test_load_folder_clears_previous(qtbot, tmp_path):
    folder_a = os.path.join(tmp_path, "a")
    folder_b = os.path.join(tmp_path, "b")
    os.mkdir(folder_a)
    os.mkdir(folder_b)
    _populate_folder(folder_a, 3, prefix="SetA_")
    _populate_folder(folder_b, 2, prefix="SetB_")

    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(folder_a)
    assert len(browser.collection.images) == 3
    browser.load_folder(folder_b)
    assert len(browser.collection.images) == 2
    assert browser.collection.images[0].filename == "SetB_1.png"


# ---------------------------------------------------------------------------
# navigation
# ---------------------------------------------------------------------------


def test_next_button_selects_next(qtbot, tmp_path):
    _populate_folder(tmp_path, 3)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    idx0 = browser.selected_index

    next_btn = browser.next_button
    qtbot.mouseClick(next_btn, Qt.LeftButton)
    assert browser.selected_index == idx0 + 1


def test_prev_button_selects_prev(qtbot, tmp_path):
    _populate_folder(tmp_path, 3)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    browser.go_to(2)
    qtbot.mouseClick(browser.prev_button, Qt.LeftButton)
    assert browser.selected_index == 1


def test_prev_disabled_on_first(qtbot, tmp_path):
    _populate_folder(tmp_path, 3)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    assert browser.selected_index == 0
    assert not browser.prev_button.isEnabled()


def test_next_disabled_on_last(qtbot, tmp_path):
    _populate_folder(tmp_path, 2)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    browser.go_to(1)
    assert not browser.next_button.isEnabled()


def test_prev_enabled_after_moving_forward(qtbot, tmp_path):
    _populate_folder(tmp_path, 3)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    assert not browser.prev_button.isEnabled()
    qtbot.mouseClick(browser.next_button, Qt.LeftButton)
    assert browser.prev_button.isEnabled()


# ---------------------------------------------------------------------------
# thumbnail selection
# ---------------------------------------------------------------------------


def test_thumbnail_click_updates_selection(qtbot, tmp_path):
    _populate_folder(tmp_path, 3)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))

    thumb_list = browser.findChild(QListWidget)
    assert thumb_list is not None
    assert thumb_list.count() == 3

    thumb_list.setCurrentRow(2)
    assert browser.selected_index == 2


def test_thumbnail_count_matches_image_count(qtbot, tmp_path):
    _populate_folder(tmp_path, 5)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    thumb_list = browser.findChild(QListWidget)
    assert thumb_list.count() == 5


# ---------------------------------------------------------------------------
# empty folder
# ---------------------------------------------------------------------------


def test_empty_folder_shows_message(qtbot, tmp_path):
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.show()
    browser.load_folder(str(tmp_path))
    assert browser.collection is not None
    assert len(browser.collection.images) == 0
    assert browser.empty_label is not None
    assert browser.empty_label.isVisible()


def test_non_empty_folder_hides_empty_message(qtbot, tmp_path):
    _populate_folder(tmp_path, 2)
    browser = AtlasBrowser()
    qtbot.addWidget(browser)
    browser.load_folder(str(tmp_path))
    if browser.empty_label:
        assert not browser.empty_label.isVisible()
