from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QPushButton, QScrollArea

from arb.widgets.norm_help_dialog import (
    IntensityNormalizationHelpDialog,
    show_norm_help,
)
import arb.widgets.norm_help_dialog as norm_help_module

from arb.widgets.norm_help_diagrams import (
    diagram_histogram_matching,
    diagram_percentile_clip,
    diagram_reference_median,
    diagram_scope_shared_ref,
    diagram_z_score,
)


@pytest.fixture(autouse=True)
def _reset_help_singleton(monkeypatch):
    monkeypatch.setattr(norm_help_module, "_help_dialog_instance", None)
    yield


class TestNormHelpDialog:

    def test_dialog_created(self, qtbot):
        dialog = IntensityNormalizationHelpDialog()
        qtbot.addWidget(dialog)
        assert dialog.windowTitle() == "Intensity Normalization Help"
        assert dialog.isVisible() is False

    def test_dialog_has_scroll_area(self, qtbot):
        dialog = IntensityNormalizationHelpDialog()
        qtbot.addWidget(dialog)
        scroll = dialog.findChild(QScrollArea)
        assert scroll is not None
        assert scroll.widgetResizable() is True

    def test_dialog_has_close_button(self, qtbot):
        dialog = IntensityNormalizationHelpDialog()
        qtbot.addWidget(dialog)
        btns = dialog.findChildren(QPushButton)
        close_btn = next((b for b in btns if b.text() == "Close"), None)
        assert close_btn is not None

    def test_close_button_closes(self, qtbot):
        dialog = IntensityNormalizationHelpDialog()
        qtbot.addWidget(dialog)
        dialog.show()
        assert dialog.isVisible()
        btns = dialog.findChildren(QPushButton)
        close_btn = next((b for b in btns if b.text() == "Close"), None)
        assert close_btn is not None
        qtbot.mouseClick(close_btn, Qt.LeftButton)
        assert not dialog.isVisible()

    def test_window_flags(self, qtbot):
        dialog = IntensityNormalizationHelpDialog()
        qtbot.addWidget(dialog)
        flags = dialog.windowFlags()
        assert flags & Qt.Window
        assert flags & Qt.WindowCloseButtonHint

    def test_shows_without_error(self, qtbot):
        dialog = IntensityNormalizationHelpDialog()
        qtbot.addWidget(dialog)
        dialog.show()
        assert dialog.isVisible()

    def test_singleton_show(self, qtbot):
        show_norm_help()
        instance = norm_help_module._help_dialog_instance
        assert instance is not None
        assert instance.isVisible()
        qtbot.addWidget(instance)

    def test_singleton_brings_to_front(self, qtbot):
        show_norm_help()
        first = norm_help_module._help_dialog_instance
        qtbot.addWidget(first)
        show_norm_help()
        assert norm_help_module._help_dialog_instance is first

    def test_singleton_dismissed_on_close(self, qtbot):
        show_norm_help()
        dialog = norm_help_module._help_dialog_instance
        qtbot.addWidget(dialog)
        dialog.close()
        assert norm_help_module._help_dialog_instance is None


class TestNormHelpDiagrams:

    def test_percentile_clip_diagram(self):
        pix = diagram_percentile_clip()
        assert not pix.isNull()
        assert pix.width() > 0

    def test_scope_shared_ref_diagram(self):
        pix = diagram_scope_shared_ref()
        assert not pix.isNull()

    def test_histogram_matching_diagram(self):
        pix = diagram_histogram_matching()
        assert not pix.isNull()

    def test_z_score_diagram(self):
        pix = diagram_z_score()
        assert not pix.isNull()

    def test_reference_median_diagram(self):
        pix = diagram_reference_median()
        assert not pix.isNull()
