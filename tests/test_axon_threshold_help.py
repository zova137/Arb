from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollArea

from arb.widgets.axon_threshold_diagrams import (
    diagram_accepted_rejected,
    diagram_axon_width_scales,
    diagram_curved_bridge,
    diagram_dashed_fragments,
    diagram_final_mask,
    diagram_observed_vs_predicted,
    diagram_orientation_coherence,
    diagram_parallel_fragments,
    diagram_punctum_vs_noise,
    diagram_ridge_vs_background,
)
from arb.widgets.axon_threshold_help import (
    AxonThresholdingHelpDialog,
    show_axon_threshold_help,
)


class TestDialog:

    def test_dialog_created(self, qtbot):
        dialog = AxonThresholdingHelpDialog(None)
        qtbot.addWidget(dialog)
        assert dialog is not None
        assert dialog.windowTitle() == "Structure-Aware Axon Detection Help"

    def test_scroll_area_exists(self, qtbot):
        dialog = AxonThresholdingHelpDialog(None)
        qtbot.addWidget(dialog)
        scroll = dialog.findChild(QScrollArea)
        assert scroll is not None

    def test_close_button_exists(self, qtbot):
        from PySide6.QtWidgets import QPushButton
        dialog = AxonThresholdingHelpDialog(None)
        qtbot.addWidget(dialog)
        buttons = dialog.findChildren(QPushButton)
        close_btns = [b for b in buttons if b.text() == "Close"]
        assert len(close_btns) == 1


class TestDiagrams:

    def test_ridge_vs_background_diagram(self):
        pixmap = diagram_ridge_vs_background()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_axon_width_scales_diagram(self):
        pixmap = diagram_axon_width_scales()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_orientation_coherence_diagram(self):
        pixmap = diagram_orientation_coherence()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_accepted_rejected_diagram(self):
        pixmap = diagram_accepted_rejected()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_dashed_fragments_diagram(self):
        pixmap = diagram_dashed_fragments()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_parallel_fragments_diagram(self):
        pixmap = diagram_parallel_fragments()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_curved_bridge_diagram(self):
        pixmap = diagram_curved_bridge()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_punctum_vs_noise_diagram(self):
        pixmap = diagram_punctum_vs_noise()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_observed_vs_predicted_diagram(self):
        pixmap = diagram_observed_vs_predicted()
        assert pixmap is not None
        assert not pixmap.isNull()

    def test_final_mask_diagram(self):
        pixmap = diagram_final_mask()
        assert pixmap is not None
        assert not pixmap.isNull()


class TestSingleton:

    def test_singleton_lifecycle(self, qtbot):
        d1 = show_axon_threshold_help()
        qtbot.addWidget(d1)
        assert d1 is not None
        assert d1.isVisible()
        d2 = show_axon_threshold_help()
        assert d2 is d1
        d1.close()
        d3 = show_axon_threshold_help()
        assert d3 is not d1

    def test_window_flags(self, qtbot):
        dialog = AxonThresholdingHelpDialog(None)
        qtbot.addWidget(dialog)
        assert dialog.windowFlags() & Qt.Window
        assert not (dialog.windowFlags() & Qt.WindowStaysOnTopHint)
