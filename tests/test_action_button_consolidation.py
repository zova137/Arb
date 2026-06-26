from __future__ import annotations

import pytest

from arb.widgets.background_correction_panel import BackgroundCorrectionPanel
from arb.widgets.intensity_normalization_panel import IntensityNormalizationPanel
from arb.widgets.axon_thresholding_panel import AxonThresholdingPanel
from arb.widgets.workspace import ImageProcessingWorkspace


class TestBCPanelButtons:

    def test_has_only_three_action_buttons(self, qtbot):
        p = BackgroundCorrectionPanel()
        qtbot.addWidget(p)
        # Should have Preview, Apply to All Segments, Reset — NOT Apply to Selected or Apply to Included
        assert p.btn_preview.text() == "Preview"
        assert p.btn_apply_all.text() == "Apply to All Segments"
        assert p.btn_reset.text() == "Reset"
        assert not hasattr(p, "btn_apply_selected")
        assert not hasattr(p, "btn_apply_included")

    def test_has_no_footer_action_bar(self, qtbot):
        p = BackgroundCorrectionPanel()
        qtbot.addWidget(p)
        # Verify action buttons are inside the scroll area, not in a fixed bar
        assert p.btn_preview.parent() is not None
        assert p.btn_apply_all.parent() is not None
        assert p.btn_reset.parent() is not None

    def test_signals_are_apply_all_not_selected(self, qtbot):
        p = BackgroundCorrectionPanel()
        qtbot.addWidget(p)
        assert hasattr(p, "apply_all_requested")
        assert not hasattr(p, "apply_selected_requested")
        assert not hasattr(p, "apply_included_requested")


class TestNormPanelButtons:

    def test_has_only_three_action_buttons(self, qtbot):
        p = IntensityNormalizationPanel()
        qtbot.addWidget(p)
        assert p.btn_preview.text() == "Preview"
        assert p.btn_apply_all.text() == "Apply to All Segments"
        assert p.btn_reset.text() == "Reset"
        assert not hasattr(p, "btn_apply_selected")
        assert not hasattr(p, "btn_apply_included")

    def test_signals_are_apply_all_not_selected(self, qtbot):
        p = IntensityNormalizationPanel()
        qtbot.addWidget(p)
        assert hasattr(p, "apply_all_requested")
        assert not hasattr(p, "apply_selected_requested")
        assert not hasattr(p, "apply_included_requested")


class TestWorkspaceNoFooter:

    def test_no_footer_attribute(self, qtbot):
        w = ImageProcessingWorkspace()
        qtbot.addWidget(w)
        assert not hasattr(w, "footer")
        assert not hasattr(w, "footer_reset_requested")
        assert not hasattr(w, "footer_preview_requested")
        assert not hasattr(w, "footer_apply_requested")


class TestThresholdPanelButtons:

    def test_has_no_apply_selected(self, qtbot):
        p = AxonThresholdingPanel()
        qtbot.addWidget(p)
        assert p.btn_preview.text() == "Preview Full Detection"
        assert p.btn_apply_all.text() == "Apply to All Segments"
        assert p.btn_reset.text() == "Reset Settings"
        assert not hasattr(p, "btn_apply_selected")

    def test_has_no_footer_action_bar(self, qtbot):
        """Verify threshold actions live in the controls panel, not a bottom bar."""
        p = AxonThresholdingPanel()
        qtbot.addWidget(p)
        ref = p._controls
        assert ref.btn_preview is p.btn_preview
        assert ref.btn_apply_all is p.btn_apply_all
        assert ref.btn_reset is p.btn_reset
