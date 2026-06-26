from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt

from arb.models.processing import (
    ChannelSelection,
    NormalizationConfig,
    NormalizationMethod,
)
from arb.widgets.intensity_normalization_panel import (
    IntensityNormalizationPanel,
)


@pytest.fixture
def panel(qtbot) -> IntensityNormalizationPanel:
    p = IntensityNormalizationPanel()
    qtbot.addWidget(p)
    p.show()
    return p


class TestPanelInitialState:

    def test_panel_created(self, panel):
        assert panel is not None

    def test_default_method_is_robust_percentile(self, panel):
        assert panel._method_from_combo() == NormalizationMethod.ROBUST_PERCENTILE

    def test_default_channel_is_grayscale(self, panel):
        assert panel._channel_from_combo() == ChannelSelection.GRAYSCALE

    def test_preview_enabled_by_default(self, panel):
        assert panel.btn_preview.isEnabled()

    def test_help_button_exists(self, panel):
        assert panel.btn_help is not None
        assert panel.btn_help.toolTip() == "Intensity Normalization Help"

    def test_buttons_exist(self, panel):
        assert panel.btn_preview.text() == "Preview"
        assert panel.btn_apply_all.text() == "Apply to All Segments"
        assert panel.btn_reset.text() == "Reset"

    def test_progress_hidden(self, panel):
        assert panel.progress.isVisible() is False


class TestPanelSignals:

    def test_preview_signal_emitted(self, panel, qtbot):
        with qtbot.waitSignal(panel.preview_requested, timeout=500):
            qtbot.mouseClick(panel.btn_preview, Qt.LeftButton)

    def test_apply_all_signal_emitted(self, panel, qtbot):
        with qtbot.waitSignal(panel.apply_all_requested, timeout=500):
            qtbot.mouseClick(panel.btn_apply_all, Qt.LeftButton)

    def test_reset_signal_emitted(self, panel, qtbot):
        with qtbot.waitSignal(panel.reset_requested, timeout=500):
            qtbot.mouseClick(panel.btn_reset, Qt.LeftButton)


class TestPanelControls:

    def test_method_switching(self, panel):
        idx = panel.cmb_method.findData(NormalizationMethod.Z_SCORE.value)
        assert idx >= 0
        panel.cmb_method.setCurrentIndex(idx)
        assert panel._method_from_combo() == NormalizationMethod.Z_SCORE

    def test_channel_switching(self, panel):
        idx = panel.cmb_channel.findData(ChannelSelection.GREEN.value)
        assert idx >= 0
        panel.cmb_channel.setCurrentIndex(idx)
        assert panel._channel_from_combo() == ChannelSelection.GREEN

    def test_config_property_roundtrip(self, panel):
        config = NormalizationConfig(
            method=NormalizationMethod.Z_SCORE,
            channel=ChannelSelection.RED,
        )
        panel.config = config
        cfg2 = panel.config
        assert cfg2.method == config.method
        assert cfg2.channel == config.channel

    def test_config_setter_updates_combos(self, panel):
        config = NormalizationConfig(
            method=NormalizationMethod.Z_SCORE,
            channel=ChannelSelection.BLUE,
        )
        panel.config = config
        assert panel._method_from_combo() == NormalizationMethod.Z_SCORE
        assert panel._channel_from_combo() == ChannelSelection.BLUE


class TestPanelReferenceList:

    def test_populate_reference_list(self, panel):
        items = [("rec1", "Rat A / +1.0 / slice1 / seg1"),
                 ("rec2", "Rat B / +2.0 / slice2 / seg2")]
        panel.populate_reference_list(items)
        assert panel.cmb_reference.count() == 3  # -- None -- + 2
        assert panel.cmb_reference.itemText(1) == "Rat A / +1.0 / slice1 / seg1"
        assert panel.cmb_reference.currentData() == "__none__"


class TestPanelPreviews:

    def test_show_preview_updates_stats_label(self, panel):
        arr = np.ones((20, 20), dtype=np.float32)
        panel.show_preview(arr, arr, "median_before: 1.0\nmedian_after: 0.0")
        assert panel.lbl_stats.text() == "median_before: 1.0\nmedian_after: 0.0"

    def test_show_preview_with_none(self, panel):
        panel.show_preview(None, None, "")
        assert panel.lbl_stats.text() == ""

    def test_clear_previews(self, panel):
        arr = np.ones((20, 20), dtype=np.float32)
        panel.show_preview(arr, arr, "some stats")
        panel.clear_previews()
        assert panel.lbl_stats.text() == ""


class TestPanelProgress:

    def test_show_progress(self, panel):
        panel.show_progress()
        assert panel.progress.isVisible()

    def test_set_progress(self, panel):
        panel.show_progress()
        panel.set_progress(5, 10, "test")
        assert panel.progress.value() == 5
        assert panel.progress.maximum() == 10

    def test_hide_progress(self, panel):
        panel.show_progress()
        panel.hide_progress()
        assert panel.progress.isVisible() is False


class TestPanelServiceAccess:

    def test_service_property(self, panel):
        service = panel.normalization_service
        assert service is not None
        assert panel.normalization_service is service
