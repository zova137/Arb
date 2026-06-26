from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QScrollArea, QWidget

import arb.widgets.bc_help_dialog as help_dialog_mod
from arb.widgets.bc_help_dialog import (
    BackgroundCorrectionHelpDialog,
    show_bc_help,
)
from arb.widgets.bc_help_diagrams import (
    diagram_clip_negative,
    diagram_gaussian_correction,
    diagram_gaussian_sigma_comparison,
    diagram_histogram_percentile,
    diagram_none_correction,
    diagram_original_minus_bg,
    diagram_radius_comparison,
)


# ============================================================================
# Diagrams
# ============================================================================


class TestDiagrams:
    def _check(self, pix, label: str) -> None:
        assert pix is not None, f"{label} returned None"
        assert not pix.isNull(), f"{label} is null"
        assert pix.width() > 0, f"{label} has zero width"
        assert pix.height() > 0, f"{label} has zero height"

    def test_diagram_original_minus_bg(self, qtbot):
        self._check(diagram_original_minus_bg(), "original_minus_bg")

    def test_diagram_radius_comparison(self, qtbot):
        self._check(diagram_radius_comparison(), "radius_comparison")

    def test_diagram_gaussian_correction(self, qtbot):
        self._check(diagram_gaussian_correction(), "gaussian_correction")

    def test_diagram_histogram_percentile(self, qtbot):
        self._check(diagram_histogram_percentile(), "histogram_percentile")

    def test_diagram_clip_negative(self, qtbot):
        self._check(diagram_clip_negative(), "clip_negative")

    def test_diagram_none_correction(self, qtbot):
        self._check(diagram_none_correction(), "none_correction")

    def test_diagram_gaussian_sigma_comparison(self, qtbot):
        self._check(
            diagram_gaussian_sigma_comparison(), "gaussian_sigma_comparison"
        )


# ============================================================================
# Help Dialog
# ============================================================================


class TestBackgroundCorrectionHelpDialog:
    _EXPECTED_SECTION_TITLES = [
        "1. What background correction does",
        "2. Choosing a correction method",
        "3. None — No correction",
        "4. Morphological Opening",
        "5. Background Radius",
        "6. Gaussian Background",
        "7. Gaussian Sigma",
        "8. Percentile Background",
        "9. Background Percentile",
        "10. Clip Negative Values",
        "11. Channel Selection",
        "12. How to evaluate the preview",
        "13. Recommended starting workflow",
        "14. Common problems",
        "15. Quick-reference table",
    ]

    def _collect_section_headings(self, parent: QWidget) -> list[str]:
        headings = []
        for label in parent.findChildren(QLabel):
            text = label.text().strip()
            if text and any(
                text.startswith(f"{i}.") for i in range(1, 16)
            ):
                headings.append(text)
        return headings

    def test_dialog_title(self, qtbot):
        dlg = BackgroundCorrectionHelpDialog()
        qtbot.addWidget(dlg)
        assert "Background Correction Help" in dlg.windowTitle()

    def test_dialog_has_scroll_area(self, qtbot):
        dlg = BackgroundCorrectionHelpDialog()
        qtbot.addWidget(dlg)
        scroll = dlg.findChild(QScrollArea)
        assert scroll is not None
        assert scroll.widgetResizable() is True

    def test_all_section_headings_present(self, qtbot):
        dlg = BackgroundCorrectionHelpDialog()
        qtbot.addWidget(dlg)
        headings = self._collect_section_headings(dlg)
        for expected in self._EXPECTED_SECTION_TITLES:
            assert expected in headings, (
                f"Section heading not found: {expected}"
            )

    def test_dialog_has_close_button(self, qtbot):
        dlg = BackgroundCorrectionHelpDialog()
        qtbot.addWidget(dlg)
        buttons = dlg.findChildren(QPushButton)
        close_buttons = [b for b in buttons if b.text() == "Close"]
        assert len(close_buttons) >= 1

    def test_close_button_closes_dialog(self, qtbot):
        dlg = BackgroundCorrectionHelpDialog()
        qtbot.addWidget(dlg)
        dlg.show()
        assert dlg.isVisible()
        buttons = dlg.findChildren(QPushButton)
        close_btn = [b for b in buttons if b.text() == "Close"][0]
        close_btn.click()
        assert not dlg.isVisible()

    def test_dialog_resizable(self, qtbot):
        dlg = BackgroundCorrectionHelpDialog()
        qtbot.addWidget(dlg)
        flags = dlg.windowFlags()
        assert flags & Qt.WindowMinMaxButtonsHint

    def test_dialog_does_not_modify_processing(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)
        config_before = panel.config
        show_bc_help(panel)
        if help_dialog_mod._help_dialog_instance:
            help_dialog_mod._help_dialog_instance.close()
        config_after = panel.config
        assert config_before == config_after

    def test_dialog_does_not_trigger_processing(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)

        triggered = []

        def on_preview():
            triggered.append("preview")

        panel.preview_requested.connect(on_preview)
        show_bc_help(panel)
        if help_dialog_mod._help_dialog_instance:
            help_dialog_mod._help_dialog_instance.close()
        assert len(triggered) == 0


# ============================================================================
# show_bc_help singleton behavior
# ============================================================================


class TestShowBcHelp:
    def _close_instance(self):
        inst = help_dialog_mod._help_dialog_instance
        if inst is not None:
            inst.close()

    def test_show_opens_dialog(self, qtbot):
        self._close_instance()
        show_bc_help()
        assert help_dialog_mod._help_dialog_instance is not None
        assert help_dialog_mod._help_dialog_instance.isVisible()
        self._close_instance()

    def test_single_instance(self, qtbot):
        self._close_instance()
        show_bc_help()
        dlg1 = help_dialog_mod._help_dialog_instance
        show_bc_help()
        dlg2 = help_dialog_mod._help_dialog_instance
        assert dlg1 is dlg2
        self._close_instance()

    def test_reopen_after_close(self, qtbot):
        self._close_instance()
        show_bc_help()
        help_dialog_mod._help_dialog_instance.close()
        assert help_dialog_mod._help_dialog_instance is None
        show_bc_help()
        assert help_dialog_mod._help_dialog_instance is not None
        assert help_dialog_mod._help_dialog_instance.isVisible()
        self._close_instance()

    def test_main_app_usable_while_open(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)
        self._close_instance()
        show_bc_help(panel)
        assert help_dialog_mod._help_dialog_instance is not None
        config = panel.config
        assert config is not None
        self._close_instance()


# ============================================================================
# Panel help button
# ============================================================================


class TestPanelHelpButton:
    def _close_instance(self):
        inst = help_dialog_mod._help_dialog_instance
        if inst is not None:
            inst.close()

    def test_help_button_exists(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)
        assert hasattr(panel, "btn_help")
        assert panel.btn_help.text() == "?"
        assert panel.btn_help.toolTip() == "Background Correction Help"

    def test_help_button_opens_dialog(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        self._close_instance()

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)
        panel.btn_help.click()
        assert help_dialog_mod._help_dialog_instance is not None
        assert help_dialog_mod._help_dialog_instance.isVisible()
        self._close_instance()

    def test_dialog_brings_to_front(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        self._close_instance()

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)
        panel.btn_help.click()
        dlg1 = help_dialog_mod._help_dialog_instance
        panel.btn_help.click()
        dlg2 = help_dialog_mod._help_dialog_instance
        assert dlg1 is dlg2
        self._close_instance()

    def test_no_side_effects_on_params(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)
        config_before = panel.config
        panel.btn_help.click()
        if help_dialog_mod._help_dialog_instance:
            help_dialog_mod._help_dialog_instance.close()
        config_after = panel.config
        assert config_before == config_after

    def test_existing_bc_tests_pass(self, qtbot):
        from arb.widgets.background_correction_panel import (
            BackgroundCorrectionPanel,
        )

        panel = BackgroundCorrectionPanel()
        qtbot.addWidget(panel)
        assert panel.config.method.value == "none"
        panel.cmb_method.setCurrentIndex(1)
        assert panel.config.method.value == "morphological_opening"
        panel.cmb_method.setCurrentIndex(2)
        assert panel.config.method.value == "gaussian"


def teardown_module():
    inst = help_dialog_mod._help_dialog_instance
    if inst is not None:
        inst.close()
