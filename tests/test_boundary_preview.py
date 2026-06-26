import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QRadioButton, QSlider, QSpinBox, QPushButton

from arb.models.boundary import BoundaryExtractionSettings
from arb.services.boundary_service import BoundaryExtractionService
from arb.widgets.boundary_preview import BoundaryPreview


# ---------------------------------------------------------------------------
# fixture helpers
# ---------------------------------------------------------------------------


def find_radio(widget, text: str) -> QRadioButton:
    for rb in widget.findChildren(QRadioButton):
        if rb.text() == text:
            return rb
    raise AssertionError(f"RadioButton '{text}' not found")


def find_checkbox(widget, text: str) -> QCheckBox:
    for cb in widget.findChildren(QCheckBox):
        if cb.text() == text:
            return cb
    raise AssertionError(f"CheckBox '{text}' not found")


def find_slider(widget) -> QSlider:
    sliders = widget.findChildren(QSlider)
    assert len(sliders) >= 1
    return sliders[0]


def find_spinbox(widget) -> list[QSpinBox]:
    return widget.findChildren(QSpinBox)


def find_button(widget, text: str) -> QPushButton:
    for b in widget.findChildren(QPushButton):
        if b.text() == text:
            return b
    raise AssertionError(f"Button '{text}' not found")


# ---------------------------------------------------------------------------
# widget creation
# ---------------------------------------------------------------------------


def test_widget_creates(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    assert pw.windowTitle() == "" or True  # no crash


# ---------------------------------------------------------------------------
# mode radio buttons
# ---------------------------------------------------------------------------


def test_mode_radio_buttons_exist(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    for label in ("Alpha", "Dark", "Light", "Auto"):
        rb = find_radio(pw, label)
        assert rb is not None
        assert rb.isCheckable()


def test_auto_is_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    auto_rb = find_radio(pw, "Auto")
    assert auto_rb.isChecked()


def test_changing_radio_emits_signal(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    signals = []
    pw.settings_changed.connect(lambda: signals.append(1))
    dark_rb = find_radio(pw, "Dark")
    dark_rb.click()
    assert len(signals) >= 1


# ---------------------------------------------------------------------------
# threshold controls
# ---------------------------------------------------------------------------


def test_threshold_has_slider_and_spin(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    threshold_spins = [s for s in spinboxes if s.minimum() == 0 and s.maximum() == 255]
    assert len(threshold_spins) >= 1


def test_threshold_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    threshold_spins = [s for s in spinboxes if s.minimum() == 0 and s.maximum() == 255]
    assert threshold_spins[0].value() == 128


def test_changing_threshold_emits(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    signals = []
    pw.settings_changed.connect(lambda: signals.append(1))
    spinboxes = find_spinbox(pw)
    threshold_spins = [s for s in spinboxes if s.minimum() == 0 and s.maximum() == 255]
    threshold_spins[0].setValue(200)
    assert len(signals) >= 1


# ---------------------------------------------------------------------------
# line thickness
# ---------------------------------------------------------------------------


def test_line_thickness_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    thick_spins = [s for s in spinboxes if s.minimum() == 1]
    assert any(s.value() == 2 for s in thick_spins)


# ---------------------------------------------------------------------------
# small object removal
# ---------------------------------------------------------------------------


def test_small_object_removal_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    removal_spins = [s for s in spinboxes if s.objectName() == "small_object_removal"]
    assert len(removal_spins) == 1
    assert removal_spins[0].value() == 10


# ---------------------------------------------------------------------------
# gap closing distance
# ---------------------------------------------------------------------------


def test_max_dash_gap_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    gap_spins = [s for s in spinboxes if s.objectName() == "max_dash_gap"]
    assert len(gap_spins) == 1
    assert gap_spins[0].value() == 10


# ---------------------------------------------------------------------------
# invert checkbox
# ---------------------------------------------------------------------------


def test_invert_checkbox_exists(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    cb = find_checkbox(pw, "Invert")
    assert cb is not None
    assert not cb.isChecked()


def test_invert_checkbox_emits(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    signals = []
    pw.settings_changed.connect(lambda: signals.append(1))
    cb = find_checkbox(pw, "Invert")
    cb.click()
    assert len(signals) >= 1


# ---------------------------------------------------------------------------
# display checkboxes
# ---------------------------------------------------------------------------


def test_show_raw_atlas_checkbox(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    cb = find_checkbox(pw, "Show raw atlas")
    assert cb is not None
    assert cb.isChecked()  # default on


def test_show_boundaries_checkbox(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    cb = find_checkbox(pw, "Show extracted boundaries")
    assert cb is not None
    assert cb.isChecked()  # default on


# ---------------------------------------------------------------------------
# boundary opacity
# ---------------------------------------------------------------------------


def test_boundary_opacity_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    opacity_spins = [s for s in spinboxes if s.objectName() == "boundary_opacity"]
    assert len(opacity_spins) == 1
    assert opacity_spins[0].value() >= 80


# ---------------------------------------------------------------------------
# reset button
# ---------------------------------------------------------------------------


def test_reset_button_exists(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Reset")
    assert btn is not None


def test_reset_restores_defaults(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    threshold_spins = [s for s in spinboxes if s.minimum() == 0 and s.maximum() == 255]
    threshold_spins[0].setValue(200)
    btn = find_button(pw, "Reset")
    btn.click()
    assert threshold_spins[0].value() == 128


def test_reset_emits_signal(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    signals = []
    pw.settings_changed.connect(lambda: signals.append(1))
    btn = find_button(pw, "Reset")
    btn.click()
    assert len(signals) >= 1


# ---------------------------------------------------------------------------
# settings output
# ---------------------------------------------------------------------------


def test_get_settings_returns_frozen_dataclass(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    s = pw.get_settings()
    assert isinstance(s, BoundaryExtractionSettings)
    with pytest.raises(AttributeError):
        s.threshold = 999


def test_get_settings_matches_widget_state(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    dark_rb = find_radio(pw, "Dark")
    dark_rb.click()
    spinboxes = find_spinbox(pw)
    threshold_spins = [s for s in spinboxes if s.minimum() == 0 and s.maximum() == 255]
    threshold_spins[0].setValue(200)
    s = pw.get_settings()
    assert s.mode == "dark"
    assert s.threshold == 200


# ---------------------------------------------------------------------------
# display state
# ---------------------------------------------------------------------------


def test_show_raw_atlas(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    assert pw.show_raw_atlas()


def test_show_boundaries(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    assert pw.show_boundaries()


def test_boundary_opacity_value(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    op = pw.boundary_opacity()
    assert 0.0 <= op <= 1.0
    assert op >= 0.8


# ---------------------------------------------------------------------------
# preview mode combo
# ---------------------------------------------------------------------------


def test_preview_mode_combo_exists(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    assert pw.preview_combo is not None
    assert pw.preview_combo.count() >= 5


def test_preview_mode_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    assert pw.get_preview_mode() == "Original atlas"


def test_preview_mode_changed_signal(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    signals = []
    pw.preview_mode_changed.connect(lambda m: signals.append(m))
    pw.preview_combo.setCurrentText("Raw extracted lines")
    assert len(signals) >= 1
    assert signals[-1] == "Raw extracted lines"


# ---------------------------------------------------------------------------
# dash reconstruction controls
# ---------------------------------------------------------------------------


def test_max_angle_diff_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    dspinboxes = pw.findChildren(QDoubleSpinBox)
    angle_spins = [s for s in dspinboxes if s.objectName() == "max_angle_diff"]
    assert len(angle_spins) == 1
    assert abs(angle_spins[0].value() - 15.0) < 0.1


def test_max_lateral_offset_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    lateral_spins = [s for s in spinboxes if s.objectName() == "max_lateral_offset"]
    assert len(lateral_spins) == 1
    assert lateral_spins[0].value() == 5


def test_min_dash_length_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    dash_spins = [s for s in spinboxes if s.objectName() == "min_dash_length"]
    assert len(dash_spins) == 1
    assert dash_spins[0].value() == 3


def test_solid_line_threshold_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    solid_spins = [s for s in spinboxes if s.objectName() == "solid_line_threshold"]
    assert len(solid_spins) == 1
    assert solid_spins[0].value() == 30


def test_show_bridges_checkbox_exists(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    cb = find_checkbox(pw, "Show reconstructed bridges")
    assert cb is not None
    assert cb.isChecked()


def test_final_gap_cleanup_default(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    spinboxes = find_spinbox(pw)
    cleanup_spins = [s for s in spinboxes if s.objectName() == "final_gap_cleanup"]
    assert len(cleanup_spins) == 1
    assert cleanup_spins[0].value() == 0


def test_settings_includes_dash_params(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    s = pw.get_settings()
    assert hasattr(s, "max_dash_gap")
    assert hasattr(s, "max_angle_diff")
    assert hasattr(s, "max_lateral_offset")
    assert hasattr(s, "min_dash_length")
    assert hasattr(s, "solid_line_threshold")
    assert hasattr(s, "final_gap_cleanup")


# ---------------------------------------------------------------------------
# back to alignment button
# ---------------------------------------------------------------------------


def test_back_to_alignment_button_exists(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Back to Alignment")
    assert btn is not None


def test_back_to_alignment_signal(qtbot):
    pw = BoundaryPreview()
    qtbot.addWidget(pw)
    signals = []
    pw.back_to_alignment.connect(lambda: signals.append(1))
    btn = find_button(pw, "Back to Alignment")
    btn.click()
    assert len(signals) >= 1
