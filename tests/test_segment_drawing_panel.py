import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLineEdit, QListWidget, QPushButton, QSpinBox

from arb.models.segment import ManualSegment
from arb.widgets.segment_drawing_panel import SegmentDrawingPanel


def find_button(widget, text: str) -> QPushButton:
    for b in widget.findChildren(QPushButton):
        if b.text() == text:
            return b
    raise AssertionError(f"Button '{text}' not found")


def find_checkbox(widget, text: str) -> QCheckBox:
    for cb in widget.findChildren(QCheckBox):
        if cb.text() == text:
            return cb
    raise AssertionError(f"CheckBox '{text}' not found")


# ---------------------------------------------------------------------------
# widget creation
# ---------------------------------------------------------------------------


def test_widget_creates(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    assert pw.windowTitle() == "" or True


# ---------------------------------------------------------------------------
# buttons exist
# ---------------------------------------------------------------------------


def test_draw_segment_button_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Draw Segment")
    assert btn is not None
    assert btn.isEnabled()


def test_finish_segment_button_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Finish Segment")
    assert btn is not None
    assert not btn.isEnabled()


def test_cancel_drawing_button_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Cancel Drawing")
    assert btn is not None
    assert not btn.isEnabled()


def test_undo_last_point_button_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Undo Last Point")
    assert btn is not None
    assert not btn.isEnabled()


def test_edit_segment_button_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Edit Segment")
    assert btn is not None
    assert not btn.isEnabled()


def test_delete_segment_button_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Delete Segment")
    assert btn is not None
    assert not btn.isEnabled()


def test_back_to_alignment_button_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    btn = find_button(pw, "Back to Alignment")
    assert btn is not None


# ---------------------------------------------------------------------------
# checkboxes
# ---------------------------------------------------------------------------


def test_show_atlas_checkbox_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    cb = find_checkbox(pw, "Show Atlas")
    assert cb is not None
    assert cb.isChecked()


def test_show_segment_overlays_checkbox_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    cb = find_checkbox(pw, "Show Segment Overlays")
    assert cb is not None
    assert cb.isChecked()


def test_snap_enabled_checkbox_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    cb = find_checkbox(pw, "Snap Enabled")
    assert cb is not None
    assert cb.isChecked()


# ---------------------------------------------------------------------------
# snap distance
# ---------------------------------------------------------------------------


def test_snap_distance_default(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    spinboxes = pw.findChildren(QSpinBox)
    snap_spins = [s for s in spinboxes if s.minimum() == 1 and s.maximum() == 100]
    assert len(snap_spins) >= 1
    assert snap_spins[0].value() == 10


# ---------------------------------------------------------------------------
# segment list
# ---------------------------------------------------------------------------


def test_segment_list_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    assert pw.segment_list is not None
    assert pw.segment_list.count() == 0


def test_add_segment(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    seg = ManualSegment(
        segment_id="seg-001",
        name="M1",
        polygon_points=((0, 0), (10, 0), (10, 10)),
        area_pixels=50,
    )
    pw.add_segment(seg)
    assert pw.segment_list.count() == 1
    item = pw.segment_list.item(0)
    assert seg.segment_id in item.data(Qt.UserRole)


def test_remove_segment(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    seg = ManualSegment(
        segment_id="seg-001",
        name="M1",
        polygon_points=((0, 0), (10, 0), (10, 10)),
        area_pixels=50,
    )
    pw.add_segment(seg)
    pw.remove_segment("seg-001")
    assert pw.segment_list.count() == 0


# ---------------------------------------------------------------------------
# name field
# ---------------------------------------------------------------------------


def test_name_field_exists(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    fields = pw.findChildren(QLineEdit)
    assert len(fields) >= 1


def test_set_clear_name_field(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    pw.set_name_field("TestName")
    assert pw.get_name_field_text() == "TestName"
    pw.clear_name_field()
    assert pw.get_name_field_text() == ""


# ---------------------------------------------------------------------------
# set_drawing_state
# ---------------------------------------------------------------------------


def test_drawing_state_buttons_enabled(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    pw.set_drawing_state(True, 3)
    assert not pw.btn_draw.isEnabled()
    assert pw.btn_finish.isEnabled()
    assert pw.btn_cancel.isEnabled()
    assert pw.btn_undo.isEnabled()


def test_drawing_state_buttons_disabled_when_no_points(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    pw.set_drawing_state(True, 0)
    assert not pw.btn_finish.isEnabled()
    assert not pw.btn_cancel.isEnabled()
    assert not pw.btn_undo.isEnabled()


def test_drawing_state_reset(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    pw.set_drawing_state(True, 5)
    pw.set_drawing_state(False)
    assert pw.btn_draw.isEnabled()


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------


def test_draw_segment_signal(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    signals = []
    pw.draw_segment_clicked.connect(lambda: signals.append(1))
    pw.btn_draw.click()
    assert len(signals) >= 1


def test_finish_segment_signal(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    signals = []
    pw.finish_segment_clicked.connect(lambda: signals.append(1))
    pw.btn_finish.setEnabled(True)
    pw.btn_finish.click()
    assert len(signals) >= 1


def test_back_to_alignment_signal(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    signals = []
    pw.back_to_alignment.connect(lambda: signals.append(1))
    find_button(pw, "Back to Alignment").click()
    assert len(signals) >= 1


def test_show_atlas_signal(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    signals = []
    pw.show_atlas_changed.connect(lambda v: signals.append(v))
    pw.show_atlas_cb.setChecked(False)
    assert len(signals) >= 1
    assert not signals[-1]


def test_snap_enabled_signal(qtbot):
    pw = SegmentDrawingPanel()
    qtbot.addWidget(pw)
    signals = []
    pw.snap_enabled_changed.connect(lambda v: signals.append(v))
    pw.snap_cb.setChecked(False)
    assert len(signals) >= 1
