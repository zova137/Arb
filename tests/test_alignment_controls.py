import os

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QPushButton,
    QSlider,
)

from arb.models.alignment import AlignmentTransform
from arb.widgets.alignment_controls import AlignmentControls


# ---------------------------------------------------------------------------
# widget structure
# ---------------------------------------------------------------------------


def test_controls_have_translate_x(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert hasattr(c, "tx_slider")
    assert isinstance(c.tx_slider, QSlider)


def test_controls_have_translate_y(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert hasattr(c, "ty_slider")
    assert isinstance(c.ty_slider, QSlider)


def test_controls_have_rotation(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert hasattr(c, "rot_slider")
    assert isinstance(c.rot_slider, QSlider)


def test_controls_have_scale_x(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert hasattr(c, "sx_slider")
    assert isinstance(c.sx_slider, QSlider)


def test_controls_have_scale_y(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert hasattr(c, "sy_slider")
    assert isinstance(c.sy_slider, QSlider)


def test_controls_have_opacity(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert hasattr(c, "op_slider")
    assert isinstance(c.op_slider, QSlider)


def test_controls_have_aspect_lock(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    cb = c.findChild(QCheckBox)
    assert cb is not None


def test_controls_have_reset_button(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    btns = {b.text() for b in c.findChildren(QPushButton)}
    assert "Reset" in btns


def test_controls_have_undo_redo(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    btns = {b.text() for b in c.findChildren(QPushButton)}
    assert "Undo" in btns
    assert "Redo" in btns


# ---------------------------------------------------------------------------
# default values
# ---------------------------------------------------------------------------


def test_controls_show_defaults(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert c.transform == AlignmentTransform()


# ---------------------------------------------------------------------------
# slider behaviour
# ---------------------------------------------------------------------------


def test_translate_x_slider_sync(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_translate_x(25.0)
    assert c.transform.translate_x == 25.0


def test_scale_x_via_slider(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_scale_x(2.5)
    assert abs(c.transform.scale_x - 2.5) < 0.01


# ---------------------------------------------------------------------------
# aspect-ratio lock
# ---------------------------------------------------------------------------


def test_aspect_lock_binds_scales(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c.aspect_lock_cb.setChecked(True)
    c._set_scale_x(2.0)
    assert abs(c.transform.scale_y - 2.0) < 0.01
    c._set_scale_y(0.5)
    assert abs(c.transform.scale_x - 0.5) < 0.01


def test_aspect_lock_does_not_affect_unlocked(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c.aspect_lock_cb.setChecked(False)
    c._set_scale_x(2.0)
    assert abs(c.transform.scale_y - 1.0) < 0.01  # stays default


# ---------------------------------------------------------------------------
# opacity
# ---------------------------------------------------------------------------


def test_opacity_sets_transform(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_opacity(75)
    assert c.transform.opacity == 0.75


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------


def test_reset_restores_defaults(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_translate_x(50)
    c._set_rotate(45)
    c._set_scale_x(2.0)
    c._on_reset()
    assert c.transform == AlignmentTransform()


# ---------------------------------------------------------------------------
# undo / redo
# ---------------------------------------------------------------------------


def test_undo_restores_previous(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_translate_x(50)
    assert c.transform.translate_x == 50
    c._on_undo()
    assert c.transform.translate_x == 0


def test_redo_works_after_undo(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_translate_x(50)
    c._on_undo()
    assert c.transform.translate_x == 0
    c._on_redo()
    assert c.transform.translate_x == 50


def test_undo_disabled_at_initial(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    assert not c.btn_undo.isEnabled()


def test_undo_enabled_after_change(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_translate_x(10)
    assert c.btn_undo.isEnabled()


def test_redo_disabled_after_new_change(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_translate_x(10)
    c._on_undo()
    assert c.btn_redo.isEnabled()
    c._set_translate_x(20)
    assert not c.btn_redo.isEnabled()


# ---------------------------------------------------------------------------
# transform_changed signal
# ---------------------------------------------------------------------------


def test_signal_emitted_on_change(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    received = []
    c.transform_changed.connect(lambda t: received.append(t))
    c._set_translate_x(15)
    assert len(received) == 1
    assert received[0].translate_x == 15.0


def test_signal_emitted_on_reset(qtbot):
    c = AlignmentControls()
    qtbot.addWidget(c)
    c._set_translate_x(15)
    received = []
    c.transform_changed.connect(lambda t: received.append(t))
    c._on_reset()
    assert len(received) == 1
    assert received[0] == AlignmentTransform()
