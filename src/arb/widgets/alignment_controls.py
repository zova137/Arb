from __future__ import annotations

import copy
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from dataclasses import replace as dataclass_replace

from arb.models.alignment import AlignmentTransform

_MAX_HISTORY = 50


class AlignmentControls(QWidget):
    transform_changed = Signal(AlignmentTransform)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._transform: AlignmentTransform = AlignmentTransform()
        self._history: list[AlignmentTransform] = [AlignmentTransform()]
        self._history_index: int = 0

        self._building = True
        self._build_ui()
        self._building = False
        self._update_button_states()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        gb = QGroupBox("Overlay Alignment")
        layout = QGridLayout(gb)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Row 0: Show overlay (full width)
        self.show_cb = QCheckBox("Show overlay")
        self.show_cb.setChecked(True)
        layout.addWidget(self.show_cb, 0, 0, 1, 4)

        # Row 1: X | Y side by side
        x_lbl = QLabel("X")
        x_lbl.setFixedWidth(18)
        self.tx_slider = QSlider(Qt.Horizontal)
        self.tx_slider.setRange(-5000, 5000)
        self.tx_slider.setValue(0)
        self.tx_slider.valueChanged.connect(lambda v: self._on_slider("tx", v))
        y_lbl = QLabel("Y")
        y_lbl.setFixedWidth(18)
        self.ty_slider = QSlider(Qt.Horizontal)
        self.ty_slider.setRange(-5000, 5000)
        self.ty_slider.setValue(0)
        self.ty_slider.valueChanged.connect(lambda v: self._on_slider("ty", v))
        layout.addWidget(x_lbl, 1, 0)
        layout.addWidget(self.tx_slider, 1, 1)
        layout.addWidget(y_lbl, 1, 2)
        layout.addWidget(self.ty_slider, 1, 3)

        # Row 2: Rotation (full width)
        rot_lbl = QLabel("Rotation")
        rot_lbl.setFixedWidth(52)
        self.rot_slider = QSlider(Qt.Horizontal)
        self.rot_slider.setRange(-180, 180)
        self.rot_slider.setValue(0)
        self.rot_slider.valueChanged.connect(lambda v: self._on_slider("rot", v))
        layout.addWidget(rot_lbl, 2, 0)
        layout.addWidget(self.rot_slider, 2, 1, 1, 3)

        # Row 3: Scale X | Scale Y side by side
        sx_lbl = QLabel("Scale X")
        sx_lbl.setFixedWidth(50)
        self.sx_slider = QSlider(Qt.Horizontal)
        self.sx_slider.setRange(1, 2000)
        self.sx_slider.setValue(100)
        self.sx_slider.valueChanged.connect(lambda v: self._on_slider("sx", v))
        sy_lbl = QLabel("Scale Y")
        sy_lbl.setFixedWidth(50)
        self.sy_slider = QSlider(Qt.Horizontal)
        self.sy_slider.setRange(1, 2000)
        self.sy_slider.setValue(100)
        self.sy_slider.valueChanged.connect(lambda v: self._on_slider("sy", v))
        layout.addWidget(sx_lbl, 3, 0)
        layout.addWidget(self.sx_slider, 3, 1)
        layout.addWidget(sy_lbl, 3, 2)
        layout.addWidget(self.sy_slider, 3, 3)

        # Row 4: Opacity (full width)
        op_lbl = QLabel("Opacity")
        op_lbl.setFixedWidth(52)
        self.op_slider = QSlider(Qt.Horizontal)
        self.op_slider.setRange(0, 100)
        self.op_slider.setValue(50)
        self.op_slider.valueChanged.connect(lambda v: self._on_slider("op", v))
        layout.addWidget(op_lbl, 4, 0)
        layout.addWidget(self.op_slider, 4, 1, 1, 3)

        # Row 5: Lock aspect + buttons
        self.aspect_lock_cb = QCheckBox("Lock Aspect Ratio")
        self.aspect_lock_cb.setChecked(False)
        layout.addWidget(self.aspect_lock_cb, 5, 0, 1, 2)

        btn_layout = QHBoxLayout()
        self.btn_reset = QPushButton("Reset")
        self.btn_undo = QPushButton("Undo")
        self.btn_redo = QPushButton("Redo")
        self.btn_fit = QPushButton("Fit Atlas")
        self.btn_fit.setStyleSheet("font-weight: bold;")
        btn_layout.addWidget(self.btn_reset)
        btn_layout.addWidget(self.btn_undo)
        btn_layout.addWidget(self.btn_redo)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_fit)
        layout.addLayout(btn_layout, 5, 2, 1, 2)

        root.addWidget(gb)

        # Connections
        self.show_cb.toggled.connect(self._on_toggle_show)
        self.btn_reset.clicked.connect(self._on_reset)
        self.btn_undo.clicked.connect(self._on_undo)
        self.btn_redo.clicked.connect(self._on_redo)
        self.btn_fit.clicked.connect(self._on_fit)

    # ------------------------------------------------------------------
    # parameter updates
    # ------------------------------------------------------------------

    def _on_slider(self, param: str, value: int) -> None:
        if self._building:
            return
        if param == "tx":
            self._set_translate_x(float(value))
        elif param == "ty":
            self._set_translate_y(float(value))
        elif param == "rot":
            self._set_rotate(float(value))
        elif param == "sx":
            self._set_scale_x(value / 100.0)
        elif param == "sy":
            self._set_scale_y(value / 100.0)
        elif param == "op":
            self._set_opacity(value)

    # ------------------------------------------------------------------
    # direct setters (called by tests too)
    # ------------------------------------------------------------------

    def _set_translate_x(self, value: float) -> None:
        t = self._replace(translate_x=value)
        self._push_history(t)
        self._sync_ui()
        self._emit()

    def _set_translate_y(self, value: float) -> None:
        t = self._replace(translate_y=value)
        self._push_history(t)
        self._sync_ui()
        self._emit()

    def _set_rotate(self, value: float) -> None:
        t = self._replace(rotation_deg=value)
        self._push_history(t)
        self._sync_ui()
        self._emit()

    def _set_scale_x(self, value: float) -> None:
        t = self._replace(scale_x=value)
        if self.aspect_lock_cb.isChecked():
            t = dataclass_replace(t, scale_y=value)
            self._building = True
            self.sy_slider.setValue(int(value * 100))
            self._building = False
        self._push_history(t)
        self._sync_ui()
        self._emit()

    def _set_scale_y(self, value: float) -> None:
        t = self._replace(scale_y=value)
        if self.aspect_lock_cb.isChecked():
            t = dataclass_replace(t, scale_x=value)
            self._building = True
            self.sx_slider.setValue(int(value * 100))
            self._building = False
        self._push_history(t)
        self._sync_ui()
        self._emit()

    def _set_opacity(self, value: int) -> None:
        t = self._replace(opacity=value / 100.0)
        self._push_history(t)
        self._sync_ui()
        self._emit()

    def _replace(self, **kwargs):
        return dataclass_replace(self._transform, **kwargs)

    # ------------------------------------------------------------------
    # history
    # ------------------------------------------------------------------

    def _push_history(self, t: AlignmentTransform) -> None:
        self._history = self._history[: self._history_index + 1]
        self._history.append(t)
        if len(self._history) > _MAX_HISTORY:
            self._history.pop(0)
        self._history_index = len(self._history) - 1
        self._transform = t
        self._update_button_states()

    def _on_reset(self) -> None:
        self._push_history(AlignmentTransform())
        self._sync_ui()
        self._emit()

    def _on_undo(self) -> None:
        if self._history_index > 0:
            self._history_index -= 1
            self._transform = self._history[self._history_index]
            self._sync_ui()
            self._update_button_states()
            self._emit()

    def _on_redo(self) -> None:
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            self._transform = self._history[self._history_index]
            self._sync_ui()
            self._update_button_states()
            self._emit()

    # ------------------------------------------------------------------
    # External update without history push
    # ------------------------------------------------------------------

    def set_transform(self, transform: AlignmentTransform) -> None:
        """Update UI from an external transform source without pushing history."""
        self._building = True
        self._transform = transform
        self._sync_ui()
        self._building = False

    # ------------------------------------------------------------------
    # UI sync
    # ------------------------------------------------------------------

    def _sync_ui(self) -> None:
        self._building = True
        t = self._transform
        self.tx_slider.setValue(int(t.translate_x))
        self.ty_slider.setValue(int(t.translate_y))
        self.rot_slider.setValue(int(t.rotation_deg))
        self.sx_slider.setValue(int(t.scale_x * 100))
        self.sy_slider.setValue(int(t.scale_y * 100))
        self.op_slider.setValue(int(t.opacity * 100))
        self._building = False

    def _update_button_states(self) -> None:
        self.btn_undo.setEnabled(self._history_index > 0)
        self.btn_redo.setEnabled(
            self._history_index < len(self._history) - 1
        )

    def _on_toggle_show(self, checked: bool) -> None:
        self.show_overlay_toggled.emit(checked)

    def _emit(self) -> None:
        self.transform_changed.emit(self._transform)

    # ------------------------------------------------------------------
    # signals
    # ------------------------------------------------------------------

    show_overlay_toggled = Signal(bool)
    fit_clicked = Signal()

    def _on_fit(self) -> None:
        self.fit_clicked.emit()

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------

    @property
    def transform(self) -> AlignmentTransform:
        return self._transform
