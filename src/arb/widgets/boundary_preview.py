from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from arb.models.boundary import BoundaryExtractionSettings


PREVIEW_MODES = [
    "Original atlas",
    "Raw extracted lines",
    "Detected dashed components",
    "Reconstructed dashed boundaries",
    "Combined boundary network",
    "Segmentation preview",
]


class BoundaryPreview(QWidget):
    settings_changed = Signal()
    back_to_alignment = Signal()
    preview_mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._building = True
        self._build_ui()
        self._building = False

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        gb = QGroupBox("Boundary Extraction")
        layout = QVBoxLayout(gb)

        # --- Preview mode ---
        preview_layout = QHBoxLayout()
        preview_layout.addWidget(QLabel("Preview:"))
        self.preview_combo = QComboBox()
        self.preview_combo.addItems(PREVIEW_MODES)
        preview_layout.addWidget(self.preview_combo)
        preview_layout.addStretch()
        layout.addLayout(preview_layout)

        # --- Mode ---
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self.rb_alpha = QRadioButton("Alpha")
        self.rb_dark = QRadioButton("Dark")
        self.rb_light = QRadioButton("Light")
        self.rb_auto = QRadioButton("Auto")
        self.rb_auto.setChecked(True)
        mode_layout.addWidget(self.rb_alpha)
        mode_layout.addWidget(self.rb_dark)
        mode_layout.addWidget(self.rb_light)
        mode_layout.addWidget(self.rb_auto)
        layout.addLayout(mode_layout)

        self.lbl_auto_mode = QLabel()
        self.lbl_auto_mode.setVisible(False)
        self.lbl_auto_mode.setStyleSheet("color: #888; font-style: italic;")
        layout.addWidget(self.lbl_auto_mode)

        # --- Threshold ---
        thresh_layout = QHBoxLayout()
        thresh_layout.addWidget(QLabel("Threshold"))
        self.thresh_slider = QSlider(Qt.Horizontal)
        self.thresh_slider.setRange(0, 255)
        self.thresh_slider.setValue(128)
        self.thresh_spin = QSpinBox()
        self.thresh_spin.setRange(0, 255)
        self.thresh_spin.setValue(128)
        thresh_layout.addWidget(self.thresh_slider)
        thresh_layout.addWidget(self.thresh_spin)
        layout.addLayout(thresh_layout)

        # --- Line thickness ---
        thick_layout = QHBoxLayout()
        thick_layout.addWidget(QLabel("Thickness"))
        self.thick_spin = QSpinBox()
        self.thick_spin.setRange(1, 20)
        self.thick_spin.setValue(2)
        self.thick_spin.setToolTip("Boundary preview thickness in pixels")
        thick_layout.addWidget(self.thick_spin)
        thick_layout.addStretch()
        layout.addLayout(thick_layout)

        # --- Small object removal ---
        removal_layout = QHBoxLayout()
        removal_layout.addWidget(QLabel("Min object (px)"))
        self.removal_spin = QSpinBox()
        self.removal_spin.setObjectName("small_object_removal")
        self.removal_spin.setRange(0, 10000)
        self.removal_spin.setValue(10)
        self.removal_spin.setToolTip("Remove components smaller than this")
        removal_layout.addWidget(self.removal_spin)
        removal_layout.addStretch()
        layout.addLayout(removal_layout)

        # --- Separator ---
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.HLine)
        sep1.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep1)

        # --- Dash Reconstruction group ---
        dash_label = QLabel("Dashed-line reconstruction")
        dash_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(dash_label)

        # Max dash gap
        gap_layout = QHBoxLayout()
        gap_layout.addWidget(QLabel("Max dash gap (px)"))
        self.gap_spin = QSpinBox()
        self.gap_spin.setObjectName("max_dash_gap")
        self.gap_spin.setRange(1, 100)
        self.gap_spin.setValue(10)
        self.gap_spin.setToolTip("Maximum gap between dashes to connect")
        gap_layout.addWidget(self.gap_spin)
        gap_layout.addStretch()
        layout.addLayout(gap_layout)

        # Max angle difference
        angle_layout = QHBoxLayout()
        angle_layout.addWidget(QLabel("Max angle diff (\u00b0)"))
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setObjectName("max_angle_diff")
        self.angle_spin.setRange(0.0, 90.0)
        self.angle_spin.setDecimals(1)
        self.angle_spin.setSingleStep(1.0)
        self.angle_spin.setValue(15.0)
        self.angle_spin.setToolTip("Maximum orientation difference to connect")
        angle_layout.addWidget(self.angle_spin)
        angle_layout.addStretch()
        layout.addLayout(angle_layout)

        # Max lateral offset
        lateral_layout = QHBoxLayout()
        lateral_layout.addWidget(QLabel("Max lateral offset (px)"))
        self.lateral_spin = QSpinBox()
        self.lateral_spin.setObjectName("max_lateral_offset")
        self.lateral_spin.setRange(0, 50)
        self.lateral_spin.setValue(5)
        self.lateral_spin.setToolTip("Maximum perpendicular offset to connect")
        lateral_layout.addWidget(self.lateral_spin)
        lateral_layout.addStretch()
        layout.addLayout(lateral_layout)

        # Min dash length
        min_dash_layout = QHBoxLayout()
        min_dash_layout.addWidget(QLabel("Min dash length (px)"))
        self.min_dash_spin = QSpinBox()
        self.min_dash_spin.setObjectName("min_dash_length")
        self.min_dash_spin.setRange(1, 100)
        self.min_dash_spin.setValue(3)
        self.min_dash_spin.setToolTip("Minimum length to consider as a dash")
        min_dash_layout.addWidget(self.min_dash_spin)
        min_dash_layout.addStretch()
        layout.addLayout(min_dash_layout)

        # Solid line threshold
        solid_thresh_layout = QHBoxLayout()
        solid_thresh_layout.addWidget(QLabel("Solid line threshold (px)"))
        self.solid_thresh_spin = QSpinBox()
        self.solid_thresh_spin.setObjectName("solid_line_threshold")
        self.solid_thresh_spin.setRange(10, 500)
        self.solid_thresh_spin.setValue(30)
        self.solid_thresh_spin.setToolTip("Minimum length to treat as a solid line")
        solid_thresh_layout.addWidget(self.solid_thresh_spin)
        solid_thresh_layout.addStretch()
        layout.addLayout(solid_thresh_layout)

        # Show reconstructed bridges
        self.show_bridges_cb = QCheckBox("Show reconstructed bridges")
        self.show_bridges_cb.setChecked(True)
        layout.addWidget(self.show_bridges_cb)

        # Final small-gap cleanup
        cleanup_layout = QHBoxLayout()
        cleanup_layout.addWidget(QLabel("Final gap cleanup (px)"))
        self.cleanup_spin = QSpinBox()
        self.cleanup_spin.setObjectName("final_gap_cleanup")
        self.cleanup_spin.setRange(0, 20)
        self.cleanup_spin.setValue(0)
        self.cleanup_spin.setToolTip("Conservative morphological closing after reconstruction")
        cleanup_layout.addWidget(self.cleanup_spin)
        cleanup_layout.addStretch()
        layout.addLayout(cleanup_layout)

        # --- Invert ---
        self.invert_cb = QCheckBox("Invert")
        layout.addWidget(self.invert_cb)

        # --- Separator ---
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep2)

        # --- Display options ---
        self.show_raw_cb = QCheckBox("Show raw atlas")
        self.show_raw_cb.setChecked(True)
        layout.addWidget(self.show_raw_cb)

        self.show_boundary_cb = QCheckBox("Show extracted boundaries")
        self.show_boundary_cb.setChecked(True)
        layout.addWidget(self.show_boundary_cb)

        # --- Boundary opacity ---
        op_layout = QHBoxLayout()
        op_layout.addWidget(QLabel("Boundary opacity"))
        self.op_slider = QSlider(Qt.Horizontal)
        self.op_slider.setRange(0, 100)
        self.op_slider.setValue(90)
        self.op_spin = QSpinBox()
        self.op_spin.setObjectName("boundary_opacity")
        self.op_spin.setRange(0, 100)
        self.op_spin.setValue(90)
        self.op_spin.setSuffix("%")
        op_layout.addWidget(self.op_slider)
        op_layout.addWidget(self.op_spin)
        layout.addLayout(op_layout)

        # --- Gap warning ---
        self.lbl_gap_warning = QLabel()
        self.lbl_gap_warning.setVisible(False)
        self.lbl_gap_warning.setStyleSheet(
            "color: #cc6600; font-weight: bold;"
        )
        layout.addWidget(self.lbl_gap_warning)

        # --- Reset ---
        self.btn_reset = QPushButton("Reset")
        layout.addWidget(self.btn_reset)

        # --- Back to Alignment ---
        self.btn_back = QPushButton("Back to Alignment")
        layout.addWidget(self.btn_back)

        root.addWidget(gb)

        # --- Signals ---
        self.preview_combo.currentTextChanged.connect(self._on_preview_changed)
        for rb in (self.rb_alpha, self.rb_dark, self.rb_light, self.rb_auto):
            rb.toggled.connect(self._on_any_change)
        self.thresh_slider.valueChanged.connect(self._on_any_change)
        self.thresh_spin.valueChanged.connect(self._on_any_change)
        self.thick_spin.valueChanged.connect(self._on_any_change)
        self.removal_spin.valueChanged.connect(self._on_any_change)
        self.gap_spin.valueChanged.connect(self._on_any_change)
        self.angle_spin.valueChanged.connect(self._on_any_change)
        self.lateral_spin.valueChanged.connect(self._on_any_change)
        self.min_dash_spin.valueChanged.connect(self._on_any_change)
        self.solid_thresh_spin.valueChanged.connect(self._on_any_change)
        self.cleanup_spin.valueChanged.connect(self._on_any_change)
        self.show_bridges_cb.toggled.connect(self._on_any_change)
        self.invert_cb.toggled.connect(self._on_any_change)
        self.show_raw_cb.toggled.connect(self._on_any_change)
        self.show_boundary_cb.toggled.connect(self._on_any_change)
        self.op_slider.valueChanged.connect(self._on_any_change)
        self.op_spin.valueChanged.connect(self._on_any_change)
        self.btn_reset.clicked.connect(self._on_reset)
        self.btn_back.clicked.connect(self._on_back)

        self.thresh_slider.valueChanged.connect(self.thresh_spin.setValue)
        self.thresh_spin.valueChanged.connect(self.thresh_slider.setValue)
        self.op_slider.valueChanged.connect(self.op_spin.setValue)
        self.op_spin.valueChanged.connect(self.op_slider.setValue)

    def _on_preview_changed(self, mode: str) -> None:
        self.preview_mode_changed.emit(mode)

    def _on_any_change(self) -> None:
        if self._building:
            return
        self.settings_changed.emit()

    def _on_reset(self) -> None:
        self._building = True
        self.rb_auto.setChecked(True)
        self.thresh_slider.setValue(128)
        self.thick_spin.setValue(2)
        self.removal_spin.setValue(10)
        self.gap_spin.setValue(10)
        self.angle_spin.setValue(15.0)
        self.lateral_spin.setValue(5)
        self.min_dash_spin.setValue(3)
        self.solid_thresh_spin.setValue(30)
        self.cleanup_spin.setValue(0)
        self.show_bridges_cb.setChecked(True)
        self.invert_cb.setChecked(False)
        self.show_raw_cb.setChecked(True)
        self.show_boundary_cb.setChecked(True)
        self.op_slider.setValue(90)
        self.lbl_gap_warning.setVisible(False)
        self._building = False
        self.settings_changed.emit()

    def _on_back(self) -> None:
        self.back_to_alignment.emit()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def get_settings(self) -> BoundaryExtractionSettings:
        if self.rb_alpha.isChecked():
            mode = "alpha"
        elif self.rb_dark.isChecked():
            mode = "dark"
        elif self.rb_light.isChecked():
            mode = "light"
        else:
            mode = "auto"
        return BoundaryExtractionSettings(
            mode=mode,
            threshold=self.thresh_spin.value(),
            line_thickness=self.thick_spin.value(),
            small_object_removal=self.removal_spin.value(),
            gap_closing_distance=self.cleanup_spin.value(),
            invert=self.invert_cb.isChecked(),
            max_dash_gap=self.gap_spin.value(),
            max_angle_diff=self.angle_spin.value(),
            max_lateral_offset=self.lateral_spin.value(),
            min_dash_length=self.min_dash_spin.value(),
            solid_line_threshold=self.solid_thresh_spin.value(),
            final_gap_cleanup=self.cleanup_spin.value(),
        )

    def get_preview_mode(self) -> str:
        return self.preview_combo.currentText()

    def set_auto_mode_label(self, text: str) -> None:
        if text:
            self.lbl_auto_mode.setText(text)
            self.lbl_auto_mode.setVisible(True)
        else:
            self.lbl_auto_mode.setVisible(False)

    def set_gap_warning(self, text: str) -> None:
        if text:
            self.lbl_gap_warning.setText(text)
            self.lbl_gap_warning.setVisible(True)
        else:
            self.lbl_gap_warning.setVisible(False)

    # ------------------------------------------------------------------
    # display state
    # ------------------------------------------------------------------

    def show_raw_atlas(self) -> bool:
        return self.show_raw_cb.isChecked()

    def show_boundaries(self) -> bool:
        return self.show_boundary_cb.isChecked()

    def show_reconstructed_bridges(self) -> bool:
        return self.show_bridges_cb.isChecked()

    def boundary_opacity(self) -> float:
        return self.op_spin.value() / 100.0
