from __future__ import annotations

import json
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from arb.models.processing import (
    BackgroundMethod,
    ChannelSelection,
    ProcessingConfig,
)
from arb.services.background_correction_service import (
    BackgroundCorrectionService,
)
from arb.widgets.bc_help_dialog import show_bc_help

_METHOD_LABELS: dict[BackgroundMethod, str] = {
    BackgroundMethod.NONE: "None",
    BackgroundMethod.MORPHOLOGICAL_OPENING: "Morphological Opening",
    BackgroundMethod.GAUSSIAN: "Gaussian Background",
}

_CHANNEL_LABELS: dict[ChannelSelection, str] = {
    ChannelSelection.GRAYSCALE: "Grayscale",
    ChannelSelection.RED: "Red",
    ChannelSelection.GREEN: "Green",
    ChannelSelection.BLUE: "Blue",
    ChannelSelection.MAX_PROJECTION: "Max Projection",
    ChannelSelection.MEAN: "Mean",
}


class BackgroundCorrectionPanel(QWidget):
    preview_requested = Signal()
    apply_all_requested = Signal()
    reset_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._correction_service = BackgroundCorrectionService()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # -- scrollable control area --
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        scroll_content = QWidget()
        scroll_content.setStyleSheet(
            "QDoubleSpinBox, QSpinBox { background: #fff; color: #333;"
            "  border: 1px solid #bbb; border-radius: 3px; padding: 2px 4px; }"
            "QComboBox { background: #fff; color: #333;"
            "  border: 1px solid #bbb; border-radius: 3px; padding: 2px 4px; }"
            "QComboBox QAbstractItemView { background: #fff; color: #333;"
            "  selection-background-color: #3d6da8; }"
            "QCheckBox { color: #333; }"
        )
        self._scroll_layout = QVBoxLayout(scroll_content)
        self._scroll_layout.setContentsMargins(4, 4, 4, 4)
        scroll.setWidget(scroll_content)
        root.addWidget(scroll, 1)

        # -- help button --
        header = QHBoxLayout()
        header.addStretch()
        self.btn_help = QPushButton("?")
        self.btn_help.setFixedSize(28, 28)
        self.btn_help.setToolTip("Background Correction Help")
        self.btn_help.setStyleSheet(
            "QPushButton { background: #e0e0f0; color: #5555aa; "
            "border: 1px solid #ccccee; border-radius: 14px; "
            "font-weight: bold; font-size: 14px; }"
            "QPushButton:hover { background: #d0d0e8; color: #444499; }"
        )
        self.btn_help.clicked.connect(lambda: show_bc_help(self))
        header.addWidget(self.btn_help)
        self._scroll_layout.addLayout(header)

        # Section heading
        heading = QLabel("Background Correction")
        heading.setStyleSheet(
            "font-size: 14px; font-weight: bold; color: #222; padding: 0 0 4px 0;"
        )
        self._scroll_layout.addWidget(heading)

        # -- compact parameters --
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(2)

        m_row = QHBoxLayout()
        self.cmb_method = QComboBox()
        for method in (BackgroundMethod.NONE, BackgroundMethod.MORPHOLOGICAL_OPENING, BackgroundMethod.GAUSSIAN):
            self.cmb_method.addItem(_METHOD_LABELS[method], method.value)
        m_row.addWidget(self.cmb_method, 1)
        form.addRow("Method:", m_row)

        c_row = QHBoxLayout()
        self.cmb_channel = QComboBox()
        for ch in ChannelSelection:
            self.cmb_channel.addItem(_CHANNEL_LABELS[ch], ch.value)
        c_row.addWidget(self.cmb_channel, 1)
        form.addRow("Channel:", c_row)

        self.sld_morph_radius = QSlider(Qt.Horizontal)
        self.sld_morph_radius.setRange(1, 500)
        self.sld_morph_radius.setValue(30)
        self.lbl_morph_value = QLabel("30")
        self.lbl_morph_value.setFixedWidth(36)
        self.lbl_morph_value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        mr_row = QHBoxLayout()
        mr_row.addWidget(self.sld_morph_radius, 1)
        mr_row.addWidget(self.lbl_morph_value)
        mr_w = QWidget()
        mr_w.setLayout(mr_row)
        form.addRow("Morph Radius:", mr_w)

        self.sld_gaussian_sigma = QSlider(Qt.Horizontal)
        self.sld_gaussian_sigma.setRange(1, 500)
        self.sld_gaussian_sigma.setValue(30)
        self.lbl_gauss_value = QLabel("30")
        self.lbl_gauss_value.setFixedWidth(36)
        self.lbl_gauss_value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        gs_row = QHBoxLayout()
        gs_row.addWidget(self.sld_gaussian_sigma, 1)
        gs_row.addWidget(self.lbl_gauss_value)
        gs_w = QWidget()
        gs_w.setLayout(gs_row)
        form.addRow("Gaussian Sigma:", gs_w)

        self._scroll_layout.addLayout(form)

        self.chk_clip = QCheckBox("Clip negative values to zero")
        self.chk_clip.setChecked(True)
        self._scroll_layout.addWidget(self.chk_clip)

        # -- action row inside scroll area --
        action_label = QLabel("Actions")
        action_label.setStyleSheet(
            "font-size: 11px; font-weight: bold; color: #555; padding: 4px 0 2px 0;"
        )
        self._scroll_layout.addWidget(action_label)

        btn_row = QHBoxLayout()
        self.btn_preview = QPushButton("Preview")
        self.btn_preview.setToolTip("Preview background correction on selected segment")
        self.btn_apply_all = QPushButton("Apply to All Segments")
        self.btn_apply_all.setToolTip("Apply correction to all included segments")
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setToolTip("Reset background correction parameters to defaults")
        for b in (self.btn_preview, self.btn_apply_all, self.btn_reset):
            b.setStyleSheet(
                "QPushButton { background: #3d6da8; color: white; border: 1px solid #2a5599; "
                "border-radius: 3px; padding: 5px 12px; font-weight: bold; min-height: 22px; }"
                "QPushButton:hover { background: #4d7db8; color: #fff; }"
                "QPushButton:pressed { background: #2d5090; }"
                "QPushButton:disabled { color: #999; background: #ddd; border-color: #ccc; }"
            )
        btn_row.addWidget(self.btn_preview)
        btn_row.addWidget(self.btn_apply_all)
        btn_row.addWidget(self.btn_reset)
        self._scroll_layout.addLayout(btn_row)

        save_btn_row = QHBoxLayout()
        self.btn_save = QPushButton("Save Setting")
        self.btn_save.setToolTip("Save current background correction settings")
        self.btn_load = QPushButton("Load Setting")
        self.btn_load.setToolTip("Restore previously saved background correction settings")
        for b in (self.btn_save, self.btn_load):
            b.setStyleSheet(
                "QPushButton { background: #3d6da8; color: white; border: 1px solid #2a5599; "
                "border-radius: 3px; padding: 5px 12px; font-weight: bold; min-height: 22px; }"
                "QPushButton:hover { background: #4d7db8; color: #fff; }"
                "QPushButton:pressed { background: #2d5090; }"
            )
        save_btn_row.addWidget(self.btn_save)
        save_btn_row.addWidget(self.btn_load)
        save_btn_row.addStretch()
        self._scroll_layout.addLayout(save_btn_row)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setMaximumHeight(16)
        self._scroll_layout.addWidget(self.progress)

        self._scroll_layout.addStretch()

        # -- connections --
        self.cmb_method.currentIndexChanged.connect(
            self._on_method_changed
        )
        self.btn_preview.clicked.connect(
            self.preview_requested.emit
        )
        self.btn_apply_all.clicked.connect(
            self.apply_all_requested.emit
        )
        self.btn_reset.clicked.connect(self.reset_requested.emit)
        self.btn_save.clicked.connect(self._save_setting)
        self.btn_load.clicked.connect(self._load_setting)

        self.sld_morph_radius.valueChanged.connect(
            lambda v: self.lbl_morph_value.setText(str(v))
        )
        self.sld_gaussian_sigma.valueChanged.connect(
            lambda v: self.lbl_gauss_value.setText(str(v))
        )

        self._update_controls()

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    @property
    def config(self) -> ProcessingConfig:
        return ProcessingConfig(
            method=self._method_from_combo(),
            channel=self._channel_from_combo(),
            morph_radius=self.sld_morph_radius.value(),
            gaussian_sigma=float(self.sld_gaussian_sigma.value()),
            percentile=10.0,
            clip_negative=self.chk_clip.isChecked(),
        )

    def _method_from_combo(self) -> BackgroundMethod:
        return BackgroundMethod(self.cmb_method.currentData())

    def _channel_from_combo(self) -> ChannelSelection:
        return ChannelSelection(self.cmb_channel.currentData())

    def _on_method_changed(self) -> None:
        self._update_controls()

    def _update_controls(self) -> None:
        method = self._method_from_combo()
        is_none = method == BackgroundMethod.NONE
        is_morph = method == BackgroundMethod.MORPHOLOGICAL_OPENING
        is_gauss = method == BackgroundMethod.GAUSSIAN

        self.sld_morph_radius.setVisible(is_morph)
        self.lbl_morph_value.setVisible(is_morph)
        self.sld_gaussian_sigma.setVisible(is_gauss)
        self.lbl_gauss_value.setVisible(is_gauss)
        self.chk_clip.setVisible(not is_none)

        self.btn_preview.setEnabled(not is_none)
        self.btn_apply_all.setEnabled(not is_none)

    # ------------------------------------------------------------------
    # Save/Load settings
    # ------------------------------------------------------------------

    def _save_setting(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Background Correction Setting", "",
            "JSON Files (*.json)"
        )
        if not path:
            return
        data = {
            "method": self.cmb_method.currentData(),
            "channel": self.cmb_channel.currentData(),
            "morph_radius": self.sld_morph_radius.value(),
            "gaussian_sigma": self.sld_gaussian_sigma.value(),
            "clip_negative": self.chk_clip.isChecked(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def _load_setting(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Background Correction Setting", "",
            "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            with open(path) as f:
                data = json.load(f)
            idx = self.cmb_method.findData(data.get("method", ""))
            if idx >= 0:
                self.cmb_method.setCurrentIndex(idx)
            idx = self.cmb_channel.findData(data.get("channel", ""))
            if idx >= 0:
                self.cmb_channel.setCurrentIndex(idx)
            self.sld_morph_radius.setValue(int(data.get("morph_radius", 30)))
            self.sld_gaussian_sigma.setValue(int(data.get("gaussian_sigma", 30)))
            self.chk_clip.setChecked(data.get("clip_negative", True))
        except Exception:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Error", "Failed to load setting file.")

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------

    def show_progress(self, visible: bool = True) -> None:
        self.progress.setVisible(visible)
        self.progress.setValue(0)

    def set_progress(
        self, current: int, total: int, label: str = ""
    ) -> None:
        self.progress.setVisible(True)
        self.progress.setMaximum(total)
        self.progress.setValue(current)

    def hide_progress(self) -> None:
        self.progress.setVisible(False)

    # ------------------------------------------------------------------
    # Service access
    # ------------------------------------------------------------------

    @property
    def correction_service(self) -> BackgroundCorrectionService:
        return self._correction_service
