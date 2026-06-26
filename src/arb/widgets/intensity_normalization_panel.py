from __future__ import annotations

import json
import logging
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from arb.models.processing import (
    ChannelSelection,
    NormalizationConfig,
    NormalizationMethod,
    NormalizationScope,
)
from arb.services.intensity_normalization_service import (
    IntensityNormalizationService,
)
from arb.widgets.norm_help_dialog import show_norm_help

logger = logging.getLogger(__name__)

PREVIEW_MAX_SIZE = 250

_METHOD_LABELS: dict[NormalizationMethod, str] = {
    NormalizationMethod.ROBUST_PERCENTILE: "Robust Percentile",
    NormalizationMethod.Z_SCORE: "Z-Score",
}

_CHANNEL_LABELS: dict[ChannelSelection, str] = {
    ChannelSelection.GRAYSCALE: "Grayscale",
    ChannelSelection.RED: "Red",
    ChannelSelection.GREEN: "Green",
    ChannelSelection.BLUE: "Blue",
    ChannelSelection.MEAN: "Mean RGB",
    ChannelSelection.MAX_PROJECTION: "Max RGB",
}

_Z_CENTER_OPTIONS: dict[str, str] = {
    "median": "Median",
    "mean": "Mean",
}

_Z_SCALE_OPTIONS: dict[str, str] = {
    "mad": "MAD (robust)",
    "std": "Std Dev",
}


class IntensityNormalizationPanel(QWidget):
    preview_requested = Signal()
    apply_all_requested = Signal()
    reset_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._normalization_service = IntensityNormalizationService()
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
        self.btn_help.setToolTip("Intensity Normalization Help")
        self.btn_help.setStyleSheet(
            "QPushButton { background: #e0e0f0; color: #5555aa; "
            "border: 1px solid #ccccee; border-radius: 14px; "
            "font-weight: bold; font-size: 14px; }"
            "QPushButton:hover { background: #d0d0e8; color: #444499; }"
        )
        self.btn_help.clicked.connect(lambda: show_norm_help(self))
        header.addWidget(self.btn_help)
        self._scroll_layout.addLayout(header)

        # Section heading
        heading = QLabel("Intensity Normalization")
        heading.setStyleSheet(
            "font-size: 14px; font-weight: bold; color: #222; padding: 0 0 4px 0;"
        )
        self._scroll_layout.addWidget(heading)

        # -- compact method/params --
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(2)

        rm = QHBoxLayout()
        self.cmb_method = QComboBox()
        for method in (NormalizationMethod.Z_SCORE, NormalizationMethod.ROBUST_PERCENTILE):
            self.cmb_method.addItem(_METHOD_LABELS[method], method.value)
        rm.addWidget(self.cmb_method, 1)
        form.addRow("Method:", rm)

        rc = QHBoxLayout()
        self.cmb_channel = QComboBox()
        for ch in ChannelSelection:
            self.cmb_channel.addItem(_CHANNEL_LABELS[ch], ch.value)
        rc.addWidget(self.cmb_channel, 1)
        form.addRow("Channel:", rc)

        self._scroll_layout.addLayout(form)

        # Percentiles
        pct_row = QHBoxLayout()
        pct_row.addWidget(QLabel("Lower:"))
        self.spin_lower_pct = QDoubleSpinBox()
        self.spin_lower_pct.setRange(0.0, 100.0)
        self.spin_lower_pct.setValue(1.0)
        self.spin_lower_pct.setSuffix(" %")
        pct_row.addWidget(self.spin_lower_pct)
        pct_row.addWidget(QLabel("Upper:"))
        self.spin_upper_pct = QDoubleSpinBox()
        self.spin_upper_pct.setRange(0.0, 100.0)
        self.spin_upper_pct.setValue(99.5)
        self.spin_upper_pct.setSuffix(" %")
        pct_row.addWidget(self.spin_upper_pct)
        pct_w = QWidget()
        pct_w.setLayout(pct_row)
        form.addRow("Percentiles:", pct_w)

        # Output range
        out_row = QHBoxLayout()
        self.spin_out_min = QDoubleSpinBox()
        self.spin_out_min.setRange(-1e6, 1e6)
        self.spin_out_min.setValue(0.0)
        out_row.addWidget(self.spin_out_min)
        out_row.addWidget(QLabel("Max:"))
        self.spin_out_max = QDoubleSpinBox()
        self.spin_out_max.setRange(-1e6, 1e6)
        self.spin_out_max.setValue(1.0)
        out_row.addWidget(self.spin_out_max)
        out_w = QWidget()
        out_w.setLayout(out_row)
        form.addRow("Output Range:", out_w)

        # Reference image
        ref_row = QHBoxLayout()
        self.cmb_reference = QComboBox()
        self.cmb_reference.addItem("-- None --", "__none__")
        ref_row.addWidget(self.cmb_reference, 1)
        ref_w = QWidget()
        ref_w.setLayout(ref_row)
        form.addRow("Reference:", ref_w)

        # Z-score
        zc_row = QHBoxLayout()
        self.cmb_z_center = QComboBox()
        for val, label in _Z_CENTER_OPTIONS.items():
            self.cmb_z_center.addItem(label, val)
        zc_row.addWidget(QLabel("Center:"))
        zc_row.addWidget(self.cmb_z_center)
        zc_row.addWidget(QLabel("Scale:"))
        self.cmb_z_scale = QComboBox()
        for val, label in _Z_SCALE_OPTIONS.items():
            self.cmb_z_scale.addItem(label, val)
        zc_row.addWidget(self.cmb_z_scale)
        zc_w = QWidget()
        zc_w.setLayout(zc_row)
        form.addRow("Z-Score:", zc_w)

        # -- action row inside scroll area --
        action_label = QLabel("Actions")
        action_label.setStyleSheet(
            "font-size: 11px; font-weight: bold; color: #555; padding: 4px 0 2px 0;"
        )
        self._scroll_layout.addWidget(action_label)

        btn_row = QHBoxLayout()
        self.btn_preview = QPushButton("Preview")
        self.btn_preview.setToolTip("Preview intensity normalization on selected segment")
        self.btn_apply_all = QPushButton("Apply to All Segments")
        self.btn_apply_all.setToolTip("Apply normalization to all included segments")
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setToolTip("Reset normalization parameters to defaults")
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
        self.btn_save.setToolTip("Save current normalization settings")
        self.btn_load = QPushButton("Load Setting")
        self.btn_load.setToolTip("Restore previously saved normalization settings")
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

        # -- stats label (preview is shared at workspace level) --
        self.lbl_stats = QLabel("")
        self.lbl_stats.setAlignment(Qt.AlignLeft)
        self.lbl_stats.setWordWrap(True)
        self.lbl_stats.setStyleSheet("color: #555; font-size: 11px; padding: 4px;")
        self._scroll_layout.addWidget(self.lbl_stats)

        # -- connections --
        self.btn_preview.clicked.connect(self.preview_requested.emit)
        self.btn_apply_all.clicked.connect(self.apply_all_requested.emit)
        self.btn_reset.clicked.connect(self.reset_requested.emit)
        self.btn_save.clicked.connect(self._save_setting)
        self.btn_load.clicked.connect(self._load_setting)

        # Visibility toggles
        self.cmb_method.currentIndexChanged.connect(self._on_method_changed)
        self._on_method_changed()

        # Set defaults
        default_method = self.cmb_method.findData(NormalizationMethod.ROBUST_PERCENTILE.value)
        if default_method >= 0:
            self.cmb_method.setCurrentIndex(default_method)
        deff_ch = self.cmb_channel.findData(ChannelSelection.GRAYSCALE.value)
        if deff_ch >= 0:
            self.cmb_channel.setCurrentIndex(deff_ch)

    # ------------------------------------------------------------------
    # Method-dependent visibility
    # ------------------------------------------------------------------

    def _on_method_changed(self) -> None:
        method = self._method_from_combo()
        is_robust = method == NormalizationMethod.ROBUST_PERCENTILE

        self.btn_preview.setEnabled(True)
        self.btn_apply_all.setEnabled(True)

        self.spin_lower_pct.setVisible(is_robust)
        self.spin_upper_pct.setVisible(is_robust)
        self.spin_out_min.setVisible(is_robust)
        self.spin_out_max.setVisible(is_robust)
        self.cmb_reference.setVisible(False)
        self.cmb_z_center.setVisible(not is_robust)
        self.cmb_z_scale.setVisible(not is_robust)

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    @property
    def config(self) -> NormalizationConfig:
        return NormalizationConfig(
            method=self._method_from_combo(),
            channel=self._channel_from_combo(),
            scope=NormalizationScope.ALL_INCLUDED,
            lower_percentile=self.spin_lower_pct.value(),
            upper_percentile=self.spin_upper_pct.value(),
            output_min=self.spin_out_min.value(),
            output_max=self.spin_out_max.value(),
            reference_record_id=self._reference_from_combo(),
            z_score_center=self.cmb_z_center.currentData(),
            z_score_scale=self.cmb_z_scale.currentData(),
        )

    @config.setter
    def config(self, cfg: NormalizationConfig) -> None:
        idx = self.cmb_method.findData(cfg.method.value)
        if idx >= 0:
            self.cmb_method.setCurrentIndex(idx)
        idx = self.cmb_channel.findData(cfg.channel.value)
        if idx >= 0:
            self.cmb_channel.setCurrentIndex(idx)
        self.spin_lower_pct.setValue(cfg.lower_percentile)
        self.spin_upper_pct.setValue(cfg.upper_percentile)
        self.spin_out_min.setValue(cfg.output_min)
        self.spin_out_max.setValue(cfg.output_max)
        if cfg.reference_record_id:
            idx = self.cmb_reference.findData(cfg.reference_record_id)
            if idx >= 0:
                self.cmb_reference.setCurrentIndex(idx)
        idx = self.cmb_z_center.findData(cfg.z_score_center)
        if idx >= 0:
            self.cmb_z_center.setCurrentIndex(idx)
        idx = self.cmb_z_scale.findData(cfg.z_score_scale)
        if idx >= 0:
            self.cmb_z_scale.setCurrentIndex(idx)

    def _method_from_combo(self) -> NormalizationMethod:
        return NormalizationMethod(self.cmb_method.currentData())

    def _channel_from_combo(self) -> ChannelSelection:
        return ChannelSelection(self.cmb_channel.currentData())

    def _reference_from_combo(self) -> Optional[str]:
        data = self.cmb_reference.currentData()
        return None if data == "__none__" else data

    # ------------------------------------------------------------------
    # Save/Load settings
    # ------------------------------------------------------------------

    def _save_setting(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Normalization Setting", "",
            "JSON Files (*.json)"
        )
        if not path:
            return
        data = {
            "method": self.cmb_method.currentData(),
            "channel": self.cmb_channel.currentData(),
            "lower_percentile": self.spin_lower_pct.value(),
            "upper_percentile": self.spin_upper_pct.value(),
            "output_min": self.spin_out_min.value(),
            "output_max": self.spin_out_max.value(),
            "z_center": self.cmb_z_center.currentData(),
            "z_scale": self.cmb_z_scale.currentData(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def _load_setting(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Normalization Setting", "",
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
            self.spin_lower_pct.setValue(float(data.get("lower_percentile", 1.0)))
            self.spin_upper_pct.setValue(float(data.get("upper_percentile", 99.5)))
            self.spin_out_min.setValue(float(data.get("output_min", 0.0)))
            self.spin_out_max.setValue(float(data.get("output_max", 1.0)))
            idx = self.cmb_z_center.findData(data.get("z_center", "median"))
            if idx >= 0:
                self.cmb_z_center.setCurrentIndex(idx)
            idx = self.cmb_z_scale.findData(data.get("z_scale", "mad"))
            if idx >= 0:
                self.cmb_z_scale.setCurrentIndex(idx)
        except Exception:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Error", "Failed to load setting file.")

    # ------------------------------------------------------------------
    # Reference list
    # ------------------------------------------------------------------

    def populate_reference_list(self, items: list[tuple[str, str]]) -> None:
        self.cmb_reference.clear()
        self.cmb_reference.addItem("-- None --", "__none__")
        for record_id, label in items:
            self.cmb_reference.addItem(label, record_id)

    # ------------------------------------------------------------------
    # Previews (stats only — shared preview is at workspace level)
    # ------------------------------------------------------------------

    def show_preview(
        self,
        before: Optional[np.ndarray] = None,
        after: Optional[np.ndarray] = None,
        stats_text: str = "",
        mask: Optional[np.ndarray] = None,
        show_boundary: bool = False,
    ) -> None:
        self.lbl_stats.setText(stats_text)

    def clear_previews(self) -> None:
        self.lbl_stats.setText("")

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------

    def show_progress(self, visible: bool = True) -> None:
        self.progress.setVisible(visible)
        self.progress.setValue(0)

    def set_progress(self, current: int, total: int, label: str = "") -> None:
        self.progress.setVisible(True)
        self.progress.setMaximum(total)
        self.progress.setValue(current)

    def hide_progress(self) -> None:
        self.progress.setVisible(False)

    # ------------------------------------------------------------------
    # Service access
    # ------------------------------------------------------------------

    @property
    def normalization_service(self) -> IntensityNormalizationService:
        return self._normalization_service


def _detect_boundary(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    result = np.zeros_like(mask, dtype=bool)
    result[1:, :] |= (mask[1:, :] & ~mask[:-1, :]).astype(bool)
    result[:-1, :] |= (mask[:-1, :] & ~mask[1:, :]).astype(bool)
    result[:, 1:] |= (mask[:, 1:] & ~mask[:, :-1]).astype(bool)
    result[:, :-1] |= (mask[:, :-1] & ~mask[:, 1:]).astype(bool)
    return result
