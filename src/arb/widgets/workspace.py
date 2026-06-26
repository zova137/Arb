from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from arb.widgets.axon_thresholding_panel import AxonThresholdingPanel
from arb.widgets.background_correction_panel import BackgroundCorrectionPanel
from arb.widgets.intensity_normalization_panel import IntensityNormalizationPanel
from arb.widgets.shared_preview import SharedBeforeAfterPreview


class _MetadataTab(QWidget):
    """Metadata display within the processing tabs."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(4, 4, 4, 4)

        from PySide6.QtWidgets import QGroupBox

        # Save path section on top
        save_group = QGroupBox("Save Path")
        save_layout = QVBoxLayout(save_group)
        self.lbl_save_path = QLabel("Save Path: --")
        self.lbl_save_path.setWordWrap(True)
        save_layout.addWidget(self.lbl_save_path)
        self.btn_set_save_path = QPushButton("Set Save Path...")
        save_layout.addWidget(self.btn_set_save_path)
        cl.addWidget(save_group)

        self.meta_group = QGroupBox("Metadata")
        meta_form = QVBoxLayout(self.meta_group)

        self.lbl_rat = QLabel("Rat ID: --")
        self.lbl_group = QLabel("Group: --")
        self.lbl_sex = QLabel("Sex: --")
        self.lbl_atlas = QLabel("Atlas Coordinate: --")
        self.lbl_slice = QLabel("Slice ID: --")
        self.lbl_hemisphere = QLabel("Hemisphere: --")
        self.lbl_segment = QLabel("Segment Name: --")
        self.lbl_file = QLabel("File: --")
        self.lbl_size = QLabel("Size: --")
        self.lbl_dtype = QLabel("Dtype: --")
        self.lbl_valid = QLabel("Valid: --")
        self.lbl_warnings = QLabel("Warnings: --")
        self.lbl_warnings.setWordWrap(True)

        for lbl in [
            self.lbl_rat, self.lbl_group, self.lbl_sex, self.lbl_atlas,
            self.lbl_slice, self.lbl_hemisphere, self.lbl_segment,
            self.lbl_file, self.lbl_size, self.lbl_dtype, self.lbl_valid,
            self.lbl_warnings,
        ]:
            meta_form.addWidget(lbl)

        cl.addWidget(self.meta_group)

        cl.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll)


class ImageProcessingWorkspace(QWidget):
    """Right-side processing workspace containing preview and processing tabs."""

    tab_changed = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Vertical splitter: preview vs tabs
        vert_splitter = QSplitter(Qt.Vertical)
        vert_splitter.setChildrenCollapsible(False)

        # 1. Shared preview (top)
        self.preview = SharedBeforeAfterPreview()
        vert_splitter.addWidget(self.preview)

        # 2. Processing tabs (middle)
        tabs_container = QWidget()
        tabs_layout = QVBoxLayout(tabs_container)
        tabs_layout.setContentsMargins(0, 0, 0, 0)
        tabs_layout.setSpacing(0)

        self.tab_widget = QTabWidget()

        # Metadata tab
        self.meta_tab = _MetadataTab()
        self.tab_widget.addTab(self.meta_tab, "Metadata")

        # Background Correction tab
        self.bc_panel = BackgroundCorrectionPanel()
        self.tab_widget.addTab(self.bc_panel, "Background Correction")

        # Intensity Normalization tab
        self.norm_panel = IntensityNormalizationPanel()
        self.tab_widget.addTab(self.norm_panel, "Intensity Normalization")

        # Axon Thresholding tab
        self.threshold_panel = AxonThresholdingPanel()
        self.tab_widget.addTab(self.threshold_panel, "Axon Thresholding")

        tabs_layout.addWidget(self.tab_widget)
        vert_splitter.addWidget(tabs_container)

        # Preview gets ~60%, tabs get ~30%
        vert_splitter.setSizes([400, 250])

        layout.addWidget(vert_splitter, 1)

        # Wire tab changes
        self.tab_widget.currentChanged.connect(self.tab_changed.emit)

    def current_tab_index(self) -> int:
        return self.tab_widget.currentIndex()
