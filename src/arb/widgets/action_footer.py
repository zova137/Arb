from __future__ import annotations

from enum import Enum, auto
from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class FooterMode(Enum):
    METADATA = auto()
    BC = auto()
    NORM = auto()
    THRESHOLD = auto()


_MODE_LABELS = {
    FooterMode.METADATA: {
        "reset": "Validate Dataset",
        "preview": "Save Metadata Changes",
        "apply": None,
    },
    FooterMode.BC: {
        "reset": "Reset Background Settings",
        "preview": "Preview Background Correction",
        "apply": "Apply Background Correction to All Segments",
    },
    FooterMode.NORM: {
        "reset": "Reset Normalization",
        "preview": "Preview Normalization",
        "apply": "Apply Normalization to All Segments",
    },
    FooterMode.THRESHOLD: {
        "reset": "Reset Thresholding",
        "preview": "Preview Thresholding",
        "apply": "Apply Thresholding to All Segments",
    },
}


class ImageProcessingActionFooter(QWidget):
    """Fixed action footer with context-aware buttons.

    Signals:
        reset_requested()
        preview_requested()
        apply_requested()
    """

    reset_requested = Signal()
    preview_requested = Signal()
    apply_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._mode = FooterMode.METADATA

        self.setStyleSheet(
            "background: #252526; border-top: 1px solid #3c3c3c;"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        btn_row = QHBoxLayout()

        self.btn_reset = QPushButton("Validate Dataset")
        self.btn_preview = QPushButton("Save Metadata Changes")
        self.btn_apply = QPushButton("Apply Background Correction to All Segments")

        for b in (self.btn_reset, self.btn_preview, self.btn_apply):
            b.setStyleSheet(
                "QPushButton { background: #3d6da8; color: white; border: 1px solid #2a5599; "
                "border-radius: 3px; padding: 5px 12px; font-weight: bold; min-height: 22px; }"
                "QPushButton:hover { background: #4d7db8; color: #fff; }"
                "QPushButton:pressed { background: #2d5090; }"
                "QPushButton:disabled { color: #999; background: #3a3a3a; border-color: #555; }"
            )

        btn_row.addWidget(self.btn_reset)
        btn_row.addWidget(self.btn_preview)
        btn_row.addWidget(self.btn_apply)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setMaximumHeight(16)
        layout.addWidget(self.progress)

        self.btn_reset.clicked.connect(self.reset_requested.emit)
        self.btn_preview.clicked.connect(self.preview_requested.emit)
        self.btn_apply.clicked.connect(self.apply_requested.emit)

    def set_mode(self, mode: FooterMode) -> None:
        self._mode = mode
        labels = _MODE_LABELS[mode]
        self.btn_reset.setText(labels["reset"])
        self.btn_preview.setText(labels["preview"])
        if labels["apply"] is not None:
            self.btn_apply.setText(labels["apply"])
            self.btn_apply.setVisible(True)
        else:
            self.btn_apply.setVisible(False)

    def mode(self) -> FooterMode:
        return self._mode

    def show_progress(self, visible: bool = True) -> None:
        self.progress.setVisible(visible)
        self.progress.setValue(0)

    def set_progress(self, value: int, maximum: int = 100) -> None:
        self.progress.setMaximum(maximum)
        self.progress.setValue(value)

    def hide_progress(self) -> None:
        self.progress.setVisible(False)
