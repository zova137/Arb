from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from arb.services.preview_service import PreviewService
from arb.widgets.image_viewer import ImageViewer, ImageViewerToolbar


class _PreviewPanel(QWidget):
    """A single viewer panel with title, subtitle, viewer, and toolbar."""

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._title = title
        self._preview_service = PreviewService()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet(
            "font-weight: bold; color: #ddd; font-size: 12px; padding: 1px 0;"
        )
        layout.addWidget(self.lbl_title)

        self.lbl_subtitle = QLabel("")
        self.lbl_subtitle.setStyleSheet(
            "color: #888; font-size: 10px; padding: 0 0 2px 0;"
        )
        self.lbl_subtitle.setVisible(False)
        layout.addWidget(self.lbl_subtitle)

        self.viewer = ImageViewer()
        layout.addWidget(self.viewer, 1)

        self.toolbar = ImageViewerToolbar(self.viewer)
        layout.addWidget(self.toolbar)

        self._empty_text = f"No {title.lower()} preview available."

    def set_image(self, arr: Optional[np.ndarray], subtitle: str = "") -> None:
        if arr is None:
            self.viewer.set_pixmap(QPixmap())
            self.lbl_subtitle.setVisible(False)
            return
        pixmap = self._preview_service.array_to_pixmap(arr)
        self.viewer.set_pixmap(pixmap)
        self.viewer.fit_to_window()
        if subtitle:
            self.lbl_subtitle.setText(subtitle)
            self.lbl_subtitle.setVisible(True)
        else:
            self.lbl_subtitle.setVisible(False)

    def clear(self) -> None:
        self.viewer.set_pixmap(QPixmap())
        self.lbl_subtitle.setVisible(False)


_DIAGNOSTIC_MODES = [
    ("Ridge Response", "ridge"),
    ("Best Scale Map", "best_scale"),
    ("Orientation Map", "orientation"),
    ("Orientation Coherence", "coherence"),
    ("Observed Score", "score"),
    ("Observed Fragments", "fragments"),
    ("Accepted Observed Axons", "accepted_axons"),
    ("Rejected Components", "rejected_components"),
    ("Skeleton and Endpoints", "skeleton"),
    ("Predicted Bridge Candidates", "bridge_candidates"),
    ("Accepted Predicted Bridges", "accepted_bridges"),
    ("Rejected Predicted Bridges", "rejected_bridges"),
    ("Accepted Puncta", "accepted_puncta"),
    ("Rejected Puncta", "rejected_puncta"),
    ("Combined Raw Mask", "combined_raw"),
    ("Cleaned Final Mask", "cleaned"),
    ("Final Overlay", "overlay"),
]


class SharedBeforeAfterPreview(QWidget):
    """Single ImageViewer panel with zoom toolbar and diagnostic mode selector.

    Provides a unified preview where processing results replace the current view.
    Supports switching between diagnostic views via the Show combo box.

    Signals:
        diagnostic_mode_changed(str) — emitted when the diagnostic mode selection changes.
    """

    diagnostic_mode_changed = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._diagnostic_maps: dict[str, Optional[np.ndarray]] = {
            k: None for _, k in _DIAGNOSTIC_MODES
        }
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Toolbar row: diagnostic selector
        toolbar_row = QHBoxLayout()
        toolbar_row.setContentsMargins(4, 2, 4, 2)

        self.cmb_diagnostic = QComboBox()
        for label, key in _DIAGNOSTIC_MODES:
            self.cmb_diagnostic.addItem(label, key)
        # Default to Final Overlay
        idx = self.cmb_diagnostic.findData("overlay")
        if idx >= 0:
            self.cmb_diagnostic.setCurrentIndex(idx)
        self.cmb_diagnostic.setToolTip(
            "Select what to display in the preview"
        )
        self.cmb_diagnostic.setStyleSheet(
            "QComboBox { background: #2a2a3a; color: #ccc; "
            "border: 1px solid #555; border-radius: 3px; padding: 2px 6px; }"
            "QComboBox::drop-down { border: none; }"
        )
        toolbar_row.addWidget(QLabel("Show:"))
        toolbar_row.addWidget(self.cmb_diagnostic)
        toolbar_row.addStretch()

        layout.addLayout(toolbar_row)

        # Single viewer
        self.preview_panel = _PreviewPanel("Preview")
        layout.addWidget(self.preview_panel, 1)

        # Connections
        self.cmb_diagnostic.currentIndexChanged.connect(
            self._on_diagnostic_changed
        )

    def _on_diagnostic_changed(self) -> None:
        mode = self.cmb_diagnostic.currentData()
        self.diagnostic_mode_changed.emit(mode)
        self._update_from_diagnostic()

    def _update_from_diagnostic(self) -> None:
        mode = self.cmb_diagnostic.currentData()
        arr = self._diagnostic_maps.get(mode)
        if arr is not None:
            self.preview_panel.set_image(arr, mode.replace("_", " ").title())

    def set_before(self, arr: Optional[np.ndarray], subtitle: str = "") -> None:
        """Set the preview image (called on initial load / selection)."""
        self.preview_panel.set_image(arr, subtitle)

    def set_after(self, arr: Optional[np.ndarray], subtitle: str = "") -> None:
        """Set the overlay and show it if diagnostic mode is 'overlay'."""
        self._diagnostic_maps["overlay"] = arr
        mode = self.cmb_diagnostic.currentData()
        if mode == "overlay":
            self.preview_panel.set_image(arr, subtitle)

    def set_diagnostic_maps(
        self,
        overlay: Optional[np.ndarray] = None,
        ridge: Optional[np.ndarray] = None,
        best_scale: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
        coherence: Optional[np.ndarray] = None,
        score: Optional[np.ndarray] = None,
        fragments: Optional[np.ndarray] = None,
        accepted_axons: Optional[np.ndarray] = None,
        rejected_components: Optional[np.ndarray] = None,
        skeleton: Optional[np.ndarray] = None,
        bridge_candidates: Optional[np.ndarray] = None,
        accepted_bridges: Optional[np.ndarray] = None,
        rejected_bridges: Optional[np.ndarray] = None,
        accepted_puncta: Optional[np.ndarray] = None,
        rejected_puncta: Optional[np.ndarray] = None,
        combined_raw: Optional[np.ndarray] = None,
        cleaned: Optional[np.ndarray] = None,
    ) -> None:
        """Update all diagnostic maps and refresh the current view."""
        updates = {
            "overlay": overlay,
            "ridge": ridge,
            "best_scale": best_scale,
            "orientation": orientation,
            "coherence": coherence,
            "score": score,
            "fragments": fragments,
            "accepted_axons": accepted_axons,
            "rejected_components": rejected_components,
            "skeleton": skeleton,
            "bridge_candidates": bridge_candidates,
            "accepted_bridges": accepted_bridges,
            "rejected_bridges": rejected_bridges,
            "accepted_puncta": accepted_puncta,
            "rejected_puncta": rejected_puncta,
            "combined_raw": combined_raw,
            "cleaned": cleaned,
        }
        for key, arr in updates.items():
            if arr is not None:
                self._diagnostic_maps[key] = arr
        self._update_from_diagnostic()

    def clear(self) -> None:
        self.preview_panel.clear()
        for k in self._diagnostic_maps:
            self._diagnostic_maps[k] = None
