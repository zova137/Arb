from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QWidget


class SegmentListItemWidget(QWidget):
    visibility_changed = Signal(str, bool)
    export_changed = Signal(str, bool)

    def __init__(
        self,
        segment_id: str,
        text: str,
        visible: bool = True,
        export_enabled: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self._segment_id = segment_id
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 1, 2, 1)
        layout.setSpacing(4)

        self.export_cb = QCheckBox()
        self.export_cb.setChecked(export_enabled)
        self.export_cb.setToolTip("Include in export")
        self.export_cb.stateChanged.connect(self._on_export_changed)
        layout.addWidget(self.export_cb)

        self.vis_cb = QCheckBox()
        self.vis_cb.setChecked(visible)
        self.vis_cb.setToolTip("Show/hide segment")
        self.vis_cb.stateChanged.connect(self._on_visibility_changed)
        layout.addWidget(self.vis_cb)

        self.label = QLabel(text)
        layout.addWidget(self.label, 1)

    def _on_visibility_changed(self, state: int) -> None:
        self.visibility_changed.emit(
            self._segment_id, state == Qt.Checked
        )

    def _on_export_changed(self, state: int) -> None:
        self.export_changed.emit(self._segment_id, state == Qt.Checked)

    @property
    def segment_id(self) -> str:
        return self._segment_id

    @property
    def is_export_enabled(self) -> bool:
        return self.export_cb.isChecked()

    def set_export_enabled(self, enabled: bool) -> None:
        self.export_cb.setChecked(enabled)
