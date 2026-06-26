from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from arb.models.segment import ManualSegment
from arb.widgets.segment_list_item import SegmentListItemWidget


class SegmentDrawingPanel(QWidget):
    draw_segment_clicked = Signal()
    finish_segment_clicked = Signal()
    cancel_drawing_clicked = Signal()
    undo_last_point_clicked = Signal()
    edit_segment_clicked = Signal(str)
    delete_segment_clicked = Signal(str)
    segment_selected = Signal(str)
    segment_visibility_changed = Signal(str, bool)
    segment_export_changed = Signal(str, bool)
    show_atlas_changed = Signal(bool)
    show_segment_overlays_changed = Signal(bool)
    snap_enabled_changed = Signal(bool)
    snap_radius_changed = Signal(int)
    back_to_alignment = Signal()
    proceed_to_export = Signal()
    segment_name_changed = Signal(str, str)
    clear_selection_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._segment_map: dict[str, ManualSegment] = {}
        self._export_enabled: set[str] = set()
        self._building = True
        self._build_ui()
        self._update_button_states()
        self._building = False

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        gb = QGroupBox("Segment Drawing")
        layout = QVBoxLayout(gb)

        # --- Draw / Finish / Cancel / Undo row ---
        draw_row = QHBoxLayout()
        self.btn_draw = QPushButton("Draw Segment")
        self.btn_finish = QPushButton("Finish Segment")
        self.btn_finish.setEnabled(False)
        self.btn_cancel = QPushButton("Cancel Drawing")
        self.btn_cancel.setEnabled(False)
        self.btn_undo = QPushButton("Undo Last Point")
        self.btn_undo.setEnabled(False)
        draw_row.addWidget(self.btn_draw)
        draw_row.addWidget(self.btn_finish)
        draw_row.addWidget(self.btn_cancel)
        draw_row.addWidget(self.btn_undo)
        layout.addLayout(draw_row)

        # --- Edit / Delete / Clear Selection row ---
        edit_row = QHBoxLayout()
        self.btn_edit = QPushButton("Edit Segment")
        self.btn_delete = QPushButton("Delete Segment")
        self.btn_clear_selection = QPushButton("Clear Selection")
        self.btn_clear_selection.setEnabled(False)
        edit_row.addWidget(self.btn_edit)
        edit_row.addWidget(self.btn_delete)
        edit_row.addWidget(self.btn_clear_selection)
        edit_row.addStretch()
        layout.addLayout(edit_row)

        # --- Separator ---
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.HLine)
        sep1.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep1)

        # --- Display options ---
        self.show_atlas_cb = QCheckBox("Show Atlas")
        self.show_atlas_cb.setChecked(True)
        layout.addWidget(self.show_atlas_cb)

        self.show_segments_cb = QCheckBox("Show Segment Overlays")
        self.show_segments_cb.setChecked(True)
        layout.addWidget(self.show_segments_cb)

        # --- Snapping options ---
        snap_layout = QHBoxLayout()
        self.snap_cb = QCheckBox("Snap Enabled")
        self.snap_cb.setChecked(True)
        snap_layout.addWidget(self.snap_cb)
        snap_layout.addWidget(QLabel("Distance"))
        self.snap_spin = QSpinBox()
        self.snap_spin.setRange(1, 100)
        self.snap_spin.setValue(10)
        self.snap_spin.setSuffix(" px")
        snap_layout.addWidget(self.snap_spin)
        snap_layout.addStretch()
        layout.addLayout(snap_layout)

        # --- Separator ---
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep2)

        # --- Segment list ---
        layout.addWidget(QLabel("Segments (\u2713 = export):"))
        self.segment_list = QListWidget()
        self.segment_list.setAlternatingRowColors(True)
        layout.addWidget(self.segment_list, 1)

        # --- Segment name ---
        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel("Name:"))
        self.name_field = QLineEdit()
        self.name_field.setPlaceholderText("Select a segment to rename...")
        name_layout.addWidget(self.name_field, 1)
        self.btn_rename = QPushButton("Apply Name")
        name_layout.addWidget(self.btn_rename)
        layout.addLayout(name_layout)

        # --- Separator ---
        sep3 = QFrame()
        sep3.setFrameShape(QFrame.HLine)
        sep3.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep3)

        # --- Navigation row ---
        nav_row = QHBoxLayout()
        self.btn_back = QPushButton("Back to Alignment")
        self.btn_proceed = QPushButton("Proceed to Export")
        self.btn_proceed.setStyleSheet("font-weight: bold;")
        nav_row.addWidget(self.btn_back)
        nav_row.addStretch()
        nav_row.addWidget(self.btn_proceed)
        layout.addLayout(nav_row)

        root.addWidget(gb)

        # --- Signals ---
        self.btn_draw.clicked.connect(self._on_draw)
        self.btn_finish.clicked.connect(self._on_finish)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_undo.clicked.connect(self._on_undo)
        self.btn_edit.clicked.connect(self._on_edit)
        self.btn_delete.clicked.connect(self._on_delete)
        self.btn_clear_selection.clicked.connect(self._on_clear_selection)
        self.segment_list.currentRowChanged.connect(self._on_selection_changed)
        self.show_atlas_cb.toggled.connect(self.show_atlas_changed.emit)
        self.show_segments_cb.toggled.connect(
            self.show_segment_overlays_changed.emit
        )
        self.snap_cb.toggled.connect(self.snap_enabled_changed.emit)
        self.snap_spin.valueChanged.connect(self.snap_radius_changed.emit)
        self.name_field.editingFinished.connect(self._on_name_changed)
        self.btn_rename.clicked.connect(self._on_name_changed)
        self.btn_back.clicked.connect(self._on_back)
        self.btn_proceed.clicked.connect(self._on_proceed)

    def _on_draw(self) -> None:
        self.draw_segment_clicked.emit()

    def _on_finish(self) -> None:
        self.finish_segment_clicked.emit()

    def _on_cancel(self) -> None:
        self.cancel_drawing_clicked.emit()

    def _on_undo(self) -> None:
        self.undo_last_point_clicked.emit()

    def _on_edit(self) -> None:
        seg_id = self._selected_segment_id()
        if seg_id:
            self.edit_segment_clicked.emit(seg_id)

    def _on_delete(self) -> None:
        seg_id = self._selected_segment_id()
        if seg_id:
            self.delete_segment_clicked.emit(seg_id)

    def _on_clear_selection(self) -> None:
        self.clear_selection_requested.emit()

    def _on_selection_changed(self, row: int) -> None:
        if self._building:
            return
        if row < 0:
            return
        item = self.segment_list.item(row)
        if item is None:
            return
        seg_id = item.data(Qt.UserRole)
        if seg_id:
            self.segment_selected.emit(seg_id)

    def _on_name_changed(self) -> None:
        seg_id = self._selected_segment_id()
        if seg_id:
            name = self.name_field.text().strip()
            if name:
                self.segment_name_changed.emit(seg_id, name)

    def _on_back(self) -> None:
        self.back_to_alignment.emit()

    def _on_proceed(self) -> None:
        self.proceed_to_export.emit()

    def _on_item_visibility_changed(self, seg_id: str, visible: bool) -> None:
        self.segment_visibility_changed.emit(seg_id, visible)

    def _on_item_export_changed(self, seg_id: str, enabled: bool) -> None:
        if enabled:
            self._export_enabled.add(seg_id)
        else:
            self._export_enabled.discard(seg_id)
        self.segment_export_changed.emit(seg_id, enabled)

    def _selected_segment_id(self) -> Optional[str]:
        item = self.segment_list.currentItem()
        if item is None:
            return None
        return item.data(Qt.UserRole)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def set_drawing_state(self, is_drawing: bool, point_count: int = 0) -> None:
        self.btn_draw.setEnabled(not is_drawing)
        self.btn_finish.setEnabled(is_drawing and point_count >= 3)
        self.btn_cancel.setEnabled(is_drawing and point_count > 0)
        self.btn_undo.setEnabled(is_drawing and point_count > 0)

    def add_segment(self, segment: ManualSegment, export_enabled: bool = True) -> None:
        self._segment_map[segment.segment_id] = segment
        if export_enabled:
            self._export_enabled.add(segment.segment_id)
        text = (
            f"{segment.segment_id[-4:]} "
            f"\u2014 {segment.name} "
            f"\u2014 {segment.area_pixels:,} px"
        )
        item = QListWidgetItem()
        item.setData(Qt.UserRole, segment.segment_id)
        widget = SegmentListItemWidget(
            segment.segment_id,
            text,
            visible=segment.visible,
            export_enabled=export_enabled,
        )
        widget.visibility_changed.connect(self._on_item_visibility_changed)
        widget.export_changed.connect(self._on_item_export_changed)
        item.setSizeHint(widget.sizeHint())
        self.segment_list.addItem(item)
        self.segment_list.setItemWidget(item, widget)

    def remove_segment(self, segment_id: str) -> None:
        self._segment_map.pop(segment_id, None)
        self._export_enabled.discard(segment_id)
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            if item and item.data(Qt.UserRole) == segment_id:
                self.segment_list.takeItem(i)
                break

    def update_segment(self, segment: ManualSegment) -> None:
        self._segment_map[segment.segment_id] = segment
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            if item and item.data(Qt.UserRole) == segment.segment_id:
                text = (
                    f"{segment.segment_id[-4:]} "
                    f"\u2014 {segment.name} "
                    f"\u2014 {segment.area_pixels:,} px"
                )
                widget = self.segment_list.itemWidget(item)
                if widget:
                    widget.label.setText(text)
                break

    def clear_segments(self) -> None:
        self._segment_map.clear()
        self._export_enabled.clear()
        self.segment_list.clear()
        self.name_field.clear()

    def set_selected_segment(self, segment_id: Optional[str]) -> None:
        if segment_id is None:
            self.segment_list.clearSelection()
            self.btn_clear_selection.setEnabled(False)
            return
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            if item and item.data(Qt.UserRole) == segment_id:
                self.segment_list.setCurrentRow(i)
                return
        self.segment_list.clearSelection()

    def deselect_segment(self) -> None:
        self.segment_list.clearSelection()
        self.name_field.clear()
        self.btn_clear_selection.setEnabled(False)

    def get_name_field_text(self) -> str:
        return self.name_field.text().strip()

    def clear_name_field(self) -> None:
        self.name_field.clear()

    def set_name_field(self, text: str) -> None:
        self.name_field.setText(text)

    def get_export_enabled_ids(self) -> list[str]:
        return list(self._export_enabled)

    def set_export_enabled_all(self, enabled: bool) -> None:
        if enabled:
            self._export_enabled = set(self._segment_map.keys())
        else:
            self._export_enabled.clear()
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            if item:
                widget = self.segment_list.itemWidget(item)
                if widget and hasattr(widget, "set_export_enabled"):
                    widget.set_export_enabled(enabled)

    @property
    def show_atlas(self) -> bool:
        return self.show_atlas_cb.isChecked()

    @property
    def show_segment_overlays(self) -> bool:
        return self.show_segments_cb.isChecked()

    @property
    def snap_enabled(self) -> bool:
        return self.snap_cb.isChecked()

    @property
    def snap_distance(self) -> int:
        return self.snap_spin.value()

    def _update_button_states(self) -> None:
        has_selection = self._selected_segment_id() is not None
        self.btn_edit.setEnabled(has_selection)
        self.btn_delete.setEnabled(has_selection)
        self.btn_clear_selection.setEnabled(has_selection)

    def set_rename_field_enabled(self, enabled: bool) -> None:
        self.name_field.setEnabled(enabled)
        self.btn_rename.setEnabled(enabled)
