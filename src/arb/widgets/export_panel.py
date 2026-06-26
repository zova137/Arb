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
    QProgressBar,
    QPushButton,
    QRadioButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from arb.models.export import ExportMetadata, ExportResult, OutsideMode


class ExportPanel(QWidget):
    export_requested = Signal()
    select_all_clicked = Signal()
    clear_selection_clicked = Signal()
    back_to_segmentation = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._output_dir: str = ""
        self._rat_id: str = ""
        self._sex: str = ""
        self._building = True
        self._last_results: list[ExportResult] = []
        self._build_ui()
        self._update_ui()
        self._building = False

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        gb = QGroupBox("Segment Export")
        layout = QVBoxLayout(gb)

        # --- Back to Segmentation button ---
        back_row = QHBoxLayout()
        self.btn_back_seg = QPushButton("Back to Segmentation")
        back_row.addWidget(self.btn_back_seg)
        back_row.addStretch()
        layout.addLayout(back_row)

        # --- Separator ---
        sep0 = QFrame()
        sep0.setFrameShape(QFrame.HLine)
        sep0.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep0)

        # --- Select All / Clear / Export row ---
        row1 = QHBoxLayout()
        self.btn_select_all = QPushButton("Select All")
        self.btn_clear = QPushButton("Clear Selection")
        self.btn_export = QPushButton("Export Selected Segments")
        self.btn_export.setStyleSheet("font-weight: bold;")
        row1.addWidget(self.btn_select_all)
        row1.addWidget(self.btn_clear)
        row1.addStretch()
        row1.addWidget(self.btn_export)
        layout.addLayout(row1)

        # --- Output folder (set via Fit Atlas) ---
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(QLabel("Output Folder:"))
        self.folder_field = QLineEdit()
        self.folder_field.setReadOnly(True)
        self.folder_field.setPlaceholderText("Set via Fit Atlas...")
        folder_layout.addWidget(self.folder_field, 1)
        layout.addLayout(folder_layout)

        # --- Outside mode ---
        mode_label = QLabel("Outside Segment:")
        mode_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(mode_label)
        mode_row = QHBoxLayout()
        self.rb_keep = QRadioButton("Keep Original Bounding Box")
        self.rb_keep.setChecked(True)
        self.rb_black = QRadioButton("Black")
        self.rb_transparent = QRadioButton("Transparent")
        mode_row.addWidget(self.rb_keep)
        mode_row.addWidget(self.rb_black)
        mode_row.addWidget(self.rb_transparent)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # --- Save options ---
        self.save_mask_cb = QCheckBox("Save Binary Mask")
        self.save_mask_cb.setChecked(True)
        layout.addWidget(self.save_mask_cb)

        self.save_preview_cb = QCheckBox("Save PNG Preview")
        self.save_preview_cb.setChecked(False)
        layout.addWidget(self.save_preview_cb)

        # --- Separator ---
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.HLine)
        sep1.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep1)

        # --- Metadata section ---
        meta_label = QLabel("Metadata (required for export):")
        meta_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(meta_label)

        grid = QVBoxLayout()
        self._meta_fields: dict[str, QLineEdit] = {}

        def add_meta_field(label: str, key: str, required: bool = True) -> None:
            hl = QHBoxLayout()
            lbl = QLabel(f"{label}:")
            lbl.setFixedWidth(120)
            edit = QLineEdit()
            edit.setObjectName(f"meta_{key}")
            if required:
                edit.setPlaceholderText("Required")
            hl.addWidget(lbl)
            hl.addWidget(edit, 1)
            grid.addLayout(hl)
            self._meta_fields[key] = edit

        add_meta_field("Atlas Coordinate", "atlas_coordinate")
        add_meta_field("Hemisphere", "hemisphere", required=False)
        add_meta_field("Experimental Group", "experimental_group", required=False)

        layout.addLayout(grid)

        self.lbl_meta_error = QLabel()
        self.lbl_meta_error.setStyleSheet("color: red; font-weight: bold;")
        self.lbl_meta_error.setVisible(False)
        layout.addWidget(self.lbl_meta_error)

        # --- Separator ---
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep2)

        # --- Progress ---
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setMaximumHeight(80)
        self.status_text.setPlaceholderText("Export status...")
        layout.addWidget(self.status_text)

        # --- Open output folder button ---
        self.btn_open_folder = QPushButton("Open Output Folder")
        self.btn_open_folder.setVisible(False)
        layout.addWidget(self.btn_open_folder)

        # --- Export summary ---
        self.summary_group = QGroupBox("Export Summary")
        self.summary_group.setVisible(False)
        summary_layout = QVBoxLayout(self.summary_group)

        self.lbl_summary_counts = QLabel()
        self.lbl_summary_counts.setStyleSheet("font-weight: bold;")
        summary_layout.addWidget(self.lbl_summary_counts)

        self.summary_detail = QTextEdit()
        self.summary_detail.setReadOnly(True)
        self.summary_detail.setMaximumHeight(100)
        summary_layout.addWidget(self.summary_detail)

        self.btn_show_summary = QPushButton("Show Summary Dialog")
        self.btn_show_summary.clicked.connect(self._on_show_summary_dialog)
        summary_layout.addWidget(self.btn_show_summary)

        layout.addWidget(self.summary_group)

        root.addWidget(gb)

        # --- Signals ---
        self.btn_back_seg.clicked.connect(self._on_back_seg)
        self.btn_select_all.clicked.connect(self._on_select_all)
        self.btn_clear.clicked.connect(self._on_clear)
        self.btn_export.clicked.connect(self._on_export)
        self.btn_open_folder.clicked.connect(self._on_open_folder)

    def _on_back_seg(self) -> None:
        self.back_to_segmentation.emit()

    def _on_select_all(self) -> None:
        self.select_all_clicked.emit()

    def _on_clear(self) -> None:
        self.clear_selection_clicked.emit()

    def _on_export(self) -> None:
        if not self.output_dir:
            self._show_error("No output folder set. Click Fit Atlas first.")
            return
        missing = self.metadata.missing_fields()
        if missing:
            self._show_error(
                f"Missing required metadata: {', '.join(missing)}"
            )
            return
        self._clear_error()
        self.export_requested.emit()

    def _on_open_folder(self) -> None:
        import subprocess
        import os

        if self._output_dir and os.path.isdir(self._output_dir):
            subprocess.Popen(
                ["explorer", os.path.normpath(self._output_dir)]
            )

    def _on_show_summary_dialog(self) -> None:
        from PySide6.QtWidgets import QDialog, QTextEdit, QVBoxLayout

        dlg = QDialog(self)
        dlg.setWindowTitle("Export Summary")
        dlg.resize(500, 400)
        layout = QVBoxLayout(dlg)
        text = QTextEdit()
        text.setReadOnly(True)
        lines = [f"{'Segment':<20} {'Status':<10} {'Output Path'}", "-" * 70]
        for r in self._last_results:
            status = "OK" if r.success else "FAIL"
            path = r.crop_path or r.error or "-"
            lines.append(f"{r.segment_name:<20} {status:<10} {path}")
        text.setPlainText("\n".join(lines))
        layout.addWidget(text)
        dlg.exec()

    def set_export_summary(self, results: list[ExportResult]) -> None:
        self._last_results = list(results)
        success = sum(1 for r in results if r.success)
        failed = len(results) - success
        self.lbl_summary_counts.setText(
            f"{success} succeeded, {failed} failed ({len(results)} total)"
        )
        lines = []
        for r in results:
            if r.success:
                lines.append(f"OK  {r.segment_name} -> {r.crop_path}")
            else:
                lines.append(f"FAIL {r.segment_name}: {r.error}")
        self.summary_detail.setPlainText("\n".join(lines))
        self.summary_group.setVisible(True)

    def _show_error(self, msg: str) -> None:
        self.lbl_meta_error.setText(msg)
        self.lbl_meta_error.setVisible(True)

    def _clear_error(self) -> None:
        self.lbl_meta_error.setVisible(False)

    def _update_ui(self) -> None:
        has_output = bool(self._output_dir)
        self.btn_export.setEnabled(has_output)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    @property
    def output_dir(self) -> str:
        return self._output_dir

    @output_dir.setter
    def output_dir(self, path: str) -> None:
        self._output_dir = path
        self.folder_field.setText(path)
        self._update_ui()

    @property
    def outside_mode(self) -> OutsideMode:
        if self.rb_black.isChecked():
            return OutsideMode.BLACK
        if self.rb_transparent.isChecked():
            return OutsideMode.TRANSPARENT
        return OutsideMode.KEEP

    @outside_mode.setter
    def outside_mode(self, mode: OutsideMode) -> None:
        self.rb_keep.setChecked(mode == OutsideMode.KEEP)
        self.rb_black.setChecked(mode == OutsideMode.BLACK)
        self.rb_transparent.setChecked(mode == OutsideMode.TRANSPARENT)

    @property
    def save_binary_mask(self) -> bool:
        return self.save_mask_cb.isChecked()

    @save_binary_mask.setter
    def save_binary_mask(self, value: bool) -> None:
        self.save_mask_cb.setChecked(value)

    @property
    def save_png_preview(self) -> bool:
        return self.save_preview_cb.isChecked()

    @save_png_preview.setter
    def save_png_preview(self, value: bool) -> None:
        self.save_preview_cb.setChecked(value)

    def set_rat_identity(self, rat_id: str, sex: str) -> None:
        self._rat_id = rat_id
        self._sex = sex

    def set_metadata(self, meta: ExportMetadata) -> None:
        self._rat_id = meta.rat_id
        self._sex = meta.sex
        self._meta_fields["atlas_coordinate"].setText(meta.atlas_coordinate)
        self._meta_fields["hemisphere"].setText(meta.hemisphere)
        self._meta_fields["experimental_group"].setText(meta.experimental_group)

    @property
    def metadata(self) -> ExportMetadata:
        return ExportMetadata(
            rat_id=self._rat_id,
            atlas_coordinate=self._meta_fields[
                "atlas_coordinate"
            ].text().strip(),
            hemisphere=self._meta_fields["hemisphere"].text().strip(),
            experimental_group=self._meta_fields[
                "experimental_group"
            ].text().strip(),
            sex=self._sex,
        )

    def set_progress(self, value: int, maximum: int = 100) -> None:
        self.progress_bar.setRange(0, maximum)
        self.progress_bar.setValue(value)
        self.progress_bar.setVisible(True)

    def hide_progress(self) -> None:
        self.progress_bar.setVisible(False)

    def append_status(self, text: str) -> None:
        self.status_text.append(text)

    def clear_status(self) -> None:
        self.status_text.clear()

    def show_open_folder_button(self, visible: bool = True) -> None:
        self.btn_open_folder.setVisible(visible)
