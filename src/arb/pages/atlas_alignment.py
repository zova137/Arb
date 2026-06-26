from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from arb.models.image_data import LoadedImage
from arb.models.alignment import AlignmentTransform
from arb.models.export import ExportSettings, OutsideMode
from arb.models.segment import ManualSegment, SegmentDrawingState
from arb.models.session import Phase1SegmentData, Phase1Session
from arb.models.workflow import Phase1Stage
from arb.services.export_service import ExportService
from arb.services.image_loader import ImageLoader, TiffLoadError
from arb.services.segment_service import SegmentService
from arb.widgets.alignment_controls import AlignmentControls
from arb.widgets.atlas_browser import AtlasBrowser
from arb.widgets.export_panel import ExportPanel
from arb.widgets.image_viewer import ImageViewerControls
from arb.widgets.overlay_viewer import OverlayViewer
from arb.widgets.segment_drawing_panel import SegmentDrawingPanel


_SEGMENT_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 0, 255),
    (0, 128, 255),
    (128, 255, 0),
    (255, 0, 128),
    (0, 255, 128),
]

_EXPORT_SEGMENT_COLORS = [
    (100, 100, 255),
    (100, 255, 100),
    (255, 100, 100),
    (200, 200, 100),
    (200, 100, 200),
    (100, 200, 200),
]


def _parse_segment_number(name: str) -> int | None:
    m = re.fullmatch(r"segmentNo(\d+)", name)
    if m:
        return int(m.group(1))
    return None


class AtlasAlignmentPage(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._loader = ImageLoader()
        self._loaded: Optional[LoadedImage] = None
        self._loaded_path: str = ""
        self._fitted_transform: Optional[AlignmentTransform] = None
        self._segments: dict[str, ManualSegment] = {}
        self._segment_color_index: int = 0
        self._drawing_state = SegmentDrawingState()
        self._current_stage: Phase1Stage = Phase1Stage.ALIGNMENT
        self._next_segment_number: int = 1
        self._selected_segment_id: Optional[str] = None

        self._build_ui()

    # ------------------------------------------------------------------
    # Next segment number logic
    # ------------------------------------------------------------------

    def _compute_next_segment_number(self) -> int:
        max_n = 0
        for seg in self._segments.values():
            n = _parse_segment_number(seg.name)
            if n is not None and n > max_n:
                max_n = n
        return max_n + 1

    def _generate_segment_name(self) -> str:
        return f"segmentNo{self._next_segment_number}"

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        # -- top toolbar --
        toolbar = QHBoxLayout()

        self.btn_load = QPushButton("Load TIFF")
        self.lbl_filename = QLabel()
        self.lbl_filename.setStyleSheet("font-weight: bold;")

        self.page_spin = QSpinBox()
        self.page_spin.setRange(1, 1)
        self.page_spin.setEnabled(False)
        self.page_spin.setToolTip("Page")
        self.lbl_page_count = QLabel("/ 1")

        toolbar.addWidget(self.btn_load)
        toolbar.addWidget(self.lbl_filename)
        toolbar.addStretch()
        toolbar.addWidget(QLabel("Page:"))
        toolbar.addWidget(self.page_spin)
        toolbar.addWidget(self.lbl_page_count)
        toolbar.addSpacing(16)

        self.lbl_meta_summary = QLabel()
        self.lbl_meta_summary.setStyleSheet("color: #666;")
        toolbar.addWidget(self.lbl_meta_summary)
        toolbar.addSpacing(16)

        self.btn_superimpose = QPushButton("Superimpose")
        self.btn_superimpose.setEnabled(False)
        toolbar.addWidget(self.btn_superimpose)
        toolbar.addSpacing(8)

        self.btn_save_session = QPushButton("Save Session")
        toolbar.addWidget(self.btn_save_session)

        self.btn_load_session = QPushButton("Load Session")
        toolbar.addWidget(self.btn_load_session)

        root.addLayout(toolbar)

        # -- horizontal splitter: viewer panel | atlas browser --
        h_splitter = QSplitter(Qt.Horizontal)

        self.overlay_viewer = OverlayViewer()

        # left panel: zoom toolbar on top, then vertical splitter below
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        controls = ImageViewerControls()
        controls.zoom_in_clicked.connect(self.overlay_viewer.zoom_in)
        controls.zoom_out_clicked.connect(self.overlay_viewer.zoom_out)
        controls.fit_clicked.connect(self.overlay_viewer.fit_to_window)
        left_layout.addWidget(controls)

        # -- vertical splitter: preview | stage panels --
        v_splitter = QSplitter(Qt.Vertical)
        v_splitter.setChildrenCollapsible(False)

        v_splitter.addWidget(self.overlay_viewer)

        # bottom section: stage panels (scrollable as fallback)
        stage_scroll = QScrollArea()
        stage_scroll.setWidgetResizable(True)
        stage_scroll.setFrameShape(QScrollArea.NoFrame)
        stage_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        stage_scroll.setMinimumHeight(60)
        stage_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        stage_container = QWidget()
        stage_layout = QVBoxLayout(stage_container)
        stage_layout.setContentsMargins(0, 0, 0, 0)
        stage_layout.setSpacing(0)

        self.alignment_controls = AlignmentControls()
        self.alignment_controls.setVisible(False)
        stage_layout.addWidget(self.alignment_controls)

        self.segment_drawing_panel = SegmentDrawingPanel()
        self.segment_drawing_panel.setVisible(False)
        stage_layout.addWidget(self.segment_drawing_panel)

        self.export_panel = ExportPanel()
        self.export_panel.setVisible(False)
        stage_layout.addWidget(self.export_panel)

        stage_scroll.setWidget(stage_container)
        v_splitter.addWidget(stage_scroll)
        v_splitter.setSizes([300, 250])

        left_layout.addWidget(v_splitter, 1)
        h_splitter.addWidget(left_panel)

        # right: atlas browser
        self.atlas_browser = AtlasBrowser()
        self.atlas_browser.setMinimumWidth(300)
        h_splitter.addWidget(self.atlas_browser)

        root.addWidget(h_splitter, 1)

        # -- connections --
        self.btn_load.clicked.connect(self._on_load)
        self.btn_superimpose.clicked.connect(self._on_superimpose)
        self.btn_save_session.clicked.connect(self._on_save_session)
        self.btn_load_session.clicked.connect(self._on_load_session)
        self.page_spin.valueChanged.connect(self._show_current_page)
        self.alignment_controls.transform_changed.connect(
            self._on_transform_changed
        )
        self.overlay_viewer.alignment_transform_changed.connect(
            self._on_overlay_transform_changed
        )
        self.alignment_controls.show_overlay_toggled.connect(
            self._on_show_overlay_toggled
        )
        self.atlas_browser.atlas_selected.connect(self._on_atlas_selected)
        self.alignment_controls.fit_clicked.connect(self._on_fit_clicked)

        # segment drawing panel signals
        panel = self.segment_drawing_panel
        panel.draw_segment_clicked.connect(self._on_draw_segment)
        panel.finish_segment_clicked.connect(self._on_finish_segment)
        panel.cancel_drawing_clicked.connect(self._on_cancel_drawing)
        panel.undo_last_point_clicked.connect(self._on_undo_point)
        panel.edit_segment_clicked.connect(self._on_edit_segment)
        panel.delete_segment_clicked.connect(self._on_delete_segment)
        panel.segment_selected.connect(self._on_segment_selected)
        panel.segment_visibility_changed.connect(
            self._on_visibility_checkbox_changed
        )
        panel.show_atlas_changed.connect(self._on_show_atlas_changed)
        panel.show_segment_overlays_changed.connect(
            self._on_show_segment_overlays_changed
        )
        panel.back_to_alignment.connect(self._on_back_to_alignment)
        panel.proceed_to_export.connect(self._on_proceed_to_export)
        panel.segment_name_changed.connect(self._on_segment_name_changed)
        panel.clear_selection_requested.connect(self._on_clear_selection)

        # export panel signals
        exp = self.export_panel
        exp.export_requested.connect(self._on_export_requested)
        exp.select_all_clicked.connect(self._on_export_select_all)
        exp.clear_selection_clicked.connect(self._on_export_clear_selection)
        exp.back_to_segmentation.connect(self._on_back_to_segmentation)

        # viewer mouse events
        self.overlay_viewer.mouse_clicked.connect(self._on_viewer_clicked)

        self._apply_stage()

    # ------------------------------------------------------------------
    # Stage management
    # ------------------------------------------------------------------

    def _set_stage(self, stage: Phase1Stage) -> None:
        self._current_stage = stage
        self._apply_stage()

    def _apply_stage(self) -> None:
        stage = self._current_stage
        is_alignment = stage == Phase1Stage.ALIGNMENT
        is_segmentation = stage == Phase1Stage.SEGMENTATION
        is_export = stage == Phase1Stage.EXPORT

        self.atlas_browser.setVisible(is_alignment)
        self.alignment_controls.setVisible(
            is_alignment and self.overlay_viewer.overlay_visible
        )
        self.btn_superimpose.setVisible(is_alignment)
        self.overlay_viewer.show_overlay(
            is_alignment or is_segmentation or is_export
        )

        self.segment_drawing_panel.setVisible(is_segmentation)
        self.export_panel.setVisible(is_export)

    # ------------------------------------------------------------------
    # slots: load, superimpose, transform
    # ------------------------------------------------------------------

    def _on_load(self) -> None:
        if self._current_stage != Phase1Stage.ALIGNMENT:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open TIFF",
            "",
            "TIFF files (*.tif *.tiff);;All files (*)",
        )
        if not path:
            return

        try:
            loaded = self._loader.load(path)
        except TiffLoadError as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(
                self, "Unexpected Error", f"Could not load file:\n{exc}"
            )
            return

        self._loaded = loaded
        self._loaded_path = path
        self._clear_overlay()
        self._update_ui()

    def _on_superimpose(self) -> None:
        if self._loaded is None:
            return
        atlas = self._current_atlas()
        if atlas is None:
            return

        page_idx = max(0, self.page_spin.value() - 1)
        page_data = self._loader.get_page(self._loaded, page_idx)
        display_bg = self._loader.normalize_for_display(page_data)
        self.overlay_viewer.set_background(display_bg)

        self.overlay_viewer.set_overlay(atlas.data)

        self.alignment_controls.setVisible(True)
        self._apply_stage()

    def _on_transform_changed(self, transform) -> None:
        self.overlay_viewer.apply_transform(transform)

    def _on_overlay_transform_changed(self, transform) -> None:
        self.alignment_controls.set_transform(transform)

    def _on_show_overlay_toggled(self, visible: bool) -> None:
        self.overlay_viewer.show_overlay(visible)

    def _on_atlas_selected(self, path: str) -> None:
        if self._current_stage != Phase1Stage.ALIGNMENT:
            return
        if self.overlay_viewer.overlay_visible:
            reply = QMessageBox.question(
                self,
                "Change Atlas",
                "Selecting a new atlas will reset the current alignment. Continue?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                return
            self._clear_overlay()
        atlas = self._current_atlas()
        self.btn_superimpose.setEnabled(
            self._loaded is not None and atlas is not None
        )

    # ------------------------------------------------------------------
    # Fit Atlas → Segment drawing mode
    # ------------------------------------------------------------------

    def _on_fit_clicked(self) -> None:
        # Prompt for rat ID, sex, and save path if not already set
        if not self.export_panel.metadata.rat_id:
            rat_id, sex, save_path = self._prompt_rat_identity()
            if rat_id is None:
                return
            self.export_panel.set_rat_identity(rat_id, sex)
        else:
            rat_id = self.export_panel.metadata.rat_id
            sex = self.export_panel.metadata.sex
            save_path = self.export_panel.output_dir

        # Create rat folder and set as export output
        if save_path and rat_id:
            # Derive base dir: if save_path already ends with rat folder, use parent
            rat_label = f"{rat_id}_{sex}"
            if os.path.basename(save_path) == rat_label:
                rat_folder = save_path
            else:
                rat_folder = os.path.join(save_path, rat_label)
            os.makedirs(rat_folder, exist_ok=True)
            self.export_panel.output_dir = rat_folder

        self._fitted_transform = self.alignment_controls.transform
        self.overlay_viewer.clear_segment_overlays()
        self._segments.clear()
        self.segment_drawing_panel.clear_segments()
        self._segment_color_index = 0
        self._drawing_state = SegmentDrawingState()
        self._selected_segment_id = None
        self._next_segment_number = 1
        self.export_panel.clear_status()
        self.segment_drawing_panel.set_drawing_state(False)
        self._set_stage(Phase1Stage.SEGMENTATION)

    @staticmethod
    def _prompt_rat_identity() -> tuple[Optional[str], Optional[str], Optional[str]]:
        from PySide6.QtWidgets import (
            QDialog, QFormLayout, QLineEdit, QDialogButtonBox, QComboBox,
            QHBoxLayout, QPushButton, QFileDialog,
        )

        dlg = QDialog()
        dlg.setWindowTitle("Fit Atlas Setup")
        dlg.setModal(True)
        layout = QFormLayout(dlg)

        rat_edit = QLineEdit()
        rat_edit.setPlaceholderText("e.g. RAT001")
        layout.addRow("Rat ID:", rat_edit)

        sex_combo = QComboBox()
        sex_combo.addItems(["M", "F"])
        layout.addRow("Sex:", sex_combo)

        path_row = QHBoxLayout()
        path_edit = QLineEdit()
        path_edit.setPlaceholderText("Select save folder...")
        path_edit.setReadOnly(True)
        path_row.addWidget(path_edit, 1)
        btn_browse = QPushButton("Browse...")
        path_row.addWidget(btn_browse)

        def _on_browse() -> None:
            folder = QFileDialog.getExistingDirectory(dlg, "Select Save Folder")
            if folder:
                path_edit.setText(folder)

        btn_browse.clicked.connect(_on_browse)
        layout.addRow("Save Path:", path_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addRow(buttons)

        if dlg.exec() != QDialog.Accepted:
            return None, None, None
        rat_id = rat_edit.text().strip()
        sex = sex_combo.currentText()
        save_path = path_edit.text().strip()
        if not rat_id or not save_path:
            return None, None, None
        return rat_id, sex, save_path

    # ------------------------------------------------------------------
    # Segment drawing
    # ------------------------------------------------------------------

    def _on_draw_segment(self) -> None:
        self._selected_segment_id = None
        self.segment_drawing_panel.deselect_segment()
        self._drawing_state.is_drawing = True
        self._drawing_state.active_points.clear()
        self.overlay_viewer.set_drawing_active(True)
        self.segment_drawing_panel.set_drawing_state(True, 0)

    def _on_viewer_clicked(self, x: float, y: float) -> None:
        if self._drawing_state.is_drawing:
            self._drawing_state.active_points.append((x, y))
            self.overlay_viewer.set_drawing_polyline(
                self._drawing_state.active_points
            )
            self.segment_drawing_panel.set_drawing_state(
                True, len(self._drawing_state.active_points)
            )

    def _on_finish_segment(self) -> None:
        points = list(self._drawing_state.active_points)
        valid, msg = SegmentService.validate_polygon_points(points)
        if not valid:
            QMessageBox.warning(self, "Invalid Polygon", msg)
            return

        tiff_shape = self._get_tiff_shape()
        if tiff_shape is None:
            return

        mask = SegmentService.rasterize_polygon(points, tiff_shape)
        bbox, centroid, area = SegmentService.compute_stats(mask)
        seg_id = SegmentService.generate_segment_id()

        self._next_segment_number = max(
            self._next_segment_number,
            self._compute_next_segment_number(),
        )
        name = self._generate_segment_name()
        self._next_segment_number += 1

        segment = ManualSegment(
            segment_id=seg_id,
            name=name,
            polygon_points=tuple(points),
            closed=True,
            mask_bytes=SegmentService.serialize_mask(mask),
            bounding_box=bbox,
            centroid=centroid,
            area_pixels=area,
            visible=True,
            stale=False,
        )
        self._segments[seg_id] = segment
        self.segment_drawing_panel.add_segment(segment)
        self._selected_segment_id = seg_id
        self.segment_drawing_panel.set_selected_segment(seg_id)
        self.segment_drawing_panel.set_name_field(segment.name)

        color = _SEGMENT_COLORS[
            self._segment_color_index % len(_SEGMENT_COLORS)
        ]
        self._segment_color_index += 1
        self.overlay_viewer.set_segment_mask(seg_id, mask, color)
        self.overlay_viewer.set_segment_outline(seg_id, points, color)

        self._drawing_state.is_drawing = False
        self._drawing_state.active_points.clear()
        self.overlay_viewer.set_drawing_active(False)
        self.overlay_viewer.clear_drawing_polyline()
        self.segment_drawing_panel.set_drawing_state(False)

    def _on_cancel_drawing(self) -> None:
        self._drawing_state.is_drawing = False
        self._drawing_state.active_points.clear()
        self.overlay_viewer.set_drawing_active(False)
        self.overlay_viewer.clear_drawing_polyline()
        self.segment_drawing_panel.set_drawing_state(False)

    def _on_undo_point(self) -> None:
        if self._drawing_state.active_points:
            self._drawing_state.active_points.pop()
            self.overlay_viewer.set_drawing_polyline(
                self._drawing_state.active_points
            )
            self.segment_drawing_panel.set_drawing_state(
                True, len(self._drawing_state.active_points)
            )

    # ------------------------------------------------------------------
    # Segment management
    # ------------------------------------------------------------------

    def _on_edit_segment(self, segment_id: str) -> None:
        pass

    def _on_delete_segment(self, segment_id: str) -> None:
        if segment_id in self._segments:
            del self._segments[segment_id]
        self.segment_drawing_panel.remove_segment(segment_id)
        self.overlay_viewer.remove_segment_overlay(segment_id)
        if self._selected_segment_id == segment_id:
            self._selected_segment_id = None
            self.segment_drawing_panel.deselect_segment()

    def _on_segment_selected(self, segment_id: str) -> None:
        segment = self._segments.get(segment_id)
        if segment is None:
            return
        self._selected_segment_id = segment_id
        self.segment_drawing_panel.set_name_field(segment.name)

    def _on_clear_selection(self) -> None:
        self._selected_segment_id = None
        self.segment_drawing_panel.deselect_segment()

    def _on_segment_name_changed(
        self, segment_id: str, new_name: str
    ) -> None:
        if not new_name:
            return
        if not self._is_name_unique(new_name, exclude=segment_id):
            QMessageBox.warning(
                self,
                "Duplicate Name",
                f"Segment name '{new_name}' already exists.",
            )
            segment = self._segments.get(segment_id)
            if segment:
                self.segment_drawing_panel.set_name_field(segment.name)
            return
        segment = self._segments.get(segment_id)
        if segment is None:
            return
        updated = ManualSegment(
            segment_id=segment.segment_id,
            name=new_name,
            polygon_points=segment.polygon_points,
            snapped_points=segment.snapped_points,
            snapped_flags=segment.snapped_flags,
            closed=segment.closed,
            mask_bytes=segment.mask_bytes,
            bounding_box=segment.bounding_box,
            centroid=segment.centroid,
            area_pixels=segment.area_pixels,
            visible=segment.visible,
            stale=segment.stale,
        )
        self._segments[segment_id] = updated
        self.segment_drawing_panel.update_segment(updated)
        self.segment_drawing_panel.set_name_field(new_name)

    def _on_show_atlas_changed(self, visible: bool) -> None:
        self.overlay_viewer.show_overlay(visible)

    def _on_show_segment_overlays_changed(self, visible: bool) -> None:
        self.overlay_viewer.show_segment_overlays(visible)

    def _on_visibility_checkbox_changed(
        self, segment_id: str, visible: bool
    ) -> None:
        if segment_id in self._segments:
            seg = self._segments[segment_id]
            updated = ManualSegment(
                segment_id=seg.segment_id,
                name=seg.name,
                polygon_points=seg.polygon_points,
                snapped_points=seg.snapped_points,
                snapped_flags=seg.snapped_flags,
                closed=seg.closed,
                mask_bytes=seg.mask_bytes,
                bounding_box=seg.bounding_box,
                centroid=seg.centroid,
                area_pixels=seg.area_pixels,
                visible=visible,
                stale=seg.stale,
            )
            self._segments[segment_id] = updated
            self.overlay_viewer.set_segment_visible(segment_id, visible)

    # ------------------------------------------------------------------
    # Stage transitions
    # ------------------------------------------------------------------

    def _on_proceed_to_export(self) -> None:
        self._set_stage(Phase1Stage.EXPORT)

    def _on_back_to_segmentation(self) -> None:
        self._set_stage(Phase1Stage.SEGMENTATION)

    def _on_back_to_alignment(self) -> None:
        if self._segments:
            reply = QMessageBox.question(
                self,
                "Back to Alignment",
                "Changing the alignment may invalidate existing segments. "
                "Continue?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                return
        self._selected_segment_id = None
        self.overlay_viewer.set_drawing_active(False)
        self.overlay_viewer.clear_drawing_polyline()
        self.overlay_viewer.show_overlay(True)
        self._set_stage(Phase1Stage.ALIGNMENT)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _on_export_requested(self) -> None:
        export_ids = self.segment_drawing_panel.get_export_enabled_ids()
        segments_to_export = [
            self._segments[sid] for sid in export_ids if sid in self._segments
        ]
        if not segments_to_export:
            QMessageBox.warning(
                self, "No Segments", "No segments selected for export."
            )
            return

        for seg in segments_to_export:
            from arb.services.filename_service import FilenameService

            valid, msg = FilenameService.validate_segment_name(seg.name)
            if not valid:
                QMessageBox.warning(
                    self,
                    "Invalid Name",
                    f"Segment '{seg.name}': {msg}",
                )
                return

        tiff_shape = self._get_tiff_shape()
        if tiff_shape is None or self._loaded is None:
            return

        page_idx = max(0, self.page_spin.value() - 1)
        tiff_data = self._loader.get_page(self._loaded, page_idx)

        atlas = self._current_atlas()
        atlas_filename = atlas.filename if atlas else "unknown"
        tiff_filename = self._loaded.metadata.filename

        transform = (
            self._fitted_transform
            if self._fitted_transform is not None
            else AlignmentTransform()
        )

        meta = self.export_panel.metadata
        settings = ExportSettings(
            output_dir=self.export_panel.output_dir,
            outside_mode=self.export_panel.outside_mode,
            save_binary_mask=self.export_panel.save_binary_mask,
            save_png_preview=self.export_panel.save_png_preview,
        )

        self.export_panel.clear_status()
        self.export_panel.set_progress(0, len(segments_to_export))
        self.export_panel.append_status(
            f"Exporting {len(segments_to_export)} segment(s)..."
        )

        results = ExportService.export_all(
            segments_to_export,
            tiff_data,
            tiff_filename,
            atlas_filename,
            transform,
            meta,
            settings,
        )

        success_count = sum(1 for r in results if r.success)
        fail_count = len(results) - success_count

        try:
            ExportService.save_alignment_json(
                settings.output_dir,
                tiff_filename,
                atlas_filename,
                transform,
            )
        except Exception as exc:
            self.export_panel.append_status(
                f"Warning: could not save alignment.json: {exc}"
            )

        try:
            ExportService.save_segments_json(
                settings.output_dir,
                results,
                tiff_data,
                meta,
                tiff_filename,
                atlas_filename,
            )
        except Exception as exc:
            self.export_panel.append_status(
                f"Warning: could not save segments.json: {exc}"
            )

        self.export_panel.set_progress(len(results))
        self.export_panel.hide_progress()

        for r in results:
            if r.success:
                self.export_panel.append_status(
                    f"\u2713 {r.segment_name}: {r.crop_path}"
                )
            else:
                self.export_panel.append_status(
                    f"\u2717 {r.segment_name}: {r.error}"
                )

        self.export_panel.append_status(
            f"Done: {success_count} succeeded, {fail_count} failed."
        )
        self.export_panel.show_open_folder_button(success_count > 0)
        self.export_panel.set_export_summary(results)

    def _on_export_select_all(self) -> None:
        self.segment_drawing_panel.set_export_enabled_all(True)

    def _on_export_clear_selection(self) -> None:
        self.segment_drawing_panel.set_export_enabled_all(False)

    # ------------------------------------------------------------------
    # Session save/load
    # ------------------------------------------------------------------

    def _on_save_session(self) -> None:
        import json

        session = Phase1Session(
            source_tiff_path=self._loaded_path
            if self._loaded_path
            else "",
            tiff_page=max(0, self.page_spin.value() - 1),
            atlas_folder_path=self.atlas_browser.collection.folder_path
            if self.atlas_browser.collection
            else "",
            atlas_selected_index=self.atlas_browser.selected_index,
            transform=self._fitted_transform or AlignmentTransform(),
            segments=[
                Phase1SegmentData.from_manual(s)
                for s in self._segments.values()
            ],
            export_enabled_ids=(
                self.segment_drawing_panel.get_export_enabled_ids()
            ),
            metadata=self.export_panel.metadata,
            output_dir=self.export_panel.output_dir,
            outside_mode=self.export_panel.outside_mode.value,
            save_binary_mask=self.export_panel.save_binary_mask,
            save_png_preview=self.export_panel.save_png_preview,
            current_stage=self._current_stage,
            next_segment_number=self._next_segment_number,
            segment_color_index=self._segment_color_index,
            selected_segment_id=self._selected_segment_id,
        )

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Phase 1 Session",
            "",
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return

        try:
            with open(path, "w") as f:
                json.dump(session.to_dict(), f, indent=2)
            QMessageBox.information(
                self,
                "Session Saved",
                f"Phase 1 session saved to:\n{path}",
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Save Error",
                f"Could not save session:\n{exc}",
            )

    def _on_load_session(self) -> None:
        import json

        if self._segments:
            reply = QMessageBox.question(
                self,
                "Load Session",
                "Loading a session will replace current segments. Continue?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Phase 1 Session",
            "",
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return

        try:
            with open(path) as f:
                data = json.load(f)
            session = Phase1Session.from_dict(data)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Load Error",
                f"Could not read session file:\n{exc}",
            )
            return

        errors = []

        # Load TIFF
        tiff_path = session.source_tiff_path
        if not tiff_path or not os.path.isfile(tiff_path):
            errors.append(f"TIFF file not found: {tiff_path}")
            self._loaded = None
        else:
            try:
                self.load_path(tiff_path)
                if session.tiff_page > 0:
                    self.page_spin.setValue(session.tiff_page + 1)
            except Exception as exc:
                errors.append(f"Could not load TIFF: {exc}")
                self._loaded = None

        # Load atlas
        atlas_path = session.atlas_folder_path
        if atlas_path and os.path.isdir(atlas_path):
            try:
                self.atlas_browser.load_folder(atlas_path)
                if session.atlas_selected_index >= 0:
                    self.atlas_browser.go_to(session.atlas_selected_index)
            except Exception as exc:
                errors.append(f"Could not load atlas: {exc}")
        elif atlas_path:
            errors.append(f"Atlas folder not found: {atlas_path}")

        # Set up overlay (superimpose atlas on TIFF)
        if self._loaded and self._current_atlas() is not None:
            self._on_superimpose()

        # Restore transform
        self._fitted_transform = session.transform

        # Restore segments
        self._segments.clear()
        self.segment_drawing_panel.clear_segments()
        self.overlay_viewer.clear_segment_overlays()
        self._segment_color_index = 0

        tiff_shape = self._get_tiff_shape()
        for sd in session.segments:
            if tiff_shape is not None:
                seg = sd.to_manual(tiff_shape)
            else:
                seg = sd.to_manual((100, 100))
            self._segments[seg.segment_id] = seg
            color_idx = self._segment_color_index % len(_SEGMENT_COLORS)
            color = _SEGMENT_COLORS[color_idx]
            self._segment_color_index += 1
            mask = SegmentService.deserialize_mask(seg.mask_bytes)
            self.overlay_viewer.set_segment_mask(
                seg.segment_id, mask, color
            )
            self.overlay_viewer.set_segment_outline(
                seg.segment_id, list(seg.polygon_points), color
            )
            export_enabled = (
                sd.segment_id in session.export_enabled_ids
            )
            self.segment_drawing_panel.add_segment(
                seg, export_enabled=export_enabled
            )

        self._next_segment_number = session.next_segment_number
        self._selected_segment_id = session.selected_segment_id

        # Restore export panel state
        self.export_panel.output_dir = session.output_dir
        self.export_panel.clear_status()
        try:
            self.export_panel.outside_mode = OutsideMode(session.outside_mode)
        except ValueError:
            pass
        self.export_panel.save_binary_mask = session.save_binary_mask
        self.export_panel.save_png_preview = session.save_png_preview

        # Restore metadata
        meta = session.metadata
        self.export_panel.set_metadata(meta)

        # Set drawing panel show-state to match session
        self.segment_drawing_panel.set_rename_field_enabled(
            session.selected_segment_id is not None
        )

        if session.selected_segment_id:
            self.segment_drawing_panel.set_selected_segment(
                session.selected_segment_id
            )
            seg = self._segments.get(session.selected_segment_id)
            if seg:
                self.segment_drawing_panel.set_name_field(seg.name)

        # Restore stage
        self._set_stage(session.current_stage)

        # Report errors
        if errors:
            QMessageBox.warning(
                self,
                "Session Loaded with Warnings",
                "The session was loaded but some files could not be "
                "restored:\n\n" + "\n".join(errors),
            )

    # ------------------------------------------------------------------
    # Phase 1 Complete validation
    # ------------------------------------------------------------------

    def _validate_phase1_complete(self) -> list[str]:
        issues = []
        if self._loaded is None:
            issues.append("No TIFF image loaded.")
        if self._current_atlas() is None:
            issues.append("No atlas image selected.")
        if self._fitted_transform is None:
            issues.append("No alignment transform fitted.")
        elif (
            self._fitted_transform.translate_x == 0.0
            and self._fitted_transform.translate_y == 0.0
            and self._fitted_transform.rotation_deg == 0.0
            and self._fitted_transform.scale_x == 1.0
            and self._fitted_transform.scale_y == 1.0
        ):
            issues.append(
                "Alignment transform is at default values "
                "(may not have been fitted)."
            )
        if not self._segments:
            issues.append("No segments defined.")
        else:
            names = [s.name for s in self._segments.values()]
            if len(names) != len(set(names)):
                issues.append("Duplicate segment names detected.")
        if not self.export_panel.metadata.is_complete():
            missing = self.export_panel.metadata.missing_fields()
            issues.append(
                "Missing required metadata: "
                + ", ".join(missing)
            )
        return issues

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _clear_overlay(self) -> None:
        self.overlay_viewer.clear_overlay()
        self.overlay_viewer.clear_boundary_overlay()
        self.overlay_viewer.clear_region_overlay()
        self.overlay_viewer.clear_segment_overlays()
        self.overlay_viewer.clear_drawing_polyline()
        self.alignment_controls.setVisible(False)
        self.segment_drawing_panel.setVisible(False)
        self.export_panel.setVisible(False)
        self._fitted_transform = None
        self._segments.clear()
        self.segment_drawing_panel.clear_segments()
        self._drawing_state = SegmentDrawingState()
        self._selected_segment_id = None
        self._next_segment_number = 1
        self._current_stage = Phase1Stage.ALIGNMENT

    def _current_atlas(self):
        coll = self.atlas_browser.collection
        if coll is None:
            return None
        idx = coll.selected_index
        if idx < 0 or idx >= len(coll.images):
            return None
        return coll.images[idx]

    def _get_tiff_shape(self) -> Optional[tuple[int, int]]:
        if self._loaded is None:
            return None
        return self._loaded.metadata.height, self._loaded.metadata.width

    def _is_name_unique(self, name: str, exclude: Optional[str] = None) -> bool:
        for seg_id, seg in self._segments.items():
            if seg.name == name and seg_id != exclude:
                return False
        return True

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _update_ui(self) -> None:
        loaded = self._loaded
        if loaded is None:
            return

        self.lbl_filename.setText(loaded.metadata.filename)

        if loaded.metadata.num_pages > 1:
            self.page_spin.setRange(1, loaded.metadata.num_pages)
            self.page_spin.setValue(1)
            self.page_spin.setEnabled(True)
            self.lbl_page_count.setText(f"/ {loaded.metadata.num_pages}")
        else:
            self.page_spin.setRange(1, 1)
            self.page_spin.setValue(1)
            self.page_spin.setEnabled(False)
            self.lbl_page_count.setText("/ 1")

        self._show_current_page()
        self.overlay_viewer.fit_to_window()

        m = loaded.metadata
        self.lbl_meta_summary.setText(
            f"{m.width}\u00d7{m.height}  {m.pixel_type}  "
            f"{m.num_pages} page{'s' if m.num_pages > 1 else ''}"
        )

        atlas = self._current_atlas()
        self.btn_superimpose.setEnabled(atlas is not None)

    def _show_current_page(self) -> None:
        loaded = self._loaded
        if loaded is None:
            return

        page_idx = max(0, self.page_spin.value() - 1)
        page_data = self._loader.get_page(loaded, page_idx)
        display = self._loader.normalize_for_display(page_data)

        qimage = self._array_to_qimage(display)
        self.overlay_viewer.set_pixmap(QPixmap.fromImage(qimage))

    @staticmethod
    def _array_to_qimage(arr: np.ndarray) -> QImage:
        h, w = arr.shape[:2]
        if arr.ndim == 2:
            return QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            rgb = np.ascontiguousarray(arr[:, :, ::-1])
            return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        raise TiffLoadError(
            f"Cannot convert array shape {arr.shape} to QImage"
        )

    def load_path(self, path: str) -> None:
        self._loaded = self._loader.load(path)
        self._loaded_path = path
        self._clear_overlay()
        self._update_ui()

    @property
    def loaded_image(self) -> Optional[LoadedImage]:
        return self._loaded

    @property
    def current_stage(self) -> Phase1Stage:
        return self._current_stage

    @property
    def next_segment_number(self) -> int:
        return self._next_segment_number

    @property
    def segments(self) -> dict[str, ManualSegment]:
        return self._segments

    @property
    def fitted_transform(self) -> Optional[AlignmentTransform]:
        return self._fitted_transform

    @property
    def selected_segment_id(self) -> Optional[str]:
        return self._selected_segment_id

    @property
    def loaded_path(self) -> str:
        return self._loaded_path
