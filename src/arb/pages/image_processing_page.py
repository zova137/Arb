from __future__ import annotations

import logging
import os
from typing import Callable, Optional

logger = logging.getLogger(__name__)

import numpy as np
from PySide6.QtCore import Qt, QObject, QThread, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from arb.models.processed_segment import (
    FileRole,
    ProcessedDataset,
    ProcessedSegmentRecord,
)
from arb.models.processing import (
    BackgroundMethod,
    ChannelSelection,
    NormalizationConfig,
    NormalizationMethod,
    ProcessingConfig,
)
from arb.services.structure_aware_detection_service import (
    StructureAwareDetectionService,
)
from arb.services.crop_mask_pairing_service import CropMaskPairingService
from arb.services.dataset_validation_service import (
    DatasetValidationService,
)
from arb.services.duplicate_detection_service import (
    DuplicateDetectionService,
)
from arb.services.file_discovery_service import FileDiscoveryService
from arb.services.metadata_loading_service import (
    MetadataLoadingService,
)
from arb.services.intensity_normalization_service import (
    DatasetReferences,
    IntensityNormalizationService,
)
from arb.services.preview_service import PreviewService
from arb.widgets.workspace import ImageProcessingWorkspace
from arb.widgets.dataset_panel import ImageProcessingDatasetPanel

TABLE_COLUMNS = [
    "Include",
    "Rat ID",
    "Group",
    "Sex",
    "Atlas Coord",
    "Slice ID",
    "Segment Name",
    "Image File",
    "Mask File",
    "Width",
    "Height",
    "Dtype",
    "Status",
]

PREVIEW_MAX_SIZE = 300


def _config_to_params_sa(config) -> dict:
    return {
        "method": "structure_aware",
        "denoise_sigma": config.denoise_sigma,
        "ridge_method": config.ridge_method.value,
        "ridge_scales": config.ridge_scales,
        "ridge_alpha": config.ridge_alpha,
        "tensor_sigma": config.tensor_sigma,
        "coherence_sigma": config.coherence_sigma,
        "observed_score_threshold": config.observed_score_threshold,
        "observed_min_area": config.observed_min_area,
        "min_skeleton_length": config.min_skeleton_length,
        "min_elongation": config.min_elongation,
        "max_orientation_variation": config.max_orientation_variation,
        "min_mean_ridge_response": config.min_mean_ridge_response,
        "min_mean_coherence": config.min_mean_coherence,
        "endpoint_direction_window": config.endpoint_direction_window,
        "max_predicted_gap": config.max_predicted_gap,
        "max_angle_difference": config.max_angle_difference,
        "max_lateral_offset": config.max_lateral_offset,
        "max_path_curvature": config.max_path_curvature,
        "min_width_similarity": config.min_width_similarity,
        "min_ridge_evidence_in_gap": config.min_ridge_evidence_in_gap,
        "min_connection_confidence": config.min_connection_confidence,
        "competing_candidate_ratio": config.competing_candidate_ratio,
        "one_to_one_matching": config.one_to_one_matching,
        "crossing_bridge_rejection": config.crossing_bridge_rejection,
        "predicted_loops": config.predicted_loops,
        "local_shortest_path_refinement": config.local_shortest_path_refinement,
        "puncta_threshold": config.puncta_threshold,
        "puncta_min_area": config.puncta_min_area,
        "puncta_max_area": config.puncta_max_area,
        "puncta_min_contrast": config.puncta_min_contrast,
        "puncta_circularity_min": config.puncta_circularity_min,
        "puncta_solidity_min": config.puncta_solidity_min,
        "use_circularity_filter": config.use_circularity_filter,
        "use_solidity_filter": config.use_solidity_filter,
        "min_object_area": config.min_object_area,
        "fill_holes": config.fill_holes,
        "remove_isolated_pixels": config.remove_isolated_pixels,
        "morph_opening": config.morph_opening,
        "morph_closing": config.morph_closing,
        "exclude_border_objects": config.exclude_border_objects,
    }


class _ThresholdWorker(QObject):
    """Runs structure-aware axon detection in a background thread."""

    process_preview = Signal(object, object, object, object)
    process_batch = Signal(object, object)
    preview_done = Signal(object, object, object)
    batch_done = Signal(object)
    progress = Signal(int, int, str)
    error = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._service = StructureAwareDetectionService()
        self._cancelled = False
        self.process_preview.connect(self._run_preview)
        self.process_batch.connect(self._run_batch)

    def cancel(self) -> None:
        self._cancelled = True
        self._service.cancel()

    @Slot(object, object, object, object)
    def _run_preview(
        self, record_id: str, image: np.ndarray, mask: Optional[np.ndarray],
        config: object,
    ) -> None:
        try:
            result = self._service.process_single(record_id, image, mask, config)
            if not self._cancelled:
                self.preview_done.emit(result, image, mask)
        except Exception as exc:
            self.error.emit(str(exc))

    @Slot(object, object)
    def _run_batch(
        self, inputs: list, config: object,
    ) -> None:
        results: list = []
        for i, (rid, img, msk) in enumerate(inputs):
            if self._cancelled:
                break
            self.progress.emit(i, len(inputs), rid)
            result = self._service.process_single(rid, img, msk, config)
            results.append((rid, result))
        self.batch_done.emit(results)


class ImageProcessingPage(QWidget):
    back_to_main_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._dataset = ProcessedDataset()
        self._records: list[ProcessedSegmentRecord] = []
        self._record_counter: int = 0
        self._include_subfolders = True  # always recursive
        self._selected_record_id: Optional[str] = None
        self._norm_output_root: Optional[str] = None
        self._threshold_thread: Optional[QThread] = None
        self._threshold_worker: Optional[_ThresholdWorker] = None
        self._save_path: Optional[str] = None

        self._build_ui()

        # Compatibility references for existing handler code
        self.table = self.dataset_panel.table
        self.lbl_counts = self.dataset_panel.lbl_counts
        self.btn_add_folder = self.dataset_panel.btn_add_folder
        self.btn_add_files = self.dataset_panel.btn_add_files
        self.btn_remove = self.dataset_panel.btn_remove
        self.btn_clear = self.dataset_panel.btn_clear
        self.btn_reload = self.dataset_panel.btn_reload
        # subfolders always included recursively
        self.btn_open_norm_output = self.dataset_panel.btn_open_output
        self.txt_norm_output = self.dataset_panel.txt_output
        self.tab_widget = self.workspace.tab_widget
        self.lbl_before_preview = self.workspace.preview.preview_panel.viewer
        self.lbl_after_preview = self.workspace.preview.preview_panel.viewer
        self.bc_panel = self.workspace.bc_panel
        self.norm_panel = self.workspace.norm_panel
        self.threshold_panel = self.workspace.threshold_panel
        self.meta_group = self.workspace.meta_tab.meta_group
        self.lbl_meta_rat = self.workspace.meta_tab.lbl_rat
        self.lbl_meta_group = self.workspace.meta_tab.lbl_group
        self.lbl_meta_sex = self.workspace.meta_tab.lbl_sex
        self.lbl_meta_atlas = self.workspace.meta_tab.lbl_atlas
        self.lbl_meta_slice = self.workspace.meta_tab.lbl_slice
        self.lbl_meta_hemisphere = self.workspace.meta_tab.lbl_hemisphere
        self.lbl_meta_segment = self.workspace.meta_tab.lbl_segment
        self.lbl_meta_file = self.workspace.meta_tab.lbl_file
        self.lbl_meta_size = self.workspace.meta_tab.lbl_size
        self.lbl_meta_dtype = self.workspace.meta_tab.lbl_dtype
        self.lbl_meta_valid = self.workspace.meta_tab.lbl_valid
        self.lbl_meta_warnings = self.workspace.meta_tab.lbl_warnings
        self.lbl_meta_save_path = self.workspace.meta_tab.lbl_save_path
        self.btn_meta_set_save_path = self.workspace.meta_tab.btn_set_save_path

        self.btn_meta_set_save_path.clicked.connect(self._on_set_save_path)

        self._init_threshold_worker()
        self.destroyed.connect(self._stop_threshold_worker)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Dataset panel (left side)
        self.dataset_panel = ImageProcessingDatasetPanel(TABLE_COLUMNS)
        self.dataset_panel.setMinimumWidth(200)
        self.dataset_panel.setMaximumWidth(400)

        # Workspace (right side)
        self.workspace = ImageProcessingWorkspace()

        # Horizontal splitter
        self._main_splitter = QSplitter(Qt.Horizontal)
        self._main_splitter.addWidget(self.dataset_panel)
        self._main_splitter.addWidget(self.workspace)
        self._main_splitter.setSizes([220, 780])
        self._main_splitter.setHandleWidth(3)
        self._main_splitter.setChildrenCollapsible(False)
        root.addWidget(self._main_splitter, 1)

        # Connections: dataset panel -> page handlers
        dp = self.dataset_panel
        dp.back_to_main_requested.connect(self.back_to_main_requested.emit)
        dp.add_folder_requested.connect(self._on_add_folder)
        dp.add_files_requested.connect(self._on_add_files)
        dp.remove_requested.connect(self._on_remove_selected)
        dp.clear_requested.connect(self._on_clear_dataset)
        dp.reload_requested.connect(self._on_reload)
        dp.selection_changed.connect(self._on_selection_changed)
        dp.cell_changed.connect(self._on_cell_changed)
        dp.open_output_requested.connect(self._on_open_norm_output)

        # Connections: workspace panels -> page handlers
        bc = self.workspace.bc_panel
        bc.preview_requested.connect(self._on_bc_preview)
        bc.apply_all_requested.connect(self._on_bc_apply_all)
        bc.reset_requested.connect(self._on_bc_reset)

        np = self.workspace.norm_panel
        np.preview_requested.connect(self._on_norm_preview)
        np.apply_all_requested.connect(self._on_norm_apply_all)
        np.reset_requested.connect(self._on_norm_reset)

        tp = self.workspace.threshold_panel
        tp.preview_requested.connect(self._on_threshold_preview)
        tp.apply_all_requested.connect(self._on_threshold_apply_all)
        tp.reset_requested.connect(self._on_threshold_reset)
        tp.btn_open_folder.clicked.connect(self._on_open_threshold_folder)

    # ------------------------------------------------------------------
    # Adding data
    # ------------------------------------------------------------------

    def _on_add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Export Folder"
        )
        if not folder:
            return
        self._load_folder(folder)
        self._update_table()
        self._update_counts()
        self._update_norm_reference_list()
        self._select_first_valid()

    def _on_add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Segment Files",
            "",
            "Image files (*.tif *.tiff *.png);;All files (*)",
        )
        if not paths:
            return
        self._load_files(paths)
        self._update_table()
        self._update_counts()
        self._update_norm_reference_list()
        self._select_first_valid()

    def _load_folder(self, folder: str) -> None:
        discovery = FileDiscoveryService.discover(
            [folder], self._include_subfolders
        )
        pairs = CropMaskPairingService.pair_all(
            discovery.crop_files, discovery.mask_files
        )

        folder_meta = MetadataLoadingService.load_segments_json(folder)
        new_records: list[ProcessedSegmentRecord] = []

        for crop_path, mask_path in pairs:
            record = self._build_record(
                crop_path, mask_path, folder, folder_meta
            )
            new_records.append(record)

        if folder not in self._dataset.source_folders:
            self._dataset.source_folders.append(folder)

        for r in new_records:
            self._add_record(r)

    def _load_files(self, paths: list[str]) -> None:
        for path in paths:
            ext = os.path.splitext(path)[1].lower()
            if ext in (".tif", ".tiff", ".png"):
                record = self._build_record(
                    path, None, os.path.dirname(path), None
                )
                self._add_record(record)

    def _build_record(
        self,
        crop_path: str,
        mask_path: Optional[str],
        folder: str,
        folder_meta: Optional[dict],
    ) -> ProcessedSegmentRecord:
        ext = os.path.splitext(crop_path)[1].lower()
        is_png = ext == ".png"
        img_dtype = ""
        width = 0
        height = 0
        try:
            arr = PreviewService.load_array(crop_path)
            if arr.ndim >= 2:
                height, width = arr.shape[:2]
            img_dtype = str(arr.dtype) if arr.size > 0 else ""
        except Exception:
            pass

        if mask_path is None:
            mask_stem = f"{_stem(crop_path)}_mask"
            mask_dir = os.path.dirname(crop_path)
            for ext_candidate in (".tif", ".tiff"):
                candidate = os.path.join(mask_dir, mask_stem + ext_candidate)
                if os.path.isfile(candidate):
                    mask_path = candidate
                    break

        file_role = self._classify_file_role(crop_path)

        record = ProcessedSegmentRecord(
            record_id=f"record_{self._record_counter}",
            image_path=crop_path,
            mask_path=mask_path,
            width=width,
            height=height,
            dtype=img_dtype,
            file_role=file_role,
        )

        self._record_counter += 1

        if folder_meta:
            meta = MetadataLoadingService.find_metadata_for_crop(
                crop_path, folder
            )
            record.rat_id = meta.get("rat_id", "")
            record.experimental_group = meta.get("experimental_group", "")
            record.sex = meta.get("sex", "")
            record.atlas_coordinate = meta.get("atlas_coordinate", "")
            record.slice_id = meta.get("slice_id", "")
            record.hemisphere = meta.get("hemisphere", "")
            record.segment_name = meta.get("segment_name", "")
            record.source_tiff = meta.get("source_tiff", "")

        if not record.segment_name:
            folder_meta2 = MetadataLoadingService.parse_folder_structure(
                crop_path
            )
            for k, v in folder_meta2.items():
                if not getattr(record, k, ""):
                    setattr(record, k, v)

        if not record.segment_name:
            fn_meta = MetadataLoadingService.parse_filename(crop_path)
            record.segment_name = fn_meta.get("segment_name", "")

        if not record.segment_name:
            stem = _stem(crop_path)
            record.segment_name = stem

        DatasetValidationService.validate_record(record)

        record.valid = len(record.warnings) == 0

        dup_ids = DuplicateDetectionService.find_duplicate_record_ids(
            self._records + [record]
        )
        if record.record_id in dup_ids:
            record.warnings.append("Duplicate image file")
            record.valid = False

        meta_issues = DatasetValidationService.check_metadata_complete(
            record
        )
        if meta_issues:
            record.warnings.extend(meta_issues)

        return record

    @staticmethod
    def _classify_file_role(path: str) -> FileRole:
        basename = os.path.basename(path)
        stem, ext = os.path.splitext(basename)
        ext_lower = ext.lower()
        stem_lower = stem.lower()

        if stem_lower.endswith("_mask"):
            return FileRole.ANATOMICAL_MASK
        if ext_lower == ".png" and stem_lower.endswith("_preview"):
            return FileRole.PREVIEW
        if ext_lower == ".png" and stem_lower.endswith("_overlay"):
            return FileRole.OVERLAY
        if stem_lower.endswith("_normalized"):
            return FileRole.NORMALIZED_OUTPUT
        if stem_lower.endswith("_corrected"):
            return FileRole.BACKGROUND_CORRECTED_OUTPUT
        return FileRole.SCIENTIFIC_SEGMENT

    def _add_record(self, record: ProcessedSegmentRecord) -> None:
        self._records.append(record)
        btn = self.btn_remove
        btn.setEnabled(len(self._records) > 0)
        self.btn_clear.setEnabled(len(self._records) > 0)
        self.btn_reload.setEnabled(len(self._records) > 0)

    # ------------------------------------------------------------------
    # Table
    # ------------------------------------------------------------------

    def _update_table(self) -> None:
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self._records))
        self.table.blockSignals(True)

        for row, rec in enumerate(self._records):
            self._set_table_row(row, rec)

        self.table.blockSignals(False)
        self.table.setSortingEnabled(True)

    def _set_table_row(
        self, row: int, rec: ProcessedSegmentRecord
    ) -> None:
        include_item = QTableWidgetItem()
        include_item.setFlags(
            Qt.ItemIsUserCheckable
            | Qt.ItemIsEnabled
            | Qt.ItemIsSelectable
        )
        include_item.setCheckState(
            Qt.Checked if rec.valid else Qt.Unchecked
        )
        self.table.setItem(row, 0, include_item)

        items = [
            QTableWidgetItem(rec.rat_id),
            QTableWidgetItem(rec.experimental_group),
            QTableWidgetItem(rec.sex),
            QTableWidgetItem(rec.atlas_coordinate),
            QTableWidgetItem(rec.slice_id),
            QTableWidgetItem(rec.segment_name),
            QTableWidgetItem(os.path.basename(rec.image_path)),
            QTableWidgetItem(
                os.path.basename(rec.mask_path) if rec.mask_path else ""
            ),
            QTableWidgetItem(str(rec.width)),
            QTableWidgetItem(str(rec.height)),
            QTableWidgetItem(rec.dtype),
            QTableWidgetItem(
                ", ".join(rec.warnings) if rec.warnings else "OK"
            ),
        ]

        for col, item in enumerate(items, start=1):
            item.setFlags(
                item.flags() & ~Qt.ItemIsEditable
            )
            self.table.setItem(row, col, item)

        if not rec.valid:
            color = QColor(255, 230, 230)
            for col in range(self.table.columnCount()):
                cell = self.table.item(row, col)
                if cell:
                    cell.setBackground(color)

    def _on_cell_changed(self, row: int, col: int) -> None:
        if col != 0:
            return
        if row < 0 or row >= len(self._records):
            return
        item = self.table.item(row, 0)
        if item is None:
            return

    def _on_selection_changed(self) -> None:
        rows = set()
        for idx in self.table.selectedIndexes():
            rows.add(idx.row())
        if not rows:
            self._clear_previews()
            self._clear_metadata()
            self._update_save_buttons()
            return
        row = sorted(rows)[0]
        if row < 0 or row >= len(self._records):
            return
        rec = self._records[row]
        self._selected_record_id = rec.record_id
        self._update_previews(rec)
        self._update_metadata(rec)
        self._update_save_buttons()

    # ------------------------------------------------------------------
    # Previews
    # ------------------------------------------------------------------

    def _update_previews(self, record: ProcessedSegmentRecord) -> None:
        self._show_before_preview(record.image_path)
        self.workspace.preview.set_after(None)

    def _show_before_preview(self, path: str) -> None:
        try:
            arr = PreviewService.load_array(path)
            self.workspace.preview.set_before(arr, path)
        except Exception:
            self.workspace.preview.set_before(None)

    def show_after_preview(self, arr: np.ndarray) -> None:
        self.workspace.preview.set_after(arr)

    def _clear_previews(self) -> None:
        self.workspace.preview.clear()

    @staticmethod
    def _ensure_2d(arr: np.ndarray) -> np.ndarray:
        """Convert a multi-channel image to 2D grayscale for processing."""
        if arr.ndim == 2:
            return arr
        if arr.ndim == 3:
            if arr.shape[2] >= 3:
                return arr[:, :, :3].max(axis=2)
            return arr[:, :, 0]
        return arr

    # ------------------------------------------------------------------
    # Metadata panel
    # ------------------------------------------------------------------

    def _update_metadata(
        self, record: ProcessedSegmentRecord
    ) -> None:
        self.lbl_meta_rat.setText(f"Rat ID: {record.rat_id or '--'}")
        self.lbl_meta_group.setText(
            f"Group: {record.experimental_group or '--'}"
        )
        self.lbl_meta_sex.setText(f"Sex: {record.sex or '--'}")
        self.lbl_meta_atlas.setText(
            f"Atlas Coordinate: {record.atlas_coordinate or '--'}"
        )
        self.lbl_meta_slice.setText(
            f"Slice ID: {record.slice_id or '--'}"
        )
        self.lbl_meta_hemisphere.setText(
            f"Hemisphere: {record.hemisphere or '--'}"
        )
        self.lbl_meta_segment.setText(
            f"Segment Name: {record.segment_name or '--'}"
        )
        self.lbl_meta_file.setText(
            f"File: {os.path.basename(record.image_path) if record.image_path else '--'}"
        )
        self.lbl_meta_size.setText(
            f"Size: {record.width}\u00d7{record.height}"
        )
        self.lbl_meta_dtype.setText(f"Dtype: {record.dtype or '--'}")
        self.lbl_meta_valid.setText(
            f"Valid: {'Yes' if record.valid else 'No'}"
        )
        if record.warnings:
            self.lbl_meta_warnings.setText(
                f"Warnings: {'; '.join(record.warnings)}"
            )
            self.lbl_meta_warnings.setStyleSheet("color: #c44;")
        else:
            self.lbl_meta_warnings.setText("Warnings: None")
            self.lbl_meta_warnings.setStyleSheet("color: #4a4;")

    def _clear_metadata(self) -> None:
        self.lbl_meta_rat.setText("Rat ID: --")
        self.lbl_meta_group.setText("Group: --")
        self.lbl_meta_sex.setText("Sex: --")
        self.lbl_meta_atlas.setText("Atlas Coordinate: --")
        self.lbl_meta_slice.setText("Slice ID: --")
        self.lbl_meta_hemisphere.setText("Hemisphere: --")
        self.lbl_meta_segment.setText("Segment Name: --")
        self.lbl_meta_file.setText("File: --")
        self.lbl_meta_size.setText("Size: --")
        self.lbl_meta_dtype.setText("Dtype: --")
        self.lbl_meta_valid.setText("Valid: --")
        self.lbl_meta_warnings.setText("Warnings: --")
        self.lbl_meta_warnings.setStyleSheet("")

    def _on_set_save_path(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Save Folder")
        if not folder:
            return
        proc_dir = os.path.join(folder, "Processed")
        os.makedirs(proc_dir, exist_ok=True)
        self._save_path = folder
        self.lbl_meta_save_path.setText(f"Save Path: {folder}")
        # Update norm output display to point at Processed
        self.txt_norm_output.setText(proc_dir)
        self.txt_norm_output.setToolTip(proc_dir)
        self.btn_open_norm_output.setEnabled(True)

    def _processed_dir(self) -> str:
        """Return the single Processed folder path."""
        return os.path.join(self._save_path or "", "Processed")

    def _processed_path(self, record: ProcessedSegmentRecord, suffix: str) -> str:
        """Build a flat path in the Processed folder: <seg>_<coord>_<hemi>_<suffix>"""
        seg = record.segment_name or "unknown"
        coord = record.atlas_coordinate or "unknown"
        hemi = record.hemisphere or "X"
        return os.path.join(self._processed_dir(), f"{seg}_{coord}_{hemi}_{suffix}")

    # ------------------------------------------------------------------
    # Counts
    # ------------------------------------------------------------------

    def _update_counts(self) -> None:
        if not self._records:
            self.lbl_counts.setText(
                "Folders: 0 | Images: 0 | Valid: 0 "
                "| Invalid: 0 | Rats: 0 | Segments: 0"
            )
            return
        ds = ProcessedDataset(records=self._records)
        self.lbl_counts.setText(
            f"Folders: {len(self._dataset.source_folders)} "
            f"| Images: {len(self._records)} "
            f"| Valid: {ds.valid_count} "
            f"| Invalid: {ds.invalid_count} "
            f"| Rats: {len(ds.unique_rats)} "
            f"| Segments: {len(ds.unique_segment_names)}"
        )

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _select_first_valid(self) -> None:
        for i, rec in enumerate(self._records):
            if rec.valid:
                self.table.selectRow(i)
                return

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_remove_selected(self) -> None:
        rows = sorted(
            set(idx.row() for idx in self.table.selectedIndexes()),
            reverse=True,
        )
        for row in rows:
            if row < len(self._records):
                del self._records[row]
        self._update_table()
        self._update_counts()
        self._clear_previews()
        self._clear_metadata()
        self._update_norm_reference_list()
        self._update_buttons()

    def _on_clear_dataset(self) -> None:
        if not self._records:
            return
        reply = QMessageBox.question(
            self,
            "Clear Dataset",
            "Remove all records from the dataset?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.No:
            return
        self._records.clear()
        self._dataset.source_folders.clear()
        self._record_counter = 0
        self._selected_record_id = None
        self._update_table()
        self._update_counts()
        self._clear_previews()
        self._clear_metadata()
        self._update_norm_reference_list()
        self._update_buttons()

    def _on_reload(self) -> None:
        folders = list(self._dataset.source_folders)
        self._records.clear()
        self._record_counter = 0
        self._selected_record_id = None
        self._dataset.source_folders.clear()
        for folder in folders:
            self._load_folder(folder)
        self._update_table()
        self._update_counts()
        self._update_norm_reference_list()
        self._select_first_valid()
        self._update_buttons()

    def _update_buttons(self) -> None:
        has_records = len(self._records) > 0
        self.btn_remove.setEnabled(has_records)
        self.btn_clear.setEnabled(has_records)
        self.btn_reload.setEnabled(has_records)
        self._update_norm_reference_list()
        self._update_save_buttons()

    def _update_save_buttons(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Background correction
    # ------------------------------------------------------------------

    def _get_selected_record(
        self,
    ) -> Optional[ProcessedSegmentRecord]:
        rows = set(
            idx.row() for idx in self.table.selectedIndexes()
        )
        if not rows:
            return None
        row = sorted(rows)[0]
        if row < 0 or row >= len(self._records):
            return None
        return self._records[row]

    def _get_included_records(self) -> list[ProcessedSegmentRecord]:
        return [
            r for r in self._records
            if r.valid and r.file_role == FileRole.SCIENTIFIC_SEGMENT
        ]

    def _load_image_and_mask(
        self, rec: ProcessedSegmentRecord
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        image: Optional[np.ndarray] = None
        mask: Optional[np.ndarray] = None
        try:
            if rec.image_path:
                image = PreviewService.load_array(rec.image_path)
        except Exception:
            pass
        try:
            if rec.mask_path:
                mask = PreviewService.load_array(rec.mask_path)
        except Exception:
            pass
        return image, mask

    def _prepare_image_for_norm(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        channel: ChannelSelection = ChannelSelection.GRAYSCALE,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if image.ndim == 2:
            return image, mask

        if image.ndim == 3:
            if image.shape[2] == 1:
                return image[:, :, 0], mask

            from arb.services.channel_extraction_service import (
                ChannelExtractionService,
            )

            nc = image.shape[2]
            if nc >= 4:
                alpha = image[:, :, 3].astype(bool, copy=False)
                effective_mask = (
                    (mask.astype(bool, copy=False) & alpha)
                    if mask is not None else alpha
                )
                intensity = ChannelExtractionService.extract(
                    image[:, :, :3].astype(np.float64, copy=False),
                    ChannelSelection.GRAYSCALE,
                )
                logger.info(
                    "RGBA norm input: extracted grayscale from RGB, "
                    "alpha+mask combined: %d valid pixels",
                    int(effective_mask.sum()),
                )
                return intensity, effective_mask

            intensity = ChannelExtractionService.extract(
                image.astype(np.float64, copy=False),
                channel,
            )
            logger.info(
                "Multichannel norm input: shape=%s channel=%s -> %s",
                image.shape, channel.value, intensity.shape,
            )
            return intensity, mask

        logger.warning(
            "Cannot prepare %dD array for normalization: shape=%s",
            image.ndim, image.shape,
        )
        return None, None

    def _on_bc_preview(self) -> None:
        rec = self._get_selected_record()
        if rec is None:
            return
        config = self.bc_panel.config
        image, mask = self._load_image_and_mask(rec)
        if image is None:
            return

        service = self.bc_panel.correction_service
        result = service.process_single(
            rec.record_id, image, mask, config
        )

        if result.status == "failed":
            QMessageBox.warning(
                self, "Preview Error", result.error or "Unknown error"
            )
            return

        # Show before (channel image), after (corrected), bg estimate
        channel_img = image.astype(np.float64, copy=False)
        if image.ndim == 3:
            from arb.services.channel_extraction_service import (
                ChannelExtractionService,
            )

            channel_img = ChannelExtractionService.extract(
                image, config.channel
            )

        after = result.corrected_array

        self.workspace.preview.set_before(
            channel_img, f"Channel: {config.channel.value}"
        )
        self.show_after_preview(after)

    def _on_bc_apply_selected(self) -> None:
        rec = self._get_selected_record()
        if rec is None:
            QMessageBox.warning(
                self, "No Selection", "Select a record first."
            )
            return
        self._apply_bc_to_records([rec])

    def _on_bc_apply_all(self) -> None:
        self._on_bc_apply_included()

    def _on_bc_apply_included(self) -> None:
        records = self._get_included_records()
        if not records:
            QMessageBox.warning(
                self,
                "No Records",
                "No valid (included) records to process.",
            )
            return
        self._apply_bc_to_records(records)

    def _apply_bc_to_records(
        self, records: list[ProcessedSegmentRecord]
    ) -> None:
        config = self.bc_panel.config
        service = self.bc_panel.correction_service
        service.reset()

        batch_input = []
        record_map: dict[str, ProcessedSegmentRecord] = {}
        for rec in records:
            image, mask = self._load_image_and_mask(rec)
            if image is None:
                continue
            batch_input.append((rec.record_id, image, mask))
            record_map[rec.record_id] = rec

        if not batch_input:
            QMessageBox.warning(
                self,
                "No Images",
                "Could not load images for any selected records.",
            )
            return

        self.bc_panel.show_progress(True)

        def progress(current: int, total: int, rid: str) -> None:
            self.bc_panel.set_progress(current, total, rid)
            QGuiApplication.processEvents()

        results = service.process_batch(
            batch_input, config, progress_callback=progress
        )

        self.bc_panel.hide_progress()

        from arb.services.tiff_writing_service import TiffWritingService

        if not self._save_path:
            QMessageBox.warning(
                self, "No Save Path",
                "Please set a save path in the Metadata tab first.",
            )
            return

        saved_count = 0
        failed_saves: list[str] = []
        for result in results:
            if result.status != "completed":
                continue
            rec = record_map.get(result.record_id)
            if rec is None or result.corrected_array is None:
                continue
            suffix = f"BGCorrected_{config.method.value}.tif"
            corrected_path = self._processed_path(rec, suffix)
            os.makedirs(self._processed_dir(), exist_ok=True)
            try:
                TiffWritingService.write_float32_tiff(corrected_path, result.corrected_array)
                saved_count += 1
            except Exception:
                logger.exception("Save failed for %s", result.record_id)
                failed_saves.append(result.record_id)

        total_bc = len(results)
        msg = f"{saved_count}/{total_bc} record(s) saved."
        if failed_saves:
            msg += f" Failed: {len(failed_saves)}"
        QMessageBox.information(self, "Background Correction", msg)

    def _on_bc_reset(self) -> None:
        self.bc_panel.correction_service.reset()
        self.bc_panel.clear_previews()
        self.bc_panel.hide_progress()

    # ------------------------------------------------------------------
    # Axon thresholding
    # ------------------------------------------------------------------

    def _load_normalized_image(
        self, rec: ProcessedSegmentRecord
    ) -> Optional[np.ndarray]:
        """Load the normalized float32 TIFF from the flat Processed folder,
        falling back to the original image path."""
        if self._save_path:
            seg = rec.segment_name or "unknown"
            coord = rec.atlas_coordinate or "unknown"
            hemi = rec.hemisphere or "X"
            proc_dir = self._processed_dir()
            if os.path.isdir(proc_dir):
                for fname in os.listdir(proc_dir):
                    if fname.startswith(f"{seg}_{coord}_{hemi}_") and "Normalized" in fname and fname.endswith(".tif"):
                        path = os.path.join(proc_dir, fname)
                        try:
                            return PreviewService.load_array(path)
                        except Exception:
                            continue
        # Fallback: load from original record path and convert to float64
        if rec.image_path:
            try:
                arr = PreviewService.load_array(rec.image_path)
                if arr.dtype != np.float64:
                    arr = arr.astype(np.float64)
                return arr
            except Exception:
                pass
        return None

    def _find_normalized_segment_records(self) -> list[ProcessedSegmentRecord]:
        """Return scientific segment records that have a normalized TIFF available."""
        result: list[ProcessedSegmentRecord] = []
        for rec in self._records:
            if not rec.valid or rec.file_role != FileRole.SCIENTIFIC_SEGMENT:
                continue
            if self._save_path:
                seg = rec.segment_name or "unknown"
                coord = rec.atlas_coordinate or "unknown"
                hemi = rec.hemisphere or "X"
                proc_dir = self._processed_dir()
                found = False
                if os.path.isdir(proc_dir):
                    for fname in os.listdir(proc_dir):
                        if fname.startswith(f"{seg}_{coord}_{hemi}_") and "Normalized" in fname and fname.endswith(".tif"):
                            found = True
                            break
                if not found:
                    continue
            result.append(rec)
        return result

    def _detect_threshold_output_root(self) -> Optional[str]:
        """Return the save path as the thresholding base."""
        return self._save_path

    def _build_threshold_overlay(
        self, norm_img: np.ndarray, cleaned: np.ndarray
    ) -> np.ndarray:
        """Create an RGB overlay of the mask over the normalized image."""
        norm_display = PreviewService.normalize_for_display(norm_img)
        if norm_display.ndim == 2:
            overlay = np.stack([norm_display] * 3, axis=-1).astype(np.float64)
        else:
            overlay = norm_display.astype(np.float64)
        # Green overlay on mask pixels
        mask_bool = cleaned > 0
        overlay[mask_bool, 1] = overlay[mask_bool, 1] * 0.5 + 200
        overlay[mask_bool, 0] = overlay[mask_bool, 0] * 0.3
        overlay[mask_bool, 2] = overlay[mask_bool, 2] * 0.3
        return np.clip(overlay, 0, 255).astype(np.uint8)

    def _threshold_output_folder(self, config) -> str:
        """Use the save path as the thresholding base (files go in Processed subfolder)."""
        return self._save_path or "detections"

    def _init_threshold_worker(self) -> None:
        """Create a persistent background thread + worker for thresholding."""
        thread = QThread(self)
        worker = _ThresholdWorker()
        worker.moveToThread(thread)
        thread.finished.connect(worker.deleteLater)
        self._threshold_thread = thread
        self._threshold_worker = worker
        thread.start()

    def _ensure_threshold_worker(self) -> _ThresholdWorker:
        """Return the persistent threshold worker (thread is always running)."""
        assert self._threshold_worker is not None
        return self._threshold_worker

    def _stop_threshold_worker(self) -> None:
        """Stop the persistent threshold thread. Called on page destruction."""
        if self._threshold_thread is not None and self._threshold_thread.isRunning():
            if self._threshold_worker is not None:
                self._threshold_worker.cancel()
            self._threshold_thread.quit()
            self._threshold_thread.wait(5000)

    def _handle_threshold_preview_result(self, result: object, image: np.ndarray,
                                            mask: Optional[np.ndarray]) -> None:
        config = self.threshold_panel.config
        if result.status == "failed":
            QMessageBox.warning(
                self, "Detection Error",
                f"Record {result.record_id}: {result.error}"
            )
            return

        overlay = self._build_threshold_overlay(image, result.cleaned_mask)

        qc_lines = ["Pipeline: Structure-Aware Axon Detection"]
        qc_lines.append(f"Ridge: {config.ridge_method.value}  scales={config.ridge_scales}")
        qc_lines.append(f"Denoise sigma: {config.denoise_sigma}")
        qc_lines.append(f"Tensor sigma: {config.tensor_sigma}  coherence sigma: {config.coherence_sigma}")
        qc_lines.append(f"Score threshold: {config.observed_score_threshold}")
        if result.warnings:
            qc_lines.append(f"Warnings: {'; '.join(result.warnings)}")

        ridge = getattr(result, 'ridge_response', None)
        best_scale = getattr(result, 'best_scale_map', None)
        orientation = getattr(result, 'orientation_map', None)
        coherence = getattr(result, 'coherence_map', None)
        score = getattr(result, 'observed_score_map', None)
        fragments = getattr(result, 'observed_fragment_mask', None)
        accepted_axons = getattr(result, 'accepted_axon_mask', None)
        rejected_components = getattr(result, 'rejected_component_mask', None)
        skeleton = getattr(result, 'skeleton_map', None)
        bridge_candidates = getattr(result, 'bridge_candidate_map', None)
        accepted_bridges = getattr(result, 'accepted_bridge_mask', None)
        rejected_bridges = getattr(result, 'rejected_bridge_mask', None)
        accepted_puncta = getattr(result, 'accepted_puncta_mask', None)
        rejected_puncta = getattr(result, 'rejected_puncta_mask', None)
        combined_raw = getattr(result, 'combined_raw_mask', None)
        cleaned = getattr(result, 'cleaned_mask', None)

        self.workspace.preview.set_diagnostic_maps(
            overlay=overlay,
            ridge=ridge,
            best_scale=best_scale,
            orientation=orientation,
            coherence=coherence,
            score=score,
            fragments=fragments,
            accepted_axons=accepted_axons,
            rejected_components=rejected_components,
            skeleton=skeleton,
            bridge_candidates=bridge_candidates,
            accepted_bridges=accepted_bridges,
            rejected_bridges=rejected_bridges,
            accepted_puncta=accepted_puncta,
            rejected_puncta=rejected_puncta,
            combined_raw=combined_raw,
            cleaned=cleaned,
        )
        self.workspace.preview.set_before(image, "Normalized input")
        self.workspace.preview.set_after(overlay, "Detection overlay")

        self.threshold_panel.show_preview(
            normalized=image,
            result_data=score,
            subtitle=f"Score: Ridge\u00d7Coherence",
        )
        self.show_after_preview(overlay)
        self.threshold_panel._controls.set_qc_text("\n".join(qc_lines))

    @Slot(object, object, object)
    def _on_preview_done(self, result: object, image: np.ndarray,
                           mask: Optional[np.ndarray]) -> None:
        self.threshold_panel.set_preview_busy(False)
        self._handle_threshold_preview_result(result, image, mask)

    @Slot(str)
    def _on_preview_error(self, msg: str) -> None:
        self.threshold_panel.set_preview_busy(False)
        QMessageBox.warning(self, "Error", msg)

    def _on_threshold_preview(self) -> None:
        rec = self._get_selected_record()
        if rec is None:
            QMessageBox.warning(self, "No Selection", "Select a record first.")
            return

        image = self._load_normalized_image(rec)
        if image is None:
            QMessageBox.warning(self, "No Image", "Could not load normalized image.")
            return
        image = self._ensure_2d(image)

        mask = None
        try:
            if rec.mask_path:
                mask = PreviewService.load_array(rec.mask_path)
        except Exception:
            pass

        config = self.threshold_panel.config

        self.threshold_panel.set_normalized_data(image, mask)

        worker = self._ensure_threshold_worker()
        self._threshold_preview_connected = getattr(self, '_threshold_preview_connected', False)
        if not self._threshold_preview_connected:
            worker.preview_done.connect(self._on_preview_done)
            worker.error.connect(self._on_preview_error)
            self._threshold_preview_connected = True
        self.threshold_panel.set_preview_busy(True)
        worker.process_preview.emit(rec.record_id, image, mask, config)

    def _on_threshold_apply_selected(self) -> None:
        rec = self._selected_normalized_record()
        if rec is None:
            QMessageBox.warning(
                self, "No Selection",
                "Select a segment record to threshold.",
            )
            return
        image = self._load_normalized_image(rec)
        if image is None:
            QMessageBox.warning(
                self, "Load Error",
                f"Could not load image for {rec.record_id}.",
            )
            return
        image = self._ensure_2d(image)
        mask = None
        try:
            if rec.mask_path:
                mask = PreviewService.load_array(rec.mask_path)
        except Exception:
            pass
        config = self.threshold_panel.config
        action_folder = self._threshold_output_folder(config)
        self.threshold_panel.set_result_folder(action_folder)
        try:
            result = self.threshold_panel.detection_service.process_single(
                rec.record_id, image, mask, config,
            )
            if result.status != "completed":
                QMessageBox.warning(
                    self, "Detection Error",
                    f"{rec.record_id}: {result.error}",
                )
                return
            self._save_threshold_result(rec, result, action_folder, config)
            QMessageBox.information(
                self, "Saved",
                f"Detection result saved to:\n{action_folder}",
            )
        except Exception as exc:
            QMessageBox.warning(
                self, "Error",
                f"Detection failed: {exc}",
            )

    def _on_threshold_apply_all(self) -> None:
        records = self._find_normalized_segment_records()
        if not records:
            QMessageBox.warning(
                self, "No Records",
                "No normalized segment records found. "
                "Apply normalization first, or load a dataset with "
                "pre-existing normalization results.",
            )
            return

        config = self.threshold_panel.config

        action_folder = self._threshold_output_folder(config)
        self.threshold_panel.set_result_folder(action_folder)

        reply = QMessageBox.question(
            self, "Confirm Detection",
            f"Run structure-aware axon detection on {len(records)} segment(s) "
            f"and save results?\n\nResults folder:\n{action_folder}",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        all_inputs: list[tuple[str, np.ndarray, Optional[np.ndarray]]] = []
        record_map: dict[str, ProcessedSegmentRecord] = {}
        load_errors: list[tuple[str, str]] = []

        for rec in records:
            image = self._load_normalized_image(rec)
            if image is None:
                load_errors.append((rec.record_id, "Could not load image"))
                continue
            image = self._ensure_2d(image)
            mask = None
            try:
                if rec.mask_path:
                    mask = PreviewService.load_array(rec.mask_path)
            except Exception:
                pass
            all_inputs.append((rec.record_id, image, mask))
            record_map[rec.record_id] = rec

        if not all_inputs:
            QMessageBox.warning(
                self, "No Data",
                "Could not load any valid images for detection.",
            )
            return

        self.threshold_panel.show_progress(True)

        self._batch_records = records
        self._batch_inputs = all_inputs
        self._batch_config = config
        self._batch_record_map = record_map
        self._batch_load_errors = load_errors
        self._batch_action_folder = action_folder

        worker = self._ensure_threshold_worker()
        self._threshold_batch_connected = getattr(self, '_threshold_batch_connected', False)
        if not self._threshold_batch_connected:
            worker.progress.connect(
                lambda cur, total, rid: (
                    self.threshold_panel.set_progress(cur, total, rid),
                    QGuiApplication.processEvents(),
                )[0]
            )
            worker.batch_done.connect(self._on_threshold_batch_finished)
            worker.error.connect(
                lambda msg: QMessageBox.warning(self, "Batch Error", msg)
            )
            self._threshold_batch_connected = True
        worker.process_batch.emit(all_inputs, config)

    def _on_threshold_batch_finished(self, results: list) -> None:
        self.threshold_panel.hide_progress()
        successful: list[str] = []
        failed_list: list[str] = []
        result_map: dict[str, object] = {}

        for rid, result in results:
            if result.status != "completed":
                failed_list.append(rid)
                continue
            rec = self._batch_record_map.get(rid)
            if rec is None:
                failed_list.append(rid)
                continue
            try:
                self._save_threshold_result(rec, result, self._batch_action_folder,
                                            self._batch_config)
                successful.append(rid)
                result_map[rid] = result
            except Exception as exc:
                logger.exception("Save failed for %s", rid)
                failed_list.append(rid)
            QGuiApplication.processEvents()

        try:
            self._save_threshold_config(self._batch_config, self._batch_records,
                                         self._batch_action_folder,
                                         successful, failed_list)
            self._save_threshold_summary(successful, failed_list,
                                          self._batch_action_folder,
                                          self._batch_record_map,
                                          result_map=result_map)
        except Exception as exc:
            logger.exception("Failed to save threshold config/summary")

        msg_parts = [
            f"Detection complete.",
            f"Successful: {len(successful)}",
        ]
        if failed_list:
            msg_parts.append(f"Failed: {len(failed_list)}")
        if self._batch_load_errors:
            msg_parts.append(f"Load errors: {len(self._batch_load_errors)}")
        msg_parts.append(f"\nResults folder:\n{self._batch_action_folder}")

        if failed_list:
            QMessageBox.warning(self, "Detection Complete", "\n".join(msg_parts))
        else:
            QMessageBox.information(self, "Detection Complete", "\n".join(msg_parts))

    def _save_threshold_result(
        self,
        rec: ProcessedSegmentRecord,
        result,
        action_folder: str,
        config,
    ) -> None:
        import json
        from arb.services.tiff_writing_service import TiffWritingService
        from arb.services.png_writing_service import PngWritingService

        seg = rec.segment_name or "unknown"
        os.makedirs(self._processed_dir(), exist_ok=True)

        cleaned = getattr(result, 'cleaned_mask', None)
        if cleaned is None:
            logger.warning("No cleaned mask to save for %s", rec.record_id)
            return

        cleaned_path = self._processed_path(rec, f"{seg}_cleaned_mask.tif")
        TiffWritingService.write_mask_tiff(cleaned_path, cleaned)

        norm_img = self._load_normalized_image(rec)
        if norm_img is not None:
            overlay = self._build_threshold_overlay(norm_img, cleaned)
            overlay_path = self._processed_path(rec, f"{seg}_overlay.png")
            PngWritingService.write_preview(overlay_path, overlay)
        else:
            overlay_path = ""

        score_map = getattr(result, 'observed_score_map', None)
        if score_map is not None:
            score_path = self._processed_path(rec, f"{seg}_score.tif")
            TiffWritingService.write_float32_tiff(score_path, score_map)

        meta: dict = {
            "pipeline": "structure_aware_axon_detection",
            "source_normalized_tiff": rec.image_path or "",
            "source_anatomical_mask": rec.mask_path or "",
            "rat_id": rec.rat_id or "",
            "atlas_coordinate": rec.atlas_coordinate or "",
            "slice_id": rec.slice_id or "",
            "segment_name": rec.segment_name or "",
            "parameters": _config_to_params_sa(config),
            "cleaned_mask_path": cleaned_path,
            "overlay_path": overlay_path,
            "warnings": result.warnings,
            "processing_status": result.status,
        }
        from datetime import datetime, timezone
        meta["timestamp"] = datetime.now(timezone.utc).isoformat()
        meta["application_version"] = "0.1.0"

        meta_path = self._processed_path(rec, f"{seg}_detection.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)

    def _save_threshold_config(
        self,
        config,
        records: list[ProcessedSegmentRecord],
        action_folder: str,
        successful: list[str],
        failed: list[str],
    ) -> None:
        import json
        import uuid
        from datetime import datetime, timezone

        cfg = {
            "processing_run_id": str(uuid.uuid4()),
            "action_name": "structure_aware_detection",
            "save_path": self._save_path or "",
            "pipeline": "structure_aware_axon_detection",
            "parameters": _config_to_params_sa(config),
            "source_save_path": self._save_path or "",
            "number_of_source_segments": len(records),
            "successful_records": len(successful),
            "failed_records": len(failed),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "application_version": "0.1.0",
        }
        base = self._save_path or action_folder
        cfg_path = os.path.join(base, "detection_config.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2, default=str)

    def _save_threshold_summary(
        self,
        successful: list[str],
        failed: list[str],
        action_folder: str,
        record_map: dict[str, ProcessedSegmentRecord],
        result_map: Optional[dict] = None,
    ) -> None:
        import csv
        base = self._save_path or action_folder
        csv_path = os.path.join(base, "detection_summary.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "record_id", "rat_id", "atlas_coordinate", "slice_id",
                "segment_name", "source_normalized_tiff", "anatomical_mask_path",
                "cleaned_mask_path", "pipeline", "ridge_method",
                "score_threshold", "processing_status", "warning",
            ])
            for rid in successful + failed:
                rec = record_map.get(rid)
                if rec is None:
                    continue
                status = "completed" if rid in successful else "failed"
                result = (result_map or {}).get(rid)
                if result:
                    warning = "; ".join(result.warnings) if result.warnings else ""
                else:
                    warning = ""
                writer.writerow([
                    rid, rec.rat_id or "", rec.atlas_coordinate or "",
                    rec.slice_id or "", rec.segment_name or "",
                    rec.image_path or "", rec.mask_path or "", "",
                    "structure_aware_axon_detection", "", "", status, warning,
                ])

    def _on_threshold_reset(self) -> None:
        self.threshold_panel.clear_previews()
        self.workspace.preview.clear()
        self.threshold_panel.hide_progress()
        self.threshold_panel.clear_result_folder()

    def _on_open_threshold_folder(self) -> None:
        folder = self.threshold_panel.lbl_result_folder.text()
        if folder and os.path.isdir(folder):
            os.startfile(folder)

    # ------------------------------------------------------------------
    # Intensity normalisation
    # ------------------------------------------------------------------

    def _on_norm_preview(self) -> None:
        rec = self._get_selected_record()
        if rec is None:
            return

        if rec.file_role not in (
            FileRole.SCIENTIFIC_SEGMENT,
            FileRole.BACKGROUND_CORRECTED_OUTPUT,
        ):
            QMessageBox.warning(
                self,
                "Preview Error",
                f"Selected file is a '{rec.file_role.value}', not a "
                f"segment image. Only scientific segment crops can be "
                f"normalized. File: {os.path.basename(rec.image_path)}",
            )
            return

        config = self.norm_panel.config
        channel = config.channel

        image, mask = self._load_image_and_mask(rec)
        if image is None:
            QMessageBox.warning(
                self, "Preview Error",
                f"Could not load scientific image for record "
                f"{rec.record_id}: {rec.image_path}",
            )
            return

        intensity, norm_mask = self._prepare_image_for_norm(
            image, mask, channel=channel
        )
        if intensity is None:
            return

        source_name = os.path.basename(rec.image_path)
        logger.info(
            "Norm preview: record=%s input=%s raw_shape=%s intensity_shape=%s "
            "dtype=%s mask_shape=%s channel=%s method=%s",
            rec.record_id, source_name, image.shape, intensity.shape,
            intensity.dtype,
            norm_mask.shape if norm_mask is not None else "none",
            channel.value,
            config.method.value,
        )

        service = self.norm_panel.normalization_service

        try:
            # Collect all scientific records for dataset-wide references
            sci_records = self._get_scientific_records()
            all_inputs: list[tuple[str, np.ndarray, Optional[np.ndarray]]] = []
            for sr in sci_records:
                if sr.record_id == rec.record_id:
                    all_inputs.append((sr.record_id, intensity, norm_mask))
                else:
                    simg, smask = self._load_image_and_mask(sr)
                    if simg is not None:
                        sint, snorm_mask = self._prepare_image_for_norm(
                            simg, smask, channel=channel
                        )
                        if sint is not None:
                            all_inputs.append((sr.record_id, sint, snorm_mask))

            dataset_refs = service.compute_dataset_references(
                all_inputs, config
            )

            if config.method == NormalizationMethod.Z_SCORE:
                result = service.process_single(
                    rec.record_id, intensity, norm_mask, config,
                    dataset_refs=dataset_refs,
                )
            elif config.method == NormalizationMethod.ROBUST_PERCENTILE:
                group_recs = [(sr.record_id, sint, snorm_mask) for sr, sint, snorm_mask in
                              [(sr, *self._prepare_image_for_norm(*self._load_image_and_mask(sr) or (None, None), channel=channel))
                               for sr in sci_records] if sint is not None]
                lower_ref, upper_ref, _, _ = service._compute_group_references(
                    all_inputs, config
                )
                result = service.process_single(
                    rec.record_id, intensity, norm_mask, config,
                    lower_ref=lower_ref, upper_ref=upper_ref,
                )
            elif config.method in (
                NormalizationMethod.REFERENCE_MEDIAN,
                NormalizationMethod.REFERENCE_PERCENTILES,
                NormalizationMethod.HISTOGRAM_MATCHING,
            ):
                ref_id = config.reference_record_id
                ref_images: Optional[dict[str, tuple[np.ndarray, Optional[np.ndarray]]]] = None
                if ref_id:
                    ref_images = {}
                    for sr in sci_records:
                        if sr.record_id == ref_id:
                            simg, smask = self._load_image_and_mask(sr)
                            if simg is not None:
                                sint, snorm_mask = self._prepare_image_for_norm(simg, smask, channel=channel)
                                if sint is not None:
                                    ref_images[ref_id] = (sint, snorm_mask)
                            break
                lower_ref, upper_ref, ref_median, ref_hist = service._compute_group_references(
                    all_inputs, config, reference_images=ref_images
                )
                result = service.process_single(
                    rec.record_id, intensity, norm_mask, config,
                    lower_ref=lower_ref, upper_ref=upper_ref,
                    ref_median=ref_median, ref_histogram=ref_hist,
                )
            else:
                result = service.process_single(
                    rec.record_id, intensity, norm_mask, config
                )

            if result.status == "failed":
                QMessageBox.warning(
                    self, "Preview Error",
                    f"Record {rec.record_id}: {result.error}"
                )
                return

            stats_lines = [
                f"Method: {config.method.value}",
                f"Channel: {config.channel.value}",
                f"Min: {result.min_before:.4f} → {result.min_after:.4f}",
                f"Max: {result.max_before:.4f} → {result.max_after:.4f}",
                f"Median: {result.median_before:.4f} → {result.median_after:.4f}",
            ]

            before_display = intensity.astype(np.float64, copy=False)
            self.norm_panel.show_preview(
                before_display,
                result.normalized_array,
                "\n".join(stats_lines),
                mask=norm_mask,
                show_boundary=True,
            )
            self.workspace.preview.set_before(
                before_display, f"Input: {config.method.value}"
            )
            self.show_after_preview(result.normalized_array)
        except Exception:
            logger.exception(
                "Normalization preview failed for record %s",
                rec.record_id,
            )
            QMessageBox.warning(
                self, "Preview Error",
                f"Normalization preview failed: check the logs for details.",
            )

    def _on_norm_apply_all(self) -> None:
        """Apply normalization to all scientific segment records and save results."""
        records = self._get_scientific_records()
        if not records:
            QMessageBox.warning(
                self, "No Records",
                "No valid scientific segment records to normalize.",
            )
            return

        if not self._save_path:
            QMessageBox.warning(
                self, "No Save Path",
                "Please set a save path in the Metadata tab first.",
            )
            return

        config = self.norm_panel.config
        channel = config.channel
        action_folder = self._save_path

        reply = QMessageBox.question(
            self, "Confirm Normalization",
            f"Normalize {len(records)} segment(s) and save results?\n\n"
            f"Results will be saved to:\n{action_folder}",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # Load all images, prepare 2D intensity arrays
        service = self.norm_panel.normalization_service
        all_inputs: list[tuple[str, np.ndarray, Optional[np.ndarray]]] = []
        record_map: dict[str, ProcessedSegmentRecord] = {}
        load_errors: list[tuple[str, str]] = []

        for rec in records:
            image, mask = self._load_image_and_mask(rec)
            if image is None:
                load_errors.append((rec.record_id, "Could not load image"))
                continue
            intensity, norm_mask = self._prepare_image_for_norm(
                image, mask, channel=channel
            )
            if intensity is None:
                load_errors.append((rec.record_id, "Could not extract 2D channel"))
                continue
            all_inputs.append((rec.record_id, intensity, norm_mask))
            record_map[rec.record_id] = rec

        if not all_inputs:
            QMessageBox.warning(
                self, "No Data",
                "Could not load any valid images for normalization.",
            )
            return

        self.norm_panel.show_progress(True)

        def progress(current: int, total: int, rid: str) -> None:
            self.norm_panel.set_progress(current, total, rid)

        # Build reference images dict for reference-based methods
        ref_images: Optional[dict[str, tuple[np.ndarray, Optional[np.ndarray]]]] = None
        ref_id = config.reference_record_id
        if ref_id and config.method in (
            NormalizationMethod.REFERENCE_MEDIAN,
            NormalizationMethod.REFERENCE_PERCENTILES,
            NormalizationMethod.HISTOGRAM_MATCHING,
        ):
            ref_images = {}
            for rid, intensity, norm_mask in all_inputs:
                if rid == ref_id:
                    ref_images[ref_id] = (intensity, norm_mask)
                    break
            if ref_id not in ref_images:
                for rec in records:
                    if rec.record_id == ref_id:
                        simg, smask = self._load_image_and_mask(rec)
                        if simg is not None:
                            sint, snorm_mask = self._prepare_image_for_norm(simg, smask, channel=channel)
                            if sint is not None:
                                ref_images[ref_id] = (sint, snorm_mask)
                        break

        # Use process_batch for all method types
        groups = [("__all__", all_inputs)]
        results = service.process_batch(
            groups, config,
            progress_callback=progress,
            reference_images=ref_images,
        )

        # Build a flat dataset refs for Z-score metadata
        dataset_refs: Optional[DatasetReferences] = None
        if config.method == NormalizationMethod.Z_SCORE:
            try:
                dataset_refs = service.compute_dataset_references(
                    all_inputs, config
                )
            except Exception:
                pass

        # Process and save each record
        successful: list[str] = []
        failed_list: list[str] = []
        skipped: list[str] = []

        for result in results:
            rid = result.record_id
            if result.status != "completed":
                failed_list.append(rid)
                continue

            rec = record_map.get(rid)
            if rec is None:
                failed_list.append(rid)
                continue

            # Save output
            try:
                self._save_norm_record(
                    rec, result, action_folder, config, dataset_refs
                )
                successful.append(rid)
            except Exception as exc:
                logger.exception("Save failed for %s", rid)
                failed_list.append(rid)

        # Save dataset config + summary
        try:
            self._save_norm_dataset_config(
                config, dataset_refs, records, action_folder,
                successful, failed_list, skipped
            )
            self._save_norm_summary_csv(
                successful, failed_list, action_folder, record_map, dataset_refs
            )
        except Exception as exc:
            logger.exception("Failed to save dataset config/summary")

        self.norm_panel.hide_progress()

        # Show summary
        msg_parts = [
            f"Normalization complete.",
            f"Successful: {len(successful)}",
        ]
        if failed_list:
            msg_parts.append(f"Failed: {len(failed_list)}")
        if skipped:
            msg_parts.append(f"Skipped: {len(skipped)}")
        if load_errors:
            msg_parts.append(f"Load errors: {len(load_errors)}")
        msg_parts.append(f"\nOutput folder:\n{action_folder}")

        if failed_list:
            QMessageBox.warning(
                self, "Normalization Complete", "\n".join(msg_parts)
            )
        else:
            QMessageBox.information(
                self, "Normalization Complete", "\n".join(msg_parts)
            )

    def _apply_norm_to_records(
        self, records: list[ProcessedSegmentRecord]
    ) -> None:
        """Apply normalization to the given records with auto-save."""
        config = self.norm_panel.config
        channel = config.channel

        if not self._save_path:
            QMessageBox.warning(
                self, "No Save Path",
                "Please set a save path in the Metadata tab first.",
            )
            return

        action_folder = self._save_path

        service = self.norm_panel.normalization_service
        all_inputs: list[tuple[str, np.ndarray, Optional[np.ndarray]]] = []
        record_map: dict[str, ProcessedSegmentRecord] = {}
        load_errors: list[tuple[str, str]] = []

        for rec in records:
            image, mask = self._load_image_and_mask(rec)
            if image is None:
                load_errors.append((rec.record_id, "Could not load image"))
                continue
            intensity, norm_mask = self._prepare_image_for_norm(
                image, mask, channel=channel
            )
            if intensity is None:
                load_errors.append((rec.record_id, "Could not extract 2D channel"))
                continue
            all_inputs.append((rec.record_id, intensity, norm_mask))
            record_map[rec.record_id] = rec

        if not all_inputs:
            QMessageBox.warning(
                self, "No Data",
                "Could not load any valid images for normalization.",
            )
            return

        self.norm_panel.show_progress(True)

        def progress(current: int, total: int, rid: str) -> None:
            self.norm_panel.set_progress(current, total, rid)
            QGuiApplication.processEvents()

        ref_images: Optional[dict[str, tuple[np.ndarray, Optional[np.ndarray]]]] = None
        ref_id = config.reference_record_id
        if ref_id and config.method in (
            NormalizationMethod.REFERENCE_MEDIAN,
            NormalizationMethod.REFERENCE_PERCENTILES,
            NormalizationMethod.HISTOGRAM_MATCHING,
        ):
            ref_images = {}
            for rid, intensity, norm_mask in all_inputs:
                if rid == ref_id:
                    ref_images[ref_id] = (intensity, norm_mask)
                    break
            if ref_id not in ref_images:
                for rec in records:
                    if rec.record_id == ref_id:
                        simg, smask = self._load_image_and_mask(rec)
                        if simg is not None:
                            sint, snorm_mask = self._prepare_image_for_norm(simg, smask, channel=channel)
                            if sint is not None:
                                ref_images[ref_id] = (sint, snorm_mask)
                        break

        groups = [("__all__", all_inputs)]
        results = service.process_batch(
            groups, config,
            progress_callback=progress,
            reference_images=ref_images,
        )

        dataset_refs: Optional[DatasetReferences] = None
        if config.method == NormalizationMethod.Z_SCORE:
            try:
                dataset_refs = service.compute_dataset_references(
                    all_inputs, config
                )
            except Exception:
                pass

        successful: list[str] = []
        failed_list: list[str] = []
        skipped: list[str] = []

        for result in results:
            rid = result.record_id
            if result.status != "completed":
                failed_list.append(rid)
                continue

            rec = record_map.get(rid)
            if rec is None:
                failed_list.append(rid)
                continue

            try:
                self._save_norm_record(
                    rec, result, action_folder, config, dataset_refs
                )
                successful.append(rid)
            except Exception as exc:
                logger.exception("Save failed for %s", rid)
                failed_list.append(rid)
            QGuiApplication.processEvents()

        try:
            self._save_norm_dataset_config(
                config, dataset_refs, records, action_folder,
                successful, failed_list, skipped
            )
            self._save_norm_summary_csv(
                successful, failed_list, action_folder, record_map, dataset_refs
            )
        except Exception as exc:
            logger.exception("Failed to save dataset config/summary")

        self.norm_panel.hide_progress()

        msg_parts = [
            f"Normalization complete.",
            f"Successful: {len(successful)}",
        ]
        if failed_list:
            msg_parts.append(f"Failed: {len(failed_list)}")
        if skipped:
            msg_parts.append(f"Skipped: {len(skipped)}")
        if load_errors:
            msg_parts.append(f"Load errors: {len(load_errors)}")
        msg_parts.append(f"\nOutput folder:\n{action_folder}")

        if failed_list:
            QMessageBox.warning(
                self, "Normalization Complete", "\n".join(msg_parts)
            )
        else:
            QMessageBox.information(
                self, "Normalization Complete", "\n".join(msg_parts)
            )

    def _on_norm_apply_selected(self) -> None:
        rec = self._get_selected_record()
        if rec is None:
            QMessageBox.warning(
                self, "No Selection", "Select a record first."
            )
            return
        self._apply_norm_to_records([rec])

    def _on_norm_apply_included(self) -> None:
        records = self._get_included_records()
        if not records:
            QMessageBox.warning(
                self,
                "No Records",
                "No valid (included) records to process.",
            )
            return
        self._apply_norm_to_records(records)

    def _on_norm_reset(self) -> None:
        self.norm_panel.clear_previews()
        self.norm_panel.hide_progress()

    def _update_norm_reference_list(self) -> None:
        items: list[tuple[str, str]] = []
        for rec in self._records:
            if rec.valid and rec.file_role == FileRole.SCIENTIFIC_SEGMENT:
                label = f"{rec.rat_id} / {rec.segment_name} / {os.path.basename(rec.image_path or '')}"
                items.append((rec.record_id, label))
        self.norm_panel.populate_reference_list(items)

    def _detect_norm_output_root(
        self, records: list[ProcessedSegmentRecord]
    ) -> Optional[str]:
        folders: list[str] = []
        for rec in records:
            if rec.image_path:
                d = os.path.dirname(rec.image_path)
                folders.append(d)
        if not folders:
            return None
        try:
            common = os.path.commonpath(folders)
            if common and os.path.isdir(common):
                return common
        except ValueError:
            pass
        # Fallback: use first folder's parent
        first = folders[0]
        parent = os.path.dirname(first)
        if parent and os.path.isdir(parent):
            return parent
        return None

    def _save_norm_record(
        self,
        rec: ProcessedSegmentRecord,
        result: NormalizationResult,
        action_folder: str,
        config: NormalizationConfig,
        dataset_refs: Optional[DatasetReferences] = None,
    ) -> None:
        """Save normalized TIFF, mask copy, and metadata for one record."""
        os.makedirs(self._processed_dir(), exist_ok=True)

        is_z = config.method == NormalizationMethod.Z_SCORE
        is_robust = is_z and config.z_score_scale == "mad"
        if is_robust:
            method_label = "robust_z_score"
        elif is_z:
            method_label = "standard_z_score"
        else:
            method_label = config.method.value

        # Include BC suffix in filename if BC was applied
        bc_suffix = ""
        bc_config = getattr(self.bc_panel, 'config', None)
        if bc_config and bc_config.method.value != "none":
            bc_suffix = f"_BGCorrected_{bc_config.method.value}"

        # Save normalized float32 TIFF
        tiff_path = self._processed_path(rec, f"{bc_suffix}_Normalized_{method_label}.tif")
        from arb.services.tiff_writing_service import TiffWritingService
        TiffWritingService.write_float32_tiff(tiff_path, result.normalized_array)

        # Copy mask TIFF beside normalized result
        if rec.mask_path and os.path.isfile(rec.mask_path):
            import shutil
            mask_dst = self._processed_path(rec, "mask.tif")
            shutil.copy2(rec.mask_path, mask_dst)

        # Save per-record normalization.json
        import json
        meta: dict = {
            "source_scientific_tiff": rec.image_path or "",
            "source_anatomical_mask": rec.mask_path or "",
            "rat_id": rec.rat_id or "",
            "atlas_coordinate": rec.atlas_coordinate or "",
            "slice_id": rec.slice_id or "",
            "segment_name": rec.segment_name or "",
            "normalization_method": method_label,
            "dataset_channel": config.channel.value,
            "valid_image_pixel_count": result.valid_pixel_count,
            "input_dtype": str(rec.image_dtype) if hasattr(rec, "image_dtype") else "unknown",
            "output_dtype": "float32",
            "output_path": tiff_path,
            "warnings": result.warnings or [],
            "processing_status": result.status,
        }
        if dataset_refs is not None:
            meta.update({
                "dataset_center": dataset_refs.center,
                "dataset_scale": dataset_refs.scale,
                "center_method": "median" if config.z_score_center == "median" else "mean",
                "scale_method": "mad" if config.z_score_scale == "mad" else "std",
                "total_dataset_valid_pixel_count": dataset_refs.total_valid_pixels,
            })
        if result.lower_reference is not None:
            meta["lower_reference"] = result.lower_reference
            meta["upper_reference"] = result.upper_reference
        if result.pct_clipped_low is not None:
            meta["pct_clipped_low"] = result.pct_clipped_low
            meta["pct_clipped_high"] = result.pct_clipped_high
        meta_path = self._processed_path(rec, f"normalization.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)

    def _save_norm_dataset_config(
        self,
        config: NormalizationConfig,
        dataset_refs: Optional[DatasetReferences],
        records: list[ProcessedSegmentRecord],
        action_folder: str,
        successful: list[str],
        failed: list[str],
        skipped: list[str],
    ) -> None:
        import json
        import uuid
        is_z = config.method == NormalizationMethod.Z_SCORE
        is_robust = is_z and config.z_score_scale == "mad"
        method_label = "robust_z_score" if is_robust else ("standard_z_score" if is_z else config.method.value)
        cfg = {
            "processing_run_id": str(uuid.uuid4()),
            "action_name": method_label,
            "save_path": self._save_path or "",
            "normalization_method": method_label,
            "dataset_channel": config.channel.value,
            "number_of_source_segments": len(records),
            "successful_records": len(successful),
            "failed_records": len(failed),
            "skipped_records": len(skipped),
        }
        if dataset_refs is not None:
            cfg["dataset_center"] = dataset_refs.center
            cfg["dataset_scale"] = dataset_refs.scale
            if dataset_refs.robust_scale is not None:
                cfg["robust_scale"] = dataset_refs.robust_scale
            cfg["total_valid_pixel_count"] = dataset_refs.total_valid_pixels

        base = self._save_path or action_folder
        cfg_path = os.path.join(base, "normalization_config.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2, default=str)

    def _save_norm_summary_csv(
        self,
        successful: list[str],
        failed: list[str],
        action_folder: str,
        record_map: dict[str, ProcessedSegmentRecord],
        dataset_refs: Optional[DatasetReferences] = None,
    ) -> None:
        import csv
        base = self._save_path or action_folder
        csv_path = os.path.join(base, "normalization_summary.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "record_id", "rat_id", "atlas_coordinate", "slice_id",
                "segment_name", "source_tiff", "mask_path", "output_tiff",
                "input_dtype", "output_dtype", "valid_pixel_count",
                "normalized_min", "normalized_max", "normalized_mean",
                "normalized_median", "processing_status", "warning",
            ])
            for rid in successful + failed:
                rec = record_map.get(rid)
                if rec is None:
                    continue
                status = "completed" if rid in successful else "failed"
                writer.writerow([
                    rid, rec.rat_id or "", rec.atlas_coordinate or "",
                    rec.slice_id or "", rec.segment_name or "",
                    rec.image_path or "", rec.mask_path or "", "",
                    str(rec.image_dtype) if hasattr(rec, "image_dtype") else "",
                    "float32", "", "", "", "", status, "",
                ])

    def _on_open_norm_output(self) -> None:
        target = self._processed_dir() if self._save_path else self._norm_output_root
        if target and os.path.isdir(target):
            import subprocess
            subprocess.Popen(["explorer", target])

    def _get_scientific_records(self) -> list[ProcessedSegmentRecord]:
        return [
            r for r in self._records
            if r.valid and r.file_role == FileRole.SCIENTIFIC_SEGMENT
        ]



    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def dataset(self) -> ProcessedDataset:
        return ProcessedDataset(
            records=list(self._records),
            source_folders=list(self._dataset.source_folders),
        )

    @property
    def records(self) -> list[ProcessedSegmentRecord]:
        return self._records


def _stem(path: str) -> str:
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    return name
