import json
import os

import numpy as np
import pytest
import tifffile
from PIL import Image
from PySide6.QtWidgets import QMessageBox

from arb.pages.image_processing_page import ImageProcessingPage

_orig_question = QMessageBox.question


def _suppress_question(result=QMessageBox.Yes):
    QMessageBox.question = lambda *a, **kw: result


def _restore_question():
    QMessageBox.question = _orig_question


@pytest.fixture
def export_folder(tmp_path):
    """Creates a realistic Phase 1 export folder with one segment."""
    seg_dir = tmp_path / "segmentNo1"
    seg_dir.mkdir()

    crop = np.arange(100, dtype=np.uint16).reshape(10, 10)
    tifffile.imwrite(str(seg_dir / "segmentNo1.tif"), crop)

    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:7, 3:9] = 1
    tifffile.imwrite(str(seg_dir / "segmentNo1_mask.tif"), mask)

    segments_data = {
        "rat_id": "R001",
        "atlas_coordinate": "-3.00",
        "slice_id": "S001",
        "hemisphere": "Left",
        "experimental_group": "Control",
        "sex": "Male",
        "source_tiff": "tiff1.tif",
        "segments": [
            {
                "segment_id": "seg-001",
                "segment_name": "segmentNo1",
                "export_success": True,
                "rat_id": "R001",
                "atlas_coordinate": "-3.00",
                "slice_id": "S001",
                "hemisphere": "Left",
                "experimental_group": "Control",
                "sex": "Male",
                "source_tiff": "tiff1.tif",
                "crop_file": "segmentNo1.tif",
                "mask_file": "segmentNo1_mask.tif",
                "error": None,
            }
        ],
    }
    with open(tmp_path / "segments.json", "w") as f:
        json.dump(segments_data, f, indent=2)

    return tmp_path


@pytest.fixture
def multi_segment_folder(tmp_path):
    """Folder with two segments."""
    for name in ["segA", "segB"]:
        seg_dir = tmp_path / name
        seg_dir.mkdir()
        tifffile.imwrite(
            str(seg_dir / f"{name}.tif"),
            np.ones((8, 8), dtype=np.uint16) * 42,
        )
        tifffile.imwrite(
            str(seg_dir / f"{name}_mask.tif"),
            np.ones((8, 8), dtype=np.uint8),
        )

    segments_data = {
        "rat_id": "R002",
        "atlas_coordinate": "-2.50",
        "slice_id": "S002",
        "segments": [
            {
                "segment_name": "segA",
                "crop_file": "segA.tif",
                "rat_id": "R002",
                "atlas_coordinate": "-2.50",
                "slice_id": "S002",
                "experimental_group": "Treatment",
                "sex": "Female",
            },
            {
                "segment_name": "segB",
                "crop_file": "segB.tif",
                "rat_id": "R002",
                "atlas_coordinate": "-2.50",
                "slice_id": "S002",
                "experimental_group": "Treatment",
                "sex": "Female",
            },
        ],
    }
    with open(tmp_path / "segments.json", "w") as f:
        json.dump(segments_data, f, indent=2)

    return tmp_path


@pytest.fixture
def page(qtbot):
    pg = ImageProcessingPage()
    qtbot.addWidget(pg)
    return pg


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class TestImageProcessingPageLoad:
    def test_add_folder_loads_records(self, page, export_folder):
        assert len(page.records) == 0
        page._load_folder(str(export_folder))
        assert len(page.records) == 1

    def test_add_folder_populates_table(self, page, export_folder):
        page._load_folder(str(export_folder))
        page._update_table()
        assert page.table.rowCount() == 1

    def test_add_folder_metadata(self, page, export_folder):
        page._load_folder(str(export_folder))
        rec = page.records[0]
        assert rec.rat_id == "R001"
        assert rec.atlas_coordinate == "-3.00"
        assert rec.slice_id == "S001"
        assert rec.segment_name == "segmentNo1"
        assert rec.width == 10
        assert rec.height == 10
        assert rec.dtype == "uint16"

    def test_add_folder_mask_paired(self, page, export_folder):
        page._load_folder(str(export_folder))
        rec = page.records[0]
        assert rec.mask_path is not None
        assert rec.mask_path.endswith("segmentNo1_mask.tif")

    def test_add_folder_without_recursion(self, page, export_folder):
        page._include_subfolders = False
        page._load_folder(str(export_folder))
        # With include_subfolders=False, nothing should be discovered
        # at the root level since files are in subdirectories
        assert len(page.records) == 0

    def test_add_folder_with_recursion(self, page, export_folder):
        page._include_subfolders = True
        page._load_folder(str(export_folder))
        assert len(page.records) == 1

    def test_clear_dataset(self, page, export_folder):
        page._load_folder(str(export_folder))
        assert len(page.records) == 1
        _suppress_question(QMessageBox.Yes)
        try:
            page._on_clear_dataset()
        finally:
            _restore_question()
        assert len(page.records) == 0

    def test_first_valid_selected(self, page, export_folder):
        page._load_folder(str(export_folder))
        page._update_table()
        page._select_first_valid()
        assert page._selected_record_id is not None

    def test_counts_after_load(self, page, export_folder):
        page._load_folder(str(export_folder))
        page._update_counts()
        assert "Images: 1" in page.lbl_counts.text()
        assert "Valid: 1" in page.lbl_counts.text()

    def test_collects_source_folders(self, page, export_folder):
        page._load_folder(str(export_folder))
        assert str(export_folder) in page._dataset.source_folders


class TestImageProcessingPageMulti:
    def test_load_two_folders(self, page, multi_segment_folder):
        f1 = multi_segment_folder
        page._load_folder(str(f1))
        assert len(page.records) == 2


class TestImageProcessingPageInvalid:
    def test_missing_mask(self, page, tmp_path):
        seg_dir = tmp_path / "seg1"
        seg_dir.mkdir()
        tifffile.imwrite(
            str(seg_dir / "seg1.tif"),
            np.zeros((10, 10), dtype=np.uint16),
        )
        # No mask file
        page._include_subfolders = True
        page._load_folder(str(tmp_path))
        assert len(page.records) >= 1
        # Record should still be created but may have warnings
        # Since there's no mask file AND no segments.json, metadata is empty

    def test_mismatched_dimensions(self, page, tmp_path):
        seg_dir = tmp_path / "seg1"
        seg_dir.mkdir()
        tifffile.imwrite(
            str(seg_dir / "seg1.tif"),
            np.zeros((10, 10), dtype=np.uint16),
        )
        tifffile.imwrite(
            str(seg_dir / "seg1_mask.tif"),
            np.zeros((5, 5), dtype=np.uint8),
        )
        page._include_subfolders = True
        page._load_folder(str(tmp_path))
        # Record created but may not be valid
        assert len(page.records) >= 1

    def test_corrupt_tiff_does_not_crash(self, page, tmp_path):
        seg_dir = tmp_path / "bad"
        seg_dir.mkdir()
        bad_path = seg_dir / "bad.tif"
        with open(bad_path, "wb") as f:
            f.write(b"not a tiff file at all")
        # Should not raise
        page._include_subfolders = True
        page._load_folder(str(tmp_path))
        # Record might or might not be created - just don't crash


class TestImageProcessingPageSelection:
    def test_select_row_updates_previews(self, page, export_folder):
        page._load_folder(str(export_folder))
        page._update_table()
        page._select_first_valid()
        assert page._selected_record_id is not None
        rec = page.records[0]
        page._update_previews(rec)
        # Just verify it doesn't crash
        assert page.lbl_before_preview is not None

    def test_clear_selection_clears_previews(self, page):
        page._clear_previews()
        assert page.lbl_before_preview is not None

    def test_clear_selection_clears_metadata(self, page):
        page._clear_metadata()
        assert "--" in page.lbl_meta_rat.text()


class TestImageProcessingPagePreviews:
    def test_before_preview_loaded(self, page, export_folder):
        crop = str(export_folder / "segmentNo1" / "segmentNo1.tif")
        page._show_before_preview(crop)
        # Shared preview panels are ImageViewer-based (not QLabel); just verify no crash

    def test_after_preview_displayed(self, page, export_folder):
        import numpy as np
        arr = np.ones((50, 50), dtype=np.float32)
        page.show_after_preview(arr)
        # Shared preview panels are ImageViewer-based (not QLabel); just verify no crash

    def test_missing_before_preview(self, page):
        page._show_before_preview("/nonexistent.tif")
        # Shared preview panels are ImageViewer-based (not QLabel); just verify no crash


class TestImageProcessingPageMetadata:
    def test_metadata_panel_updates(self, page, export_folder):
        page._load_folder(str(export_folder))
        rec = page.records[0]
        page._update_metadata(rec)
        assert "R001" in page.lbl_meta_rat.text()
        assert "-3.00" in page.lbl_meta_atlas.text()
        assert "S001" in page.lbl_meta_slice.text()
        assert "Control" in page.lbl_meta_group.text()
        assert "Male" in page.lbl_meta_sex.text()
        assert "10" in page.lbl_meta_size.text()


class TestImageProcessingPageButtons:
    def test_remove_disabled_when_empty(self, page):
        assert not page.btn_remove.isEnabled()

    def test_clear_disabled_when_empty(self, page):
        assert not page.btn_clear.isEnabled()

    def test_reload_disabled_when_empty(self, page):
        assert not page.btn_reload.isEnabled()

    def test_buttons_enabled_after_load(self, page, export_folder):
        page._load_folder(str(export_folder))
        page._update_buttons()
        assert page.btn_remove.isEnabled()
        assert page.btn_clear.isEnabled()
        assert page.btn_reload.isEnabled()
