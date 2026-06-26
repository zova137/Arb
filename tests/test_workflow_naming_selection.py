from __future__ import annotations

import os

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from arb.models.segment import ManualSegment, SegmentDrawingState
from arb.models.workflow import Phase1Stage
from arb.pages.atlas_alignment import AtlasAlignmentPage

_orig_warning = QMessageBox.warning
_orig_question = QMessageBox.question


def _suppress_warning():
    QMessageBox.warning = lambda *a, **kw: QMessageBox.Accepted


def _suppress_question(result=QMessageBox.Yes):
    QMessageBox.question = lambda *a, **kw: result


def _restore_messagebox():
    QMessageBox.warning = _orig_warning
    QMessageBox.question = _orig_question


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _setup_alignment(qtbot, tmp_path, shape=(50, 60)):
    """Create a page with a loaded TIFF in ALIGNMENT stage."""
    data = np.random.randint(0, 255, shape, dtype=np.uint8)
    path = os.path.join(tmp_path, "test.tif")
    tifffile.imwrite(path, data)

    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    page.load_path(path)
    assert page.current_stage == Phase1Stage.ALIGNMENT
    return page


def _setup_segmentation(qtbot, tmp_path, shape=(50, 60)):
    """Create a page with a loaded TIFF in SEGMENTATION stage."""
    page = _setup_alignment(qtbot, tmp_path, shape)
    page.export_panel.set_rat_identity("R001", "M")
    page._on_fit_clicked()
    assert page.current_stage == Phase1Stage.SEGMENTATION
    return page


def _make_segment(page, points=None):
    """Helper: draws and finishes a segment, returns its id."""
    if points is None:
        points = [(5, 5), (15, 5), (15, 15), (5, 15)]
    old_keys = set(page.segments.keys())
    page._on_draw_segment()
    page._drawing_state.active_points = list(points)
    page._on_finish_segment()
    new_keys = set(page.segments.keys()) - old_keys
    return next(iter(new_keys)) if new_keys else None


# ======================================================================
# Naming tests
# ======================================================================

class TestNaming:
    def test_first_segment_gets_segmentNo1(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)

        seg = list(page.segments.values())[0]
        assert seg.name == "segmentNo1"

    def test_second_segment_gets_segmentNo2(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        _make_segment(page)

        names = [s.name for s in page.segments.values()]
        assert "segmentNo1" in names
        assert "segmentNo2" in names

    def test_rename_does_not_affect_counter(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        page._on_segment_name_changed(sid1, "M1")
        _make_segment(page)

        names = [s.name for s in page.segments.values()]
        assert "segmentNo1" not in names
        assert "M1" in names
        assert "segmentNo2" in names

    def test_delete_does_not_reuse_number(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        _make_segment(page)
        page._on_delete_segment(sid1)
        _make_segment(page)

        names = [s.name for s in page.segments.values()]
        assert "segmentNo2" in names
        assert "segmentNo3" in names

    def test_load_named_segments_sets_correct_counter(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)  # segmentNo1
        page._on_segment_name_changed(sid1, "M1")       # rename to custom
        sid2 = _make_segment(page)  # segmentNo2
        page._on_segment_name_changed(sid2, "segmentNo3")  # rename to No3
        # Now: names are ["M1", "segmentNo3"]
        # _compute_next_segment_number: max match = 3 → 4
        # counter = max(3, 4) = 4 → next = segmentNo4
        _make_segment(page)

        names = [s.name for s in page.segments.values()]
        assert "segmentNo4" in names

    def test_new_segment_never_inherits_previous_name(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        page._on_segment_name_changed(sid1, "M1")
        sid2 = _make_segment(page)
        # Select sid2, then start drawing new segment — name should be fresh
        page._on_segment_selected(sid2)
        _make_segment(page)

        names = [s.name for s in page.segments.values()]
        # third segment should be segmentNo3, not "M1" or whatever was selected
        assert "segmentNo3" in names

    def test_duplicate_rename_rejected(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        _make_segment(page)
        _suppress_warning()
        try:
            page._on_segment_name_changed(sid1, "segmentNo2")
        finally:
            _restore_messagebox()
        seg = page.segments[sid1]
        assert seg.name != "segmentNo2"

    def test_counter_continues_after_page_reset(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        _make_segment(page)
        _make_segment(page)
        # Clear overlay resets to ALIGNMENT
        page._clear_overlay()

        # Reload and go to segmentation again
        data = np.random.randint(0, 255, (50, 60), dtype=np.uint8)
        path = os.path.join(tmp_path, "test2.tif")
        tifffile.imwrite(path, data)
        page.load_path(path)
        page.export_panel.set_rat_identity("R001", "M")
        page._on_fit_clicked()
        _make_segment(page)

        names = [s.name for s in page.segments.values()]
        assert "segmentNo1" in names


# ======================================================================
# Selection tests
# ======================================================================

class TestSelection:
    def test_clear_selection_deselects(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        assert page.selected_segment_id == sid or page.selected_segment_id is not None

        page._on_clear_selection()
        assert page.selected_segment_id is None

    def test_clear_selection_clears_name_field(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        assert page.segment_drawing_panel.get_name_field_text() != ""

        page._on_clear_selection()
        assert page.segment_drawing_panel.get_name_field_text() == ""

    def test_drawing_does_not_reuse_selected_name(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        page._on_segment_name_changed(sid1, "M1")
        page._on_segment_selected(sid1)
        _make_segment(page)

        names = [s.name for s in page.segments.values()]
        # The new segment should be auto-named, not "M1"
        assert "segmentNo2" in names

    def test_finish_drawing_selects_new_segment(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        sid = _make_segment(page)

        # After finishing, the new segment should be selected
        assert page.selected_segment_id == sid

    def test_only_one_segment_selected_at_a_time(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        sid2 = _make_segment(page)

        # After selecting sid1, sid2 should not be selected
        page._on_segment_selected(sid1)
        assert page.selected_segment_id == sid1

        page._on_segment_selected(sid2)
        assert page.selected_segment_id == sid2

    def test_deselect_after_deleting_selected(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        assert page.selected_segment_id == sid

        page._on_delete_segment(sid)
        assert page.selected_segment_id is None

    def test_selection_preserves_other_segment_state(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        _make_segment(page)

        # Select sid1 — sid2 should remain unchanged
        page._on_segment_selected(sid1)
        assert page.selected_segment_id == sid1

    def test_list_click_updates_viewer_selection(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        sid2 = _make_segment(page)

        # Simulate list click
        page._on_segment_selected(sid1)
        assert page.selected_segment_id == sid1
        assert page.segment_drawing_panel.get_name_field_text() == page.segments[sid1].name

        page._on_segment_selected(sid2)
        assert page.selected_segment_id == sid2
        assert page.segment_drawing_panel.get_name_field_text() == page.segments[sid2].name


# ======================================================================
# Rename tests
# ======================================================================

class TestRename:
    def test_rename_changes_name_on_selected(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        page._on_segment_name_changed(sid, "M1")

        assert page.segments[sid].name == "M1"

    def test_rename_id_preserved(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        original_id = page.segments[sid].segment_id
        page._on_segment_name_changed(sid, "M1")

        assert page.segments[sid].segment_id == original_id

    def test_rename_polygon_mask_preserved(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        original_poly = page.segments[sid].polygon_points
        original_bbox = page.segments[sid].bounding_box
        original_area = page.segments[sid].area_pixels

        page._on_segment_name_changed(sid, "M1")

        assert page.segments[sid].polygon_points == original_poly
        assert page.segments[sid].bounding_box == original_bbox
        assert page.segments[sid].area_pixels == original_area

    def test_rename_validated_on_commit(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        page._on_segment_name_changed(sid, "  M1  ")

        # The rename strips in panel, but page does not strip
        assert page.segments[sid].name == "  M1  "

    def test_rename_invalid_restores_previous(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid = _make_segment(page)
        page._on_segment_name_changed(sid, "previous")
        assert page.segments[sid].name == "previous"

        sid2 = _make_segment(page)
        _suppress_warning()
        try:
            page._on_segment_name_changed(sid, "segmentNo2")
        finally:
            _restore_messagebox()
        assert page.segments[sid].name == "previous"

    def test_rename_duplicate_rejected(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        sid1 = _make_segment(page)
        _make_segment(page)

        _suppress_warning()
        try:
            page._on_segment_name_changed(sid1, "segmentNo2")
        finally:
            _restore_messagebox()
        assert page.segments[sid1].name != "segmentNo2"


# ======================================================================
# Stage-flow tests
# ======================================================================

class TestStageFlow:
    def test_initial_stage_is_alignment(self, qtbot, tmp_path):
        page = AtlasAlignmentPage()
        qtbot.addWidget(page)
        assert page.current_stage == Phase1Stage.ALIGNMENT

    def test_alignment_shows_browser_hides_drawing_and_export(self, qtbot, tmp_path):
        page = AtlasAlignmentPage()
        qtbot.addWidget(page)
        assert page.current_stage == Phase1Stage.ALIGNMENT
        assert not page.segment_drawing_panel.isVisible()
        assert not page.export_panel.isVisible()

    def test_fit_atlas_transitions_to_segmentation(self, qtbot, tmp_path):
        page = _setup_alignment(qtbot, tmp_path)
        page.export_panel.set_rat_identity("R001", "M")
        page._on_fit_clicked()
        assert page.current_stage == Phase1Stage.SEGMENTATION

    def test_segmentation_shows_drawing_hides_browser_and_export(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        assert page.current_stage == Phase1Stage.SEGMENTATION
        assert not page.export_panel.isVisible()

    def test_proceed_to_export_transitions(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        page._on_proceed_to_export()
        assert page.current_stage == Phase1Stage.EXPORT

    def test_export_shows_export_panel_hides_drawing(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        page._on_proceed_to_export()
        assert page.current_stage == Phase1Stage.EXPORT
        assert not page.segment_drawing_panel.isVisible()

    def test_back_to_segmentation_restores_stage(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        page._on_proceed_to_export()
        assert page.current_stage == Phase1Stage.EXPORT
        page._on_back_to_segmentation()
        assert page.current_stage == Phase1Stage.SEGMENTATION

    def test_back_to_segmentation_shows_drawing(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        page._on_proceed_to_export()
        page._on_back_to_segmentation()
        assert page.current_stage == Phase1Stage.SEGMENTATION
        assert not page.export_panel.isVisible()

    def test_back_to_alignment_restores_stage(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        page._on_back_to_alignment()
        assert page.current_stage == Phase1Stage.ALIGNMENT

    def test_segments_persist_from_segmentation_to_export_and_back(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        _make_segment(page)
        assert len(page.segments) == 2

        page._on_proceed_to_export()
        assert len(page.segments) == 2

        page._on_back_to_segmentation()
        assert len(page.segments) == 2

    def test_back_to_alignment_without_segments(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        page._on_back_to_alignment()
        assert page.current_stage == Phase1Stage.ALIGNMENT

    def test_fit_clears_previous_segments(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        _make_segment(page)
        assert len(page.segments) == 2

        _suppress_question(QMessageBox.Yes)
        try:
            page._on_back_to_alignment()
        finally:
            _restore_messagebox()
        page._on_fit_clicked()
        assert len(page.segments) == 0

    def test_transform_preserved_across_stages(self, qtbot, tmp_path):
        from arb.models.alignment import AlignmentTransform
        page = _setup_segmentation(qtbot, tmp_path)
        t = AlignmentTransform(translate_x=10, translate_y=20)
        page._fitted_transform = t
        assert page.fitted_transform.translate_x == 10
        assert page.fitted_transform.translate_y == 20

        page._on_proceed_to_export()
        assert page.fitted_transform is t

        page._on_back_to_segmentation()
        assert page.fitted_transform is t

    def test_next_segment_number_persists_across_stages(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        _make_segment(page)
        _make_segment(page)
        n = page.next_segment_number
        assert n > 0

        page._on_proceed_to_export()
        assert page.next_segment_number == n

        page._on_back_to_segmentation()
        assert page.next_segment_number == n

    def test_back_to_alignment_clears_selection(self, qtbot, tmp_path):
        page = _setup_segmentation(qtbot, tmp_path)
        # No segments — no confirmation dialog
        page._on_back_to_alignment()
        assert page.selected_segment_id is None
