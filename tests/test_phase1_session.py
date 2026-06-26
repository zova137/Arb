from __future__ import annotations

import json
import os

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt

from arb.models.alignment import AlignmentTransform
from arb.models.export import ExportMetadata, ExportResult
from arb.models.segment import ManualSegment
from arb.models.session import Phase1SegmentData, Phase1Session
from arb.models.workflow import Phase1Stage
from arb.pages.atlas_alignment import AtlasAlignmentPage
from arb.services.segment_service import SegmentService


# ======================================================================
# Phase1Session serialization tests
# ======================================================================

class TestPhase1SessionRoundTrip:
    def test_empty_session_round_trip(self):
        s1 = Phase1Session()
        d = s1.to_dict()
        s2 = Phase1Session.from_dict(d)
        assert s2.version == s1.version
        assert s2.source_tiff_path == ""
        assert s2.atlas_folder_path == ""
        assert s2.atlas_selected_index == -1
        assert s2.segments == []
        assert s2.export_enabled_ids == []
        assert s2.current_stage == Phase1Stage.ALIGNMENT
        assert s2.next_segment_number == 1
        assert s2.selected_segment_id is None

    def test_with_transform(self):
        t = AlignmentTransform(
            translate_x=10.5,
            translate_y=-3.2,
            rotation_deg=45.0,
            scale_x=1.5,
            scale_y=0.8,
            opacity=0.7,
        )
        s1 = Phase1Session(transform=t)
        d = s1.to_dict()
        s2 = Phase1Session.from_dict(d)
        assert s2.transform.translate_x == 10.5
        assert s2.transform.translate_y == -3.2
        assert s2.transform.rotation_deg == 45.0
        assert s2.transform.scale_x == 1.5
        assert s2.transform.scale_y == 0.8
        assert s2.transform.opacity == 0.7

    def test_with_metadata(self):
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
            hemisphere="Left",
            experimental_group="Control",
            sex="Male",
        )
        s1 = Phase1Session(metadata=meta)
        d = s1.to_dict()
        s2 = Phase1Session.from_dict(d)
        assert s2.metadata.rat_id == "R001"
        assert s2.metadata.atlas_coordinate == "Bregma -3.00"
        assert s2.metadata.slice_id == "S001"
        assert s2.metadata.hemisphere == "Left"
        assert s2.metadata.experimental_group == "Control"
        assert s2.metadata.sex == "Male"

    def test_with_stage(self):
        s1 = Phase1Session(current_stage=Phase1Stage.EXPORT)
        d = s1.to_dict()
        s2 = Phase1Session.from_dict(d)
        assert s2.current_stage == Phase1Stage.EXPORT

    def test_with_segments(self):
        seg_data = Phase1SegmentData(
            segment_id="seg-001",
            name="M1",
            polygon_points=[(0, 0), (10, 0), (10, 10), (0, 10)],
            closed=True,
            visible=True,
            stale=False,
        )
        s1 = Phase1Session(
            segments=[seg_data],
            export_enabled_ids=["seg-001"],
            next_segment_number=5,
            segment_color_index=3,
            selected_segment_id="seg-001",
        )
        d = s1.to_dict()
        s2 = Phase1Session.from_dict(d)
        assert len(s2.segments) == 1
        assert s2.segments[0].segment_id == "seg-001"
        assert s2.segments[0].name == "M1"
        assert s2.segments[0].polygon_points == [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert s2.export_enabled_ids == ["seg-001"]
        assert s2.next_segment_number == 5
        assert s2.segment_color_index == 3
        assert s2.selected_segment_id == "seg-001"

    def test_json_serialization_round_trip(self, tmp_path):
        """Serialize session to JSON file and read it back."""
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        seg_data = Phase1SegmentData(
            segment_id="seg-001",
            name="M1",
            polygon_points=[(5, 5), (15, 5), (15, 15), (5, 15)],
            closed=True,
        )
        s1 = Phase1Session(
            source_tiff_path="/path/to/test.tif",
            atlas_folder_path="/path/to/atlas",
            atlas_selected_index=2,
            transform=AlignmentTransform(translate_x=1.0, translate_y=2.0),
            segments=[seg_data],
            export_enabled_ids=["seg-001"],
            metadata=meta,
            output_dir="/path/to/output",
            current_stage=Phase1Stage.EXPORT,
            next_segment_number=3,
        )
        path = os.path.join(tmp_path, "session.json")
        with open(path, "w") as f:
            json.dump(s1.to_dict(), f, indent=2)
        with open(path) as f:
            data = json.load(f)
        s2 = Phase1Session.from_dict(data)
        assert s2.source_tiff_path == "/path/to/test.tif"
        assert s2.atlas_folder_path == "/path/to/atlas"
        assert s2.atlas_selected_index == 2
        assert s2.transform.translate_x == 1.0
        assert s2.transform.translate_y == 2.0
        assert len(s2.segments) == 1
        assert s2.segments[0].name == "M1"
        assert s2.export_enabled_ids == ["seg-001"]
        assert s2.metadata.rat_id == "R001"
        assert s2.output_dir == "/path/to/output"
        assert s2.current_stage == Phase1Stage.EXPORT
        assert s2.next_segment_number == 3

    def test_backward_compat_missing_fields(self):
        """Minimal dict should produce valid default session."""
        data = {
            "version": 1,
            "source_tiff_path": "",
            "atlas_folder_path": "",
            "atlas_selected_index": -1,
            "transform": {},
            "segments": [],
            "export_enabled_ids": [],
            "metadata": {},
            "output_dir": "",
            "current_stage": "ALIGNMENT",
            "next_segment_number": 1,
            "segment_color_index": 0,
        }
        session = Phase1Session.from_dict(data)
        assert session.current_stage == Phase1Stage.ALIGNMENT
        assert session.selected_segment_id is None
        assert session.transform.translate_x == 0.0

    def test_unknown_stage_defaults_to_alignment(self):
        data = {
            "current_stage": "UNKNOWN_STAGE",
        }
        session = Phase1Session.from_dict(data)
        assert session.current_stage == Phase1Stage.ALIGNMENT


# ======================================================================
# Phase1SegmentData conversion tests
# ======================================================================

class TestPhase1SegmentData:
    def test_from_manual_preserves_fields(self):
        points = [(5, 5), (15, 5), (15, 15), (5, 15)]
        mask = SegmentService.rasterize_polygon(points, (50, 50))
        bbox, centroid, area = SegmentService.compute_stats(mask)
        seg = ManualSegment(
            segment_id="seg-test",
            name="TestSeg",
            polygon_points=tuple(points),
            closed=True,
            mask_bytes=SegmentService.serialize_mask(mask),
            bounding_box=bbox,
            centroid=centroid,
            area_pixels=area,
        )
        sd = Phase1SegmentData.from_manual(seg)
        assert sd.segment_id == "seg-test"
        assert sd.name == "TestSeg"
        assert sd.polygon_points == points
        assert sd.closed is True
        assert sd.visible is True
        assert sd.stale is False

    def test_to_manual_restores_polygon_and_mask(self):
        points = [(5, 5), (15, 5), (15, 15), (5, 15)]
        sd = Phase1SegmentData(
            segment_id="seg-test",
            name="TestSeg",
            polygon_points=points,
            closed=True,
        )
        seg = sd.to_manual((50, 50))
        assert seg.segment_id == "seg-test"
        assert seg.name == "TestSeg"
        assert seg.polygon_points == tuple(points)
        mask = SegmentService.deserialize_mask(seg.mask_bytes)
        assert mask.shape == (50, 50)
        assert mask.sum() > 0
        assert seg.bounding_box is not None
        assert seg.area_pixels > 0

    def test_from_manual_to_manual_roundtrip(self):
        points = [(2, 3), (12, 3), (12, 13), (2, 13)]
        mask = SegmentService.rasterize_polygon(points, (30, 40))
        bbox, centroid, area = SegmentService.compute_stats(mask)
        seg1 = ManualSegment(
            segment_id="seg-rt",
            name="RoundTrip",
            polygon_points=tuple(points),
            closed=True,
            mask_bytes=SegmentService.serialize_mask(mask),
            bounding_box=bbox,
            centroid=centroid,
            area_pixels=area,
        )
        sd = Phase1SegmentData.from_manual(seg1)
        seg2 = sd.to_manual((30, 40))
        assert seg2.segment_id == seg1.segment_id
        assert seg2.name == seg1.name
        assert seg2.polygon_points == seg1.polygon_points
        assert seg2.area_pixels == seg1.area_pixels
        assert seg2.bounding_box == seg1.bounding_box
        assert seg2.visible == seg1.visible
        assert seg2.closed == seg1.closed


# ======================================================================
# Validation tests
# ======================================================================

def _make_simple_segment(
    name: str = "segmentNo1",
    shape: tuple[int, int] = (50, 60),
) -> ManualSegment:
    points = [(5, 5), (15, 5), (15, 15), (5, 15)]
    mask = SegmentService.rasterize_polygon(points, shape)
    bbox, centroid, area = SegmentService.compute_stats(mask)
    return ManualSegment(
        segment_id=f"seg-{name}",
        name=name,
        polygon_points=tuple(points),
        closed=True,
        mask_bytes=SegmentService.serialize_mask(mask),
        bounding_box=bbox,
        centroid=centroid,
        area_pixels=area,
    )


class TestPhase1Validation:
    def test_no_tiff_issues(self, qtbot, tmp_path):
        page = AtlasAlignmentPage()
        qtbot.addWidget(page)
        issues = page._validate_phase1_complete()
        assert any("No TIFF" in i for i in issues)

    def test_no_atlas_issues(self, qtbot, tmp_path):
        data = np.random.randint(0, 255, (50, 60), dtype=np.uint8)
        path = os.path.join(tmp_path, "test.tif")
        tifffile.imwrite(path, data)
        page = AtlasAlignmentPage()
        qtbot.addWidget(page)
        page.load_path(path)
        issues = page._validate_phase1_complete()
        assert any("No atlas" in i for i in issues)

    def test_no_transform_issues(self, qtbot, tmp_path):
        data = np.random.randint(0, 255, (50, 60), dtype=np.uint8)
        path = os.path.join(tmp_path, "test.tif")
        tifffile.imwrite(path, data)
        page = AtlasAlignmentPage()
        qtbot.addWidget(page)
        page.load_path(path)
        page.export_panel.set_rat_identity("R001", "M")
        page._on_fit_clicked()
        page._fitted_transform = None
        issues = page._validate_phase1_complete()
        assert any("no alignment" in i.lower() for i in issues)

    def test_default_transform_issues(self, qtbot, tmp_path):
        data = np.random.randint(0, 255, (50, 60), dtype=np.uint8)
        path = os.path.join(tmp_path, "test.tif")
        tifffile.imwrite(path, data)
        page = AtlasAlignmentPage()
        qtbot.addWidget(page)
        page.load_path(path)
        page.export_panel.set_rat_identity("R001", "M")
        page._on_fit_clicked()
        issues = page._validate_phase1_complete()
        assert any("default" in i.lower() for i in issues)

    def test_no_segments_issues(self, qtbot, tmp_path):
        page = _setup_validation_page(qtbot, tmp_path)
        issues = page._validate_phase1_complete()
        assert any("no segments" in i.lower() for i in issues)

    def test_duplicate_names_issues(self, qtbot, tmp_path):
        page = _setup_validation_page(qtbot, tmp_path)
        _add_segment(page, "DupeName")
        _add_segment(page, "DupeName")
        issues = page._validate_phase1_complete()
        assert any("duplicate" in i.lower() for i in issues)

    def test_missing_metadata_issues(self, qtbot, tmp_path):
        page = _setup_validation_page(qtbot, tmp_path)
        _add_segment(page, "M1")
        issues = page._validate_phase1_complete()
        assert any("metadata" in i.lower() for i in issues)

    def test_all_conditions_met(self, qtbot, tmp_path):
        page = _setup_validation_page(qtbot, tmp_path)
        _add_segment(page, "M1")
        page.export_panel.set_metadata(
            ExportMetadata(
                rat_id="R001",
                atlas_coordinate="Bregma -3.00",
                slice_id="S001",
            )
        )
        issues = page._validate_phase1_complete()
        assert len(issues) == 0


def _setup_validation_page(qtbot, tmp_path):
    data = np.random.randint(0, 255, (50, 60), dtype=np.uint8)
    path = os.path.join(tmp_path, "test.tif")
    tifffile.imwrite(path, data)

    # Create a fake atlas folder with a PNG
    atlas_dir = os.path.join(tmp_path, "atlas")
    os.makedirs(atlas_dir, exist_ok=True)
    atlas_data = np.random.randint(0, 255, (50, 60, 3), dtype=np.uint8)
    from PIL import Image
    Image.fromarray(atlas_data).save(os.path.join(atlas_dir, "001.png"))

    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    page.load_path(path)
    page.atlas_browser.load_folder(atlas_dir)
    page._on_superimpose()
    page.export_panel.set_rat_identity("R001", "M")
    page._on_fit_clicked()
    page._fitted_transform = AlignmentTransform(
        translate_x=10.0, translate_y=5.0
    )
    return page


_add_counter = 0


def _add_segment(page, name: str) -> str:
    global _add_counter
    _add_counter += 1
    points = [(5, 5), (15, 5), (15, 15), (5, 15)]
    mask = SegmentService.rasterize_polygon(points, (50, 60))
    bbox, centroid, area = SegmentService.compute_stats(mask)
    seg = ManualSegment(
        segment_id=f"seg-{name}-{_add_counter}",
        name=name,
        polygon_points=tuple(points),
        closed=True,
        mask_bytes=SegmentService.serialize_mask(mask),
        bounding_box=bbox,
        centroid=centroid,
        area_pixels=area,
    )
    page._segments[seg.segment_id] = seg
    page.segment_drawing_panel.add_segment(seg)
    return seg.segment_id


# ======================================================================
# Export summary tests
# ======================================================================

class TestExportSummary:
    def test_summary_shows_counts(self, qtbot, tmp_path):
        from arb.widgets.export_panel import ExportPanel

        panel = ExportPanel()
        panel.show()
        qtbot.addWidget(panel)
        results = [
            ExportResult(
                segment_id="s1", segment_name="M1", success=True,
                crop_path=str(tmp_path / "M1" / "M1.tif"),
            ),
            ExportResult(
                segment_id="s2", segment_name="M2", success=False,
                error="File error",
            ),
        ]
        panel.set_export_summary(results)
        assert panel.summary_group.isVisible()
        assert "1 succeeded" in panel.lbl_summary_counts.text()
        assert "1 failed" in panel.lbl_summary_counts.text()
        assert "2 total" in panel.lbl_summary_counts.text()

    def test_summary_detail_shows_paths(self, qtbot, tmp_path):
        from arb.widgets.export_panel import ExportPanel

        panel = ExportPanel()
        panel.show()
        qtbot.addWidget(panel)
        results = [
            ExportResult(
                segment_id="s1", segment_name="M1", success=True,
                crop_path=str(tmp_path / "M1" / "M1.tif"),
            ),
            ExportResult(
                segment_id="s2", segment_name="M2", success=False,
                error="File error",
            ),
        ]
        panel.set_export_summary(results)
        detail = panel.summary_detail.toPlainText()
        assert "M1" in detail
        assert "M1.tif" in detail
        assert "M2" in detail
        assert "File error" in detail
