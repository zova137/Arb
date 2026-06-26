import pytest

from arb.models.export import ExportMetadata, ExportResult, ExportSettings, OutsideMode


class TestOutsideMode:
    def test_black_value(self):
        assert OutsideMode.BLACK.value == "black"

    def test_transparent_value(self):
        assert OutsideMode.TRANSPARENT.value == "transparent"

    def test_keep_value(self):
        assert OutsideMode.KEEP.value == "keep"

    def test_all_members_present(self):
        members = set(OutsideMode)
        assert members == {OutsideMode.BLACK, OutsideMode.TRANSPARENT, OutsideMode.KEEP}


class TestExportSettings:
    def test_defaults(self):
        s = ExportSettings()
        assert s.output_dir == ""
        assert s.outside_mode == OutsideMode.KEEP
        assert s.save_binary_mask is True
        assert s.save_png_preview is False

    def test_custom_values(self):
        s = ExportSettings(
            output_dir="/tmp/out",
            outside_mode=OutsideMode.BLACK,
            save_binary_mask=False,
            save_png_preview=True,
        )
        assert s.output_dir == "/tmp/out"
        assert s.outside_mode == OutsideMode.BLACK
        assert s.save_binary_mask is False
        assert s.save_png_preview is True


class TestExportResult:
    def test_success_result(self):
        r = ExportResult(
            segment_id="seg-001",
            segment_name="M1",
            success=True,
            crop_path="/out/M1/M1.tif",
            mask_path="/out/M1/M1_mask.tif",
        )
        assert r.segment_id == "seg-001"
        assert r.segment_name == "M1"
        assert r.success is True
        assert r.crop_path == "/out/M1/M1.tif"
        assert r.mask_path == "/out/M1/M1_mask.tif"
        assert r.preview_path is None
        assert r.error is None

    def test_failure_result(self):
        r = ExportResult(
            segment_id="seg-002",
            segment_name="M2",
            success=False,
            error="Something broke",
        )
        assert r.segment_id == "seg-002"
        assert r.success is False
        assert r.error == "Something broke"
        assert r.crop_path is None

    def test_with_preview(self):
        r = ExportResult(
            segment_id="seg-003",
            segment_name="M3",
            success=True,
            preview_path="/out/M3/M3_preview.png",
        )
        assert r.preview_path == "/out/M3/M3_preview.png"


class TestExportMetadata:
    def test_defaults_empty(self):
        m = ExportMetadata()
        assert m.rat_id == ""
        assert m.atlas_coordinate == ""
        assert m.slice_id == ""
        assert m.hemisphere == ""
        assert m.experimental_group == ""
        assert m.sex == ""

    def test_is_complete_returns_true(self):
        m = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        assert m.is_complete() is True

    def test_is_complete_missing_rat_id(self):
        m = ExportMetadata(
            rat_id="",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        assert m.is_complete() is False

    def test_is_complete_missing_coordinate(self):
        m = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="",
            slice_id="S001",
        )
        assert m.is_complete() is False

    def test_is_complete_all_empty(self):
        m = ExportMetadata()
        assert m.is_complete() is False

    def test_missing_fields_none(self):
        m = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
        )
        assert m.missing_fields() == []

    def test_missing_fields_rat_id(self):
        m = ExportMetadata(
            rat_id="",
            atlas_coordinate="Bregma -3.00",
        )
        assert m.missing_fields() == ["Rat ID"]

    def test_missing_fields_all(self):
        m = ExportMetadata()
        missing = m.missing_fields()
        assert "Rat ID" in missing
        assert "Atlas Coordinate" in missing
        assert len(missing) == 2

    def test_optional_fields_not_required_for_complete(self):
        m = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        assert m.is_complete() is True
        assert m.hemisphere == ""
        assert m.experimental_group == ""
        assert m.sex == ""
