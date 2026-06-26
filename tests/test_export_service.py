import json
import os

import numpy as np
import pytest

from arb.models.alignment import AlignmentTransform
from arb.models.export import ExportMetadata, ExportResult, ExportSettings, OutsideMode
from arb.models.segment import ManualSegment
from arb.services.export_service import ExportService
from arb.services.segment_service import SegmentService


@pytest.fixture
def sample_tiff():
    return np.arange(100, dtype=np.uint16).reshape(10, 10)


@pytest.fixture
def sample_mask():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:7, 3:9] = 1
    return mask


@pytest.fixture
def sample_bbox():
    return (3, 2, 6, 5)


@pytest.fixture
def sample_segment():
    points = [(3, 2), (9, 2), (9, 7), (3, 7)]
    mask = SegmentService.rasterize_polygon(points, (10, 10))
    bbox, centroid, area = SegmentService.compute_stats(mask)
    return ManualSegment(
        segment_id="seg-test-001",
        name="TestRegion",
        polygon_points=tuple(points),
        closed=True,
        mask_bytes=SegmentService.serialize_mask(mask),
        bounding_box=bbox,
        centroid=centroid,
        area_pixels=area,
    )


# ---------------------------------------------------------------------------
# crop_segment
# ---------------------------------------------------------------------------


class TestCropSegment:
    def test_crops_correct_region(self, sample_tiff, sample_bbox):
        crop = ExportService.crop_segment(sample_tiff, None, sample_bbox)
        x, y, w, h = sample_bbox
        expected = sample_tiff[y : y + h, x : x + w]
        np.testing.assert_array_equal(crop, expected)

    def test_crop_returns_view(self, sample_tiff, sample_bbox):
        crop = ExportService.crop_segment(sample_tiff, None, sample_bbox)
        crop[0, 0] = 999
        assert sample_tiff[sample_bbox[1], sample_bbox[0]] == 999


# ---------------------------------------------------------------------------
# apply_outside_mode
# ---------------------------------------------------------------------------


class TestApplyOutsideMode:
    def test_keep_returns_copy(self, sample_tiff, sample_mask, sample_bbox):
        crop = ExportService.crop_segment(sample_tiff, None, sample_bbox)
        mask_crop = ExportService.crop_mask(sample_mask, sample_bbox)
        result = ExportService.apply_outside_mode(crop, mask_crop, OutsideMode.KEEP)
        expected = crop.copy()
        np.testing.assert_array_equal(result, expected)
        assert result is not crop

    def test_keep_preserves_all_values(self, sample_tiff, sample_mask, sample_bbox):
        crop = ExportService.crop_segment(sample_tiff, None, sample_bbox)
        mask_crop = ExportService.crop_mask(sample_mask, sample_bbox)
        result = ExportService.apply_outside_mode(crop, mask_crop, OutsideMode.KEEP)
        np.testing.assert_array_equal(result, crop)

    def test_black_zeros_outside_mask(self):
        tiff = np.ones((10, 10), dtype=np.uint16) * 255
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:5, 2:5] = 1
        bbox = (2, 2, 6, 6)
        crop = ExportService.crop_segment(tiff, None, bbox)
        mask_crop = ExportService.crop_mask(mask, bbox)
        result = ExportService.apply_outside_mode(crop, mask_crop, OutsideMode.BLACK)
        assert (result[mask_crop > 0] == 255).all()
        assert (result[mask_crop == 0] == 0).all()

    def test_black_2d(self):
        crop = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint16)
        mask = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8)
        result = ExportService.apply_outside_mode(crop, mask, OutsideMode.BLACK)
        assert result[1, 1] == 5
        assert result[0, 0] == 0
        assert result[2, 2] == 0

    def test_black_3d(self):
        crop = np.ones((3, 3, 3), dtype=np.uint16) * 100
        mask = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8)
        crop[1, 1, :] = [50, 60, 70]
        result = ExportService.apply_outside_mode(crop, mask, OutsideMode.BLACK)
        np.testing.assert_array_equal(result[1, 1], [50, 60, 70])
        assert result[0, 0, 0] == 0
        assert result[2, 2, 2] == 0

    def test_transparent_returns_rgba(self):
        crop = np.array([[1, 2], [3, 4]], dtype=np.uint16)
        mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        result = ExportService.apply_outside_mode(crop, mask, OutsideMode.TRANSPARENT)
        assert result.shape == (2, 2, 4)
        assert result.dtype == np.uint16
        # Alpha should be max uint16 inside mask, 0 outside
        assert result[0, 0, 3] == 0
        assert result[0, 1, 3] == 65535
        assert result[1, 0, 3] == 65535
        assert result[1, 1, 3] == 0
        # RGB channels should have original values
        assert result[0, 0, 0] == 1
        assert result[0, 0, 1] == 1
        assert result[0, 1, 0] == 2

    def test_transparent_rgb_input(self):
        crop = np.ones((2, 2, 3), dtype=np.uint8) * 100
        mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        result = ExportService.apply_outside_mode(crop, mask, OutsideMode.TRANSPARENT)
        assert result.shape == (2, 2, 4)
        assert result[0, 1, 3] == 255
        assert result[0, 0, 3] == 0


# ---------------------------------------------------------------------------
# crop_mask
# ---------------------------------------------------------------------------


class TestCropMask:
    def test_crops_mask(self, sample_mask, sample_bbox):
        cropped = ExportService.crop_mask(sample_mask, sample_bbox)
        x, y, w, h = sample_bbox
        expected = sample_mask[y : y + h, x : x + w]
        np.testing.assert_array_equal(cropped, expected)

    def test_returns_copy(self, sample_mask, sample_bbox):
        cropped = ExportService.crop_mask(sample_mask, sample_bbox)
        cropped[0, 0] = 99
        assert sample_mask[sample_bbox[1], sample_bbox[0]] != 99


# ---------------------------------------------------------------------------
# _detect_boundary
# ---------------------------------------------------------------------------


class TestDetectBoundary:
    def test_simple_rectangle_boundary(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:7, 3:9] = 1
        boundary = ExportService._detect_boundary(mask)
        assert boundary[3, 3]
        assert boundary[4, 8]
        assert not boundary[4, 5]

    def test_no_mask_no_boundary(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        boundary = ExportService._detect_boundary(mask)
        assert (~boundary).all()

    def test_full_mask_interior_not_boundary(self):
        mask = np.ones((5, 5), dtype=np.uint8)
        boundary = ExportService._detect_boundary(mask)
        assert not boundary[2, 2]

    def test_single_pixel(self):
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[2, 2] = 1
        boundary = ExportService._detect_boundary(mask)
        assert boundary[2, 2]

    def test_isolated_interior_pixel_not_boundary(self):
        mask = np.zeros((7, 7), dtype=np.uint8)
        mask[2:5, 2:5] = 1
        boundary = ExportService._detect_boundary(mask)
        assert not boundary[3, 3]
        assert boundary[2, 2]

    def test_boundary_at_interior_edges(self):
        mask = np.zeros((6, 6), dtype=np.uint8)
        mask[1:4, 1:4] = 1
        boundary = ExportService._detect_boundary(mask)
        assert boundary[1, 1]
        assert boundary[2, 1]
        assert boundary[3, 2]
        assert not boundary[2, 2]


# ---------------------------------------------------------------------------
# save_tiff, save_mask, save_preview (I/O)
# ---------------------------------------------------------------------------


class TestSaveTiff:
    def test_saves_and_reloads(self, tmp_path):
        data = np.array([[1, 2], [3, 4]], dtype=np.uint16)
        path = str(tmp_path / "test.tif")
        ExportService.save_tiff(path, data)
        assert os.path.isfile(path)

        import tifffile
        reloaded = tifffile.imread(path)
        np.testing.assert_array_equal(reloaded, data)

    def test_creates_parent_dirs(self, tmp_path):
        data = np.ones((2, 2), dtype=np.uint8)
        path = str(tmp_path / "a" / "b" / "test.tif")
        ExportService.save_tiff(path, data)
        assert os.path.isfile(path)

    def test_preserves_dtype(self, tmp_path):
        data = np.ones((2, 2), dtype=np.float32)
        path = str(tmp_path / "float.tif")
        ExportService.save_tiff(path, data)

        import tifffile
        reloaded = tifffile.imread(path)
        assert reloaded.dtype == np.float32


class TestSaveMask:
    def test_saves_binary(self, tmp_path):
        mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        path = str(tmp_path / "mask.tif")
        ExportService.save_mask(path, mask)
        assert os.path.isfile(path)

        import tifffile
        reloaded = tifffile.imread(path)
        assert reloaded.dtype == np.uint8
        np.testing.assert_array_equal(reloaded, mask)

    def test_creates_parent_dirs(self, tmp_path):
        mask = np.ones((2, 2), dtype=np.uint8)
        path = str(tmp_path / "x" / "y" / "mask.tif")
        ExportService.save_mask(path, mask)
        assert os.path.isfile(path)

    def test_non_binary_input_converted(self, tmp_path):
        mask = np.array([[0, 2], [3, 0]], dtype=np.uint8)
        path = str(tmp_path / "conv.tif")
        ExportService.save_mask(path, mask)
        import tifffile
        reloaded = tifffile.imread(path)
        expected = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(reloaded, expected)


class TestSavePreview:
    def test_saves_png(self, tmp_path):
        crop = np.ones((5, 5), dtype=np.uint16) * 100
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:4, 1:4] = 1
        path = str(tmp_path / "preview.png")
        ExportService.save_preview(path, crop, mask)
        assert os.path.isfile(path)
        assert path.endswith(".png")

    def test_creates_parent_dirs(self, tmp_path):
        crop = np.ones((3, 3), dtype=np.uint16)
        mask = np.zeros((3, 3), dtype=np.uint8)
        mask[1, 1] = 1
        path = str(tmp_path / "a" / "b" / "prev.png")
        ExportService.save_preview(path, crop, mask)
        assert os.path.isfile(path)

    def test_boundary_drawn_on_preview(self, tmp_path):
        crop = np.ones((5, 5), dtype=np.uint16) * 100
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:4, 1:4] = 1
        path = str(tmp_path / "boundary.png")
        ExportService.save_preview(path, crop, mask)

        from PIL import Image
        img = Image.open(path)
        arr = np.array(img)
        assert arr.shape == (5, 5, 3)
        boundary_pixel = arr[1, 1]
        assert boundary_pixel[1] > 0

    def test_grayscale_crop_rgb_output(self, tmp_path):
        crop = np.ones((3, 3), dtype=np.uint16) * 100
        mask = np.zeros((3, 3), dtype=np.uint8)
        mask[1, 1] = 1
        path = str(tmp_path / "gray.png")
        ExportService.save_preview(path, crop, mask)

        from PIL import Image
        img = Image.open(path)
        assert img.mode == "RGB"

    def test_3d_crop_converted_to_grayscale(self, tmp_path):
        crop = np.ones((3, 3, 3), dtype=np.uint16) * 100
        mask = np.zeros((3, 3), dtype=np.uint8)
        mask[1, 1] = 1
        path = str(tmp_path / "rgb.png")
        ExportService.save_preview(path, crop, mask)

        from PIL import Image
        img = Image.open(path)
        assert img.mode == "RGB"


# ---------------------------------------------------------------------------
# export_segment
# ---------------------------------------------------------------------------


class TestExportSegment:
    def test_export_success(self, sample_segment, sample_tiff, tmp_path):
        settings = ExportSettings(
            output_dir=str(tmp_path),
            save_binary_mask=True,
            save_png_preview=True,
        )
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        result = ExportService.export_segment(
            sample_segment,
            sample_tiff,
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
            meta,
            settings,
        )
        assert result.success is True
        assert result.segment_name == "TestRegion"
        assert result.crop_path is not None
        assert os.path.isfile(result.crop_path)
        assert result.mask_path is not None
        assert os.path.isfile(result.mask_path)
        assert result.preview_path is not None
        assert os.path.isfile(result.preview_path)

    def test_export_no_mask_or_preview(self, sample_segment, sample_tiff, tmp_path):
        settings = ExportSettings(
            output_dir=str(tmp_path),
            save_binary_mask=False,
            save_png_preview=False,
        )
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        result = ExportService.export_segment(
            sample_segment,
            sample_tiff,
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
            meta,
            settings,
        )
        assert result.success is True
        assert result.crop_path is not None
        assert os.path.isfile(result.crop_path)
        assert result.mask_path is None
        assert result.preview_path is None

    def test_export_black_mode(self, sample_segment, sample_tiff, tmp_path):
        settings = ExportSettings(
            output_dir=str(tmp_path),
            outside_mode=OutsideMode.BLACK,
        )
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        result = ExportService.export_segment(
            sample_segment,
            sample_tiff,
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
            meta,
            settings,
        )
        assert result.success is True

        import tifffile
        crop = tifffile.imread(result.crop_path)
        assert crop.dtype == sample_tiff.dtype

    def test_export_failure_invalid_name(self, sample_segment, sample_tiff, tmp_path):
        bad_seg = ManualSegment(
            segment_id="bad",
            name="",
            polygon_points=((0, 0), (1, 0), (0, 1)),
        )
        settings = ExportSettings(output_dir=str(tmp_path))
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        result = ExportService.export_segment(
            bad_seg,
            sample_tiff,
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
            meta,
            settings,
        )
        assert result.success is False
        assert result.error is not None


# ---------------------------------------------------------------------------
# export_all
# ---------------------------------------------------------------------------


class TestExportAll:
    def test_export_multiple_segments(self, sample_segment, sample_tiff, tmp_path):
        seg2 = ManualSegment(
            segment_id="seg-test-002",
            name="Region2",
            polygon_points=((0, 0), (5, 0), (5, 5), (0, 5)),
            closed=True,
            mask_bytes=SegmentService.serialize_mask(
                SegmentService.rasterize_polygon(
                    [(0, 0), (5, 0), (5, 5), (0, 5)], (10, 10)
                )
            ),
            bounding_box=(0, 0, 5, 5),
            centroid=(2.5, 2.5),
            area_pixels=25,
        )
        settings = ExportSettings(output_dir=str(tmp_path))
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        results = ExportService.export_all(
            [sample_segment, seg2],
            sample_tiff,
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
            meta,
            settings,
        )
        assert len(results) == 2
        assert all(r.success for r in results)

    def test_one_fails_others_succeed(self, sample_segment, sample_tiff, tmp_path):
        bad_seg = ManualSegment(
            segment_id="bad",
            name="",
            polygon_points=((0, 0), (1, 0), (0, 1)),
        )
        settings = ExportSettings(output_dir=str(tmp_path))
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        results = ExportService.export_all(
            [sample_segment, bad_seg],
            sample_tiff,
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
            meta,
            settings,
        )
        assert len(results) == 2
        assert results[0].success is True
        assert results[1].success is False

    def test_empty_segments(self, sample_tiff, tmp_path):
        settings = ExportSettings(output_dir=str(tmp_path))
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
        )
        results = ExportService.export_all(
            [],
            sample_tiff,
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
            meta,
            settings,
        )
        assert results == []


# ---------------------------------------------------------------------------
# save_alignment_json
# ---------------------------------------------------------------------------


class TestSaveAlignmentJson:
    def test_saves_json(self, tmp_path):
        transform = AlignmentTransform(
            translate_x=10.0,
            translate_y=20.0,
            rotation_deg=5.0,
            scale_x=1.5,
            scale_y=0.8,
        )
        path = ExportService.save_alignment_json(
            str(tmp_path),
            "test.tif",
            "atlas.png",
            transform,
        )
        assert os.path.isfile(path)
        with open(path) as f:
            data = json.load(f)
        assert data["source_tiff"] == "test.tif"
        assert data["atlas_file"] == "atlas.png"
        assert data["translation_x"] == 10.0
        assert data["translation_y"] == 20.0
        assert data["rotation_degrees"] == 5.0
        assert data["scale_x"] == 1.5
        assert data["scale_y"] == 0.8
        assert "alignment_timestamp" in data
        assert "application_version" in data

    def test_creates_parent_dirs(self, tmp_path):
        path = ExportService.save_alignment_json(
            str(tmp_path / "subdir"),
            "test.tif",
            "atlas.png",
            AlignmentTransform(),
        )
        assert os.path.isfile(path)


# ---------------------------------------------------------------------------
# save_segments_json
# ---------------------------------------------------------------------------


class TestSaveSegmentsJson:
    def test_saves_json_with_segments(self, tmp_path):
        results = [
            ExportResult(
                segment_id="seg-001",
                segment_name="M1",
                success=True,
                crop_path="/out/M1/M1.tif",
                mask_path="/out/M1/M1_mask.tif",
            ),
            ExportResult(
                segment_id="seg-002",
                segment_name="M2",
                success=False,
                error="fail",
            ),
        ]
        tiff = np.ones((2, 2), dtype=np.uint8)
        meta = ExportMetadata(
            rat_id="R001",
            atlas_coordinate="Bregma -3.00",
            slice_id="S001",
            hemisphere="Left",
            experimental_group="Control",
            sex="Male",
        )
        path = ExportService.save_segments_json(
            str(tmp_path),
            results,
            tiff,
            meta,
            "test.tif",
            "atlas.png",
        )
        assert os.path.isfile(path)

        with open(path) as f:
            data = json.load(f)
        assert data["rat_id"] == "R001"
        assert data["atlas_coordinate"] == "Bregma -3.00"
        assert data["slice_id"] == "S001"
        assert data["hemisphere"] == "Left"
        assert data["experimental_group"] == "Control"
        assert data["sex"] == "Male"
        assert len(data["segments"]) == 2

        seg1 = data["segments"][0]
        assert seg1["segment_name"] == "M1"
        assert seg1["export_success"] is True
        assert seg1["crop_file"] == "M1.tif"
        assert seg1["mask_file"] == "M1_mask.tif"

        seg2 = data["segments"][1]
        assert seg2["segment_name"] == "M2"
        assert seg2["export_success"] is False
        assert seg2["error"] == "fail"
