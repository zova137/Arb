import json
import os

import numpy as np
import pytest
import tifffile

from arb.models.processed_segment import (
    ProcessedDataset,
    ProcessedSegmentRecord,
)
from arb.services.crop_mask_pairing_service import CropMaskPairingService
from arb.services.dataset_validation_service import (
    DatasetValidationService,
)
from arb.services.duplicate_detection_service import (
    DuplicateDetectionService,
)
from arb.services.file_discovery_service import FileDiscoveryService
from arb.services.metadata_loading_service import MetadataLoadingService
from arb.services.preview_service import PreviewService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def export_folder(tmp_path):
    """Creates a realistic Phase 1 export folder with one segment."""
    seg_dir = tmp_path / "segmentNo1"
    seg_dir.mkdir()

    # crop TIFF (10x10 uint16)
    crop = np.arange(100, dtype=np.uint16).reshape(10, 10)
    tifffile.imwrite(str(seg_dir / "segmentNo1.tif"), crop)

    # mask TIFF (10x10 uint8 binary)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:7, 3:9] = 1
    tifffile.imwrite(str(seg_dir / "segmentNo1_mask.tif"), mask)

    # preview PNG (excluded from dataset)
    from PIL import Image

    preview = np.zeros((10, 10, 3), dtype=np.uint8)
    Image.fromarray(preview).save(str(seg_dir / "segmentNo1_preview.png"))

    # overlay PNG (excluded)
    overlay = np.zeros((10, 10, 3), dtype=np.uint8)
    Image.fromarray(overlay).save(str(seg_dir / "segmentNo1_overlay.png"))

    # segments.json
    segments_data = {
        "rat_id": "R001",
        "atlas_coordinate": "-3.00",
        "slice_id": "S001",
        "hemisphere": "Left",
        "experimental_group": "Control",
        "sex": "Male",
        "source_tiff": "tiff1.tif",
        "atlas_file": "atlas.png",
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
                "atlas_file": "atlas.png",
                "crop_file": "segmentNo1.tif",
                "mask_file": "segmentNo1_mask.tif",
                "preview_file": None,
                "error": None,
            }
        ],
    }
    with open(tmp_path / "segments.json", "w") as f:
        json.dump(segments_data, f, indent=2)

    # alignment.json (should be ignored)
    with open(tmp_path / "alignment.json", "w") as f:
        json.dump({"source_tiff": "tiff1.tif"}, f)

    return tmp_path


@pytest.fixture
def multi_export_folders(tmp_path):
    """Creates two export folders with different rats."""
    # Folder 1: R001
    f1 = tmp_path / "R001"
    seg1_dir = f1 / "segmentNo1"
    seg1_dir.mkdir(parents=True)
    crop1 = np.ones((5, 5), dtype=np.uint16) * 100
    tifffile.imwrite(str(seg1_dir / "segmentNo1.tif"), crop1)
    mask1 = np.ones((5, 5), dtype=np.uint8)
    tifffile.imwrite(str(seg1_dir / "segmentNo1_mask.tif"), mask1)
    with open(f1 / "segments.json", "w") as f:
        json.dump(
            {
                "rat_id": "R001",
                "atlas_coordinate": "-2.00",
                "slice_id": "S001",
                "segments": [
                    {
                        "segment_name": "segmentNo1",
                        "crop_file": "segmentNo1.tif",
                        "rat_id": "R001",
                        "atlas_coordinate": "-2.00",
                        "slice_id": "S001",
                        "experimental_group": "Control",
                        "sex": "Female",
                    }
                ],
            },
            f,
        )

    # Folder 2: R002
    f2 = tmp_path / "R002"
    seg2_dir = f2 / "segmentNo1"
    seg2_dir.mkdir(parents=True)
    crop2 = np.ones((8, 8), dtype=np.uint8) * 50
    tifffile.imwrite(str(seg2_dir / "segmentNo1.tif"), crop2)
    with open(f2 / "segments.json", "w") as f:
        json.dump(
            {
                "rat_id": "R002",
                "atlas_coordinate": "-4.00",
                "slice_id": "S002",
                "segments": [
                    {
                        "segment_name": "segmentNo1",
                        "crop_file": "segmentNo1.tif",
                        "rat_id": "R002",
                        "atlas_coordinate": "-4.00",
                        "slice_id": "S002",
                        "experimental_group": "Treatment",
                        "sex": "Male",
                    }
                ],
            },
            f,
        )

    return tmp_path


# ---------------------------------------------------------------------------
# FileDiscoveryService
# ---------------------------------------------------------------------------


class TestFileDiscoveryService:
    def test_discover_export_folder(self, export_folder):
        result = FileDiscoveryService.discover([str(export_folder)], True)
        assert len(result.crop_files) == 1
        assert result.crop_files[0].endswith("segmentNo1.tif")
        assert len(result.mask_files) == 1
        assert result.mask_files[0].endswith("segmentNo1_mask.tif")
        assert len(result.preview_files) == 1  # _preview.png only
        assert len(result.overlay_files) == 1  # _overlay.png
        assert len(result.other_files) == 2  # segments.json + alignment.json

    def test_discover_non_recursive(self, export_folder):
        result = FileDiscoveryService.discover(
            [str(export_folder)], False
        )
        # Without recursion, files in subdirs are not found
        assert len(result.crop_files) == 0
        # JSON files at the root are found but in other_files
        assert len(result.other_files) > 0

    def test_discover_nonexistent_folder(self):
        result = FileDiscoveryService.discover(
            ["/nonexistent/path"], True
        )
        assert len(result.all_files) == 0

    def test_discover_multiple_folders(self, multi_export_folders):
        f1 = str(multi_export_folders / "R001")
        f2 = str(multi_export_folders / "R002")
        result = FileDiscoveryService.discover([f1, f2], True)
        assert len(result.crop_files) == 2
        assert len(result.mask_files) == 1  # R002 has no mask

    def test_ignores_unrelated_png(self, tmp_path):
        from PIL import Image

        img = Image.new("RGB", (10, 10))
        img.save(str(tmp_path / "readme.png"))
        result = FileDiscoveryService.discover([str(tmp_path)], True)
        assert len(result.crop_files) == 1  # PNG is a crop file
        assert len(result.preview_files) == 0

    def test_discover_empty_folder(self, tmp_path):
        result = FileDiscoveryService.discover([str(tmp_path)], True)
        assert len(result.all_files) == 0
        assert len(result.crop_files) == 0


# ---------------------------------------------------------------------------
# CropMaskPairingService
# ---------------------------------------------------------------------------


class TestCropMaskPairingService:
    def test_find_mask_for_crop(self, export_folder):
        crop = str(export_folder / "segmentNo1" / "segmentNo1.tif")
        masks = [
            str(export_folder / "segmentNo1" / "segmentNo1_mask.tif"),
            str(export_folder / "other" / "other_mask.tif"),
        ]
        found = CropMaskPairingService.find_mask_for_crop(crop, masks)
        assert found is not None
        assert found.endswith("segmentNo1_mask.tif")

    def test_find_mask_no_match(self, export_folder):
        crop = str(export_folder / "segmentNo1" / "segmentNo1.tif")
        masks = [
            str(export_folder / "other" / "other_mask.tif"),
        ]
        found = CropMaskPairingService.find_mask_for_crop(crop, masks)
        assert found is None

    def test_pair_all(self, export_folder):
        crops = [str(export_folder / "segmentNo1" / "segmentNo1.tif")]
        masks = [
            str(export_folder / "segmentNo1" / "segmentNo1_mask.tif"),
        ]
        pairs = CropMaskPairingService.pair_all(crops, masks)
        assert len(pairs) == 1
        crop, mask = pairs[0]
        assert crop.endswith("segmentNo1.tif")
        assert mask is not None
        assert mask.endswith("segmentNo1_mask.tif")

    def test_pair_all_no_masks(self, export_folder):
        crops = [str(export_folder / "segmentNo1" / "segmentNo1.tif")]
        pairs = CropMaskPairingService.pair_all(crops, [])
        assert len(pairs) == 1
        crop, mask = pairs[0]
        assert mask is None


# ---------------------------------------------------------------------------
# MetadataLoadingService
# ---------------------------------------------------------------------------


class TestMetadataLoadingService:
    def test_load_segments_json(self, export_folder):
        data = MetadataLoadingService.load_segments_json(
            str(export_folder)
        )
        assert data is not None
        assert data["rat_id"] == "R001"
        assert data["atlas_coordinate"] == "-3.00"

    def test_load_segments_json_missing(self, tmp_path):
        data = MetadataLoadingService.load_segments_json(str(tmp_path))
        assert data is None

    def test_load_segments_json_invalid(self, tmp_path):
        with open(tmp_path / "segments.json", "w") as f:
            f.write("not json")
        data = MetadataLoadingService.load_segments_json(str(tmp_path))
        assert data is None

    def test_find_export_root(self, export_folder):
        crop = str(export_folder / "segmentNo1" / "segmentNo1.tif")
        root = MetadataLoadingService.find_export_root(crop)
        assert root == str(export_folder)

    def test_find_metadata_for_crop(self, export_folder):
        crop = str(export_folder / "segmentNo1" / "segmentNo1.tif")
        meta = MetadataLoadingService.find_metadata_for_crop(
            crop, str(export_folder)
        )
        assert meta.get("rat_id") == "R001"
        assert meta.get("atlas_coordinate") == "-3.00"
        assert meta.get("slice_id") == "S001"
        assert meta.get("experimental_group") == "Control"
        assert meta.get("sex") == "Male"
        assert meta.get("segment_name") == "segmentNo1"

    def test_find_metadata_no_segments_json(self, tmp_path):
        crop = str(tmp_path / "segmentNo1.tif")
        meta = MetadataLoadingService.find_metadata_for_crop(
            crop, str(tmp_path)
        )
        assert meta == {}

    def test_parse_folder_structure(self):
        path = "/data/rat_R001/Control/-3.00mm/Slice_S001/segmentNo1.tif"
        meta = MetadataLoadingService.parse_folder_structure(path)
        assert meta.get("rat_id") == "R001"
        assert meta.get("atlas_coordinate") == "-3.00"
        assert meta.get("slice_id") == "S001"

    def test_parse_folder_structure_no_match(self):
        path = "/data/random/folder/file.tif"
        meta = MetadataLoadingService.parse_folder_structure(path)
        assert meta == {}

    def test_parse_filename_segment(self):
        meta = MetadataLoadingService.parse_filename(
            "/path/to/segmentNo42.tif"
        )
        assert meta.get("segment_name") == "segmentNo42"

    def test_parse_filename_no_match(self):
        meta = MetadataLoadingService.parse_filename(
            "/path/to/some_image.tif"
        )
        assert meta.get("segment_name") is None


# ---------------------------------------------------------------------------
# DatasetValidationService
# ---------------------------------------------------------------------------


class TestDatasetValidationService:
    def test_validate_valid_record(self, export_folder):
        crop = str(export_folder / "segmentNo1" / "segmentNo1.tif")
        mask = str(export_folder / "segmentNo1" / "segmentNo1_mask.tif")
        record = ProcessedSegmentRecord(
            record_id="r1",
            image_path=crop,
            mask_path=mask,
            width=10,
            height=10,
        )
        warnings = DatasetValidationService.validate_record(record)
        assert "Image dimensions" not in " ".join(warnings).lower()

    def test_validate_missing_mask(self, export_folder):
        crop = str(export_folder / "segmentNo1" / "segmentNo1.tif")
        record = ProcessedSegmentRecord(
            record_id="r1",
            image_path=crop,
            mask_path=str(
                export_folder / "segmentNo1" / "nonexistent.tif"
            ),
        )
        warnings = DatasetValidationService.validate_record(record)
        mask_warnings = [w for w in warnings if "not found" in w.lower()]
        assert len(mask_warnings) >= 1

    def test_validate_missing_image(self, tmp_path):
        record = ProcessedSegmentRecord(
            record_id="r1",
            image_path=str(tmp_path / "nonexistent.tif"),
        )
        warnings = DatasetValidationService.validate_record(record)
        assert any("not found" in w.lower() for w in warnings)

    def test_validate_dimension_mismatch(self, tmp_path):
        crop = tmp_path / "seg.tif"
        mask = tmp_path / "seg_mask.tif"
        tifffile.imwrite(str(crop), np.zeros((10, 10), dtype=np.uint16))
        tifffile.imwrite(str(mask), np.zeros((5, 5), dtype=np.uint8))
        record = ProcessedSegmentRecord(
            record_id="r1",
            image_path=str(crop),
            mask_path=str(mask),
        )
        warnings = DatasetValidationService.validate_record(record)
        dim_warnings = [
            w for w in warnings if "dimension" in w.lower()
        ]
        assert len(dim_warnings) >= 1

    def test_validate_dimension_match(self, tmp_path):
        crop = tmp_path / "seg.tif"
        mask = tmp_path / "seg_mask.tif"
        tifffile.imwrite(str(crop), np.zeros((10, 10), dtype=np.uint16))
        tifffile.imwrite(str(mask), np.zeros((10, 10), dtype=np.uint8))
        record = ProcessedSegmentRecord(
            record_id="r1",
            image_path=str(crop),
            mask_path=str(mask),
        )
        warnings = DatasetValidationService.validate_record(record)
        dim_warnings = [
            w for w in warnings if "dimension" in w.lower()
        ]
        assert len(dim_warnings) == 0

    def test_check_metadata_complete(self):
        record = ProcessedSegmentRecord(
            record_id="r1",
            rat_id="R001",
            atlas_coordinate="-3.00",
            slice_id="S001",
            segment_name="seg1",
        )
        issues = DatasetValidationService.check_metadata_complete(record)
        assert len(issues) == 0

    def test_check_metadata_incomplete(self):
        record = ProcessedSegmentRecord(
            record_id="r1",
        )
        issues = DatasetValidationService.check_metadata_complete(record)
        assert len(issues) == 4


# ---------------------------------------------------------------------------
# DuplicateDetectionService
# ---------------------------------------------------------------------------


class TestDuplicateDetectionService:
    def test_no_duplicates(self):
        records = [
            ProcessedSegmentRecord(
                record_id="r1", image_path="/a/1.tif"
            ),
            ProcessedSegmentRecord(
                record_id="r2", image_path="/b/2.tif"
            ),
        ]
        dups = DuplicateDetectionService.find_duplicate_record_ids(
            records
        )
        assert len(dups) == 0

    def test_finds_duplicates(self):
        records = [
            ProcessedSegmentRecord(
                record_id="r1", image_path="/a/dup.tif"
            ),
            ProcessedSegmentRecord(
                record_id="r2", image_path="/a/dup.tif"
            ),
        ]
        dups = DuplicateDetectionService.find_duplicate_record_ids(
            records
        )
        assert dups == {"r2"}

    def test_multiple_duplicates(self):
        records = [
            ProcessedSegmentRecord(
                record_id="r1", image_path="/a/x.tif"
            ),
            ProcessedSegmentRecord(
                record_id="r2", image_path="/a/x.tif"
            ),
            ProcessedSegmentRecord(
                record_id="r3", image_path="/b/y.tif"
            ),
            ProcessedSegmentRecord(
                record_id="r4", image_path="/b/y.tif"
            ),
        ]
        dups = DuplicateDetectionService.find_duplicate_record_ids(
            records
        )
        assert dups == {"r2", "r4"}


# ---------------------------------------------------------------------------
# PreviewService
# ---------------------------------------------------------------------------


class TestPreviewService:
    def test_load_tiff(self, export_folder):
        path = str(
            export_folder / "segmentNo1" / "segmentNo1.tif"
        )
        arr = PreviewService.load_array(path)
        assert arr.shape == (10, 10)
        assert arr.dtype == np.uint16

    def test_load_png(self, tmp_path):
        from PIL import Image

        img = Image.new("RGB", (20, 30), color=(128, 64, 0))
        path = str(tmp_path / "test.png")
        img.save(path)
        arr = PreviewService.load_array(path)
        assert arr.shape == (30, 20, 3)

    def test_preserves_dtype(self, export_folder):
        path = str(
            export_folder / "segmentNo1" / "segmentNo1.tif"
        )
        arr = PreviewService.load_array(path)
        assert arr.dtype == np.uint16

    def test_normalize_for_display(self):
        arr = np.array([0, 100, 200], dtype=np.uint16).reshape(1, 3)
        display = PreviewService.normalize_for_display(arr)
        assert display.dtype == np.uint8
        assert display[0, 0] == 0
        assert display[0, 2] == 255

    def test_normalize_constant(self):
        arr = np.ones((5, 5), dtype=np.uint16) * 42
        display = PreviewService.normalize_for_display(arr)
        assert display.dtype == np.uint8
        assert display.max() == 0  # all zeros

    def test_array_to_qimage_grayscale(self):
        arr = np.zeros((10, 10), dtype=np.uint8)
        qimage = PreviewService.array_to_qimage(arr)
        assert qimage.width() == 10
        assert qimage.height() == 10


# ---------------------------------------------------------------------------
# ProcessedDataset model
# ---------------------------------------------------------------------------


class TestProcessedDataset:
    def test_valid_count(self):
        ds = ProcessedDataset(
            records=[
                ProcessedSegmentRecord(
                    record_id="r1", valid=True
                ),
                ProcessedSegmentRecord(
                    record_id="r2", valid=False
                ),
                ProcessedSegmentRecord(
                    record_id="r3", valid=True
                ),
            ]
        )
        assert ds.valid_count == 2
        assert ds.invalid_count == 1

    def test_unique_rats(self):
        ds = ProcessedDataset(
            records=[
                ProcessedSegmentRecord(
                    record_id="r1", rat_id="R001"
                ),
                ProcessedSegmentRecord(
                    record_id="r2", rat_id="R001"
                ),
                ProcessedSegmentRecord(
                    record_id="r3", rat_id="R002"
                ),
                ProcessedSegmentRecord(
                    record_id="r4", rat_id=""
                ),
            ]
        )
        assert ds.unique_rats == {"R001", "R002"}

    def test_unique_segments(self):
        ds = ProcessedDataset(
            records=[
                ProcessedSegmentRecord(
                    record_id="r1", segment_name="segA"
                ),
                ProcessedSegmentRecord(
                    record_id="r2", segment_name="segA"
                ),
                ProcessedSegmentRecord(
                    record_id="r3", segment_name="segB"
                ),
            ]
        )
        assert ds.unique_segment_names == {"segA", "segB"}
