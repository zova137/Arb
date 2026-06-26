import numpy as np
import pytest

from arb.services.segment_service import SegmentService


# ---------------------------------------------------------------------------
# generate_segment_id
# ---------------------------------------------------------------------------


def test_generate_segment_id_unique():
    ids = {SegmentService.generate_segment_id() for _ in range(100)}
    assert len(ids) == 100
    for seg_id in ids:
        assert seg_id.startswith("segment-")


# ---------------------------------------------------------------------------
# validate_polygon_points
# ---------------------------------------------------------------------------


def test_validate_valid_triangle():
    valid, msg = SegmentService.validate_polygon_points(
        [(0, 0), (10, 0), (5, 10)]
    )
    assert valid
    assert msg == ""


def test_validate_rejects_less_than_3():
    valid, msg = SegmentService.validate_polygon_points([(0, 0), (10, 0)])
    assert not valid
    assert "at least 3" in msg


def test_validate_rejects_duplicate_points():
    valid, msg = SegmentService.validate_polygon_points(
        [(0, 0), (10, 0), (0, 0)]
    )
    assert not valid
    assert "unique" in msg


def test_validate_rejects_self_intersecting():
    valid, msg = SegmentService.validate_polygon_points(
        [(0, 0), (10, 10), (10, 0), (0, 10)]
    )
    assert not valid
    assert "self-intersecting" in msg


# ---------------------------------------------------------------------------
# is_self_intersecting
# ---------------------------------------------------------------------------


def test_self_intersecting_simple():
    assert SegmentService.is_self_intersecting(
        [(0, 0), (10, 10), (10, 0), (0, 10)]
    )


def test_not_self_intersecting():
    assert not SegmentService.is_self_intersecting(
        [(0, 0), (10, 0), (10, 10), (0, 10)]
    )


def test_not_self_intersecting_triangle():
    assert not SegmentService.is_self_intersecting(
        [(0, 0), (10, 0), (5, 10)]
    )


# ---------------------------------------------------------------------------
# rasterize_polygon
# ---------------------------------------------------------------------------


def test_rasterize_rectangle():
    mask = SegmentService.rasterize_polygon(
        [(2, 2), (7, 2), (7, 7), (2, 7)], (10, 10)
    )
    assert mask.shape == (10, 10)
    assert mask.dtype == np.uint8
    assert mask[5, 5] == 1
    assert mask[0, 0] == 0
    assert mask[9, 9] == 0
    # All interior pixels should be filled
    assert mask[2:8, 2:8].all()


def test_rasterize_preserves_tiff_shape():
    mask = SegmentService.rasterize_polygon(
        [(5, 5), (15, 5), (15, 15), (5, 15)], (20, 30)
    )
    assert mask.shape == (20, 30)


# ---------------------------------------------------------------------------
# compute_stats
# ---------------------------------------------------------------------------


def test_compute_stats_rectangle():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:7, 3:9] = 1
    bbox, centroid, area = SegmentService.compute_stats(mask)
    assert bbox == (3, 2, 6, 5)
    assert area == 5 * 6
    assert abs(centroid[0] - 5.5) < 0.1
    assert abs(centroid[1] - 4.0) < 0.1


def test_compute_stats_empty():
    mask = np.zeros((10, 10), dtype=np.uint8)
    bbox, centroid, area = SegmentService.compute_stats(mask)
    assert bbox == (0, 0, 0, 0)
    assert centroid == (0.0, 0.0)
    assert area == 0


# ---------------------------------------------------------------------------
# polygon_area
# ---------------------------------------------------------------------------


def test_polygon_area_rectangle():
    area = SegmentService.polygon_area([(0, 0), (10, 0), (10, 5), (0, 5)])
    assert abs(area - 50.0) < 0.01


def test_polygon_area_triangle():
    area = SegmentService.polygon_area([(0, 0), (10, 0), (5, 10)])
    assert abs(area - 50.0) < 0.01


def test_polygon_area_less_than_3():
    area = SegmentService.polygon_area([(0, 0), (10, 0)])
    assert area == 0.0


# ---------------------------------------------------------------------------
# mask serialization
# ---------------------------------------------------------------------------


def test_serialize_deserialize_roundtrip():
    original = np.zeros((10, 10), dtype=np.uint8)
    original[3:7, 2:9] = 1
    data = SegmentService.serialize_mask(original)
    restored = SegmentService.deserialize_mask(data)
    np.testing.assert_array_equal(original, restored)
