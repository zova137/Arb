import pickle

import pytest

from arb.models.segment import ManualSegment, SegmentDrawingState


def test_manual_segment_creation():
    seg = ManualSegment(
        segment_id="seg-001",
        name="M1",
        polygon_points=((0, 0), (10, 0), (10, 10)),
    )
    assert seg.segment_id == "seg-001"
    assert seg.name == "M1"
    assert len(seg.polygon_points) == 3
    assert not seg.closed
    assert seg.visible
    assert not seg.stale


def test_manual_segment_frozen():
    seg = ManualSegment(
        segment_id="seg-001",
        name="M1",
        polygon_points=((0, 0), (10, 0), (10, 10)),
    )
    with pytest.raises(AttributeError):
        seg.name = "M2"


def test_manual_segment_defaults():
    seg = ManualSegment(
        segment_id="seg-001",
        name="M1",
        polygon_points=((0, 0), (10, 0), (10, 10)),
    )
    assert seg.snapped_points == ()
    assert seg.snapped_flags == ()
    assert seg.mask_bytes is None
    assert seg.bounding_box is None
    assert seg.centroid is None
    assert seg.area_pixels == 0


def test_drawing_state_defaults():
    ds = SegmentDrawingState()
    assert not ds.is_drawing
    assert ds.active_points == []
    assert ds.snap_enabled
    assert ds.snap_radius == 10
    assert not ds.edge_snap_enabled
    assert ds.selected_segment_id is None


def test_drawing_state_mutable():
    ds = SegmentDrawingState()
    ds.is_drawing = True
    ds.active_points.append((5.0, 10.0))
    ds.snap_radius = 20
    assert ds.is_drawing
    assert ds.active_points == [(5.0, 10.0)]
    assert ds.snap_radius == 20
