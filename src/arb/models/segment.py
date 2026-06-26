from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ManualSegment:
    segment_id: str
    name: str
    polygon_points: tuple[tuple[float, float], ...]
    snapped_points: tuple[tuple[float, float], ...] = ()
    snapped_flags: tuple[bool, ...] = ()
    closed: bool = False
    mask_bytes: Optional[bytes] = None
    bounding_box: Optional[tuple[int, int, int, int]] = None
    centroid: Optional[tuple[float, float]] = None
    area_pixels: int = 0
    visible: bool = True
    stale: bool = False


@dataclass
class SegmentDrawingState:
    is_drawing: bool = False
    active_points: list[tuple[float, float]] = field(default_factory=list)
    snap_enabled: bool = True
    snap_radius: int = 10
    edge_snap_enabled: bool = False
    selected_segment_id: Optional[str] = None
