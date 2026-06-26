from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundaryExtractionSettings:
    mode: str = "auto"
    threshold: int = 128
    line_thickness: int = 2
    small_object_removal: int = 10
    gap_closing_distance: int = 5
    invert: bool = False
    # Dashed-line reconstruction
    max_dash_gap: int = 10
    max_angle_diff: float = 15.0
    max_lateral_offset: int = 5
    min_dash_length: int = 3
    solid_line_threshold: int = 30
    final_gap_cleanup: int = 0
