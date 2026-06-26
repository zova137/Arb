from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AlignmentTransform:
    translate_x: float = 0.0
    translate_y: float = 0.0
    rotation_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    opacity: float = 0.5
