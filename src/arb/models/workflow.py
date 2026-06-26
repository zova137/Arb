from __future__ import annotations

from enum import Enum


class Phase1Stage(str, Enum):
    ALIGNMENT = "ALIGNMENT"
    SEGMENTATION = "SEGMENTATION"
    EXPORT = "EXPORT"
