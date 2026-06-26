from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class OutsideMode(str, Enum):
    BLACK = "black"
    TRANSPARENT = "transparent"
    KEEP = "keep"


@dataclass
class ExportMetadata:
    rat_id: str = ""
    atlas_coordinate: str = ""
    slice_id: str = ""
    hemisphere: str = ""
    experimental_group: str = ""
    sex: str = ""

    def is_complete(self) -> bool:
        return bool(self.rat_id and self.atlas_coordinate)

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.rat_id:
            missing.append("Rat ID")
        if not self.atlas_coordinate:
            missing.append("Atlas Coordinate")
        return missing


@dataclass
class ExportSettings:
    output_dir: str = ""
    outside_mode: OutsideMode = OutsideMode.KEEP
    save_binary_mask: bool = True
    save_png_preview: bool = False


@dataclass
class ExportResult:
    segment_id: str
    segment_name: str
    success: bool
    crop_path: Optional[str] = None
    mask_path: Optional[str] = None
    preview_path: Optional[str] = None
    error: Optional[str] = None
