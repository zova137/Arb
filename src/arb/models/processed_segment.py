from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class FileRole(str, Enum):
    SCIENTIFIC_SEGMENT = "scientific_segment"
    ANATOMICAL_MASK = "anatomical_mask"
    PREVIEW = "preview"
    OVERLAY = "overlay"
    NORMALIZED_OUTPUT = "normalized_output"
    BACKGROUND_CORRECTED_OUTPUT = "background_corrected_output"
    UNKNOWN = "unknown"


@dataclass
class ProcessedSegmentRecord:
    record_id: str
    rat_id: str = ""
    experimental_group: str = ""
    sex: str = ""
    atlas_coordinate: str = ""
    slice_id: str = ""
    hemisphere: str = ""
    segment_name: str = ""
    image_path: str = ""
    mask_path: Optional[str] = None
    source_tiff: str = ""
    width: int = 0
    height: int = 0
    dtype: str = ""
    valid: bool = True
    warnings: list[str] = field(default_factory=list)
    file_role: FileRole = FileRole.SCIENTIFIC_SEGMENT


@dataclass
class ProcessedDataset:
    records: list[ProcessedSegmentRecord] = field(default_factory=list)
    source_folders: list[str] = field(default_factory=list)

    @property
    def valid_count(self) -> int:
        return sum(1 for r in self.records if r.valid)

    @property
    def invalid_count(self) -> int:
        return sum(1 for r in self.records if not r.valid)

    @property
    def unique_rats(self) -> set[str]:
        return {r.rat_id for r in self.records if r.rat_id}

    @property
    def unique_segment_names(self) -> set[str]:
        return {r.segment_name for r in self.records if r.segment_name}
