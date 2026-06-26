from __future__ import annotations

import json
import os
import re
from typing import Optional


class MetadataLoadingService:

    @staticmethod
    def load_segments_json(folder: str) -> Optional[dict]:
        path = os.path.join(folder, "segments.json")
        if not os.path.isfile(path):
            return None
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    @staticmethod
    def find_export_root(crop_path: str) -> Optional[str]:
        parent = os.path.dirname(crop_path)
        if not parent:
            return None
        grandparent = os.path.dirname(parent)
        if not grandparent:
            return None
        return grandparent

    @staticmethod
    def find_metadata_for_crop(
        crop_path: str, folder: str
    ) -> dict[str, str]:
        meta: dict[str, str] = {}
        segments_data = MetadataLoadingService.load_segments_json(folder)
        if segments_data:
            crop_basename = os.path.basename(crop_path)
            crop_stem, _ = os.path.splitext(crop_basename)
            segments = segments_data.get("segments", [])
            if isinstance(segments, list):
                for seg in segments:
                    if not isinstance(seg, dict):
                        continue
                    seg_name = seg.get("segment_name", "")
                    crop_file = seg.get("crop_file", "")
                    if crop_file == crop_basename or seg_name == crop_stem:
                        meta.setdefault(
                            "rat_id", str(seg.get("rat_id", ""))
                        )
                        meta.setdefault(
                            "experimental_group",
                            str(seg.get("experimental_group", "")),
                        )
                        meta.setdefault("sex", str(seg.get("sex", "")))
                        meta.setdefault(
                            "atlas_coordinate",
                            str(seg.get("atlas_coordinate", "")),
                        )
                        meta.setdefault(
                            "slice_id", str(seg.get("slice_id", ""))
                        )
                        meta.setdefault(
                            "hemisphere", str(seg.get("hemisphere", ""))
                        )
                        meta.setdefault(
                            "segment_name", seg_name
                        )
                        meta.setdefault(
                            "source_tiff",
                            str(seg.get("source_tiff", "")),
                        )
                        break
        return meta

    @staticmethod
    def parse_folder_structure(
        crop_path: str,
    ) -> dict[str, str]:
        meta: dict[str, str] = {}
        parts = crop_path.replace("\\", "/").split("/")
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            lower = part.lower()
            m = re.match(r"^rat[_\-]?(\w+)$", lower, re.IGNORECASE)
            if m:
                meta.setdefault("rat_id", m.group(1).upper())
                continue
            m = re.match(
                r"^(-?\d+\.?\d*)\s*mm$", lower, re.IGNORECASE
            )
            if m:
                meta.setdefault("atlas_coordinate", m.group(1))
                continue
            m = re.match(
                r"^slice[_\-]?(\w+)$", lower, re.IGNORECASE
            )
            if m:
                meta.setdefault("slice_id", m.group(1).upper())
                continue
        return meta

    @staticmethod
    def parse_filename(filename: str) -> dict[str, str]:
        meta: dict[str, str] = {}
        stem, _ = os.path.splitext(os.path.basename(filename))
        if re.match(r"^segmentNo\d+$", stem, re.IGNORECASE):
            meta["segment_name"] = stem
        return meta
