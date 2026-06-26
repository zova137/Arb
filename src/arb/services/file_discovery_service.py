from __future__ import annotations

import os

from arb.models.processed_segment import FileRole

CROP_EXTENSIONS = {".tif", ".tiff", ".png", ".json"}
DERIVED_SUFFIXES = (
    "_mask",
    "_preview",
    "_overlay",
    "_normalized",
    "_corrected",
    "_background",
    "_skeleton",
    "_axon_mask",
    "_cleaned_mask",
)
IGNORED_FILES = {
    "alignment.json",
    "segments.json",
    "processing_config.json",
}


class FileDiscoveryResult:
    def __init__(self) -> None:
        self.all_files: list[str] = []
        self.crop_files: list[str] = []
        self.mask_files: list[str] = []
        self.preview_files: list[str] = []
        self.overlay_files: list[str] = []
        self.other_files: list[str] = []


class FileDiscoveryService:

    @staticmethod
    def discover(
        folders: list[str], include_subfolders: bool
    ) -> FileDiscoveryResult:
        result = FileDiscoveryResult()
        for folder in folders:
            if not os.path.isdir(folder):
                continue
            result.all_files.extend(
                FileDiscoveryService._walk(folder, include_subfolders)
            )
        result.all_files.sort()
        FileDiscoveryService._classify(result)
        return result

    @staticmethod
    def _walk(folder: str, recursive: bool) -> list[str]:
        files: list[str] = []
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if entry.is_file():
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext in CROP_EXTENSIONS:
                            files.append(entry.path)
                        elif entry.name in IGNORED_FILES:
                            continue
                        elif entry.name.endswith(".json"):
                            files.append(entry.path)
                    elif entry.is_dir() and recursive:
                        files.extend(
                            FileDiscoveryService._walk(
                                entry.path, recursive
                            )
                        )
                except OSError:
                    continue
        return files

    @staticmethod
    def _classify(result: FileDiscoveryResult) -> None:
        for fp in result.all_files:
            basename = os.path.basename(fp)
            stem, ext = os.path.splitext(basename)
            ext_lower = ext.lower()

            if basename in IGNORED_FILES:
                result.other_files.append(fp)
                continue

            if basename.endswith(".json"):
                result.other_files.append(fp)
                continue

            if ext_lower == ".png":
                if stem.endswith("_preview") or stem.endswith("_overlay"):
                    if stem.endswith("_overlay"):
                        result.overlay_files.append(fp)
                    else:
                        result.preview_files.append(fp)
                    continue

            if ext_lower in (".tif", ".tiff"):
                if stem.endswith("_mask"):
                    result.mask_files.append(fp)
                    continue
                if any(stem.endswith(s) for s in DERIVED_SUFFIXES):
                    if stem.endswith("_normalized"):
                        result.other_files.append(fp)
                    elif stem.endswith("_corrected"):
                        result.other_files.append(fp)
                    else:
                        result.other_files.append(fp)
                    continue

            result.crop_files.append(fp)
