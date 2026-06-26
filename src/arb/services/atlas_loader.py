from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from arb.models.atlas_data import AtlasCollection, AtlasImage


class AtlasLoadError(Exception):
    pass


class AtlasFolderService:
    THUMB_SIZE = (120, 120)

    @staticmethod
    def _natural_key(p: Path) -> tuple:
        return tuple(
            int(s) if s.isdigit() else s.lower()
            for s in re.split(r"(\d+)", p.stem)
        )

    @staticmethod
    def discover_files(folder_path: str) -> list[Path]:
        folder = Path(folder_path)
        if not folder.is_dir():
            return []
        pngs = sorted(folder.glob("*.png"), key=AtlasFolderService._natural_key)
        return pngs

    @staticmethod
    def load_single(path: str) -> AtlasImage:
        p = Path(path)
        try:
            pil_im = Image.open(p)
            pil_im.load()
        except Exception as exc:
            raise AtlasLoadError(
                f"Could not read '{p.name}' as a PNG: {exc}"
            ) from exc

        arr = np.array(pil_im)
        if arr.ndim not in (2, 3):
            raise AtlasLoadError(
                f"Unsupported PNG dimensions: {arr.shape}"
            )

        h, w = arr.shape[:2]
        thumbnail = AtlasFolderService._make_thumbnail(arr)
        return AtlasImage(
            path=str(p.resolve()),
            filename=p.name,
            data=arr,
            thumbnail=thumbnail,
            width=w,
            height=h,
            mode=pil_im.mode,
            dtype_str=str(arr.dtype),
        )

    @staticmethod
    def load_all(folder_path: str) -> AtlasCollection:
        files = AtlasFolderService.discover_files(folder_path)
        images = []
        for f in files:
            try:
                img = AtlasFolderService.load_single(str(f))
                images.append(img)
            except AtlasLoadError:
                continue
        selected = 0 if images else -1
        return AtlasCollection(
            folder_path=folder_path,
            images=images,
            selected_index=selected,
        )

    @staticmethod
    def normalize_for_display(data: np.ndarray) -> np.ndarray:
        if data.dtype == np.uint8:
            return data.copy()
        data_f = data.astype(np.float32)
        lo = data_f.min()
        hi = data_f.max()
        if hi > lo:
            scaled = ((data_f - lo) / (hi - lo) * 255).astype(np.uint8)
        else:
            scaled = np.zeros_like(data, dtype=np.uint8)
        return scaled

    @staticmethod
    def _make_thumbnail(data: np.ndarray) -> np.ndarray:
        pil_im = Image.fromarray(data)
        pil_im.thumbnail(AtlasFolderService.THUMB_SIZE, Image.NEAREST)
        return np.array(pil_im)
