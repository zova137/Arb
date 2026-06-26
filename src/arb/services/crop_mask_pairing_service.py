from __future__ import annotations

import os
from typing import Optional


class CropMaskPairingService:

    @staticmethod
    def find_mask_for_crop(
        crop_path: str, mask_paths: list[str]
    ) -> Optional[str]:
        crop_dir = os.path.dirname(crop_path)
        crop_stem = _stem(crop_path)
        expected_name = f"{crop_stem}_mask"
        for mp in mask_paths:
            mp_stem = _stem(mp)
            if mp_stem == expected_name and os.path.dirname(mp) == crop_dir:
                return mp
        return None

    @staticmethod
    def pair_all(
        crop_paths: list[str], mask_paths: list[str]
    ) -> list[tuple[str, Optional[str]]]:
        mask_set = set(mask_paths)
        result: list[tuple[str, Optional[str]]] = []
        for crop in crop_paths:
            mask = CropMaskPairingService.find_mask_for_crop(crop, mask_paths)
            result.append((crop, mask))
        return result


def _stem(path: str) -> str:
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    return name
