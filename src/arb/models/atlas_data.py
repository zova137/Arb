from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AtlasImage:
    path: str
    filename: str
    data: np.ndarray
    thumbnail: np.ndarray
    width: int
    height: int
    mode: str
    dtype_str: str


@dataclass
class AtlasCollection:
    folder_path: str
    images: list[AtlasImage] = field(default_factory=list)
    selected_index: int = 0
