from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ImageMetadata:
    filename: str
    width: int
    height: int
    pixel_type: str
    num_pages: int
    min_intensity: float
    max_intensity: float
    dtype_str: str


@dataclass
class LoadedImage:
    data: np.ndarray
    metadata: ImageMetadata
    current_page: int = 0
