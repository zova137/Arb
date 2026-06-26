from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from arb.models.image_data import ImageMetadata, LoadedImage


class TiffLoadError(Exception):
    pass


class ImageLoader:
    def load(self, path: str) -> LoadedImage:
        path = Path(path)
        if not path.exists():
            raise TiffLoadError(f"File not found: {path}")

        try:
            with tifffile.TiffFile(str(path)) as tif:
                num_pages = len(tif.pages)
                if num_pages == 1:
                    data = tif.pages[0].asarray()
                else:
                    data = np.stack([p.asarray() for p in tif.pages])
        except Exception as exc:
            raise TiffLoadError(
                f"Could not read '{path.name}' as a TIFF: {exc}"
            ) from exc

        if data is None or data.size == 0:
            raise TiffLoadError(f"'{path.name}' contains no image data")

        width, height, pixel_type = self._infer_dimensions(data, num_pages)

        min_val = float(data.min())
        max_val = float(data.max())

        metadata = ImageMetadata(
            filename=path.name,
            width=width,
            height=height,
            pixel_type=pixel_type,
            num_pages=num_pages,
            min_intensity=min_val,
            max_intensity=max_val,
            dtype_str=str(data.dtype),
        )

        return LoadedImage(data=data, metadata=metadata)

    def get_page(self, image: LoadedImage, page: int) -> np.ndarray:
        if page < 0 or page >= image.metadata.num_pages:
            raise IndexError(
                f"Page {page} out of range "
                f"(0–{image.metadata.num_pages - 1})"
            )
        if image.metadata.num_pages == 1:
            return image.data
        return image.data[page]

    def normalize_for_display(self, data: np.ndarray) -> np.ndarray:
        if data.dtype == np.uint8:
            return data.copy()

        if data.dtype == np.uint16:
            data_f = data.astype(np.float32)
            lo = data_f.min()
            hi = data_f.max()
            if hi > lo:
                scaled = ((data_f - lo) / (hi - lo) * 255).astype(np.uint8)
            else:
                scaled = np.zeros_like(data, dtype=np.uint8)
            return scaled

        raise TiffLoadError(f"Cannot display dtype {data.dtype}")

    # ------------------------------------------------------------------
    # private helpers
    # ------------------------------------------------------------------

    def _infer_dimensions(
        self, data: np.ndarray, num_pages: int
    ) -> tuple[int, int, str]:
        ndim = data.ndim

        if ndim not in (2, 3, 4):
            raise TiffLoadError(
                f"Unsupported TIFF dimensions: {data.shape}"
            )

        if ndim == 2:
            return (data.shape[1], data.shape[0], str(data.dtype))

        if ndim == 3:
            if num_pages > 1 and data.shape[0] == num_pages:
                return (
                    data.shape[2],
                    data.shape[1],
                    str(data.dtype),
                )
            if data.shape[2] == 3:
                return (data.shape[1], data.shape[0], f"{data.dtype.name} RGB")
            if data.shape[2] == 4:
                return (
                    data.shape[1],
                    data.shape[0],
                    f"{data.dtype.name} RGBA",
                )
            return (data.shape[2], data.shape[1], str(data.dtype))

        if ndim == 4:
            return (
                data.shape[3],
                data.shape[2],
                f"{data.dtype.name} RGB",
            )

        return (0, 0, str(data.dtype))
