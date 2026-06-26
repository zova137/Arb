from __future__ import annotations

import numpy as np
from PySide6.QtGui import QTransform

from arb.models.alignment import AlignmentTransform


class TransformService:

    @staticmethod
    def compute_qtransform(
        transform: AlignmentTransform,
        tiff_shape: tuple[int, int],
        atlas_shape: tuple[int, int],
    ) -> QTransform:
        tcx = tiff_shape[1] / 2.0
        tcy = tiff_shape[0] / 2.0
        acx = atlas_shape[1] / 2.0
        acy = atlas_shape[0] / 2.0

        m = QTransform()
        m.translate(tcx + transform.translate_x, tcy + transform.translate_y)
        m.rotate(transform.rotation_deg)
        m.scale(transform.scale_x, transform.scale_y)
        m.translate(-acx, -acy)
        return m

    @staticmethod
    def compute_affine_matrix(
        transform: AlignmentTransform,
        tiff_shape: tuple[int, int],
        atlas_shape: tuple[int, int],
    ) -> np.ndarray:
        q = TransformService.compute_qtransform(transform, tiff_shape, atlas_shape)
        return np.array(
            [
                [q.m11(), q.m21(), q.m31()],
                [q.m12(), q.m22(), q.m32()],
            ],
            dtype=np.float64,
        )
