from __future__ import annotations

import io
import pickle
import uuid
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw


class SegmentService:

    @staticmethod
    def generate_segment_id() -> str:
        return f"segment-{uuid.uuid4().hex[:8]}"

    @staticmethod
    def validate_polygon_points(
        points: list[tuple[float, float]],
    ) -> tuple[bool, str]:
        if len(points) < 3:
            return False, "Polygon must have at least 3 points"
        unique = set()
        for p in points:
            unique.add((round(p[0], 4), round(p[1], 4)))
        if len(unique) < 3:
            return False, "Polygon must have at least 3 unique points"
        if SegmentService.is_self_intersecting(points):
            return False, "Polygon is self-intersecting"
        return True, ""

    @staticmethod
    def is_self_intersecting(points: list[tuple[float, float]]) -> bool:
        n = len(points)
        if n < 4:
            return False
        for i in range(n):
            p1 = points[i]
            p2 = points[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                p3 = points[j]
                p4 = points[(j + 1) % n]
                if SegmentService._segments_intersect(p1, p2, p3, p4):
                    return True
        return False

    @staticmethod
    def _segments_intersect(
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
        d: tuple[float, float],
    ) -> bool:
        # Exclude shared endpoints
        if a in (c, d) or b in (c, d):
            return False

        def ccw(ax, ay, bx, by, cx, cy):
            return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)

        return ccw(*a, *b, *c) != ccw(*a, *b, *d) and ccw(*c, *d, *a) != ccw(
            *c, *d, *b
        )

    @staticmethod
    def rasterize_polygon(
        points: list[tuple[float, float]], shape: tuple[int, int]
    ) -> np.ndarray:
        img = Image.new("1", (shape[1], shape[0]), 0)
        draw = ImageDraw.Draw(img)
        draw.polygon([(int(x), int(y)) for x, y in points], outline=1, fill=1)
        return np.array(img, dtype=np.uint8)

    @staticmethod
    def compute_stats(
        mask: np.ndarray,
    ) -> tuple[tuple[int, int, int, int], tuple[float, float], int]:
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return (0, 0, 0, 0), (0.0, 0.0), 0
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        bbox = (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)
        centroid = (float(xs.mean()), float(ys.mean()))
        area = len(ys)
        return bbox, centroid, area

    @staticmethod
    def polygon_area(points: list[tuple[float, float]]) -> float:
        n = len(points)
        if n < 3:
            return 0.0
        area = 0.0
        for i in range(n):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % n]
            area += x1 * y2 - x2 * y1
        return abs(area) / 2.0

    @staticmethod
    def serialize_mask(mask: np.ndarray) -> bytes:
        buf = io.BytesIO()
        np.save(buf, mask)
        return buf.getvalue()

    @staticmethod
    def deserialize_mask(data: bytes) -> np.ndarray:
        buf = io.BytesIO(data)
        return np.load(buf, allow_pickle=True)
