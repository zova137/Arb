from __future__ import annotations

import numpy as np
from PIL import Image

from arb.models.alignment import AlignmentTransform
from arb.models.boundary import BoundaryExtractionSettings
from arb.services.transform_service import TransformService


class BoundaryExtractionService:

    # ======================================================================
    # Basic extraction (unchanged)
    # ======================================================================

    @staticmethod
    def extract(
        data: np.ndarray, settings: BoundaryExtractionSettings
    ) -> np.ndarray:
        mask, _ = BoundaryExtractionService.extract_with_info(data, settings)
        return mask

    @staticmethod
    def extract_with_info(
        data: np.ndarray, settings: BoundaryExtractionSettings
    ) -> tuple[np.ndarray, dict]:
        mode = settings.mode
        threshold = settings.threshold
        info = {"inverted": settings.invert}

        if mode == "auto":
            det_mode, det_threshold = BoundaryExtractionService.auto_detect(data)
            info["selected_mode"] = det_mode
            info["detected_threshold"] = det_threshold
            mode = det_mode
            threshold = det_threshold

        mask = BoundaryExtractionService._extract_in_mode(data, mode, threshold)

        if settings.invert:
            mask = ~mask

        return mask, info

    @staticmethod
    def auto_detect(
        data: np.ndarray,
    ) -> tuple[str, int]:
        if data.ndim == 3 and data.shape[2] >= 4:
            alpha = data[:, :, 3]
            if alpha.min() < 255:
                return ("alpha", 128)
        if data.ndim == 3:
            gray = np.mean(data[:, :, :3], axis=2).astype(np.float32)
        else:
            gray = data.astype(np.float32)
        median = np.median(gray)
        if median > 128:
            return ("dark", 128)
        else:
            return ("light", 128)

    @staticmethod
    def _to_grayscale(data: np.ndarray) -> np.ndarray:
        if data.ndim == 2:
            return data.astype(np.float32)
        elif data.ndim == 3 and data.shape[2] >= 3:
            return np.mean(data[:, :, :3], axis=2).astype(np.float32)
        return data.astype(np.float32)

    @staticmethod
    def _extract_in_mode(
        data: np.ndarray, mode: str, threshold: int
    ) -> np.ndarray:
        if mode == "alpha":
            if data.ndim == 3 and data.shape[2] >= 4:
                return data[:, :, 3] > threshold
            gray = BoundaryExtractionService._to_grayscale(data)
            return gray < threshold
        elif mode == "dark":
            gray = BoundaryExtractionService._to_grayscale(data)
            return gray < threshold
        elif mode == "light":
            gray = BoundaryExtractionService._to_grayscale(data)
            return gray > threshold
        else:
            raise ValueError(f"Unknown extraction mode: {mode}")

    @staticmethod
    def remove_small_objects(
        mask: np.ndarray, min_size: int
    ) -> np.ndarray:
        if min_size <= 1:
            return mask.copy()
        labels = BoundaryExtractionService._label_components(mask)
        unique, counts = np.unique(labels[labels > 0], return_counts=True)
        small_labels = unique[counts < min_size]
        result = mask.copy()
        for lbl in small_labels:
            result[labels == lbl] = False
        return result

    # ======================================================================
    # Label components
    # ======================================================================

    @staticmethod
    def _label_components(mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        labels = np.zeros((h, w), dtype=np.int32)
        current_label = 1
        parent: dict[int, int] = {}

        def find(x: int) -> int:
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        for y in range(h):
            for x in range(w):
                if not mask[y, x]:
                    continue
                left = labels[y, x - 1] if x > 0 else 0
                up = labels[y - 1, x] if y > 0 else 0
                if left == 0 and up == 0:
                    labels[y, x] = current_label
                    parent[current_label] = current_label
                    current_label += 1
                elif left == 0:
                    labels[y, x] = up
                elif up == 0:
                    labels[y, x] = left
                elif left == up:
                    labels[y, x] = left
                else:
                    min_l = min(left, up)
                    labels[y, x] = min_l
                    union(left, up)

        for y in range(h):
            for x in range(w):
                if labels[y, x] > 0:
                    labels[y, x] = find(labels[y, x])

        unique = np.unique(labels)
        mapping = {old: new for new, old in enumerate(unique)}
        for y in range(h):
            for x in range(w):
                labels[y, x] = mapping.get(labels[y, x], 0)

        return labels

    # ======================================================================
    # Morphology (unchanged)
    # ======================================================================

    @staticmethod
    def _disk(radius: int) -> np.ndarray:
        d = 2 * radius + 1
        y, x = np.ogrid[:d, :d]
        return ((x - radius) ** 2 + (y - radius) ** 2) <= radius ** 2

    @staticmethod
    def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
        if radius <= 0:
            return mask.copy()
        h, w = mask.shape
        se = BoundaryExtractionService._disk(radius)
        padded = np.pad(mask.astype(bool), radius)
        result = np.zeros((h, w), dtype=bool)
        r = radius
        offsets = np.argwhere(se) - r
        for dy, dx in offsets:
            result |= padded[r - dy : r + h - dy, r - dx : r + w - dx]
        return result

    @staticmethod
    def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
        if radius <= 0:
            return mask.copy()
        return ~BoundaryExtractionService._dilate(~mask, radius)

    @staticmethod
    def close_gaps(mask: np.ndarray, distance: int) -> np.ndarray:
        if distance <= 0:
            return mask.copy()
        dilated = BoundaryExtractionService._dilate(mask, distance)
        return BoundaryExtractionService._erode(dilated, distance)

    # ======================================================================
    # Transform (unchanged)
    # ======================================================================

    @staticmethod
    def transform_boundary(
        mask: np.ndarray,
        transform: AlignmentTransform,
        tiff_shape: tuple[int, int],
        atlas_shape: tuple[int, int],
    ) -> np.ndarray:
        affine = TransformService.compute_affine_matrix(
            transform, tiff_shape, atlas_shape
        )
        A = affine[:, :2]
        t = affine[:, 2]
        A_inv = np.linalg.inv(A)
        t_inv = -A_inv @ t
        pil_affine = (
            A_inv[0, 0],
            A_inv[0, 1],
            t_inv[0],
            A_inv[1, 0],
            A_inv[1, 1],
            t_inv[1],
        )
        mask_uint8 = (mask.astype(np.uint8) * 255)
        pil_img = Image.fromarray(mask_uint8)
        result = pil_img.transform(
            (tiff_shape[1], tiff_shape[0]),
            Image.AFFINE,
            pil_affine,
            fill=0,
            resample=Image.NEAREST,
        )
        return np.array(result, dtype=bool)

    # ======================================================================
    # Full pipeline: extract all masks
    # ======================================================================

    @staticmethod
    def extract_all_masks(
        data: np.ndarray, settings: BoundaryExtractionSettings
    ) -> dict:
        result: dict = {}

        raw = BoundaryExtractionService.extract(data, settings)
        result["raw_boundary_mask"] = raw

        if settings.small_object_removal > 0:
            cleaned = BoundaryExtractionService.remove_small_objects(
                raw, settings.small_object_removal
            )
        else:
            cleaned = raw.copy()
        result["cleaned_mask"] = cleaned

        solid_mask, dash_mask = BoundaryExtractionService.classify_components(
            cleaned, settings.solid_line_threshold, settings.min_dash_length
        )
        result["solid_boundary_mask"] = solid_mask
        result["dashed_component_mask"] = dash_mask

        reconstructed = BoundaryExtractionService.reconstruct_dashes(
            dash_mask, solid_mask, settings
        )
        result["reconstructed_dash_mask"] = reconstructed

        combined = solid_mask | reconstructed
        if settings.final_gap_cleanup > 0:
            combined = BoundaryExtractionService.close_gaps(
                combined, settings.final_gap_cleanup
            )
        result["combined_boundary_mask"] = combined

        issues = BoundaryExtractionService.validate_network(combined)
        result["issues"] = issues

        return result

    # ======================================================================
    # Classify components: solid lines vs dashed segments
    # ======================================================================

    @staticmethod
    def classify_components(
        mask: np.ndarray, solid_threshold: int, min_dash_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        labels = BoundaryExtractionService._label_components(mask)
        unique_labels = np.unique(labels[labels > 0])

        solid_mask = np.zeros_like(mask)
        dash_mask = np.zeros_like(mask)

        for label_id in unique_labels:
            component_mask = labels == label_id
            points = np.argwhere(component_mask)
            props = BoundaryExtractionService._compute_component_props(points)
            comp_length = props["axis_span"]

            if comp_length >= solid_threshold:
                solid_mask[component_mask] = True
            elif comp_length >= min_dash_length:
                dash_mask[component_mask] = True

        return solid_mask, dash_mask

    @staticmethod
    def _compute_component_props(
        points: np.ndarray,
    ) -> dict:
        if len(points) < 2:
            return {
                "centroid": np.array([0.0, 0.0]),
                "orientation": 0.0,
                "major_axis": np.array([0.0, 0.0]),
                "endpoints": np.array([[0, 0], [0, 0]]),
                "axis_span": 1,
            }

        xy = points[:, ::-1].astype(np.float64)
        centroid = xy.mean(axis=0)
        centered = xy - centroid

        cov = centered.T @ centered / max(len(points) - 1, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        max_idx = np.argmax(eigenvalues)
        major_axis = eigenvectors[:, max_idx]
        orientation = np.degrees(np.arctan2(major_axis[1], major_axis[0]))

        proj = xy @ major_axis
        span = proj.max() - proj.min()
        min_idx = np.argmin(proj)
        max_idx_proj = np.argmax(proj)

        endpoints = np.array([
            [xy[min_idx, 1], xy[min_idx, 0]],
            [xy[max_idx_proj, 1], xy[max_idx_proj, 0]],
        ])

        return {
            "centroid": np.array([centroid[1], centroid[0]]),
            "orientation": orientation,
            "major_axis": np.array([major_axis[1], major_axis[0]]),
            "endpoints": endpoints,
            "axis_span": span,
        }

    # ======================================================================
    # Dashed-line reconstruction via orientation-aware endpoint linking
    # ======================================================================

    @staticmethod
    def reconstruct_dashes(
        dash_mask: np.ndarray,
        solid_mask: np.ndarray,
        settings: BoundaryExtractionSettings,
    ) -> np.ndarray:
        labels = BoundaryExtractionService._label_components(dash_mask)
        unique_labels = np.unique(labels[labels > 0])

        if len(unique_labels) < 2:
            return np.zeros_like(dash_mask)

        dash_props: dict[int, dict] = {}
        for label_id in unique_labels:
            component_mask = labels == label_id
            points = np.argwhere(component_mask)
            dash_props[int(label_id)] = (
                BoundaryExtractionService._compute_component_props(points)
            )

        connections = []
        label_list = list(unique_labels)
        for i in range(len(label_list)):
            for j in range(i + 1, len(label_list)):
                li, lj = int(label_list[i]), int(label_list[j])
                if BoundaryExtractionService._should_connect(
                    dash_props[li], dash_props[lj], settings, solid_mask
                ):
                    connections.append((li, lj))

        reconstructed = np.zeros_like(dash_mask)
        drawn_pairs: set[tuple] = set()

        for li, lj in connections:
            key = (min(li, lj), max(li, lj))
            if key in drawn_pairs:
                continue
            drawn_pairs.add(key)

            ep_i = dash_props[li]["endpoints"]
            ep_j = dash_props[lj]["endpoints"]

            candidates = [
                (np.linalg.norm(ep_i[0] - ep_j[0]), ep_i[0], ep_j[0]),
                (np.linalg.norm(ep_i[0] - ep_j[1]), ep_i[0], ep_j[1]),
                (np.linalg.norm(ep_i[1] - ep_j[0]), ep_i[1], ep_j[0]),
                (np.linalg.norm(ep_i[1] - ep_j[1]), ep_i[1], ep_j[1]),
            ]
            _, ep1, ep2 = min(candidates, key=lambda x: x[0])

            gap = float(np.linalg.norm(ep1 - ep2))
            if gap > settings.max_dash_gap:
                continue

            y0, x0 = int(round(ep1[0])), int(round(ep1[1]))
            y1, x1 = int(round(ep2[0])), int(round(ep2[1]))

            BoundaryExtractionService._draw_line(reconstructed, y0, x0, y1, x1)

        return reconstructed

    @staticmethod
    def _should_connect(
        props_i: dict,
        props_j: dict,
        settings: BoundaryExtractionSettings,
        solid_mask: np.ndarray,
    ) -> bool:
        angle_diff = abs(props_i["orientation"] - props_j["orientation"])
        angle_diff = min(angle_diff, 180 - angle_diff)
        if angle_diff > settings.max_angle_diff:
            return False

        ep_i = props_i["endpoints"]
        ep_j = props_j["endpoints"]

        candidates = [
            (np.linalg.norm(ep_i[0] - ep_j[0]), ep_i[0], ep_j[0]),
            (np.linalg.norm(ep_i[0] - ep_j[1]), ep_i[0], ep_j[1]),
            (np.linalg.norm(ep_i[1] - ep_j[0]), ep_i[1], ep_j[0]),
            (np.linalg.norm(ep_i[1] - ep_j[1]), ep_i[1], ep_j[1]),
        ]
        min_dist, ep1, ep2 = min(candidates, key=lambda x: x[0])

        gap = float(np.linalg.norm(ep1 - ep2))
        if gap > settings.max_dash_gap:
            return False

        axis_i = props_i["major_axis"]
        axis_norm = np.linalg.norm(axis_i)
        if axis_norm > 1e-10:
            v = axis_i / axis_norm
            w = ep2 - ep1
            lateral = abs(v[0] * w[1] - v[1] * w[0])
            if lateral > settings.max_lateral_offset:
                return False

        mid_y = int(round((ep1[0] + ep2[0]) / 2))
        mid_x = int(round((ep1[1] + ep2[1]) / 2))
        if (
            0 <= mid_y < solid_mask.shape[0]
            and 0 <= mid_x < solid_mask.shape[1]
            and solid_mask[mid_y, mid_x]
        ):
            return False

        return True

    # ======================================================================
    # Line drawing (Bresenham)
    # ======================================================================

    @staticmethod
    def _draw_line(
        mask: np.ndarray, y0: int, x0: int, y1: int, x1: int
    ) -> None:
        dy = abs(y1 - y0)
        dx = abs(x1 - x0)
        steep = dy > dx
        if steep:
            y0, x0 = x0, y0
            y1, x1 = x1, y1
            dy, dx = dx, dy
        if x0 > x1:
            x0, x1 = x1, x0
            y0, y1 = y1, y0
        dy = abs(y1 - y0)
        dx = x1 - x0
        error = dx // 2
        y = y0
        ystep = 1 if y0 < y1 else -1
        for x in range(x0, x1 + 1):
            if steep:
                if 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1]:
                    mask[x, y] = True
            else:
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                    mask[y, x] = True
            error -= dy
            if error < 0:
                y += ystep
                error += dx

    # ======================================================================
    # Network validation
    # ======================================================================

    @staticmethod
    def validate_network(mask: np.ndarray) -> list[str]:
        issues: list[str] = []
        labels = BoundaryExtractionService._label_components(mask)
        unique_labels = [l for l in np.unique(labels) if l > 0]

        if not unique_labels:
            issues.append("No boundaries found")
            return issues

        open_endpoints = 0
        for label_id in unique_labels:
            component = labels == label_id
            neighbor_count = (
                BoundaryExtractionService._convolve_3x3(
                    component.astype(np.uint8)
                )
            )
            endpoints = np.sum(component & (neighbor_count == 1))
            open_endpoints += endpoints

        if open_endpoints > 2:
            issues.append(
                f"Boundary network has {open_endpoints} open endpoints; "
                "regions may not be fully enclosed"
            )

        return issues

    @staticmethod
    def _convolve_3x3(arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape
        padded = np.pad(arr, 1, mode="constant")
        result = np.zeros_like(arr, dtype=np.int32)
        for dy in range(3):
            for dx in range(3):
                if dy == 1 and dx == 1:
                    continue
                result += padded[dy : dy + h, dx : dx + w].astype(np.int32)
        return result

    # ======================================================================
    # Region segmentation
    # ======================================================================

    @staticmethod
    def segment_regions(
        combined_mask: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        interior = ~combined_mask
        labels = BoundaryExtractionService._label_components(interior)

        h, w = labels.shape
        border_labels: set[int] = set()
        for y in range(h):
            if labels[y, 0] != 0:
                border_labels.add(labels[y, 0])
            if labels[y, w - 1] != 0:
                border_labels.add(labels[y, w - 1])
        for x in range(w):
            if labels[0, x] != 0:
                border_labels.add(labels[0, x])
            if labels[h - 1, x] != 0:
                border_labels.add(labels[h - 1, x])

        valid_labels = sorted(
            [l for l in np.unique(labels) if l > 0 and l not in border_labels]
        )

        result = np.zeros_like(labels, dtype=np.int32)
        for new_id, old_id in enumerate(valid_labels, 1):
            result[labels == old_id] = new_id

        return result, len(valid_labels)
