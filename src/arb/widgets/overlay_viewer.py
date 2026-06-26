from __future__ import annotations

from dataclasses import replace as dataclass_replace
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import (
    QBrush, QColor, QImage, QPainterPath, QPen, QPixmap, QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

from arb.models.alignment import AlignmentTransform
from arb.services.transform_service import TransformService
from arb.widgets.image_viewer import ImageViewer


_LABEL_COLORS = np.array([
    [255, 0, 0], [0, 255, 0], [0, 0, 255],
    [255, 255, 0], [255, 0, 255], [0, 255, 255],
    [255, 128, 0], [128, 0, 255], [0, 128, 255],
    [128, 255, 0], [255, 0, 128], [0, 255, 128],
], dtype=np.uint8)


class OverlayViewer(ImageViewer):
    mouse_clicked = Signal(float, float)
    mouse_moved = Signal(float, float)
    alignment_transform_changed = Signal(AlignmentTransform)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._background_item: QGraphicsPixmapItem = self._pixmap_item
        self._overlay_item = QGraphicsPixmapItem()
        self._overlay_item.setVisible(False)
        self._overlay_item.setTransformationMode(Qt.SmoothTransformation)
        self._scene.addItem(self._overlay_item)

        self._boundary_item = QGraphicsPixmapItem()
        self._boundary_item.setVisible(False)
        self._boundary_item.setTransformationMode(Qt.FastTransformation)
        self._scene.addItem(self._boundary_item)

        self._region_item = QGraphicsPixmapItem()
        self._region_item.setVisible(False)
        self._region_item.setTransformationMode(Qt.FastTransformation)
        self._scene.addItem(self._region_item)

        # Drawing polyline
        self._draw_path_item = QGraphicsPathItem()
        self._draw_path_item.setVisible(False)
        self._draw_path_item.setPen(QPen(QColor(0, 255, 0), 2))
        self._scene.addItem(self._draw_path_item)

        self._draw_point_items: list[QGraphicsEllipseItem] = []

        # Segment overlays
        self._segment_mask_items: dict[str, QGraphicsPixmapItem] = {}
        self._segment_outline_items: dict[str, QGraphicsPathItem] = {}

        self._tiff_shape: Optional[tuple[int, int]] = None
        self._atlas_shape: Optional[tuple[int, int]] = None
        self._current_transform: AlignmentTransform = AlignmentTransform()
        self._drawing_active: bool = False

        # Alignment mouse interaction state
        self._alignment_dragging: bool = False
        self._drag_start_scene: QPointF = QPointF()
        self._drag_start_transform: AlignmentTransform = AlignmentTransform()

    # ------------------------------------------------------------------
    # Mouse events
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if self._can_drag_overlay() and event.button() == Qt.LeftButton:
            self._alignment_dragging = True
            self._drag_start_scene = self.mapToScene(event.pos())
            self._drag_start_transform = self._current_transform
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        scene_pos = self.mapToScene(event.pos())
        self.mouse_clicked.emit(scene_pos.x(), scene_pos.y())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._alignment_dragging:
            current_scene = self.mapToScene(event.pos())
            dx = current_scene.x() - self._drag_start_scene.x()
            dy = current_scene.y() - self._drag_start_scene.y()
            new_t = dataclass_replace(
                self._drag_start_transform,
                translate_x=self._drag_start_transform.translate_x + dx,
                translate_y=self._drag_start_transform.translate_y + dy,
            )
            self.apply_transform(new_t)
            self.alignment_transform_changed.emit(new_t)
            event.accept()
            return
        self._update_overlay_cursor(event.pos())
        scene_pos = self.mapToScene(event.pos())
        self.mouse_moved.emit(scene_pos.x(), scene_pos.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._alignment_dragging:
            self._alignment_dragging = False
            self._update_overlay_cursor(event.pos())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _can_drag_overlay(self) -> bool:
        return (
            self._overlay_item.isVisible()
            and not self._drawing_active
            and self._overlay_item.pixmap() is not None
            and not self._overlay_item.pixmap().isNull()
        )

    def _update_overlay_cursor(self, view_pos) -> None:
        if self._can_drag_overlay():
            scene_pos = self.mapToScene(view_pos)
            if self._overlay_item.boundingRect().contains(scene_pos):
                self.setCursor(Qt.OpenHandCursor)
                return
        self.setCursor(Qt.ArrowCursor)

    # ------------------------------------------------------------------
    # Wheel event — rotate (Ctrl) / scale (Shift) overlay
    # ------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._can_drag_overlay():
            if event.modifiers() & Qt.ControlModifier:
                delta = event.angleDelta().y()
                rot_change = delta / 120 * 1.0
                new_t = dataclass_replace(
                    self._current_transform,
                    rotation_deg=self._current_transform.rotation_deg + rot_change,
                )
                self.apply_transform(new_t)
                self.alignment_transform_changed.emit(new_t)
                event.accept()
                return
            elif event.modifiers() & Qt.ShiftModifier:
                delta = event.angleDelta().y()
                factor = 1.05 if delta > 0 else 0.95
                new_t = dataclass_replace(
                    self._current_transform,
                    scale_x=self._current_transform.scale_x * factor,
                    scale_y=self._current_transform.scale_y * factor,
                )
                self.apply_transform(new_t)
                self.alignment_transform_changed.emit(new_t)
                event.accept()
                return
        super().wheelEvent(event)

    # ------------------------------------------------------------------
    # Background / overlay
    # ------------------------------------------------------------------

    def set_background(self, arr: np.ndarray) -> None:
        self._tiff_shape = arr.shape[:2]
        qimage = self._array_to_qimage(arr)
        self.set_pixmap(QPixmap.fromImage(qimage))

    def set_overlay(self, arr: np.ndarray) -> None:
        self._atlas_shape = arr.shape[:2]
        qimage = self._array_to_qimage(arr)
        self._overlay_item.setPixmap(QPixmap.fromImage(qimage))
        self._overlay_item.setVisible(True)
        self._overlay_item.setPos(0, 0)
        self.apply_transform(self._current_transform)

    def clear_overlay(self) -> None:
        self._overlay_item.setVisible(False)
        self._overlay_item.setPixmap(QPixmap())
        self._atlas_shape = None

    def apply_transform(self, transform: AlignmentTransform) -> None:
        self._current_transform = transform
        if self._tiff_shape is None or self._atlas_shape is None:
            return
        qt = TransformService.compute_qtransform(
            transform, self._tiff_shape, self._atlas_shape
        )
        self._overlay_item.setTransform(qt)
        self._overlay_item.setOpacity(transform.opacity)

    def set_overlay_opacity(self, value: float) -> None:
        self._overlay_item.setOpacity(value)

    def show_overlay(self, visible: bool) -> None:
        self._overlay_item.setVisible(visible)

    @property
    def overlay_visible(self) -> bool:
        return self._overlay_item.isVisible()

    # ------------------------------------------------------------------
    # Drawing polyline
    # ------------------------------------------------------------------

    def set_drawing_active(self, active: bool) -> None:
        self._drawing_active = active
        if not active:
            self.clear_drawing_polyline()

    def set_drawing_polyline(self, points: list[tuple[float, float]]) -> None:
        if len(points) == 0:
            self.clear_drawing_polyline()
            return

        path = QPainterPath()
        path.moveTo(points[0][0], points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, y)

        self._draw_path_item.setPath(path)
        self._draw_path_item.setVisible(True)

        for item in self._draw_point_items:
            self._scene.removeItem(item)
        self._draw_point_items.clear()

        for x, y in points:
            ellipse = QGraphicsEllipseItem(x - 3, y - 3, 6, 6)
            ellipse.setBrush(QBrush(QColor(0, 255, 0)))
            ellipse.setPen(QPen(QColor(0, 200, 0), 1))
            self._scene.addItem(ellipse)
            self._draw_point_items.append(ellipse)

    def clear_drawing_polyline(self) -> None:
        self._draw_path_item.setVisible(False)
        for item in self._draw_point_items:
            self._scene.removeItem(item)
        self._draw_point_items.clear()

    # ------------------------------------------------------------------
    # Segment overlays
    # ------------------------------------------------------------------

    def set_segment_mask(
        self,
        segment_id: str,
        mask: np.ndarray,
        color: tuple[int, int, int] = (255, 0, 0),
        opacity: float = 0.4,
    ) -> None:
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        alpha = int(255 * opacity)
        rgba[mask, 0] = color[0]
        rgba[mask, 1] = color[1]
        rgba[mask, 2] = color[2]
        rgba[mask, 3] = alpha
        qimage = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888)
        item = QGraphicsPixmapItem()
        item.setPixmap(QPixmap.fromImage(qimage))
        item.setVisible(True)
        item.setPos(0, 0)
        self._scene.addItem(item)

        if segment_id in self._segment_mask_items:
            self._scene.removeItem(self._segment_mask_items[segment_id])
        self._segment_mask_items[segment_id] = item

    def set_segment_outline(
        self,
        segment_id: str,
        points: list[tuple[float, float]],
        color: tuple[int, int, int] = (255, 255, 0),
    ) -> None:
        if len(points) < 2:
            return
        path = QPainterPath()
        path.moveTo(points[0][0], points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, y)
        path.closeSubpath()

        item = QGraphicsPathItem()
        item.setPath(path)
        item.setPen(QPen(QColor(*color), 2))
        item.setVisible(True)
        self._scene.addItem(item)

        if segment_id in self._segment_outline_items:
            self._scene.removeItem(self._segment_outline_items[segment_id])
        self._segment_outline_items[segment_id] = item

    def remove_segment_overlay(self, segment_id: str) -> None:
        if segment_id in self._segment_mask_items:
            self._scene.removeItem(self._segment_mask_items[segment_id])
            del self._segment_mask_items[segment_id]
        if segment_id in self._segment_outline_items:
            self._scene.removeItem(self._segment_outline_items[segment_id])
            del self._segment_outline_items[segment_id]

    def clear_segment_overlays(self) -> None:
        for item in self._segment_mask_items.values():
            self._scene.removeItem(item)
        self._segment_mask_items.clear()
        for item in self._segment_outline_items.values():
            self._scene.removeItem(item)
        self._segment_outline_items.clear()

    def show_segment_overlays(self, visible: bool) -> None:
        for item in self._segment_mask_items.values():
            item.setVisible(visible)
        for item in self._segment_outline_items.values():
            item.setVisible(visible)

    def set_segment_visible(self, segment_id: str, visible: bool) -> None:
        if segment_id in self._segment_mask_items:
            self._segment_mask_items[segment_id].setVisible(visible)
        if segment_id in self._segment_outline_items:
            self._segment_outline_items[segment_id].setVisible(visible)

    # ------------------------------------------------------------------
    # Boundary overlay (kept for backward compat / Increment 2)
    # ------------------------------------------------------------------

    def set_boundary_overlay(
        self, mask: np.ndarray, opacity: float = 0.8, color: tuple = (255, 0, 0)
    ) -> None:
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        alpha = int(255 * opacity)
        rgba[mask, 0] = color[0]
        rgba[mask, 1] = color[1]
        rgba[mask, 2] = color[2]
        rgba[mask, 3] = alpha
        qimage = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888)
        self._boundary_item.setPixmap(QPixmap.fromImage(qimage))
        self._boundary_item.setVisible(True)
        self._boundary_item.setPos(0, 0)

    def clear_boundary_overlay(self) -> None:
        self._boundary_item.setVisible(False)
        self._boundary_item.setPixmap(QPixmap())

    def show_boundary_overlay(self, visible: bool) -> None:
        self._boundary_item.setVisible(visible)

    # ------------------------------------------------------------------
    # Region overlay
    # ------------------------------------------------------------------

    def set_region_overlay(
        self, labels: np.ndarray, opacity: float = 0.4
    ) -> None:
        h, w = labels.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        alpha = int(255 * opacity)
        unique = np.unique(labels[labels > 0])
        for i, label_id in enumerate(unique):
            mask = labels == label_id
            color = _LABEL_COLORS[i % len(_LABEL_COLORS)]
            rgba[mask, 0] = color[0]
            rgba[mask, 1] = color[1]
            rgba[mask, 2] = color[2]
            rgba[mask, 3] = alpha
        qimage = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888)
        self._region_item.setPixmap(QPixmap.fromImage(qimage))
        self._region_item.setVisible(True)
        self._region_item.setPos(0, 0)

    def clear_region_overlay(self) -> None:
        self._region_item.setVisible(False)
        self._region_item.setPixmap(QPixmap())

    def show_region_overlay(self, visible: bool) -> None:
        self._region_item.setVisible(visible)

    # ------------------------------------------------------------------

    def _array_to_qimage(self, arr: np.ndarray) -> QImage:
        h, w = arr.shape[:2]
        if arr.ndim == 2:
            return QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            rgb = np.ascontiguousarray(arr[:, :, ::-1])
            return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        if arr.ndim == 3 and arr.shape[2] == 4:
            rgba = np.ascontiguousarray(arr)
            return QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888)
        return QImage()
