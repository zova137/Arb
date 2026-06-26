from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QPixmap, QPainter, QKeyEvent, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class ImageViewer(QGraphicsView):
    """Zoomable/pannable image viewer with keyboard shortcuts.

    Signals:
        zoom_changed(float): emitted when zoom level changes, with factor.
    """

    zoom_changed = Signal(float)

    MIN_ZOOM = 0.02
    MAX_ZOOM = 50.0
    ZOOM_STEP = 1.15

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self.setRenderHints(
            QPainter.SmoothPixmapTransform | QPainter.Antialiasing
        )
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(200, 200)
        self.setStyleSheet("QGraphicsView { border: none; background: #111; }")

        self._zoom = 1.0
        self._pixmap: Optional[QPixmap] = None
        self._suppress_zoom_signal = False

    # --- public API ---

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(pixmap.rect())

    def fit_to_window(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self._zoom = 1.0
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self._emit_zoom()

    def zoom_to_100(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self._zoom = 1.0
        self.resetTransform()
        self._emit_zoom()

    def zoom_in(self) -> None:
        self._zoom_relative(self.ZOOM_STEP)

    def zoom_out(self) -> None:
        self._zoom_relative(1.0 / self.ZOOM_STEP)

    def set_zoom(self, factor: float) -> None:
        factor = max(self.MIN_ZOOM, min(self.MAX_ZOOM, factor))
        if self._pixmap_item.pixmap().isNull():
            return
        self._zoom = factor
        self.resetTransform()
        self.scale(factor, factor)
        self._emit_zoom()

    @property
    def zoom_percent(self) -> float:
        return self._zoom * 100.0

    # --- internal ---

    def _zoom_relative(self, factor: float) -> None:
        new_zoom = self._zoom * factor
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, new_zoom))
        actual = new_zoom / self._zoom
        self._zoom = new_zoom
        self.scale(actual, actual)
        self._emit_zoom()

    def _emit_zoom(self) -> None:
        if not self._suppress_zoom_signal:
            self.zoom_changed.emit(self._zoom)

    # --- events ---

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = self.ZOOM_STEP if event.angleDelta().y() > 0 else 1.0 / self.ZOOM_STEP
        self._zoom_relative(factor)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Plus or (
            event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key.Key_Equal
        ):
            self.zoom_in()
        elif (
            event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key.Key_Minus
        ):
            self.zoom_out()
        elif event.key() == Qt.Key.Key_0 or (
            event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key.Key_0
        ):
            self.fit_to_window()
        elif event.key() == Qt.Key.Key_1 or (
            event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key.Key_1
        ):
            self.zoom_to_100()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)


class ImageViewerToolbar(QWidget):
    """Zoom toolbar with slider, buttons, and percentage label.

    Usage:
        toolbar = ImageViewerToolbar(viewer)
        toolbar.connect_viewer(viewer)
    """

    zoom_in_clicked = Signal()
    zoom_out_clicked = Signal()
    fit_clicked = Signal()
    zoom_100_clicked = Signal()
    zoom_slider_moved = Signal(float)

    def __init__(self, viewer: Optional[ImageViewer] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._viewer: Optional[ImageViewer] = None
        self._updating_slider = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setFixedSize(28, 28)
        self.btn_zoom_out.setToolTip("Zoom Out (Ctrl+-)")
        layout.addWidget(self.btn_zoom_out)

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(0, 1000)
        self.zoom_slider.setValue(500)
        self.zoom_slider.setFixedWidth(120)
        self.zoom_slider.setToolTip("Zoom level")
        layout.addWidget(self.zoom_slider)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedSize(28, 28)
        self.btn_zoom_in.setToolTip("Zoom In (Ctrl++)")
        layout.addWidget(self.btn_zoom_in)

        self.lbl_zoom_pct = QLabel("100%")
        self.lbl_zoom_pct.setFixedWidth(50)
        self.lbl_zoom_pct.setAlignment(Qt.AlignCenter)
        self.lbl_zoom_pct.setStyleSheet("color: #aaa; font-size: 10pt;")
        layout.addWidget(self.lbl_zoom_pct)

        self.btn_fit = QPushButton("Fit")
        self.btn_fit.setFixedWidth(40)
        self.btn_fit.setToolTip("Fit to Window (Ctrl+0)")
        layout.addWidget(self.btn_fit)

        self.btn_100 = QPushButton("100%")
        self.btn_100.setFixedWidth(48)
        self.btn_100.setToolTip("Actual Size (Ctrl+1)")
        layout.addWidget(self.btn_100)

        layout.addStretch()

        self.btn_zoom_out.clicked.connect(self.zoom_out_clicked.emit)
        self.btn_zoom_in.clicked.connect(self.zoom_in_clicked.emit)
        self.btn_fit.clicked.connect(self.fit_clicked.emit)
        self.btn_100.clicked.connect(self.zoom_100_clicked.emit)
        self.zoom_slider.valueChanged.connect(self._on_slider)

        if viewer is not None:
            self.connect_viewer(viewer)

    def connect_viewer(self, viewer: ImageViewer) -> None:
        self._viewer = viewer
        viewer.zoom_changed.connect(self._on_viewer_zoom)
        self.zoom_in_clicked.connect(viewer.zoom_in)
        self.zoom_out_clicked.connect(viewer.zoom_out)
        self.fit_clicked.connect(viewer.fit_to_window)
        self.zoom_100_clicked.connect(viewer.zoom_to_100)

    def _on_viewer_zoom(self, zoom: float) -> None:
        if self._updating_slider:
            return
        pct = zoom * 100.0
        self.lbl_zoom_pct.setText(f"{pct:.0f}%")
        # Logarithmic slider mapping
        if zoom > 0:
            import math
            val = int(math.log(zoom) / math.log(self._viewer.ZOOM_STEP) * 50 + 500)
            val = max(0, min(1000, val))
            self._updating_slider = True
            self.zoom_slider.setValue(val)
            self._updating_slider = False

    def _on_slider(self, value: int) -> None:
        if self._updating_slider or self._viewer is None:
            return
        # Inverse log mapping
        import math
        zoom = math.exp((value - 500) / 50.0 * math.log(self._viewer.ZOOM_STEP))
        zoom = max(self._viewer.MIN_ZOOM, min(self._viewer.MAX_ZOOM, zoom))
        self.zoom_slider_moved.emit(zoom)
        self._viewer.set_zoom(zoom)


# Backward-compatible alias
ImageViewerControls = ImageViewerToolbar
