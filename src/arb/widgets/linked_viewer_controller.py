from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, QRectF, Signal
from PySide6.QtWidgets import QGraphicsView

from arb.widgets.image_viewer import ImageViewer


class LinkedViewerController(QObject):
    """Synchronises zoom and pan between two ImageViewers.

    Uses normalised image coordinates (0–1) for pan so that different-sized
    images stay aligned.  Zoom is expressed as a ratio (1.0 = 100 %).

    When *linked* is ``True`` any zoom or scroll event in one viewer is
    mirrored in the other.  A re‑entry guard prevents recursive signals.

    Signals
    -------
    zoom_changed(float)
        Emitted when either viewer's zoom changes (the new zoom factor).
    center_changed(float, float)
        Emitted when the visible centre moves (normalised cx, cy).
    """

    zoom_changed = Signal(float)
    center_changed = Signal(float, float)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._linked = True
        self._before: Optional[ImageViewer] = None
        self._after: Optional[ImageViewer] = None
        self._updating = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def linked(self) -> bool:
        return self._linked

    @linked.setter
    def linked(self, value: bool) -> None:
        self._linked = value

    def set_viewers(self, before: ImageViewer, after: ImageViewer) -> None:
        """Register the two viewers and wire their signals."""
        self._before = before
        self._after = after

        before.zoom_changed.connect(lambda z: self._on_zoom_changed(before, z))
        after.zoom_changed.connect(lambda z: self._on_zoom_changed(after, z))

        before.horizontalScrollBar().valueChanged.connect(
            lambda: self._on_scroll(before))
        before.verticalScrollBar().valueChanged.connect(
            lambda: self._on_scroll(before))
        after.horizontalScrollBar().valueChanged.connect(
            lambda: self._on_scroll(after))
        after.verticalScrollBar().valueChanged.connect(
            lambda: self._on_scroll(after))

    def sync_now(self) -> None:
        """Copy the Before viewer's zoom and centre to After."""
        if self._before is None or self._after is None:
            return
        self._sync_zoom_from(self._before, self._after)
        self._sync_center_from(self._before, self._after)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _on_zoom_changed(self, source: ImageViewer, zoom: float) -> None:
        if not self._linked or self._updating:
            return
        target = self._after if source is self._before else self._before
        if target is None:
            return
        self._sync_zoom_from(source, target)
        self.zoom_changed.emit(zoom)

    def _on_scroll(self, source: ImageViewer) -> None:
        if not self._linked or self._updating:
            return
        target = self._after if source is self._before else self._before
        if target is None:
            return
        self._sync_center_from(source, target)

    def _sync_zoom_from(self, source: ImageViewer, target: ImageViewer) -> None:
        zoom = source.zoom_percent / 100.0
        self._updating = True
        target._suppress_zoom_signal = True
        target.set_zoom(zoom)
        target._suppress_zoom_signal = False
        self._updating = False

    def _sync_center_from(self, source: ImageViewer, target: ImageViewer) -> None:
        """Copy the normalised viewport centre from *source* to *target*."""
        src_cx, src_cy = self._normalised_center(source)
        self._set_normalised_center(target, src_cx, src_cy)

    def _normalised_center(self, viewer: ImageViewer) -> tuple[float, float]:
        """Return (cx, cy) in 0–1 coordinates of the visible image."""
        pix = viewer._pixmap_item.pixmap()
        if pix.isNull():
            return 0.5, 0.5
        iw, ih = pix.width(), pix.height()
        if iw == 0 or ih == 0:
            return 0.5, 0.5
        vr = viewer.viewport().rect()
        vp = viewer.mapToScene(vr.center())
        return vp.x() / iw, vp.y() / ih

    def _set_normalised_center(
        self, viewer: ImageViewer, cx: float, cy: float
    ) -> None:
        """Scroll *viewer* so that normalised (cx, cy) is at its centre."""
        pix = viewer._pixmap_item.pixmap()
        if pix.isNull():
            return
        iw, ih = pix.width(), pix.height()
        scene_pt = viewer._pixmap_item.mapToScene(
            int(cx * iw), int(cy * ih)
        ) if hasattr(viewer._pixmap_item, "mapToScene") else viewer._pixmap_item.pos() + (
            int(cx * iw), int(cy * ih)
        )
        self._updating = True
        viewer.centerOn(scene_pt)
        self._updating = False
        self.center_changed.emit(cx, cy)
