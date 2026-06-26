from __future__ import annotations

import concurrent.futures
import logging
import os
import threading
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, Slot, QObject
from PySide6.QtGui import (
    QPainter,
    QPixmap,
    QWheelEvent,
    QMouseEvent,
)
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QWidget,
    QGraphicsView,
    QGraphicsScene,
    QFrame,
    QSizePolicy,
)

from arb.models.processing import ThresholdConfig, ThresholdMethod, ThresholdResult
from arb.services.axon_thresholding_service import AxonThresholdingService
from arb.services.preview_service import PreviewService

logger = logging.getLogger(__name__)

_METHOD_LABELS: dict[ThresholdMethod, str] = {
    ThresholdMethod.MANUAL: "Manual Global",
    ThresholdMethod.OTSU: "Otsu",
    ThresholdMethod.TRIANGLE: "Triangle",
    ThresholdMethod.YEN: "Yen",
    ThresholdMethod.LI: "Li",
    ThresholdMethod.LOCAL_ADAPTIVE: "Local Adaptive",
    ThresholdMethod.BACKGROUND_MEDIAN: "Background + Noise",
    ThresholdMethod.HYSTERESIS: "Hysteresis",
    ThresholdMethod.AXON_PUNCTA_HYBRID: "Axon + Puncta Hybrid",
}


def _build_overlay(norm_img: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    norm_display = PreviewService.normalize_for_display(norm_img)
    if norm_display.ndim == 2:
        overlay = np.stack([norm_display] * 3, axis=-1).astype(np.float64)
    else:
        overlay = norm_display.astype(np.float64)
    mask_bool = cleaned > 0
    overlay[mask_bool, 1] = overlay[mask_bool, 1] * 0.5 + 200
    overlay[mask_bool, 0] = overlay[mask_bool, 0] * 0.3
    overlay[mask_bool, 2] = overlay[mask_bool, 2] * 0.3
    return np.clip(overlay, 0, 255).astype(np.uint8)


class ZoomablePreview(QGraphicsView):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMinimumSize(140, 120)
        self.setStyleSheet("border: 1px solid #555; background: #111;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._zoom_level = 0

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._scene.clear()
        self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(pixmap.rect())
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom_level = 0

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y() > 0:
            self._zoom_in()
        else:
            self._zoom_out()

    def _zoom_in(self) -> None:
        self._zoom_level += 1
        self.scale(1.25, 1.25)

    def _zoom_out(self) -> None:
        self._zoom_level -= 1
        self.scale(0.8, 0.8)

    def fit_view(self) -> None:
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom_level = 0


class MethodPreviewCard(QFrame):
    clicked = Signal(str)

    def __init__(self, method: ThresholdMethod, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._method = method
        self._method_value = method.value
        self._selected = False
        self._result: Optional[ThresholdResult] = None

        self.setFrameStyle(QFrame.Box)
        self.setLineWidth(2)
        self.setStyleSheet(
            "MethodPreviewCard { border: 2px solid #444; background: #1e1e2e; border-radius: 4px; }"
            "MethodPreviewCard:hover { border: 2px solid #888; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        self._name_label = QLabel(_METHOD_LABELS.get(method, method.value))
        self._name_label.setStyleSheet("color: #ccccff; font-weight: bold; font-size: 10pt; border: none;")
        self._name_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._name_label)

        self._view = ZoomablePreview()
        layout.addWidget(self._view, 1)

        zoom_bar = QHBoxLayout()
        zoom_bar.setSpacing(2)
        btn_zi = QPushButton("+")
        btn_zo = QPushButton("-")
        btn_fit = QPushButton("F")
        for btn in (btn_zi, btn_zo, btn_fit):
            btn.setFixedSize(26, 22)
            btn.setStyleSheet(
                "font-size: 10pt; font-weight: bold; border: 1px solid #555; background: #2a2a3a; color: #ccc;"
            )
        btn_zi.clicked.connect(self._view._zoom_in)
        btn_zo.clicked.connect(self._view._zoom_out)
        btn_fit.clicked.connect(self._view.fit_view)
        zoom_bar.addWidget(btn_zi)
        zoom_bar.addWidget(btn_zo)
        zoom_bar.addWidget(btn_fit)
        zoom_bar.addStretch()
        layout.addLayout(zoom_bar)

        self._status_label = QLabel("Waiting...")
        self._status_label.setStyleSheet("color: #888; font-size: 8pt; border: none;")
        self._status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._status_label)

    @property
    def method_value(self) -> str:
        return self._method_value

    @property
    def result(self) -> Optional[ThresholdResult]:
        return self._result

    def set_processing(self) -> None:
        self._status_label.setText("Processing...")
        self._status_label.setStyleSheet("color: #ffcc00; font-size: 8pt; border: none;")

    def set_ready(self, result: ThresholdResult) -> None:
        self._result = result
        if result.status == "failed":
            self._status_label.setText(f"Error")
            self._status_label.setStyleSheet("color: #ff6666; font-size: 8pt; border: none;")
            return
        self._status_label.setText("Ready")
        self._status_label.setStyleSheet("color: #88cc88; font-size: 8pt; border: none;")

    def set_overlay(self, overlay: np.ndarray) -> None:
        display = PreviewService.normalize_for_display(overlay)
        qimage = PreviewService.array_to_qimage(display)
        pixmap = QPixmap.fromImage(qimage)
        self._view.set_pixmap(pixmap)

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        if selected:
            self.setStyleSheet(
                "MethodPreviewCard { border: 3px solid #66ff66; background: #1e2e1e; border-radius: 4px; }"
                "MethodPreviewCard:hover { border: 3px solid #88ff88; }"
            )
        else:
            self.setStyleSheet(
                "MethodPreviewCard { border: 2px solid #444; background: #1e1e2e; border-radius: 4px; }"
                "MethodPreviewCard:hover { border: 2px solid #888; }"
            )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.clicked.emit(self._method_value)
        super().mousePressEvent(event)


class _ComparisonWorker(QObject):
    """Runs all 8 threshold methods in parallel using a thread pool."""

    result_ready = Signal(str, object, object)
    all_complete = Signal()

    def __init__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        base_config: ThresholdConfig,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._image = image
        self._mask = mask
        self._base_config = base_config
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @Slot()
    def run(self) -> None:
        configs = self._build_configs()

        def process_one(method_val: str, config: ThresholdConfig) -> tuple:
            if self._cancel_event.is_set():
                return method_val, None, None
            try:
                service = AxonThresholdingService()
                result = service.process_single(
                    f"compare_{method_val}", self._image, self._mask, config
                )
                cleaned = result.cleaned_mask if result.cleaned_mask is not None else result.raw_mask
                if cleaned is not None:
                    overlay = _build_overlay(self._image, cleaned)
                else:
                    overlay = np.zeros((*self._image.shape[:2], 3), dtype=np.uint8)
                return method_val, result, overlay
            except Exception as exc:
                logger.exception("Comparison failed for %s", method_val)
                return method_val, None, None

        n_workers = min(len(configs), max(1, os.cpu_count() or 4))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(process_one, mv, cfg): mv for mv, cfg in configs}
            for future in concurrent.futures.as_completed(futures):
                if self._cancel_event.is_set():
                    break
                try:
                    method_val, result, overlay = future.result()
                    if result is not None and result.status != "failed":
                        self.result_ready.emit(method_val, result, overlay)
                except Exception:
                    pass

        if not self._cancel_event.is_set():
            self.all_complete.emit()

    def _build_configs(self) -> list[tuple[str, ThresholdConfig]]:
        base = self._base_config
        shared = dict(
            min_object_area=base.min_object_area,
            fill_holes=base.fill_holes,
            remove_isolated_pixels=base.remove_isolated_pixels,
            morph_opening=base.morph_opening,
            morph_closing=base.morph_closing,
            exclude_border_objects=base.exclude_border_objects,
        )
        return [
            (ThresholdMethod.MANUAL.value, ThresholdConfig(
                method=ThresholdMethod.MANUAL,
                manual_threshold=base.manual_threshold,
                **shared,
            )),
            (ThresholdMethod.OTSU.value, ThresholdConfig(
                method=ThresholdMethod.OTSU, **shared,
            )),
            (ThresholdMethod.TRIANGLE.value, ThresholdConfig(
                method=ThresholdMethod.TRIANGLE, **shared,
            )),
            (ThresholdMethod.YEN.value, ThresholdConfig(
                method=ThresholdMethod.YEN, **shared,
            )),
            (ThresholdMethod.LI.value, ThresholdConfig(
                method=ThresholdMethod.LI, **shared,
            )),
            (ThresholdMethod.LOCAL_ADAPTIVE.value, ThresholdConfig(
                method=ThresholdMethod.LOCAL_ADAPTIVE,
                local_window_size=base.local_window_size,
                local_offset=base.local_offset,
                local_gaussian_weight=base.local_gaussian_weight,
                **shared,
            )),
            (ThresholdMethod.BACKGROUND_MEDIAN.value, ThresholdConfig(
                method=ThresholdMethod.BACKGROUND_MEDIAN,
                low_threshold=base.low_threshold,
                bg_noise_multiplier=base.bg_noise_multiplier,
                **shared,
            )),
            (ThresholdMethod.HYSTERESIS.value, ThresholdConfig(
                method=ThresholdMethod.HYSTERESIS,
                low_threshold=base.low_threshold,
                high_threshold=base.high_threshold,
                **shared,
            )),
            (ThresholdMethod.AXON_PUNCTA_HYBRID.value, ThresholdConfig(
                method=ThresholdMethod.AXON_PUNCTA_HYBRID,
                low_threshold=base.low_threshold,
                high_threshold=base.high_threshold,
                low_noise_multiplier=base.low_noise_multiplier,
                high_noise_multiplier=base.high_noise_multiplier,
                puncta_noise_multiplier=base.puncta_noise_multiplier,
                puncta_min_area=base.puncta_min_area,
                puncta_max_area=base.puncta_max_area,
                puncta_min_contrast=base.puncta_min_contrast,
                use_circularity_filter=base.use_circularity_filter,
                puncta_circularity_min=base.puncta_circularity_min,
                use_solidity_filter=base.use_solidity_filter,
                puncta_solidity_min=base.puncta_solidity_min,
                **shared,
            )),
        ]


class ThresholdComparisonDialog(QDialog):
    def __init__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        base_config: ThresholdConfig,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare Threshold Methods")
        self.setMinimumSize(750, 650)
        self.resize(820, 720)

        self._image = image
        self._mask = mask
        self._base_config = base_config
        self._selected_method: Optional[str] = None
        self._thread: Optional[QThread] = None
        self._worker: Optional[_ComparisonWorker] = None

        self._build_ui()
        self._start_processing()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        instr = QLabel(
            "Click a method preview to select it. "
            "Use mouse wheel or +/- to zoom, F to fit view."
        )
        instr.setStyleSheet("color: #aaa; font-size: 10pt; padding: 4px;")
        layout.addWidget(instr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        grid_widget = QWidget()
        self._grid = QGridLayout(grid_widget)
        self._grid.setSpacing(10)

        self._cards: dict[str, MethodPreviewCard] = {}
        methods = list(ThresholdMethod)
        n_cols = 3
        for i, method in enumerate(methods):
            card = MethodPreviewCard(method)
            card.clicked.connect(self._on_card_clicked)
            row, col = divmod(i, n_cols)
            self._grid.addWidget(card, row, col)
            self._cards[method.value] = card

        scroll.setWidget(grid_widget)
        layout.addWidget(scroll, 1)

        bottom = QHBoxLayout()
        self._selected_label = QLabel("No method selected")
        self._selected_label.setStyleSheet("color: #888; font-size: 10pt;")
        bottom.addWidget(self._selected_label, 1)

        self._btn_select = QPushButton("Apply Selected Threshold")
        self._btn_select.setEnabled(False)
        self._btn_select.clicked.connect(self.accept)
        bottom.addWidget(self._btn_select)

        self._btn_cancel = QPushButton("Cancel")
        self._btn_cancel.clicked.connect(self.reject)
        bottom.addWidget(self._btn_cancel)
        layout.addLayout(bottom)

    def _start_processing(self) -> None:
        for card in self._cards.values():
            card.set_processing()

        thread = QThread(self)
        worker = _ComparisonWorker(self._image, self._mask, self._base_config)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.result_ready.connect(self._on_result_ready)
        worker.all_complete.connect(self._on_all_complete)
        worker.destroyed.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._worker = worker
        thread.start()

    def _cleanup(self) -> None:
        if self._worker:
            self._worker.cancel()
        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)

    def accept(self) -> None:
        self._cleanup()
        super().accept()

    def reject(self) -> None:
        self._cleanup()
        super().reject()

    @Slot(str, object, object)
    def _on_result_ready(self, method_value: str, result: ThresholdResult,
                         overlay: np.ndarray) -> None:
        card = self._cards.get(method_value)
        if card is None:
            return
        card.set_ready(result)
        card.set_overlay(overlay)

    @Slot()
    def _on_all_complete(self) -> None:
        pass

    def _on_card_clicked(self, method_value: str) -> None:
        for mv, card in self._cards.items():
            card.set_selected(mv == method_value)
        self._selected_method = method_value
        label = _METHOD_LABELS.get(
            ThresholdMethod(method_value), method_value
        )
        self._selected_label.setText(f"Selected: {label}")
        self._selected_label.setStyleSheet("color: #66ff66; font-size: 10pt; font-weight: bold;")
        self._btn_select.setEnabled(True)

    @property
    def selected_method(self) -> Optional[str]:
        return self._selected_method
