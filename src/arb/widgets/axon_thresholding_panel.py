from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from arb.models.processing import StructureAwareConfig
from arb.models.stages import WorkflowStep
from arb.services.brightness_continuity_detection_service import (
    BrightnessContinuityDetectionService,
)
from arb.services.structure_aware_detection_service import (
    StructureAwareDetectionService,
)

from arb.widgets.threshold_controls_panel import ThresholdControlsPanel

logger = logging.getLogger(__name__)


class AxonThresholdingPanel(QWidget):
    """Structure-aware axon detection panel with 5-step guided workflow.

    Signals are forwarded from the ThresholdControlsPanel.
    """

    preview_requested = Signal()
    stage_preview_requested = Signal(object)  # DetectionStage
    step_preview_requested = Signal(object)  # WorkflowStep
    step_accepted = Signal(object)  # WorkflowStep
    apply_all_requested = Signal()
    reset_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._detection_service = StructureAwareDetectionService()
        self._brightness_continuity_service = BrightnessContinuityDetectionService()

        self._normalized_image: Optional[np.ndarray] = None
        self._normalized_mask: Optional[np.ndarray] = None

        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._controls = ThresholdControlsPanel()
        self._controls.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self._controls, 1)

        # -- Compatibility references --
        self.lbl_qc = self._controls.lbl_qc
        self.btn_help = self._controls.btn_help
        self.btn_preview = self._controls.btn_preview
        self.btn_apply_all = self._controls.btn_apply_all
        self.btn_reset = self._controls.btn_reset
        self.lbl_result_folder = self._controls.lbl_result_folder
        self.btn_open_folder = self._controls.btn_open_folder
        self.progress = self._controls.progress

    def _connect_signals(self) -> None:
        self._controls.preview_requested.connect(self.preview_requested.emit)
        self._controls.stage_preview_requested.connect(self.stage_preview_requested.emit)
        self._controls.step_preview_requested.connect(self.step_preview_requested.emit)
        self._controls.step_accepted.connect(self.step_accepted.emit)
        self._controls.apply_all_requested.connect(self.apply_all_requested.emit)
        self._controls.reset_requested.connect(self.reset_requested.emit)

        self._controls.param_changed.connect(self._on_param_changed)
        self._controls.help_requested.connect(self._show_help)

    # ------------------------------------------------------------------
    # Parameter changes
    # ------------------------------------------------------------------

    def _on_param_changed(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    @property
    def config(self) -> StructureAwareConfig:
        return self._controls.config

    @config.setter
    def config(self, cfg: StructureAwareConfig) -> None:
        self._controls.config = cfg

    # ------------------------------------------------------------------
    # Result folder
    # ------------------------------------------------------------------

    def set_result_folder(self, path: str) -> None:
        self.lbl_result_folder.setText(path)
        self.lbl_result_folder.setToolTip(path)
        self.btn_open_folder.setEnabled(bool(path))

    def clear_result_folder(self) -> None:
        self.lbl_result_folder.setText("")
        self.lbl_result_folder.setToolTip("")
        self.btn_open_folder.setEnabled(False)

    # ------------------------------------------------------------------
    # Previews
    # ------------------------------------------------------------------

    def show_preview(
        self,
        normalized: Optional[np.ndarray],
        result_data: Optional[np.ndarray],
        subtitle: str = "",
    ) -> None:
        """Store normalized data for reference (histogram removed)."""
        if normalized is not None:
            self._normalized_image = normalized

    # ------------------------------------------------------------------
    # Stage control
    # ------------------------------------------------------------------

    def set_stage_status(self, stage, status) -> None:
        self._controls.set_stage_status(stage, status)

    def set_stage_qc(self, stage, metrics) -> None:
        self._controls.set_stage_qc(stage, metrics)

    def set_input_info(self, text: str) -> None:
        self._controls.set_input_info(text)

    def get_stale_warnings(self) -> list[str]:
        return self._controls.get_stale_warnings()

    # ------------------------------------------------------------------
    # Previews
    # ------------------------------------------------------------------

    def set_normalized_data(
        self,
        image: Optional[np.ndarray],
        mask: Optional[np.ndarray],
    ) -> None:
        self._normalized_image = image
        self._normalized_mask = mask

    def clear_previews(self) -> None:
        self._controls.set_qc_text("")
        self._controls.set_warnings([])
        self._normalized_image = None
        self._normalized_mask = None

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------

    def show_progress(self, visible: bool = True) -> None:
        self.progress.setVisible(visible)
        self.progress.setValue(0)

    def set_progress(self, current: int, total: int, label: str = "") -> None:
        self.progress.setVisible(True)
        self.progress.setMaximum(total)
        self.progress.setValue(current)

    def hide_progress(self) -> None:
        self.progress.setVisible(False)

    # ------------------------------------------------------------------
    # Preview state
    # ------------------------------------------------------------------

    def set_preview_busy(self, busy: bool) -> None:
        self.btn_preview.setEnabled(not busy)
        self.btn_preview.setText("Running\u2026" if busy else "Preview")

    # ------------------------------------------------------------------
    # Service access
    # ------------------------------------------------------------------

    @property
    def detection_service(self) -> StructureAwareDetectionService:
        return self._detection_service

    @property
    def thresholding_service(self) -> StructureAwareDetectionService:
        """Alias for backward compatibility with page code."""
        return self._detection_service

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def _show_help(self) -> None:
        from arb.widgets.axon_threshold_help import show_axon_threshold_help
        show_axon_threshold_help(self)

    # ------------------------------------------------------------------
    # Normalized image access
    # ------------------------------------------------------------------

    @property
    def normalized_image(self) -> Optional[np.ndarray]:
        return self._normalized_image

    @property
    def normalized_mask(self) -> Optional[np.ndarray]:
        return self._normalized_mask

    # ------------------------------------------------------------------
    # Brightness-Continuity service
    # ------------------------------------------------------------------

    @property
    def brightness_continuity_service(self) -> BrightnessContinuityDetectionService:
        return self._brightness_continuity_service
