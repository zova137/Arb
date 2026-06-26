from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import Qt, QSettings, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from arb.models.processing import RidgeMethod, StructureAwareConfig
from arb.models.stages import (
    DetectionStage,
    StageStatus,
    StepStatus,
    WorkflowStep,
    WORKFLOW_STEP_NAMES,
    WORKFLOW_STEP_SHORT,
)
from arb.widgets.parameter_grid import (
    CompactCheckboxRow,
    ParameterCard,
    ParameterSection,
)
from arb.widgets.pipeline_overview import StepNavigator

logger = logging.getLogger(__name__)

_GROUP_BOX_STYLE = (
    "QGroupBox { font-weight: bold; color: #333; border: 1px solid #bbb; "
    "border-radius: 4px; margin-top: 8px; padding: 12px 4px 4px 4px; }"
    "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
)
_BUTTON_STYLE = (
    "QPushButton { background: #3d6da8; color: white; border: 1px solid #2a5599; "
    "border-radius: 3px; padding: 5px 12px; font-weight: bold; min-height: 22px; }"
    "QPushButton:hover { background: #4d7db8; color: #fff; }"
    "QPushButton:pressed { background: #2d5090; }"
    "QPushButton:disabled { color: #999; background: #ddd; border-color: #ccc; }"
    "QPushButton:focus { border: 2px solid #66aaff; outline: none; }"
)
_SMALL_BUTTON_STYLE = (
    "QPushButton { background: #e8e8f0; color: #444; border: 1px solid #ccc; "
    "border-radius: 3px; padding: 2px 8px; font-size: 10px; min-height: 18px; }"
    "QPushButton:hover { background: #dddde8; }"
    "QPushButton:disabled { color: #999; background: #eee; border-color: #ddd; }"
)
_ACCEPT_BUTTON_STYLE = (
    "QPushButton { background: #2a8a4a; color: white; border: 1px solid #1a7a3a; "
    "border-radius: 3px; padding: 4px 12px; font-weight: bold; min-height: 22px; }"
    "QPushButton:hover { background: #3a9a5a; }"
    "QPushButton:disabled { color: #999; background: #ddd; border-color: #ccc; }"
)
_BACK_BUTTON_STYLE = (
    "QPushButton { background: #888; color: white; border: 1px solid #777; "
    "border-radius: 3px; padding: 4px 12px; font-weight: bold; min-height: 22px; }"
    "QPushButton:hover { background: #999; }"
    "QPushButton:disabled { color: #999; background: #ddd; border-color: #ccc; }"
)
_GUIDE_STYLE = "color: #666; font-size: 10px; padding: 2px 0;"

# ---------------------------------------------------------------------------
# Hint text constants
# ---------------------------------------------------------------------------
HINT_DENOISE_SIGMA = "Increase to suppress more fine noise. Too high may blur thin axons."
HINT_RIDGE_METHOD = "Choose filter for tubular structures."
HINT_RIDGE_SCALES = "More scales detect more widths but increase processing time."
HINT_RIDGE_ALPHA = "Lower detects faint ridges. Higher suppresses background."
HINT_TENSOR_SIGMA = "Smaller values capture finer orientation details."
HINT_COHERENCE_SIGMA = "Higher values smooth coherence over larger regions."
HINT_OBS_THRESHOLD = "Lower increases sensitivity. Higher reduces false positives."
HINT_OBS_MIN_AREA = "Increase to reject tiny noise fragments."
HINT_INTENSITY_WEIGHT = "Higher favours bright signal."
HINT_RIDGE_WEIGHT = "Higher favours elongated structures."
HINT_COHERENCE_WEIGHT = "Higher favours consistent direction."
HINT_MIN_SKELETON_LENGTH = "Higher values remove short components."
HINT_MIN_ELONGATION = "Higher favours narrow elongated objects."
HINT_MAX_ORIENTATION_VARIATION = "Lower favours straight axons."
HINT_MIN_MEAN_RIDGE = "Lower accepts weaker ridge responses."
HINT_MIN_MEAN_COHERENCE = "Higher requires strong directional agreement (Advanced)."
HINT_ENDPOINT_WINDOW = "Larger windows stabilise direction."
HINT_MAX_PREDICTED_GAP = "Higher connects farther fragments."
HINT_MAX_ANGLE_DIFF = "Lower requires collinearity."
HINT_MAX_LATERAL_OFFSET = "Lower prevents sideways jumps."
HINT_MAX_PATH_CURVATURE = "Lower favours straight bridges."
HINT_MIN_WIDTH_SIMILARITY = "Higher requires similar fragment widths."
HINT_MIN_RIDGE_GAP = "Increase to require structural evidence in gap."
HINT_MIN_CONNECTION_CONF = "Higher creates fewer, safer bridges."
HINT_COMPETING_RATIO = "Higher requires best match to clearly beat alternatives."
HINT_PUNCTA_THRESHOLD = "Controls puncta sensitivity."
HINT_PUNCTA_MIN_AREA = "Increase to remove tiny noise."
HINT_PUNCTA_MAX_AREA = "Lower rejects large blobs."
HINT_PUNCTA_MIN_CONTRAST = "Higher requires puncta to stand out."
HINT_MIN_CIRCULARITY = "Higher favours round dots."
HINT_MIN_SOLIDITY = "Higher rejects fragmented shapes."
HINT_MIN_AREA = "Increase to reject tiny detections."
HINT_FILL_HOLES = "Fill small gaps inside detected components."
HINT_REMOVE_ISO = "Remove isolated single-pixel detections."
HINT_MORPH_OPEN = "Affects only the final cleaned mask."
HINT_MORPH_CLOSE = "Affects only the final cleaned mask."
HINT_EXCLUDE_BORDER = "Remove components touching the image edge."

_RIDGE_LABELS: dict[RidgeMethod, str] = {
    RidgeMethod.MEIJERING: "Meijering (Neuriteness)",
    RidgeMethod.FRANGI: "Frangi (Vesselness)",
    RidgeMethod.SATO: "Sato (Tubeness)",
}

_ADVANCED_WARN = (
    "These parameters are safe to leave at defaults for most datasets. "
    "Only adjust if you understand the effect."
)


class ThresholdControlsPanel(QWidget):
    """5-step guided workflow for Structure-Aware Axon Detection."""

    param_changed = Signal()
    help_requested = Signal()
    preview_requested = Signal()
    stage_preview_requested = Signal(object)  # DetectionStage (kept for compat)
    step_preview_requested = Signal(object)  # WorkflowStep
    step_accepted = Signal(object)  # WorkflowStep
    apply_all_requested = Signal()
    reset_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._step_statuses: dict[WorkflowStep, StepStatus] = {
            s: StepStatus.NOT_READY for s in WorkflowStep
        }
        self._current_step = WorkflowStep.ENHANCE
        self._dynamic_cards: dict[str, ParameterCard] = {}
        self._step_widgets: dict[WorkflowStep, QWidget] = {}
        self._build_ui()
        self._step_navigator.select_step(WorkflowStep.ENHANCE)
        self._update_step_access()

    def _pc(self, label: str, widget: QWidget, unit: str = "", hint: str = "") -> ParameterCard:
        return ParameterCard(label, widget, unit=unit, hint=hint)

    def _separator(self) -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.HLine)
        f.setStyleSheet("color: #ddd; margin: 0; padding: 0;")
        return f

    # ------------------------------------------------------------------
    # Main UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(scroll, 1)

        content = QWidget()
        content.setStyleSheet(
            "QWidget#content { background: #f5f5f5; }"
            "QDoubleSpinBox, QSpinBox {"
            "  background: #fff; color: #333;"
            "  border: 1px solid #bbb; border-radius: 3px; padding: 2px 4px;"
            "}"
            "QComboBox {"
            "  background: #fff; color: #333;"
            "  border: 1px solid #bbb; border-radius: 3px; padding: 2px 4px;"
            "}"
            "QComboBox QAbstractItemView {"
            "  background: #fff; color: #333; selection-background-color: #3d6da8;"
            "}"
            "QLineEdit {"
            "  background: #fff; color: #333;"
            "  border: 1px solid #bbb; border-radius: 3px; padding: 2px 4px;"
            "}"
            "QCheckBox { color: #333; }"
        )
        content.setObjectName("content")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        # Step navigator
        self._step_navigator = StepNavigator()
        self._step_navigator.step_selected.connect(self._on_step_selected)
        layout.addWidget(self._step_navigator)

        layout.addWidget(self._separator())

        # Header
        header = QHBoxLayout()
        self.btn_help = QPushButton("?")
        self.btn_help.setFixedSize(28, 28)
        self.btn_help.setToolTip("Structure-Aware Axon Detection Help")
        self.btn_help.setStyleSheet(
            "QPushButton { background: #e0e0f0; color: #5555aa; "
            "border: 1px solid #ccccee; border-radius: 14px; "
            "font-weight: bold; font-size: 14px; }"
            "QPushButton:hover { background: #d0d0e8; color: #444499; }"
        )
        self.btn_help.clicked.connect(self.help_requested.emit)
        header.addWidget(self.btn_help)
        layout.addLayout(header)

        heading = QLabel("Axon Detection")
        heading.setStyleSheet(
            "font-size: 14px; font-weight: bold; color: #222; padding: 0 0 4px 0;"
        )
        layout.addWidget(heading)

        self._guide_label = QLabel(
            "Follow the steps from left to right. "
            "Preview each step before moving to the next."
        )
        self._guide_label.setStyleSheet(_GUIDE_STYLE)
        self._guide_label.setWordWrap(True)
        layout.addWidget(self._guide_label)

        # Stacked widget for 5 steps
        self._step_stack = QStackedWidget()
        self._build_step1_enhance()
        self._build_step2_detect()
        self._build_step3_connect()
        self._build_step4_dots()
        self._build_step5_final()
        layout.addWidget(self._step_stack, 1)

        # QC
        qc_group = QGroupBox("Quality Control")
        qc_group.setStyleSheet(_GROUP_BOX_STYLE)
        qc_lay = QVBoxLayout(qc_group)
        qc_lay.setContentsMargins(4, 4, 4, 4)
        self.lbl_qc = QLabel("")
        self.lbl_qc.setAlignment(Qt.AlignLeft)
        self.lbl_qc.setWordWrap(True)
        self.lbl_qc.setStyleSheet("color: #555; font-size: 12px;")
        self.lbl_qc.setToolTip("Detection quality metrics")
        qc_lay.addWidget(self.lbl_qc)
        layout.addWidget(qc_group)

        # Actions
        action_group = QGroupBox("Actions")
        action_group.setStyleSheet(_GROUP_BOX_STYLE)
        ag_lay = QVBoxLayout(action_group)
        ag_lay.setContentsMargins(4, 4, 4, 4)
        ag_lay.setSpacing(2)

        btn_row = QHBoxLayout()
        self.btn_preview = QPushButton("Preview Full Detection")
        self.btn_preview.setToolTip("Run full detection on selected segment")
        self.btn_apply_all = QPushButton("Apply to All Segments")
        self.btn_apply_all.setToolTip("Run detection on all included segments")
        self.btn_reset = QPushButton("Reset Settings")
        self.btn_reset.setToolTip("Reset detection parameters to defaults")
        for b in (self.btn_preview, self.btn_apply_all, self.btn_reset):
            b.setStyleSheet(_BUTTON_STYLE)
        btn_row.addWidget(self.btn_preview)
        btn_row.addWidget(self.btn_apply_all)
        btn_row.addWidget(self.btn_reset)
        ag_lay.addLayout(btn_row)

        save_row = QHBoxLayout()
        self.btn_save = QPushButton("Save Setting")
        self.btn_save.setToolTip("Save current axon detection settings")
        self.btn_load = QPushButton("Load Setting")
        self.btn_load.setToolTip("Restore previously saved axon detection settings")
        for b in (self.btn_save, self.btn_load):
            b.setStyleSheet(_BUTTON_STYLE)
        save_row.addWidget(self.btn_save)
        save_row.addWidget(self.btn_load)
        save_row.addStretch()
        ag_lay.addLayout(save_row)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setMaximumHeight(16)
        self.progress.setStyleSheet(
            "QProgressBar { background: #eee; border: 1px solid #bbb; border-radius: 3px; "
            "text-align: center; color: #333; font-size: 11px; }"
            "QProgressBar::chunk { background: #3d6da8; }"
        )
        ag_lay.addWidget(self.progress)

        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Results:"))
        self.lbl_result_folder = QLabel("")
        self.lbl_result_folder.setStyleSheet(
            "color: #555; background: #eee; padding: 2px 6px; "
            "border: 1px solid #bbb; border-radius: 3px;"
        )
        folder_row.addWidget(self.lbl_result_folder, 1)
        self.btn_open_folder = QPushButton("Open Folder")
        self.btn_open_folder.setEnabled(False)
        self.btn_open_folder.setStyleSheet(_BUTTON_STYLE)
        folder_row.addWidget(self.btn_open_folder)
        ag_lay.addLayout(folder_row)

        layout.addWidget(action_group)

        # Warnings
        self.lbl_warnings = QLabel("")
        self.lbl_warnings.setAlignment(Qt.AlignLeft)
        self.lbl_warnings.setWordWrap(True)
        self.lbl_warnings.setStyleSheet(
            "color: #cc6600; font-size: 12px; padding: 4px; "
            "background: #fff5e6; border: 1px solid #ffcc88; border-radius: 3px;"
        )
        self.lbl_warnings.setVisible(False)
        layout.addWidget(self.lbl_warnings)

        layout.addStretch()
        scroll.setWidget(content)

        # Connections
        self.btn_preview.clicked.connect(self.preview_requested.emit)
        self.btn_apply_all.clicked.connect(self.apply_all_requested.emit)
        self.btn_reset.clicked.connect(self.reset_requested.emit)
        self.btn_save.clicked.connect(self._save_setting)
        self.btn_load.clicked.connect(self._load_setting)

        self._update_dynamic_hints()

    # ------------------------------------------------------------------
    # Step page builders
    # ------------------------------------------------------------------

    def _step_page(self) -> QWidget:
        """Create a reusable step page container."""
        w = QWidget()
        w.setStyleSheet("background: #f5f5f5;")
        w._controls_layout = QVBoxLayout(w)
        w._controls_layout.setContentsMargins(0, 0, 0, 0)
        w._controls_layout.setSpacing(4)
        return w

    def _add_step_buttons(self, page: QWidget, step: WorkflowStep) -> None:
        """Add navigation and action buttons to a step page."""
        row = QHBoxLayout()
        row.setContentsMargins(4, 4, 4, 4)
        row.setSpacing(6)

        btn_back = QPushButton("\u2190 Back")
        btn_back.setStyleSheet(_BACK_BUTTON_STYLE)
        btn_back.setToolTip(f"Go to previous step")
        if step == WorkflowStep.ENHANCE:
            btn_back.setEnabled(False)

        btn_preview = QPushButton("Preview This Step")
        btn_preview.setStyleSheet(_BUTTON_STYLE)
        btn_preview.setToolTip(f"Preview {WORKFLOW_STEP_NAMES[step]}")

        btn_accept = QPushButton("Accept and Continue \u2192")
        btn_accept.setStyleSheet(_ACCEPT_BUTTON_STYLE)
        btn_accept.setToolTip("Accept results and proceed to next step")

        btn_reset = QPushButton("Reset This Step")
        btn_reset.setStyleSheet(_SMALL_BUTTON_STYLE)
        btn_reset.setToolTip(f"Reset {WORKFLOW_STEP_NAMES[step]} to defaults")

        row.addWidget(btn_back)
        row.addStretch()
        row.addWidget(btn_preview)
        row.addWidget(btn_accept)
        row.addWidget(btn_reset)
        page._controls_layout.addLayout(row)

        page._btn_back = btn_back
        page._btn_preview = btn_preview
        page._btn_accept = btn_accept
        page._btn_reset_step = btn_reset

        btn_back.clicked.connect(lambda: self._go_to_step(WorkflowStep(step.value - 1)))
        btn_preview.clicked.connect(lambda: self._on_step_preview(step))
        btn_accept.clicked.connect(lambda: self._on_step_accept(step))
        btn_reset.clicked.connect(lambda: self._on_step_reset(step))

    def _add_advanced_section(self, page: QWidget, title: str) -> QWidget:
        """Add a collapsed advanced section container to a step page."""
        warn = QLabel(_ADVANCED_WARN)
        warn.setStyleSheet(
            "color: #cc6600; font-size: 9px; padding: 2px 4px; "
            "background: #fff5e6; border: 1px solid #ffcc88; border-radius: 2px;"
        )
        warn.setWordWrap(True)
        page._controls_layout.addWidget(warn)
        sec = ParameterSection(title, collapsed=True)
        page._controls_layout.addWidget(sec)
        return sec

    # ------------------------------------------------------------------
    # Step 1: Enhance Axons
    # ------------------------------------------------------------------

    def _build_step1_enhance(self) -> None:
        page = self._step_page()
        page._controls_layout.setSpacing(3)

        info = QLabel("Adjust enhancement to make axon structures clearly visible.")
        info.setStyleSheet(_GUIDE_STYLE)
        info.setWordWrap(True)
        page._controls_layout.addWidget(info)

        # Denoising
        self.spin_denoise_sigma = QDoubleSpinBox()
        self.spin_denoise_sigma.setRange(0.0, 10.0)
        self.spin_denoise_sigma.setValue(1.0)
        self.spin_denoise_sigma.setSingleStep(0.5)
        self.spin_denoise_sigma.setDecimals(2)
        self.spin_denoise_sigma.setToolTip("Gaussian blur sigma. 0 = no denoising.")
        self.spin_denoise_sigma.valueChanged.connect(self._on_param_changed)

        grid = self._add_param_grid(page)
        grid.add_card(self._pc("Denoise Sigma", self.spin_denoise_sigma, hint=HINT_DENOISE_SIGMA), col_span=1)

        # Ridge Enhancement
        self.cmb_ridge_method = QComboBox()
        for method in RidgeMethod:
            self.cmb_ridge_method.addItem(_RIDGE_LABELS[method], method.value)
        self.cmb_ridge_method.setToolTip("Ridge filter method")
        self.cmb_ridge_method.currentIndexChanged.connect(self._on_param_changed)

        self.spin_ridge_alpha = QDoubleSpinBox()
        self.spin_ridge_alpha.setRange(0.0, 1.0)
        self.spin_ridge_alpha.setValue(0.5)
        self.spin_ridge_alpha.setSingleStep(0.1)
        self.spin_ridge_alpha.setDecimals(3)
        self.spin_ridge_alpha.setToolTip("Alpha for ridge filter sensitivity")
        self.spin_ridge_alpha.valueChanged.connect(self._on_param_changed)

        self.edit_ridge_scales = QLineEdit("1, 2, 3, 4")
        self.edit_ridge_scales.setToolTip("Comma-separated sigma scales")
        self.edit_ridge_scales.textChanged.connect(self._on_param_changed)

        grid2 = self._add_param_grid(page)
        grid2.add_card(self._pc("Ridge Filter", self.cmb_ridge_method, hint=HINT_RIDGE_METHOD), col_span=1)
        grid2.add_card(self._pc("Sensitivity (Alpha)", self.spin_ridge_alpha, hint=HINT_RIDGE_ALPHA), col_span=1)
        grid2.add_card(self._pc("Width Scales", self.edit_ridge_scales, hint=HINT_RIDGE_SCALES), col_span=1)

        self._add_step_buttons(page, WorkflowStep.ENHANCE)
        self._step_stack.addWidget(page)
        self._step_widgets[WorkflowStep.ENHANCE] = page

    # ------------------------------------------------------------------
    # Step 2: Detect Fragments
    # ------------------------------------------------------------------

    def _build_step2_detect(self) -> None:
        page = self._step_page()
        page._controls_layout.setSpacing(3)

        info = QLabel("Detect axon fragments from enhanced image using orientation and score threshold.")
        info.setStyleSheet(_GUIDE_STYLE)
        info.setWordWrap(True)
        page._controls_layout.addWidget(info)

        # Orientation & Coherence
        self.spin_tensor_sigma = QDoubleSpinBox()
        self.spin_tensor_sigma.setRange(0.1, 20.0)
        self.spin_tensor_sigma.setValue(1.0)
        self.spin_tensor_sigma.setSingleStep(0.5)
        self.spin_tensor_sigma.setDecimals(2)
        self.spin_tensor_sigma.setToolTip("Gradient scale for structure tensor")
        self.spin_tensor_sigma.valueChanged.connect(self._on_param_changed)

        self.spin_coherence_sigma = QDoubleSpinBox()
        self.spin_coherence_sigma.setRange(0.1, 50.0)
        self.spin_coherence_sigma.setValue(3.0)
        self.spin_coherence_sigma.setSingleStep(0.5)
        self.spin_coherence_sigma.setDecimals(2)
        self.spin_coherence_sigma.setToolTip("Integration scale for tensor smoothing")
        self.spin_coherence_sigma.valueChanged.connect(self._on_param_changed)

        grid = self._add_param_grid(page)
        grid.add_card(self._pc("Tensor Sigma", self.spin_tensor_sigma, hint=HINT_TENSOR_SIGMA), col_span=1)
        grid.add_card(self._pc("Coherence Sigma", self.spin_coherence_sigma, hint=HINT_COHERENCE_SIGMA), col_span=1)

        # Observed Score
        self.spin_obs_threshold = QDoubleSpinBox()
        self.spin_obs_threshold.setRange(0.0, 1.0)
        self.spin_obs_threshold.setValue(0.1)
        self.spin_obs_threshold.setSingleStep(0.05)
        self.spin_obs_threshold.setDecimals(4)
        self.spin_obs_threshold.setToolTip("Threshold for observed-score map")
        self.spin_obs_threshold.valueChanged.connect(self._on_param_changed)

        self.spin_obs_min_area = QSpinBox()
        self.spin_obs_min_area.setRange(0, 1000)
        self.spin_obs_min_area.setValue(5)
        self.spin_obs_min_area.setSuffix(" px")
        self.spin_obs_min_area.setToolTip("Minimum fragment area")
        self.spin_obs_min_area.valueChanged.connect(self._on_param_changed)

        grid2 = self._add_param_grid(page)
        grid2.add_card(self._pc("Detection Sensitivity", self.spin_obs_threshold, hint=HINT_OBS_THRESHOLD), col_span=1)
        grid2.add_card(self._pc("Min Fragment Area", self.spin_obs_min_area, hint=HINT_OBS_MIN_AREA), col_span=1)

        # Weights info
        ww = QWidget()
        wl = QHBoxLayout(ww)
        wl.setContentsMargins(4, 0, 4, 0)
        wl.setSpacing(8)
        self._lbl_intensity_weight = QLabel("Intensity: 1.0")
        self._lbl_intensity_weight.setStyleSheet("color: #555; font-size: 11px;")
        self._lbl_ridge_weight = QLabel("Ridge: 1.0")
        self._lbl_ridge_weight.setStyleSheet("color: #555; font-size: 11px;")
        self._lbl_coherence_weight = QLabel("Coherence: 1.0")
        self._lbl_coherence_weight.setStyleSheet("color: #555; font-size: 11px;")
        wl.addWidget(self._lbl_intensity_weight)
        wl.addWidget(self._lbl_ridge_weight)
        wl.addWidget(self._lbl_coherence_weight)
        wl.addStretch()
        page._controls_layout.addWidget(ww)

        # Advanced: Component Filtering + Skeleton
        adv = self._add_advanced_section(page, "Component Filtering (Advanced)")

        self.spin_min_skeleton_length = QSpinBox()
        self.spin_min_skeleton_length.setRange(0, 10000)
        self.spin_min_skeleton_length.setValue(10)
        self.spin_min_skeleton_length.setSuffix(" px")
        self.spin_min_skeleton_length.setToolTip("Minimum skeleton length")
        self.spin_min_skeleton_length.valueChanged.connect(self._on_param_changed)

        self.spin_min_elongation = QDoubleSpinBox()
        self.spin_min_elongation.setRange(0.0, 1.0)
        self.spin_min_elongation.setValue(0.3)
        self.spin_min_elongation.setSingleStep(0.05)
        self.spin_min_elongation.setDecimals(3)
        self.spin_min_elongation.setToolTip("Minimum elongation")
        self.spin_min_elongation.valueChanged.connect(self._on_param_changed)

        self.spin_max_orientation_variation = QDoubleSpinBox()
        self.spin_max_orientation_variation.setRange(0.0, 180.0)
        self.spin_max_orientation_variation.setValue(60.0)
        self.spin_max_orientation_variation.setSingleStep(5.0)
        self.spin_max_orientation_variation.setDecimals(1)
        self.spin_max_orientation_variation.setSuffix("\u00b0")
        self.spin_max_orientation_variation.setToolTip("Max orientation variation")
        self.spin_max_orientation_variation.valueChanged.connect(self._on_param_changed)

        self.spin_min_mean_ridge = QDoubleSpinBox()
        self.spin_min_mean_ridge.setRange(0.0, 1.0)
        self.spin_min_mean_ridge.setValue(0.05)
        self.spin_min_mean_ridge.setSingleStep(0.01)
        self.spin_min_mean_ridge.setDecimals(4)
        self.spin_min_mean_ridge.setToolTip("Min mean ridge response")
        self.spin_min_mean_ridge.valueChanged.connect(self._on_param_changed)

        self.spin_min_mean_coherence = QDoubleSpinBox()
        self.spin_min_mean_coherence.setRange(0.0, 1.0)
        self.spin_min_mean_coherence.setValue(0.1)
        self.spin_min_mean_coherence.setSingleStep(0.05)
        self.spin_min_mean_coherence.setDecimals(3)
        self.spin_min_mean_coherence.setToolTip("Min mean coherence")
        self.spin_min_mean_coherence.valueChanged.connect(self._on_param_changed)

        self.spin_endpoint_window = QSpinBox()
        self.spin_endpoint_window.setRange(1, 100)
        self.spin_endpoint_window.setValue(5)
        self.spin_endpoint_window.setSuffix(" px")
        self.spin_endpoint_window.setToolTip("Endpoint direction window")
        self.spin_endpoint_window.valueChanged.connect(self._on_param_changed)

        adv.add_card(self._pc("Min Skeleton Length", self.spin_min_skeleton_length, hint=HINT_MIN_SKELETON_LENGTH), col_span=1)
        adv.add_card(self._pc("Min Elongation", self.spin_min_elongation, hint=HINT_MIN_ELONGATION), col_span=1)
        adv.add_card(self._pc("Max Orientation Variation", self.spin_max_orientation_variation, hint=HINT_MAX_ORIENTATION_VARIATION), col_span=1)
        adv.add_card(self._pc("Min Mean Ridge", self.spin_min_mean_ridge, hint=HINT_MIN_MEAN_RIDGE), col_span=1)
        adv.add_card(self._pc("Min Mean Coherence", self.spin_min_mean_coherence, hint=HINT_MIN_MEAN_COHERENCE), col_span=1)
        adv.add_card(self._pc("Endpoint Window", self.spin_endpoint_window, hint=HINT_ENDPOINT_WINDOW), col_span=1)

        self._add_step_buttons(page, WorkflowStep.DETECT)
        self._step_widgets[WorkflowStep.DETECT] = page
        self._step_stack.addWidget(page)

    # ------------------------------------------------------------------
    # Step 3: Connect Broken Axons
    # ------------------------------------------------------------------

    def _build_step3_connect(self) -> None:
        page = self._step_page()
        page._controls_layout.setSpacing(3)

        info = QLabel("Connect dashed axon fragments into continuous axons.")
        info.setStyleSheet(_GUIDE_STYLE)
        info.setWordWrap(True)
        page._controls_layout.addWidget(info)

        # Continuity Prediction
        self.spin_max_predicted_gap = QSpinBox()
        self.spin_max_predicted_gap.setRange(0, 1000)
        self.spin_max_predicted_gap.setValue(30)
        self.spin_max_predicted_gap.setSuffix(" px")
        self.spin_max_predicted_gap.setToolTip("Maximum gap to bridge")
        self.spin_max_predicted_gap.valueChanged.connect(self._on_param_changed)
        _c = self._pc("Max Gap", self.spin_max_predicted_gap, hint=HINT_MAX_PREDICTED_GAP)
        self._dynamic_cards["max_gap"] = _c

        self.spin_max_angle_diff = QDoubleSpinBox()
        self.spin_max_angle_diff.setRange(0.0, 180.0)
        self.spin_max_angle_diff.setValue(30.0)
        self.spin_max_angle_diff.setSingleStep(5.0)
        self.spin_max_angle_diff.setSuffix("\u00b0")
        self.spin_max_angle_diff.setToolTip("Max angle difference")
        self.spin_max_angle_diff.valueChanged.connect(self._on_param_changed)

        self.spin_max_lateral_offset = QDoubleSpinBox()
        self.spin_max_lateral_offset.setRange(0.0, 100.0)
        self.spin_max_lateral_offset.setValue(10.0)
        self.spin_max_lateral_offset.setSingleStep(1.0)
        self.spin_max_lateral_offset.setDecimals(1)
        self.spin_max_lateral_offset.setSuffix(" px")
        self.spin_max_lateral_offset.valueChanged.connect(self._on_param_changed)

        self.spin_max_path_curvature = QDoubleSpinBox()
        self.spin_max_path_curvature.setRange(0.0, 180.0)
        self.spin_max_path_curvature.setValue(45.0)
        self.spin_max_path_curvature.setSingleStep(5.0)
        self.spin_max_path_curvature.setSuffix("\u00b0")
        self.spin_max_path_curvature.valueChanged.connect(self._on_param_changed)

        grid = self._add_param_grid(page)
        grid.add_card(self._pc("Max Predicted Gap", self.spin_max_predicted_gap, hint=HINT_MAX_PREDICTED_GAP), col_span=1)
        grid.add_card(self._pc("Angle Tolerance", self.spin_max_angle_diff, hint=HINT_MAX_ANGLE_DIFF), col_span=1)
        grid.add_card(self._pc("Lateral Offset", self.spin_max_lateral_offset, hint=HINT_MAX_LATERAL_OFFSET), col_span=1)
        grid.add_card(self._pc("Path Curvature", self.spin_max_path_curvature, hint=HINT_MAX_PATH_CURVATURE), col_span=1)

        self.spin_min_width_similarity = QDoubleSpinBox()
        self.spin_min_width_similarity.setRange(0.0, 1.0)
        self.spin_min_width_similarity.setValue(0.5)
        self.spin_min_width_similarity.setSingleStep(0.05)
        self.spin_min_width_similarity.setDecimals(3)
        self.spin_min_width_similarity.setToolTip("Min width similarity")
        self.spin_min_width_similarity.valueChanged.connect(self._on_param_changed)

        self.spin_min_ridge_gap = QDoubleSpinBox()
        self.spin_min_ridge_gap.setRange(0.0, 1.0)
        self.spin_min_ridge_gap.setValue(0.05)
        self.spin_min_ridge_gap.setSingleStep(0.01)
        self.spin_min_ridge_gap.setDecimals(4)
        self.spin_min_ridge_gap.setToolTip("Min ridge evidence in gap")
        self.spin_min_ridge_gap.valueChanged.connect(self._on_param_changed)

        self.spin_min_connection_conf = QDoubleSpinBox()
        self.spin_min_connection_conf.setRange(0.0, 1.0)
        self.spin_min_connection_conf.setValue(0.7)
        self.spin_min_connection_conf.setSingleStep(0.05)
        self.spin_min_connection_conf.setDecimals(3)
        self.spin_min_connection_conf.setToolTip("Min connection confidence")
        self.spin_min_connection_conf.valueChanged.connect(self._on_param_changed)

        self.spin_competing_ratio = QDoubleSpinBox()
        self.spin_competing_ratio.setRange(1.0, 10.0)
        self.spin_competing_ratio.setValue(1.5)
        self.spin_competing_ratio.setSingleStep(0.1)
        self.spin_competing_ratio.setDecimals(2)
        self.spin_competing_ratio.setToolTip("Best/second-best ratio")
        self.spin_competing_ratio.valueChanged.connect(self._on_param_changed)

        grid2 = self._add_param_grid(page)
        grid2.add_card(self._pc("Width Similarity", self.spin_min_width_similarity, hint=HINT_MIN_WIDTH_SIMILARITY), col_span=1)
        grid2.add_card(self._pc("Ridge Evidence in Gap", self.spin_min_ridge_gap, hint=HINT_MIN_RIDGE_GAP), col_span=1)
        grid2.add_card(self._pc("Connection Confidence", self.spin_min_connection_conf, hint=HINT_MIN_CONNECTION_CONF), col_span=1)
        grid2.add_card(self._pc("Competing Ratio", self.spin_competing_ratio, hint=HINT_COMPETING_RATIO), col_span=1)

        # Matching checkboxes
        chk_row = CompactCheckboxRow()
        self.chk_one_to_one = chk_row.add_checkbox("One-to-One Matching", checked=True,
            tooltip="Each endpoint matches at most one other")
        self.chk_crossing_reject = chk_row.add_checkbox("Reject Crossing Bridges", checked=True,
            tooltip="Reject bridges crossing unrelated structures")
        self.chk_predicted_loops = chk_row.add_checkbox("Allow Predicted Loops", checked=False,
            tooltip="Auto-inferred loops (disabled by default)")
        for cb in (self.chk_one_to_one, self.chk_crossing_reject, self.chk_predicted_loops):
            cb.toggled.connect(self._on_param_changed)
        page._controls_layout.addWidget(chk_row)

        # Advanced: Path Refinement
        adv = self._add_advanced_section(page, "Path Refinement (Advanced)")
        self.chk_shortest_path = QCheckBox("Enable Local Shortest-Path Refinement")
        self.chk_shortest_path.setChecked(True)
        self.chk_shortest_path.setToolTip("Refine bridge path using local ridge evidence")
        self.chk_shortest_path.toggled.connect(self._on_param_changed)
        adv.add_card(self._pc("", self.chk_shortest_path, hint="Improves bridge geometry using local image evidence."), col_span=2)

        self._add_step_buttons(page, WorkflowStep.CONNECT)
        self._step_widgets[WorkflowStep.CONNECT] = page
        self._step_stack.addWidget(page)

    # ------------------------------------------------------------------
    # Step 4: Detect Axon Dots (Puncta)
    # ------------------------------------------------------------------

    def _build_step4_dots(self) -> None:
        page = self._step_page()
        page._controls_layout.setSpacing(3)

        info = QLabel("Detect cross-section dots (puncta). Independent from connection step.")
        info.setStyleSheet(_GUIDE_STYLE)
        info.setWordWrap(True)
        page._controls_layout.addWidget(info)

        self.spin_puncta_threshold = QDoubleSpinBox()
        self.spin_puncta_threshold.setRange(0.0, 20.0)
        self.spin_puncta_threshold.setValue(3.0)
        self.spin_puncta_threshold.setSingleStep(0.5)
        self.spin_puncta_threshold.setDecimals(2)
        self.spin_puncta_threshold.setToolTip("Noise multiplier threshold for puncta")
        self.spin_puncta_threshold.valueChanged.connect(self._on_param_changed)

        self.spin_puncta_min_area = QSpinBox()
        self.spin_puncta_min_area.setRange(1, 10000)
        self.spin_puncta_min_area.setValue(2)
        self.spin_puncta_min_area.setSuffix(" px")
        self.spin_puncta_min_area.setToolTip("Minimum punctum area")
        self.spin_puncta_min_area.valueChanged.connect(self._on_param_changed)
        _c_min = self._pc("Min Punctum Area", self.spin_puncta_min_area, hint=HINT_PUNCTA_MIN_AREA)
        self._dynamic_cards["puncta_min"] = _c_min

        self.spin_puncta_max_area = QSpinBox()
        self.spin_puncta_max_area.setRange(1, 10000)
        self.spin_puncta_max_area.setValue(100)
        self.spin_puncta_max_area.setSuffix(" px")
        self.spin_puncta_max_area.setToolTip("Maximum punctum area")
        self.spin_puncta_max_area.valueChanged.connect(self._on_param_changed)
        _c_max = self._pc("Max Punctum Area", self.spin_puncta_max_area, hint=HINT_PUNCTA_MAX_AREA)
        self._dynamic_cards["puncta_max"] = _c_max

        self.spin_puncta_min_contrast = QDoubleSpinBox()
        self.spin_puncta_min_contrast.setRange(0.0, 1.0)
        self.spin_puncta_min_contrast.setValue(0.05)
        self.spin_puncta_min_contrast.setSingleStep(0.01)
        self.spin_puncta_min_contrast.setDecimals(4)
        self.spin_puncta_min_contrast.setToolTip("Minimum local contrast")
        self.spin_puncta_min_contrast.valueChanged.connect(self._on_param_changed)

        grid = self._add_param_grid(page)
        grid.add_card(self._pc("Axon Dots Threshold", self.spin_puncta_threshold, hint=HINT_PUNCTA_THRESHOLD), col_span=1)
        grid.add_card(_c_min, col_span=1)
        grid.add_card(_c_max, col_span=1)
        grid.add_card(self._pc("Min Local Contrast", self.spin_puncta_min_contrast, hint=HINT_PUNCTA_MIN_CONTRAST), col_span=1)

        # Advanced: Circularity + Solidity
        adv = self._add_advanced_section(page, "Shape Filters (Advanced)")

        ccirc = QWidget()
        cl = QHBoxLayout(ccirc)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(4)
        self.chk_use_circularity = QCheckBox("Enable")
        self.chk_use_circularity.toggled.connect(self._on_param_changed)
        self.spin_puncta_circularity = QDoubleSpinBox()
        self.spin_puncta_circularity.setRange(0.0, 1.0)
        self.spin_puncta_circularity.setValue(0.7)
        self.spin_puncta_circularity.setSingleStep(0.05)
        self.spin_puncta_circularity.setDecimals(3)
        self.spin_puncta_circularity.setEnabled(False)
        self.chk_use_circularity.toggled.connect(self.spin_puncta_circularity.setEnabled)
        self.spin_puncta_circularity.valueChanged.connect(self._on_param_changed)
        cl.addWidget(self.chk_use_circularity)
        cl.addWidget(QLabel("Min Circularity:"))
        cl.addWidget(self.spin_puncta_circularity)
        cl.addStretch()
        adv.add_card(self._pc("Circularity Filter", ccirc, hint=HINT_MIN_CIRCULARITY), col_span=1)

        csol = QWidget()
        sl = QHBoxLayout(csol)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(4)
        self.chk_use_solidity = QCheckBox("Enable")
        self.chk_use_solidity.toggled.connect(self._on_param_changed)
        self.spin_puncta_solidity = QDoubleSpinBox()
        self.spin_puncta_solidity.setRange(0.0, 1.0)
        self.spin_puncta_solidity.setValue(0.8)
        self.spin_puncta_solidity.setSingleStep(0.05)
        self.spin_puncta_solidity.setDecimals(3)
        self.spin_puncta_solidity.setEnabled(False)
        self.chk_use_solidity.toggled.connect(self.spin_puncta_solidity.setEnabled)
        self.spin_puncta_solidity.valueChanged.connect(self._on_param_changed)
        sl.addWidget(self.chk_use_solidity)
        sl.addWidget(QLabel("Min Solidity:"))
        sl.addWidget(self.spin_puncta_solidity)
        sl.addStretch()
        adv.add_card(self._pc("Solidity Filter", csol, hint=HINT_MIN_SOLIDITY), col_span=1)

        self._add_step_buttons(page, WorkflowStep.DOTS)
        self._step_widgets[WorkflowStep.DOTS] = page
        self._step_stack.addWidget(page)

    # ------------------------------------------------------------------
    # Step 5: Review Final Result
    # ------------------------------------------------------------------

    def _build_step5_final(self) -> None:
        page = self._step_page()
        page._controls_layout.setSpacing(3)

        info = QLabel("Review final output and apply cleanup post-processing.")
        info.setStyleSheet(_GUIDE_STYLE)
        info.setWordWrap(True)
        page._controls_layout.addWidget(info)

        # Cleanup
        self.spin_min_area = QSpinBox()
        self.spin_min_area.setRange(0, 100000)
        self.spin_min_area.setValue(10)
        self.spin_min_area.setSuffix(" px")
        self.spin_min_area.setToolTip("Minimum object area after detection")
        self.spin_min_area.valueChanged.connect(self._on_param_changed)

        self.chk_fill_holes = QCheckBox("Fill Small Holes")
        self.chk_fill_holes.setToolTip("Fill small gaps inside detected components")
        self.chk_fill_holes.toggled.connect(self._on_param_changed)

        self.chk_remove_iso = QCheckBox("Remove Isolated Pixels")
        self.chk_remove_iso.setChecked(True)
        self.chk_remove_iso.setToolTip("Remove isolated single-pixel detections")
        self.chk_remove_iso.toggled.connect(self._on_param_changed)

        self.spin_morph_open = QSpinBox()
        self.spin_morph_open.setRange(0, 50)
        self.spin_morph_open.setValue(0)
        self.spin_morph_open.setSuffix(" px")
        self.spin_morph_open.setToolTip("Morphological opening radius")
        self.spin_morph_open.valueChanged.connect(self._on_param_changed)

        self.spin_morph_close = QSpinBox()
        self.spin_morph_close.setRange(0, 50)
        self.spin_morph_close.setValue(0)
        self.spin_morph_close.setSuffix(" px")
        self.spin_morph_close.setToolTip("Morphological closing radius")
        self.spin_morph_close.valueChanged.connect(self._on_param_changed)

        self.chk_exclude_border = QCheckBox("Exclude Border Objects")
        self.chk_exclude_border.setToolTip("Remove components touching the image edge")
        self.chk_exclude_border.toggled.connect(self._on_param_changed)

        grid = self._add_param_grid(page)
        grid.add_card(self._pc("Min Object Area", self.spin_min_area, hint=HINT_MIN_AREA), col_span=1)
        grid.add_card(self._pc("", self.chk_fill_holes, hint=HINT_FILL_HOLES), col_span=1)
        grid.add_card(self._pc("", self.chk_remove_iso, hint=HINT_REMOVE_ISO), col_span=1)
        grid.add_card(self._pc("Opening Radius", self.spin_morph_open, hint=HINT_MORPH_OPEN), col_span=1)
        grid.add_card(self._pc("Closing Radius", self.spin_morph_close, hint=HINT_MORPH_CLOSE), col_span=1)
        grid.add_card(self._pc("", self.chk_exclude_border, hint=HINT_EXCLUDE_BORDER), col_span=1)

        self._add_step_buttons(page, WorkflowStep.FINAL)
        # Final step: accept goes to nothing, rename to "Done"
        page._btn_accept.setText("Mark Complete")
        page._btn_accept.setToolTip("Mark review as complete")
        page._btn_accept.clicked.disconnect()
        page._btn_accept.clicked.connect(lambda: self._on_step_accept(WorkflowStep.FINAL))
        self._step_widgets[WorkflowStep.FINAL] = page
        self._step_stack.addWidget(page)

    # ------------------------------------------------------------------
    # Step management
    # ------------------------------------------------------------------

    def _go_to_step(self, step: WorkflowStep) -> None:
        self._step_navigator.select_step(step)

    def _on_step_selected(self, step: WorkflowStep) -> None:
        self._current_step = step
        self._step_stack.setCurrentIndex(step.value - 1)

    def _on_step_preview(self, step: WorkflowStep) -> None:
        self._step_navigator.select_step(step)
        self.step_preview_requested.emit(step)
        # Also emit legacy signal for backward compat
        stage_map = {
            WorkflowStep.ENHANCE: DetectionStage.RIDGE,
            WorkflowStep.DETECT: DetectionStage.OBSERVED_SCORE,
            WorkflowStep.CONNECT: DetectionStage.CONTINUITY,
            WorkflowStep.DOTS: DetectionStage.PUNCTA,
            WorkflowStep.FINAL: DetectionStage.CLEANUP,
        }
        if step in stage_map:
            self.stage_preview_requested.emit(stage_map[step])

    def _on_step_accept(self, step: WorkflowStep) -> None:
        self._step_statuses[step] = StepStatus.PREVIEWED
        self._step_navigator.set_step_status(step, StepStatus.PREVIEWED)
        self.step_accepted.emit(step)
        # Advance to next step
        if step.value < len(WorkflowStep):
            next_step = WorkflowStep(step.value + 1)
            self._go_to_step(next_step)
            self._update_step_access()

    def _on_step_reset(self, step: WorkflowStep) -> None:
        self._step_statuses[step] = StepStatus.NOT_READY
        self._step_navigator.set_step_status(step, StepStatus.NOT_READY)

    def _update_step_access(self) -> None:
        """Update navigator status badges based on progress."""
        for step in WorkflowStep:
            status = self._step_statuses.get(step, StepStatus.NOT_READY)
            self._step_navigator.set_step_status(step, status)

    def _add_param_grid(self, page: QWidget):
        """Add a compact parameter grid to a step page."""
        from arb.widgets.parameter_grid import ResponsiveParameterGrid
        grid = ResponsiveParameterGrid()
        page._controls_layout.addWidget(grid)
        return grid

    # ------------------------------------------------------------------
    # Backward compat: stage-based methods
    # ------------------------------------------------------------------

    def set_stage_status(self, stage: DetectionStage, status: StageStatus) -> None:
        pass  # No-op: stages replaced by steps

    def set_stage_qc(self, stage: DetectionStage, metrics: dict) -> None:
        pass  # No-op

    def get_stale_warnings(self) -> list[str]:
        return []

    def set_input_info(self, text: str) -> None:
        pass  # No-op: input step removed

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    @property
    def config(self) -> StructureAwareConfig:
        scales = self._parse_scales()
        return StructureAwareConfig(
            denoise_sigma=self.spin_denoise_sigma.value(),
            ridge_method=RidgeMethod(self.cmb_ridge_method.currentData()),
            ridge_scales=scales,
            ridge_alpha=self.spin_ridge_alpha.value(),
            tensor_sigma=self.spin_tensor_sigma.value(),
            coherence_sigma=self.spin_coherence_sigma.value(),
            observed_score_threshold=self.spin_obs_threshold.value(),
            observed_min_area=self.spin_obs_min_area.value(),
            min_skeleton_length=self.spin_min_skeleton_length.value(),
            min_elongation=self.spin_min_elongation.value(),
            max_orientation_variation=self.spin_max_orientation_variation.value(),
            min_mean_ridge_response=self.spin_min_mean_ridge.value(),
            min_mean_coherence=self.spin_min_mean_coherence.value(),
            endpoint_direction_window=self.spin_endpoint_window.value(),
            max_predicted_gap=self.spin_max_predicted_gap.value(),
            max_angle_difference=self.spin_max_angle_diff.value(),
            max_lateral_offset=self.spin_max_lateral_offset.value(),
            max_path_curvature=self.spin_max_path_curvature.value(),
            min_width_similarity=self.spin_min_width_similarity.value(),
            min_ridge_evidence_in_gap=self.spin_min_ridge_gap.value(),
            min_connection_confidence=self.spin_min_connection_conf.value(),
            competing_candidate_ratio=self.spin_competing_ratio.value(),
            one_to_one_matching=self.chk_one_to_one.isChecked(),
            crossing_bridge_rejection=self.chk_crossing_reject.isChecked(),
            predicted_loops=self.chk_predicted_loops.isChecked(),
            local_shortest_path_refinement=self.chk_shortest_path.isChecked(),
            puncta_threshold=self.spin_puncta_threshold.value(),
            puncta_min_area=self.spin_puncta_min_area.value(),
            puncta_max_area=self.spin_puncta_max_area.value(),
            puncta_min_contrast=self.spin_puncta_min_contrast.value(),
            puncta_circularity_min=self.spin_puncta_circularity.value(),
            puncta_solidity_min=self.spin_puncta_solidity.value(),
            use_circularity_filter=self.chk_use_circularity.isChecked(),
            use_solidity_filter=self.chk_use_solidity.isChecked(),
            min_object_area=self.spin_min_area.value(),
            fill_holes=self.chk_fill_holes.isChecked(),
            remove_isolated_pixels=self.chk_remove_iso.isChecked(),
            morph_opening=self.spin_morph_open.value(),
            morph_closing=self.spin_morph_close.value(),
            exclude_border_objects=self.chk_exclude_border.isChecked(),
        )

    @config.setter
    def config(self, cfg: StructureAwareConfig) -> None:
        self.spin_denoise_sigma.setValue(cfg.denoise_sigma)
        idx = self.cmb_ridge_method.findData(cfg.ridge_method.value)
        if idx >= 0:
            self.cmb_ridge_method.setCurrentIndex(idx)
        self.edit_ridge_scales.setText(", ".join(str(s) for s in cfg.ridge_scales))
        self.spin_ridge_alpha.setValue(cfg.ridge_alpha)
        self.spin_tensor_sigma.setValue(cfg.tensor_sigma)
        self.spin_coherence_sigma.setValue(cfg.coherence_sigma)
        self.spin_obs_threshold.setValue(cfg.observed_score_threshold)
        self.spin_obs_min_area.setValue(cfg.observed_min_area)
        self.spin_min_skeleton_length.setValue(cfg.min_skeleton_length)
        self.spin_min_elongation.setValue(cfg.min_elongation)
        self.spin_max_orientation_variation.setValue(cfg.max_orientation_variation)
        self.spin_min_mean_ridge.setValue(cfg.min_mean_ridge_response)
        self.spin_min_mean_coherence.setValue(cfg.min_mean_coherence)
        self.spin_endpoint_window.setValue(cfg.endpoint_direction_window)
        self.spin_max_predicted_gap.setValue(cfg.max_predicted_gap)
        self.spin_max_angle_diff.setValue(cfg.max_angle_difference)
        self.spin_max_lateral_offset.setValue(cfg.max_lateral_offset)
        self.spin_max_path_curvature.setValue(cfg.max_path_curvature)
        self.spin_min_width_similarity.setValue(cfg.min_width_similarity)
        self.spin_min_ridge_gap.setValue(cfg.min_ridge_evidence_in_gap)
        self.spin_min_connection_conf.setValue(cfg.min_connection_confidence)
        self.spin_competing_ratio.setValue(cfg.competing_candidate_ratio)
        self.chk_one_to_one.setChecked(cfg.one_to_one_matching)
        self.chk_crossing_reject.setChecked(cfg.crossing_bridge_rejection)
        self.chk_predicted_loops.setChecked(cfg.predicted_loops)
        self.chk_shortest_path.setChecked(cfg.local_shortest_path_refinement)
        self.spin_puncta_threshold.setValue(cfg.puncta_threshold)
        self.spin_puncta_min_area.setValue(cfg.puncta_min_area)
        self.spin_puncta_max_area.setValue(cfg.puncta_max_area)
        self.spin_puncta_min_contrast.setValue(cfg.puncta_min_contrast)
        self.chk_use_circularity.setChecked(cfg.use_circularity_filter)
        self.spin_puncta_circularity.setValue(cfg.puncta_circularity_min)
        self.chk_use_solidity.setChecked(cfg.use_solidity_filter)
        self.spin_puncta_solidity.setValue(cfg.puncta_solidity_min)
        self.spin_min_area.setValue(cfg.min_object_area)
        self.chk_fill_holes.setChecked(cfg.fill_holes)
        self.chk_remove_iso.setChecked(cfg.remove_isolated_pixels)
        self.spin_morph_open.setValue(cfg.morph_opening)
        self.spin_morph_close.setValue(cfg.morph_closing)
        self.chk_exclude_border.setChecked(cfg.exclude_border_objects)

    # ------------------------------------------------------------------
    # Save/Load
    # ------------------------------------------------------------------

    def _save_setting(self) -> None:
        s = QSettings("Arb", "ArbApp")
        s.beginGroup("threshold_detection")
        s.setValue("denoise_sigma", self.spin_denoise_sigma.value())
        s.setValue("ridge_method", self.cmb_ridge_method.currentData())
        s.setValue("ridge_scales", self.edit_ridge_scales.text())
        s.setValue("ridge_alpha", self.spin_ridge_alpha.value())
        s.setValue("tensor_sigma", self.spin_tensor_sigma.value())
        s.setValue("coherence_sigma", self.spin_coherence_sigma.value())
        s.setValue("obs_threshold", self.spin_obs_threshold.value())
        s.setValue("obs_min_area", self.spin_obs_min_area.value())
        s.setValue("min_skeleton_length", self.spin_min_skeleton_length.value())
        s.setValue("min_elongation", self.spin_min_elongation.value())
        s.setValue("max_orientation_variation", self.spin_max_orientation_variation.value())
        s.setValue("min_mean_ridge", self.spin_min_mean_ridge.value())
        s.setValue("min_mean_coherence", self.spin_min_mean_coherence.value())
        s.setValue("endpoint_window", self.spin_endpoint_window.value())
        s.setValue("max_predicted_gap", self.spin_max_predicted_gap.value())
        s.setValue("max_angle_diff", self.spin_max_angle_diff.value())
        s.setValue("max_lateral_offset", self.spin_max_lateral_offset.value())
        s.setValue("max_path_curvature", self.spin_max_path_curvature.value())
        s.setValue("min_width_similarity", self.spin_min_width_similarity.value())
        s.setValue("min_ridge_gap", self.spin_min_ridge_gap.value())
        s.setValue("min_connection_conf", self.spin_min_connection_conf.value())
        s.setValue("competing_ratio", self.spin_competing_ratio.value())
        s.setValue("one_to_one", self.chk_one_to_one.isChecked())
        s.setValue("crossing_reject", self.chk_crossing_reject.isChecked())
        s.setValue("predicted_loops", self.chk_predicted_loops.isChecked())
        s.setValue("shortest_path", self.chk_shortest_path.isChecked())
        s.setValue("puncta_threshold", self.spin_puncta_threshold.value())
        s.setValue("puncta_min_area", self.spin_puncta_min_area.value())
        s.setValue("puncta_max_area", self.spin_puncta_max_area.value())
        s.setValue("puncta_min_contrast", self.spin_puncta_min_contrast.value())
        s.setValue("puncta_circularity", self.spin_puncta_circularity.value())
        s.setValue("puncta_solidity", self.spin_puncta_solidity.value())
        s.setValue("use_circularity", self.chk_use_circularity.isChecked())
        s.setValue("use_solidity", self.chk_use_solidity.isChecked())
        s.setValue("min_object_area", self.spin_min_area.value())
        s.setValue("fill_holes", self.chk_fill_holes.isChecked())
        s.setValue("remove_iso", self.chk_remove_iso.isChecked())
        s.setValue("morph_open", self.spin_morph_open.value())
        s.setValue("morph_close", self.spin_morph_close.value())
        s.setValue("exclude_border", self.chk_exclude_border.isChecked())
        s.endGroup()

    def _load_setting(self) -> None:
        s = QSettings("Arb", "ArbApp")
        s.beginGroup("threshold_detection")
        if not s.childKeys():
            s.endGroup()
            return
        self.spin_denoise_sigma.setValue(float(s.value("denoise_sigma", 1.0)))
        idx = self.cmb_ridge_method.findData(s.value("ridge_method", ""))
        if idx >= 0:
            self.cmb_ridge_method.setCurrentIndex(idx)
        self.edit_ridge_scales.setText(s.value("ridge_scales", "1, 2, 3, 4"))
        self.spin_ridge_alpha.setValue(float(s.value("ridge_alpha", 0.5)))
        self.spin_tensor_sigma.setValue(float(s.value("tensor_sigma", 1.0)))
        self.spin_coherence_sigma.setValue(float(s.value("coherence_sigma", 3.0)))
        self.spin_obs_threshold.setValue(float(s.value("obs_threshold", 0.1)))
        self.spin_obs_min_area.setValue(int(s.value("obs_min_area", 5)))
        self.spin_min_skeleton_length.setValue(int(s.value("min_skeleton_length", 10)))
        self.spin_min_elongation.setValue(float(s.value("min_elongation", 0.3)))
        self.spin_max_orientation_variation.setValue(float(s.value("max_orientation_variation", 60.0)))
        self.spin_min_mean_ridge.setValue(float(s.value("min_mean_ridge", 0.05)))
        self.spin_min_mean_coherence.setValue(float(s.value("min_mean_coherence", 0.1)))
        self.spin_endpoint_window.setValue(int(s.value("endpoint_window", 5)))
        self.spin_max_predicted_gap.setValue(int(s.value("max_predicted_gap", 30)))
        self.spin_max_angle_diff.setValue(float(s.value("max_angle_diff", 30.0)))
        self.spin_max_lateral_offset.setValue(float(s.value("max_lateral_offset", 10.0)))
        self.spin_max_path_curvature.setValue(float(s.value("max_path_curvature", 45.0)))
        self.spin_min_width_similarity.setValue(float(s.value("min_width_similarity", 0.5)))
        self.spin_min_ridge_gap.setValue(float(s.value("min_ridge_gap", 0.05)))
        self.spin_min_connection_conf.setValue(float(s.value("min_connection_conf", 0.7)))
        self.spin_competing_ratio.setValue(float(s.value("competing_ratio", 1.5)))
        self.chk_one_to_one.setChecked(s.value("one_to_one", True) in ("true", True))
        self.chk_crossing_reject.setChecked(s.value("crossing_reject", True) in ("true", True))
        self.chk_predicted_loops.setChecked(s.value("predicted_loops", False) in ("true", True))
        self.chk_shortest_path.setChecked(s.value("shortest_path", True) in ("true", True))
        self.spin_puncta_threshold.setValue(float(s.value("puncta_threshold", 3.0)))
        self.spin_puncta_min_area.setValue(int(s.value("puncta_min_area", 2)))
        self.spin_puncta_max_area.setValue(int(s.value("puncta_max_area", 100)))
        self.spin_puncta_min_contrast.setValue(float(s.value("puncta_min_contrast", 0.05)))
        self.spin_puncta_circularity.setValue(float(s.value("puncta_circularity", 0.7)))
        self.spin_puncta_solidity.setValue(float(s.value("puncta_solidity", 0.8)))
        self.chk_use_circularity.setChecked(s.value("use_circularity", False) in ("true", True))
        self.chk_use_solidity.setChecked(s.value("use_solidity", False) in ("true", True))
        self.spin_min_area.setValue(int(s.value("min_object_area", 10)))
        self.chk_fill_holes.setChecked(s.value("fill_holes", False) in ("true", True))
        self.chk_remove_iso.setChecked(s.value("remove_iso", True) in ("true", True))
        self.spin_morph_open.setValue(int(s.value("morph_open", 0)))
        self.spin_morph_close.setValue(int(s.value("morph_close", 0)))
        self.chk_exclude_border.setChecked(s.value("exclude_border", False) in ("true", True))
        s.endGroup()
        self._update_dynamic_hints()

    # ------------------------------------------------------------------
    # Hints
    # ------------------------------------------------------------------

    def _on_param_changed(self, value=None) -> None:
        self._update_dynamic_hints()
        self.param_changed.emit()

    def _update_dynamic_hints(self) -> None:
        if "max_gap" in self._dynamic_cards:
            v = self.spin_max_predicted_gap.value()
            self._dynamic_cards["max_gap"].set_hint(
                f"Current value may connect fragments up to {v} px apart."
            )
        if "obs_threshold" in self._dynamic_cards:
            v = self.spin_obs_threshold.value()
            self._dynamic_cards["obs_threshold"].set_hint(
                f"Current threshold {v:.4f}. Lower = more sensitive."
            )
        if "puncta_min" in self._dynamic_cards and "puncta_max" in self._dynamic_cards:
            mn = self.spin_puncta_min_area.value()
            mx = self.spin_puncta_max_area.value()
            if mn > mx:
                msg = "WARNING: Minimum area exceeds maximum area. No puncta detected."
                self._dynamic_cards["puncta_min"].set_hint(msg)
                self._dynamic_cards["puncta_max"].set_hint(msg)
            else:
                self._dynamic_cards["puncta_min"].set_hint(HINT_PUNCTA_MIN_AREA)
                self._dynamic_cards["puncta_max"].set_hint(HINT_PUNCTA_MAX_AREA)

    def _parse_scales(self) -> list[float]:
        raw = self.edit_ridge_scales.text()
        parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
        try:
            scales = [float(p) for p in parts]
            if not scales:
                return [1.0, 2.0, 3.0, 4.0]
            return scales
        except ValueError:
            return [1.0, 2.0, 3.0, 4.0]

    # ------------------------------------------------------------------
    # QC
    # ------------------------------------------------------------------

    def set_qc_text(self, text: str) -> None:
        self.lbl_qc.setText(text)
        self.lbl_qc.setToolTip(text if text else "Detection quality metrics")

    # ------------------------------------------------------------------
    # Warnings
    # ------------------------------------------------------------------

    def set_warnings(self, warnings: list[str]) -> None:
        if warnings:
            self.lbl_warnings.setText("\n".join(warnings))
            self.lbl_warnings.setVisible(True)
        else:
            self.lbl_warnings.clear()
            self.lbl_warnings.setVisible(False)
