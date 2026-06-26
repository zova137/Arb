from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from arb.models.stages import StepStatus, WorkflowStep, WORKFLOW_STEP_SHORT

_STEP_COLORS = {
    StepStatus.NOT_READY: "#888",
    StepStatus.READY: "#3d6da8",
    StepStatus.PREVIEWED: "#2a8a4a",
    StepStatus.NEEDS_UPDATE: "#cc6600",
    StepStatus.ERROR: "#cc3333",
}

_STEP_BG = {
    StepStatus.NOT_READY: "#f0f0f0",
    StepStatus.READY: "#e0e8f5",
    StepStatus.PREVIEWED: "#e0f5e8",
    StepStatus.NEEDS_UPDATE: "#fff5e6",
    StepStatus.ERROR: "#ffe8e8",
}


class StepButton(QPushButton):
    step_clicked = Signal(object)  # WorkflowStep

    def __init__(self, step: WorkflowStep, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._step = step
        self._status = StepStatus.NOT_READY
        self._title = WORKFLOW_STEP_SHORT[step]

        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(30)
        self.setMaximumHeight(38)
        self.setMinimumWidth(72)
        self.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self._update_style()
        self.clicked.connect(lambda: self.step_clicked.emit(self._step))

    @property
    def step(self) -> WorkflowStep:
        return self._step

    @property
    def status(self) -> StepStatus:
        return self._status

    def set_status(self, status: StepStatus) -> None:
        self._status = status
        self._update_style()

    def _update_style(self) -> None:
        color = _STEP_COLORS.get(self._status, "#888")
        bg = _STEP_BG.get(self._status, "#f0f0f0")
        border = color
        self.setStyleSheet(
            f"QPushButton {{ background: {bg}; color: #333; "
            f"border: 2px solid {border}; border-radius: 4px; "
            f"padding: 2px 6px; font-size: 10px; font-weight: bold; }}"
            f"QPushButton:checked {{ background: #d0d8e8; "
            f"border: 2px solid #2a5599; }}"
            f"QPushButton:hover {{ border-color: #3d6da8; }}"
        )


class ArrowLabel(QLabel):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("\u2192", parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("color: #aaa; font-size: 14px; padding: 0 2px;")
        self.setFixedWidth(16)


class StepNavigator(QWidget):
    """5-step navigator bar with status badges."""

    step_selected = Signal(object)  # WorkflowStep

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._buttons: dict[WorkflowStep, StepButton] = {}
        self._current_step: Optional[WorkflowStep] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 2)
        layout.setSpacing(0)

        steps = [
            WorkflowStep.ENHANCE,
            WorkflowStep.DETECT,
            WorkflowStep.CONNECT,
            WorkflowStep.DOTS,
            WorkflowStep.FINAL,
        ]
        for i, step in enumerate(steps):
            if i > 0:
                a = ArrowLabel()
                layout.addWidget(a)
            btn = StepButton(step)
            btn.step_clicked.connect(self._on_step_clicked)
            self._buttons[step] = btn
            layout.addWidget(btn)
        layout.addStretch()

        # Status legend
        legend = QLabel(
            "\u25cf Not Ready   \u25cf Ready   \u25cf Previewed   \u25cf Needs Update"
        )
        legend.setStyleSheet("color: #999; font-size: 8px; padding: 0 4px;")
        layout.addWidget(legend)

    def _on_step_clicked(self, step: WorkflowStep) -> None:
        if self._current_step is not None and self._current_step in self._buttons:
            self._buttons[self._current_step].setChecked(False)
        self._current_step = step
        if step in self._buttons:
            self._buttons[step].setChecked(True)
        self.step_selected.emit(step)

    def select_step(self, step: WorkflowStep) -> None:
        self._on_step_clicked(step)

    def current_step(self) -> Optional[WorkflowStep]:
        return self._current_step

    def set_step_status(self, step: WorkflowStep, status: StepStatus) -> None:
        if step in self._buttons:
            self._buttons[step].set_status(status)

    def set_statuses(self, statuses: dict[WorkflowStep, StepStatus]) -> None:
        for step, status in statuses.items():
            self.set_step_status(step, status)
