from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class ScrollableControlPanel(QWidget):
    """Wraps a control panel in a QScrollArea so parameters stay scrollable.

    Usage:
        panel = ScrollableControlPanel()
        panel.set_content(my_widget)
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._action_bar: Optional[QWidget] = None
        self._content_widget: Optional[QWidget] = None

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._scroll.setFrameShape(self._scroll.NoFrame)
        self._layout.addWidget(self._scroll, 1)

    def set_content(self, widget: QWidget) -> None:
        self._content_widget = widget
        self._scroll.setWidget(widget)

    def set_action_bar(
        self, buttons: list[QPushButton], fixed: bool = True
    ) -> None:
        bar = QWidget()
        bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 4, 8, 4)
        for btn in buttons:
            layout.addWidget(btn)
        layout.addStretch()
        self._action_bar = bar
        self._layout.addWidget(bar)

    def scroll_to_top(self) -> None:
        self._scroll.verticalScrollBar().setValue(0)

    def ensure_visible(self, widget: QWidget) -> None:
        self._scroll.ensureWidgetVisible(widget)


class CollapsibleGroupBox(QWidget):
    """A collapsible section with a toggle button.

    Usage:
        group = CollapsibleGroupBox("Advanced Options")
        group.set_content(my_widget)
        layout.addWidget(group)
    """

    def __init__(
        self, title: str, collapsed: bool = True, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self._collapsed = collapsed
        self._content: Optional[QWidget] = None

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        btn_text = "▶  " + title if collapsed else "▼  " + title
        self._toggle = QPushButton(btn_text)
        self._toggle.setCursor(Qt.PointingHandCursor)
        self._toggle.setStyleSheet(
            "QPushButton { text-align: left; padding: 6px 8px; "
            "font-weight: bold; border: 1px solid #ccc; "
            "background: #e8e8e8; color: #333; border-radius: 3px; }"
            "QPushButton:hover { background: #ddd; }"
            "QPushButton:focus { border: 2px solid #66aaff; }"
        )
        self._toggle.setCheckable(True)
        self._toggle.setChecked(not collapsed)
        self._toggle.clicked.connect(self._on_toggle)
        self._layout.addWidget(self._toggle)

        self._content_container = QWidget()
        self._content_container.setVisible(not collapsed)
        self._layout.addWidget(self._content_container)
        self._content_layout = QVBoxLayout(self._content_container)
        self._content_layout.setContentsMargins(4, 4, 4, 4)

    def _on_toggle(self) -> None:
        self._collapsed = not self._toggle.isChecked()
        self._content_container.setVisible(not self._collapsed)
        self._update_text()

    def _update_text(self) -> None:
        txt = self._toggle.text()
        label = txt.split("  ", 1)[1] if "  " in txt else ""
        icon = "▼" if not self._collapsed else "▶"
        self._toggle.setText(f"{icon}  {label}")

    def set_content(self, widget: QWidget) -> None:
        self._content = widget
        self._content_layout.addWidget(widget)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self._toggle.setChecked(not collapsed)
        self._content_container.setVisible(not collapsed)
        self._update_text()

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed
