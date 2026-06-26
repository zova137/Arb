from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


_HINT_STYLE = (
    "color: #888888; font-size: 10px; font-style: italic; "
    "padding: 0; margin: 0; line-height: 13px;"
)
_LABEL_STYLE = "color: #333333; font-size: 11px; font-weight: normal; padding: 0; margin: 0;"
_UNIT_STYLE = "color: #777777; font-size: 10px; padding: 0; margin: 0;"


class ParameterHintLabel(QLabel):
    """Short optimization hint displayed below a parameter control."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setStyleSheet(_HINT_STYLE)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.setTextFormat(Qt.PlainText)


class ParameterCard(QWidget):
    """Compact card for a single parameter: label + control + hint."""

    def __init__(
        self,
        label: str,
        widget: QWidget,
        unit: str = "",
        hint: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._widget = widget
        self._hint_label = ParameterHintLabel(hint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(1)

        if label:
            lbl = QLabel(label)
            lbl.setStyleSheet(_LABEL_STYLE)
            lbl.setBuddy(widget)
            layout.addWidget(lbl)

        if unit:
            wc = QWidget()
            wc_layout = QHBoxLayout(wc)
            wc_layout.setContentsMargins(0, 0, 0, 0)
            wc_layout.setSpacing(2)
            wc_layout.addWidget(widget, 1)
            u = QLabel(unit)
            u.setStyleSheet(_UNIT_STYLE)
            wc_layout.addWidget(u)
            layout.addWidget(wc)
        else:
            layout.addWidget(widget)

        layout.addWidget(self._hint_label)

    @property
    def hint_label(self) -> ParameterHintLabel:
        return self._hint_label

    def set_hint(self, text: str) -> None:
        self._hint_label.setText(text)


class CompactCheckboxRow(QWidget):
    """Horizontal row of compact checkboxes."""

    changed = Signal(bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._checkboxes: list[QCheckBox] = []
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(4, 2, 4, 2)
        self._layout.setSpacing(8)

    def add_checkbox(
        self, label: str, checked: bool = False, tooltip: str = ""
    ) -> QCheckBox:
        cb = QCheckBox(label)
        cb.setChecked(checked)
        if tooltip:
            cb.setToolTip(tooltip)
        cb.toggled.connect(self.changed.emit)
        self._checkboxes.append(cb)
        self._layout.addWidget(cb)
        return cb

    def __iter__(self):
        return iter(self._checkboxes)

    def __getitem__(self, index: int) -> QCheckBox:
        return self._checkboxes[index]


class ResponsiveParameterGrid(QWidget):
    """Grid that adjusts column count based on available width.

    Parameters are added via add_card() with an optional column_span.
    Columns recalculated on resize via a debounced timer.
    """

    BREAKPOINT_3 = 900
    BREAKPOINT_2 = 600

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cards: list[tuple[ParameterCard, int]] = []  # (card, col_span)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(2)
        self._grid.setVerticalSpacing(0)
        self._column_count = 3
        self._resize_timer = QTimer()
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._reflow)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)

    def add_card(self, card: ParameterCard, col_span: int = 1) -> None:
        self._cards.append((card, col_span))
        self._reflow()

    def add_widget(self, widget: QWidget, col_span: int = 3) -> None:
        """Add a non-card widget (e.g. checkbox row) that spans full width."""
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        wl.setContentsMargins(4, 2, 4, 2)
        wl.addWidget(widget)
        # Store as a fake card-like entry
        self._cards.append((wrapper, col_span))  # type: ignore[arg-type]
        self._reflow()

    def clear(self) -> None:
        self._cards.clear()
        self._reflow()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._resize_timer.start(50)

    def _compute_columns(self) -> int:
        w = self.width()
        if w >= self.BREAKPOINT_3:
            return 3
        elif w >= self.BREAKPOINT_2:
            return 2
        return 1

    def _reflow(self) -> None:
        cols = self._compute_columns()
        self._column_count = cols

        # Remove all items from grid
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item and item.widget():
                item.widget().setParent(None)

        row = 0
        col = 0
        for card, span in self._cards:
            span = min(span, cols)
            if col + span > cols:
                row += 1
                col = 0
            self._grid.addWidget(card, row, col, 1, span)
            col += span

        self._grid.setColumnStretch(cols, 0)
        # Make all columns equal
        for c in range(cols):
            self._grid.setColumnStretch(c, 1)

        self.updateGeometry()


class ParameterSection(QWidget):
    """Collapsible section containing a responsive parameter grid."""

    def __init__(
        self,
        title: str,
        collapsed: bool = True,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._grid = ResponsiveParameterGrid()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        from arb.widgets.scrollable_panel import CollapsibleGroupBox

        self._group = CollapsibleGroupBox(title, collapsed=collapsed)
        self._group.set_content(self._grid)
        layout.addWidget(self._group)

        self._collapsed = collapsed
        self._title = title

    @property
    def grid(self) -> ResponsiveParameterGrid:
        return self._grid

    @property
    def is_collapsed(self) -> bool:
        return self._group.is_collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._group.set_collapsed(collapsed)

    def add_card(self, card: ParameterCard, col_span: int = 1) -> None:
        self._grid.add_card(card, col_span)

    def add_widget(self, widget: QWidget, col_span: int = 3) -> None:
        self._grid.add_widget(widget, col_span)

    def add_checkbox_row(self) -> CompactCheckboxRow:
        row = CompactCheckboxRow()
        self.add_widget(row, col_span=3)
        return row
