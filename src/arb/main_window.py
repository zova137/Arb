from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from arb.pages.atlas_alignment import AtlasAlignmentPage
from arb.pages.image_processing_page import ImageProcessingPage

PAGE_NAMES = [
    "Atlas Alignment",
    "Image Processing",
    "Quantification",
    "Statistics",
]

ENABLED_PAGES = {"Atlas Alignment", "Image Processing"}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Arb V0")
        self.resize(1000, 700)

        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Left panel: navigation or dataset panel
        self.left_stack = QStackedWidget()
        self.left_stack.setMinimumWidth(100)
        self.left_stack.setMaximumWidth(200)

        self.nav = QListWidget()
        self.nav.setFocusPolicy(Qt.NoFocus)
        self.left_stack.addWidget(self.nav)  # index 0

        # Right panel: page stack
        self.stack = QStackedWidget()
        self._pages: dict[str, QWidget] = {}

        for name in PAGE_NAMES:
            item = QListWidgetItem(name)

            if name in ENABLED_PAGES:
                item.setFlags(item.flags() | Qt.ItemIsEnabled)
            else:
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)

            self.nav.addItem(item)

            if name == "Atlas Alignment":
                page = AtlasAlignmentPage()
            elif name == "Image Processing":
                page = ImageProcessingPage()
                page.back_to_main_requested.connect(self._on_back_to_main)
                # Add dataset panel to left stack (index 1)
                self.left_stack.addWidget(page.dataset_panel)
            else:
                page = QWidget()
                page_layout = QVBoxLayout(page)
                label = QLabel(name)
                label.setAlignment(Qt.AlignCenter)
                page_layout.addWidget(label)

            page.setProperty("page_name", name)
            self.stack.addWidget(page)
            self._pages[name] = page

        # Main horizontal splitter
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.addWidget(self.left_stack)
        self.main_splitter.addWidget(self.stack)
        self.main_splitter.setSizes([110, 890])
        self.main_splitter.setHandleWidth(3)
        layout.addWidget(self.main_splitter)

        self.nav.currentRowChanged.connect(self._on_nav_changed)

        # Keyboard shortcuts for "Back to Main Panel"
        esc_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self)
        esc_shortcut.activated.connect(self._on_back_to_main)
        ctrl_shift_m = QShortcut(QKeySequence("Ctrl+Shift+M"), self)
        ctrl_shift_m.activated.connect(self._on_back_to_main)

        # start on Atlas Alignment
        self.nav.setCurrentRow(0)

    def _on_nav_changed(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        name = PAGE_NAMES[index] if index < len(PAGE_NAMES) else ""
        if name == "Image Processing":
            self._enter_image_processing_mode()
        else:
            self._leave_image_processing_mode()

    def _enter_image_processing_mode(self) -> None:
        self.left_stack.setCurrentIndex(1)  # dataset panel
        self.left_stack.setMaximumWidth(600)
        self.main_splitter.setSizes([600, 400])

    def _leave_image_processing_mode(self) -> None:
        self.left_stack.setCurrentIndex(0)  # nav
        self.left_stack.setMaximumWidth(200)
        self.main_splitter.setSizes([110, 890])

    def _on_back_to_main(self) -> None:
        self._leave_image_processing_mode()
        self.nav.setCurrentRow(0)
