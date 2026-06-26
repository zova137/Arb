from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ImageProcessingDatasetPanel(QWidget):
    """Left-side dataset management panel for the Image Processing workspace.

    Signals:
        back_to_main_requested()
        add_folder_requested()
        add_files_requested()
        remove_requested()
        clear_requested()
        reload_requested()
        selection_changed()
        cell_changed(int, int)
    """

    back_to_main_requested = Signal()
    add_folder_requested = Signal()
    add_files_requested = Signal()
    remove_requested = Signal()
    clear_requested = Signal()
    reload_requested = Signal()
    open_output_requested = Signal()
    selection_changed = Signal()
    cell_changed = Signal(int, int)

    def __init__(self, table_columns: list[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._table_columns = table_columns
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        # Back to Main Panel button
        self.btn_back = QPushButton("\u2190 Back to Main Panel")
        self.btn_back.setToolTip("Return to main navigation panel (Escape / Ctrl+Shift+M)")
        self.btn_back.setStyleSheet(
            "QPushButton { background: #4a4a5a; color: #e0e0e0; border: 1px solid #666688; "
            "border-radius: 4px; padding: 6px 12px; font-weight: bold; font-size: 12px; }"
            "QPushButton:hover { background: #5a5a6a; color: #fff; border-color: #8888aa; }"
            "QPushButton:pressed { background: #3a3a4a; }"
        )
        layout.addWidget(self.btn_back)

        # Separator
        sep = QLabel()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: #3c3c3c;")
        layout.addWidget(sep)

        # Dataset toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(2)

        self.btn_add_folder = QPushButton("Add Folder")
        self.btn_add_files = QPushButton("Add Files")
        self.btn_remove = QPushButton("Remove")
        self.btn_clear = QPushButton("Clear")
        self.btn_reload = QPushButton("Reload")

        self.btn_remove.setEnabled(False)
        self.btn_clear.setEnabled(False)
        self.btn_reload.setEnabled(False)

        for b in (self.btn_add_folder, self.btn_add_files, self.btn_remove,
                  self.btn_clear, self.btn_reload):
            b.setStyleSheet(
                "QPushButton { background: #3d6da8; color: white; border: 1px solid #2a5599; "
                "border-radius: 3px; padding: 4px 8px; font-weight: bold; font-size: 10px; "
                "min-height: 20px; }"
                "QPushButton:hover { background: #4d7db8; color: #fff; }"
                "QPushButton:pressed { background: #2d5090; }"
                "QPushButton:disabled { color: #999; background: #3a3a3a; border-color: #555; }"
            )

        toolbar.addWidget(self.btn_add_folder)
        toolbar.addWidget(self.btn_add_files)
        toolbar.addWidget(self.btn_remove)
        toolbar.addWidget(self.btn_clear)
        toolbar.addWidget(self.btn_reload)
        layout.addLayout(toolbar)

        # Recursive checkbox
        rec_row = QHBoxLayout()
        rec_row.addStretch()
        layout.addLayout(rec_row)

        # Dataset summary
        self.lbl_counts = QLabel(
            "Folders: 0 | Images: 0 | Valid: 0 | Invalid: 0 | Rats: 0 | Segments: 0"
        )
        self.lbl_counts.setStyleSheet("color: #999; padding: 2px 0; font-size: 10px;")
        layout.addWidget(self.lbl_counts)

        # Output folder bar
        out_row = QHBoxLayout()
        out_row.setSpacing(2)
        out_lbl = QLabel("Output:")
        out_lbl.setStyleSheet("font-weight: bold; font-size: 10px; color: #bbb;")
        self.txt_output = QLineEdit()
        self.txt_output.setReadOnly(True)
        self.txt_output.setPlaceholderText("Auto-detected")
        self.txt_output.setStyleSheet(
            "background: #1e1e1e; color: #888; border: 1px solid #333; "
            "border-radius: 2px; padding: 2px 4px; font-size: 10px;"
        )
        self.btn_open_output = QPushButton("Open")
        self.btn_open_output.setEnabled(False)
        self.btn_open_output.setMaximumWidth(60)
        self.btn_open_output.setStyleSheet(
            "QPushButton { background: #3d6da8; color: white; border: 1px solid #2a5599; "
            "border-radius: 3px; padding: 3px 8px; font-weight: bold; font-size: 10px; }"
            "QPushButton:hover { background: #4d7db8; }"
            "QPushButton:pressed { background: #2d5090; }"
            "QPushButton:disabled { color: #999; background: #3a3a3a; border-color: #555; }"
        )
        out_row.addWidget(out_lbl)
        out_row.addWidget(self.txt_output, 1)
        out_row.addWidget(self.btn_open_output)
        layout.addLayout(out_row)

        # Dataset table
        self.table = QTableWidget()
        self.table.setColumnCount(len(self._table_columns))
        self.table.setHorizontalHeaderLabels(self._table_columns)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet(
            "QTableWidget { background: #1e1e1e; color: #ccc; gridline-color: #333; "
            "font-size: 10px; }"
            "QTableWidget::item:selected { background: #264f78; color: #fff; }"
            "QHeaderView::section { background: #2d2d2d; color: #aaa; "
            "border: 1px solid #3c3c3c; padding: 2px; font-size: 10px; }"
        )
        layout.addWidget(self.table, 1)

        # Connections
        self.btn_back.clicked.connect(self.back_to_main_requested.emit)
        self.btn_add_folder.clicked.connect(self.add_folder_requested.emit)
        self.btn_add_files.clicked.connect(self.add_files_requested.emit)
        self.btn_remove.clicked.connect(self.remove_requested.emit)
        self.btn_clear.clicked.connect(self.clear_requested.emit)
        self.btn_reload.clicked.connect(self.reload_requested.emit)
        self.btn_open_output.clicked.connect(self.open_output_requested.emit)
        self.table.itemSelectionChanged.connect(self.selection_changed.emit)
        self.table.cellChanged.connect(self.cell_changed.emit)

    def set_counts_text(self, text: str) -> None:
        self.lbl_counts.setText(text)

    def set_output_folder(self, path: str, tooltip: str = "") -> None:
        self.txt_output.setText(path)
        self.txt_output.setToolTip(tooltip or path)
