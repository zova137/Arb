from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from arb.services.atlas_loader import AtlasFolderService, AtlasLoadError
from arb.models.atlas_data import AtlasCollection
from arb.widgets.image_viewer import ImageViewer


class AtlasBrowser(QWidget):
    atlas_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._service = AtlasFolderService()
        self.collection: Optional[AtlasCollection] = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # -- toolbar --
        toolbar = QHBoxLayout()

        self.btn_load = QPushButton("Load Atlas Folder")
        self.filename_label = QLabel()
        self.filename_label.setStyleSheet("font-weight: bold;")
        self.index_label = QLabel()

        toolbar.addWidget(self.btn_load)
        toolbar.addWidget(self.filename_label)
        toolbar.addStretch()
        toolbar.addWidget(self.index_label)

        root.addLayout(toolbar)

        # -- navigation --
        nav_layout = QHBoxLayout()

        self.prev_button = QPushButton("Previous")
        self.next_button = QPushButton("Next")
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)

        nav_layout.addWidget(self.prev_button)
        nav_layout.addWidget(self.next_button)
        nav_layout.addStretch()

        root.addLayout(nav_layout)

        # -- large preview --
        self.preview = ImageViewer()
        self.preview.setMinimumHeight(200)
        root.addWidget(self.preview, 1)

        # -- thumbnail strip --
        self.thumb_list = QListWidget()
        self.thumb_list.setViewMode(QListWidget.IconMode)
        self.thumb_list.setIconSize(QSize(100, 100))
        self.thumb_list.setSpacing(4)
        self.thumb_list.setMovement(QListWidget.Static)
        self.thumb_list.setFlow(QListWidget.LeftToRight)
        self.thumb_list.setWrapping(False)
        self.thumb_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.thumb_list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.thumb_list.setMaximumHeight(130)
        self.thumb_list.setMinimumHeight(120)
        self.thumb_list.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )

        root.addWidget(self.thumb_list)

        # -- empty message (hidden by default) --
        self.empty_label = QLabel("No atlas images found in the selected folder.")
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.empty_label.setStyleSheet("color: #888; padding: 20px;")
        self.empty_label.setVisible(False)
        root.addWidget(self.empty_label)

        # -- connections --
        self.btn_load.clicked.connect(self._on_load_folder)
        self.prev_button.clicked.connect(self._on_prev)
        self.next_button.clicked.connect(self._on_next)
        self.thumb_list.currentRowChanged.connect(self._on_thumb_selected)

    # ------------------------------------------------------------------
    # slots
    # ------------------------------------------------------------------

    def _on_load_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Atlas Folder"
        )
        if not folder:
            return
        self.load_folder(folder)

    def _on_prev(self) -> None:
        if self.collection is None:
            return
        new_idx = self.collection.selected_index - 1
        if new_idx >= 0:
            self._select(new_idx)

    def _on_next(self) -> None:
        if self.collection is None:
            return
        new_idx = self.collection.selected_index + 1
        if new_idx < len(self.collection.images):
            self._select(new_idx)

    def _on_thumb_selected(self, row: int) -> None:
        if row < 0 or self.collection is None:
            return
        if row != self.collection.selected_index:
            self._select(row)

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------

    def _select(self, index: int) -> None:
        if self.collection is None:
            return
        if index < 0 or index >= len(self.collection.images):
            return

        self.collection.selected_index = index
        self._update_ui()
        self.atlas_selected.emit(self._current_path())

    def _current_path(self) -> str:
        if self.collection is None:
            return ""
        idx = self.collection.selected_index
        if idx < 0 or idx >= len(self.collection.images):
            return ""
        return self.collection.images[idx].path

    def _update_ui(self) -> None:
        coll = self.collection
        if coll is None:
            return

        count = len(coll.images)
        idx = coll.selected_index

        # empty state
        if count == 0:
            self.empty_label.setVisible(True)
            self.thumb_list.clear()
            self.preview.set_pixmap(QPixmap())
            self.filename_label.setText("")
            self.index_label.setText("")
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            self.thumb_list.setVisible(False)
            return

        self.empty_label.setVisible(False)
        self.thumb_list.setVisible(True)

        # filename & index
        img = coll.images[idx]
        self.filename_label.setText(img.filename)
        self.index_label.setText(f"{idx + 1} of {count}")

        # preview
        display = self._service.normalize_for_display(img.data)
        qp = self._array_to_pixmap(display)
        self.preview.set_pixmap(qp)
        self.preview.fit_to_window()

        # nav buttons
        self.prev_button.setEnabled(idx > 0)
        self.next_button.setEnabled(idx < count - 1)

        # sync thumbnail selection (avoid recursion)
        self.thumb_list.blockSignals(True)
        self.thumb_list.setCurrentRow(idx)
        self.thumb_list.blockSignals(False)

    def _array_to_pixmap(self, arr: "np.ndarray") -> QPixmap:
        import numpy as np

        h, w = arr.shape[:2]
        if arr.ndim == 2:
            from PySide6.QtGui import QImage

            qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
            return QPixmap.fromImage(qimg)

        if arr.ndim == 3 and arr.shape[2] == 3:
            from PySide6.QtGui import QImage

            rgb = np.ascontiguousarray(arr[:, :, ::-1])
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
            return QPixmap.fromImage(qimg)

        if arr.ndim == 3 and arr.shape[2] == 4:
            from PySide6.QtGui import QImage

            rgba = np.ascontiguousarray(arr)
            qimg = QImage(
                rgba.data, w, h, w * 4, QImage.Format_RGBA8888
            )
            return QPixmap.fromImage(qimg)

        return QPixmap()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def load_folder(self, folder_path: str) -> None:
        try:
            coll = self._service.load_all(folder_path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Load Error", f"Could not load folder:\n{exc}"
            )
            return

        self.collection = coll
        self._populate_thumbnails()

        if coll.images:
            self._select(0)
        else:
            self._update_ui()

    def go_to(self, index: int) -> None:
        self._select(index)

    @property
    def selected_index(self) -> int:
        if self.collection is None:
            return -1
        idx = self.collection.selected_index
        if idx < 0 or idx >= len(self.collection.images):
            return -1
        return idx

    # ------------------------------------------------------------------
    # thumbnails
    # ------------------------------------------------------------------

    def _populate_thumbnails(self) -> None:
        self.thumb_list.clear()
        if self.collection is None:
            return
        for img in self.collection.images:
            qp = self._array_to_pixmap(img.thumbnail)
            item = QListWidgetItem()
            item.setIcon(qp)
            self.thumb_list.addItem(item)
