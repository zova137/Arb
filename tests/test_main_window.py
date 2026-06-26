from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMainWindow, QListWidget, QStackedWidget

from arb.main_window import MainWindow

PAGE_NAMES = [
    "Atlas Alignment",
    "Image Processing",
    "Quantification",
    "Statistics",
]


def test_is_qmainwindow(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    assert isinstance(window, QMainWindow)


def test_window_title(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.windowTitle() == "Arb V0"


def test_has_four_navigation_items(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    nav = window.findChild(QListWidget)
    assert nav is not None
    assert nav.count() == 4


def test_navigation_items_have_correct_names(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    nav = window.findChild(QListWidget)
    names = [nav.item(i).text() for i in range(nav.count())]
    assert names == PAGE_NAMES


def test_atlas_alignment_item_is_enabled(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    nav = window.findChild(QListWidget)
    item = nav.item(0)
    assert item.flags() & Qt.ItemIsEnabled


def test_quant_and_stats_nav_items_are_disabled(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    nav = window.findChild(QListWidget)
    for i in range(2, nav.count()):
        item = nav.item(i)
        assert not (item.flags() & Qt.ItemIsEnabled)

def test_image_processing_nav_item_is_enabled(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    nav = window.findChild(QListWidget)
    item = nav.item(1)
    assert item.flags() & Qt.ItemIsEnabled


def test_has_stacked_widget_with_four_pages(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    stacked = window.findChild(QStackedWidget)
    assert stacked is not None
    assert stacked.count() == 4


def test_stacked_pages_have_correct_names(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    stacked = window.findChild(QStackedWidget)
    for i in range(stacked.count()):
        page = stacked.widget(i)
        assert page.property("page_name") == PAGE_NAMES[i]
