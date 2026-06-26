from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from arb.widgets.bc_help_diagrams import (
    diagram_clip_negative,
    diagram_gaussian_correction,
    diagram_gaussian_sigma_comparison,
    diagram_histogram_percentile,
    diagram_none_correction,
    diagram_original_minus_bg,
    diagram_radius_comparison,
)

WINDOW_TITLE = "Background Correction Help"
WINDOW_WIDTH = 720
WINDOW_HEIGHT = 680

_SECTION_FONT = QFont("Segoe UI", 16, QFont.Bold)
_SUB_FONT = QFont("Segoe UI", 13, QFont.Bold)
_BODY_FONT = QFont("Segoe UI", 10)
_BODY_COLOR = "#cccccc"
_HEADING_COLOR = "#ccccff"
_SUBHEADING_COLOR = "#aaaadd"
_WARN_COLOR = "#ffcc88"
_TIP_COLOR = "#88ddbb"


def _h(text: str) -> str:
    return f'<span style="color:{_HEADING_COLOR}; font-size:16pt; font-weight:bold;">{text}</span>'


def _h2(text: str) -> str:
    return f'<span style="color:{_SUBHEADING_COLOR}; font-size:13pt; font-weight:bold;">{text}</span>'


def _bold(text: str) -> str:
    return f"<b>{text}</b>"


def _p(text: str) -> str:
    return f'<p style="color:{_BODY_COLOR}; font-size:10pt; margin:4px 0;">{text}</p>'


def _warn(text: str) -> str:
    return f'<p style="color:{_WARN_COLOR}; font-size:10pt; margin:4px 0;">⚠ {text}</p>'


def _tip(text: str) -> str:
    return f'<p style="color:{_TIP_COLOR}; font-size:10pt; margin:4px 0;">{text}</p>'


def _table(rows: list[list[str]]) -> str:
    html = '<table border="1" style="border-collapse:collapse; color:#cccccc; font-size:10pt; margin:8px 0;" cellpadding="6">'
    for r in rows:
        html += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    html += "</table>"
    return html


def _image(pixmap: QPixmap) -> QLabel:
    lbl = QLabel()
    lbl.setPixmap(pixmap)
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setStyleSheet("margin: 8px 0;")
    return lbl


def _section(title: str, *children: QWidget | str) -> QWidget:
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(16, 12, 16, 12)

    heading = QLabel(title)
    heading.setStyleSheet(
        f"color: {_HEADING_COLOR}; font-size: 16pt; font-weight: bold; margin: 0;"
    )
    layout.addWidget(heading)

    for child in children:
        if isinstance(child, str):
            lbl = QLabel(child)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"color: {_BODY_COLOR}; font-size: 10pt; margin: 2px 0;")
            lbl.setTextFormat(Qt.RichText)
            layout.addWidget(lbl)
        else:
            layout.addWidget(child)

    layout.addStretch()
    return container


class BackgroundCorrectionHelpDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        self.setWindowFlags(
            Qt.Window | Qt.WindowCloseButtonHint | Qt.WindowMinMaxButtonsHint
        )
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "QScrollArea { border: none; background: #222233; }"
        )

        content = QWidget()
        content.setStyleSheet("background: #222233;")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Add all sections
        layout.addWidget(self._section01())
        layout.addWidget(self._section02())
        layout.addWidget(self._section03())
        layout.addWidget(self._section04())
        layout.addWidget(self._section05())
        layout.addWidget(self._section06())
        layout.addWidget(self._section07())
        layout.addWidget(self._section08())
        layout.addWidget(self._section09())
        layout.addWidget(self._section10())
        layout.addWidget(self._section11())
        layout.addWidget(self._section12())
        layout.addWidget(self._section13())
        layout.addWidget(self._section14())
        layout.addWidget(self._section15())

        scroll.setWidget(content)
        root.addWidget(scroll)

        # Close button
        btn_bar = QHBoxLayout()
        btn_bar.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setMinimumWidth(100)
        close_btn.setStyleSheet(
            "QPushButton { padding: 6px 20px; font-size: 11pt; }"
        )
        close_btn.clicked.connect(self.close)
        btn_bar.addWidget(close_btn)
        btn_bar.setContentsMargins(12, 6, 12, 6)
        root.addLayout(btn_bar)

    # ------------------------------------------------------------------
    # Section builders
    # ------------------------------------------------------------------

    def _section01(self) -> QWidget:
        """What background correction does"""
        html = (
            _p(
                "Background correction estimates unwanted background intensity "
                "caused by:"
            )
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>tissue autofluorescence</li>"
            + "<li>uneven illumination</li>"
            + "<li>camera offset</li>"
            + "<li>broad fluorescence gradients</li>"
            + "<li>staining background</li>"
            + "</ul>"
            + _p(
                "The estimated background is subtracted from the original image "
                "before normalization and thresholding."
            )
        )
        return _section(
            "1. What background correction does",
            html,
            _image(diagram_original_minus_bg()),
        )

    def _section02(self) -> QWidget:
        """Choosing a correction method"""
        tbl = _table([
            [
                _bold("Method"),
                _bold("Best for"),
                _bold("Main risk"),
                _bold("Speed"),
            ],
            [
                "None",
                "Images already corrected",
                "Leaves background unchanged",
                "Very fast",
            ],
            [
                "Morphological Opening",
                "Uneven autofluorescence",
                "Small radius may remove axons",
                "Medium to slow",
            ],
            [
                "Gaussian Background",
                "Smooth illumination gradients",
                "Small sigma may subtract signal",
                "Medium",
            ],
            [
                "Percentile Background",
                "Uniform background",
                "Cannot correct spatial gradients",
                "Fast",
            ],
        ])
        return _section("2. Choosing a correction method", tbl)

    def _section03(self) -> QWidget:
        """None"""
        html = (
            _p(
                "No background subtraction is applied. The corrected output "
                "equals the selected-channel input converted to float64."
            )
            + _p(
                "Use this only when the image already has low and uniform background. "
                "Useful as a reference for comparing corrected and uncorrected results."
            )
            + _p("Example:")
            + _p(
                "A dark image with bright axons and no visible brightness "
                "gradient may not need correction."
            )
        )
        return _section("3. None — No correction", html, _image(diagram_none_correction()))

    def _section04(self) -> QWidget:
        """Morphological Opening"""
        html = (
            _p(
                "Morphological opening estimates the background by removing structures "
                "smaller than a selected radius. It uses grayscale erosion followed by "
                "dilation with a disk-shaped structuring element."
            )
            + _p("It is often useful when:")
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>autofluorescence is uneven</li>"
            + "<li>illumination changes across the image</li>"
            + "<li>axons are narrow compared with the background structures</li>"
            + "</ul>"
            + _p(
                _bold("Important rule:") + " The background radius should be "
                "larger than the widest axonal structure that should be preserved."
            )
            + _p(
                _bold("Too-small radius:") + " removes part of the axons, produces "
                "weak or broken axonal signal. The background estimate may contain "
                "visible axons."
            )
            + _p(
                _bold("Too-large radius:") + " broad background may remain, local "
                "autofluorescent patches may not be removed, processing becomes slower."
            )
        )
        return _section(
            "4. Morphological Opening",
            html,
            _image(diagram_radius_comparison()),
        )

    def _section05(self) -> QWidget:
        """Background Radius"""
        html = (
            _p(
                "The radius controls the spatial scale at which features are "
                "considered background. It is the radius of the disk-shaped "
                "structuring element in pixels."
            )
            + _p("Example values:")
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>5 pixels</b> — very local correction; high risk of removing thin signal</li>"
            + "<li><b>20 pixels</b> — moderate correction; useful starting point when axons are 2-5 px wide</li>"
            + "<li><b>50 pixels</b> — broad background correction; may miss smaller autofluorescent regions</li>"
            + "</ul>"
            + _warn(
                "These values are examples only. The correct radius depends on "
                "image resolution, microscope magnification, expected axon width, "
                "and the size of autofluorescent structures."
            )
        )
        return _section("5. Background Radius", html)

    def _section06(self) -> QWidget:
        """Gaussian Background"""
        html = (
            _p(
                "Gaussian Background creates a strongly blurred copy of the image "
                "and treats it as the estimated background."
            )
            + _p(_bold("Best for:") + " smooth brightness gradients, gradual "
                 "left-to-right illumination changes, broad shading caused by acquisition.")
            + _p(_bold("Less suitable for:") + " large bright tissue structures, "
                 "irregular autofluorescent blobs, images where broad real signal "
                 "must be preserved.")
        )
        return _section("6. Gaussian Background", html, _image(diagram_gaussian_correction()))

    def _section07(self) -> QWidget:
        """Gaussian Sigma"""
        html = (
            _p(
                "Sigma controls how strongly the image is blurred. It is the "
                "standard deviation of the Gaussian kernel in pixels."
            )
            + _p(
                _bold("Small sigma:") + " the background estimate follows fine "
                "structures; axons may be subtracted."
            )
            + _p(
                _bold("Large sigma:") + " only broad background is estimated; "
                "smaller background variations may remain."
            )
            + _p("Example values:")
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>Sigma 2</b> — very local blur; usually too small for axon preservation</li>"
            + "<li><b>Sigma 10</b> — medium-scale correction</li>"
            + "<li><b>Sigma 30</b> — broad illumination correction</li>"
            + "</ul>"
            + _warn("Sigma is measured in pixels and depends on image dimensions and axon width.")
        )
        return _section(
            "7. Gaussian Sigma",
            html,
            _image(diagram_gaussian_sigma_comparison()),
        )

    def _section08(self) -> QWidget:
        """Percentile Background"""
        html = (
            _p(
                "Percentile Background estimates one background value from the "
                "valid pixels inside the segment mask. The same scalar value is "
                "subtracted from the entire image."
            )
            + _p(_bold("Best for:") + " approximately uniform background, fast batch "
                 "processing, images with no strong spatial gradient.")
            + _p(_bold("Not suitable for:") + " uneven illumination, local "
                 "autofluorescent patches, strong edge-to-center brightness changes.")
        )
        return _section(
            "8. Percentile Background",
            html,
            _image(diagram_histogram_percentile()),
        )

    def _section09(self) -> QWidget:
        """Background Percentile"""
        html = (
            _p("Low percentiles represent darker pixels. Higher percentiles subtract more intensity.")
            + _p("Examples:")
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>1st percentile</b> — very conservative; leaves more background</li>"
            + "<li><b>10th percentile</b> — practical initial value for uniform background</li>"
            + "<li><b>25th percentile</b> — stronger subtraction; may remove weak axonal signal</li>"
            + "</ul>"
        )
        return _section("9. Background Percentile", html)

    def _section10(self) -> QWidget:
        """Clip Negative Values"""
        html = (
            _p(
                "After subtraction, some corrected pixels may become negative "
                "where the original intensity was below the estimated background."
            )
            + _p(
                _bold("When enabled:") + " negative values become zero. Useful for "
                "mask creation and thresholding."
            )
            + _p(
                _bold("When disabled:") + " negative values are preserved. Useful "
                "for inspecting the full mathematical correction."
            )
            + _warn("The original TIFF is never changed.")
        )
        return _section("10. Clip Negative Values", html, _image(diagram_clip_negative()))

    def _section11(self) -> QWidget:
        """Channel Selection"""
        html = (
            _p(
                "For RGB or multichannel images, you must select the channel "
                "containing the real axonal signal."
            )
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>Grayscale</b> — use for single-channel images</li>"
            + "<li><b>Red</b> — use when the fluorophore signal is in the red channel</li>"
            + "<li><b>Green</b> — use when the fluorophore signal is in the green channel</li>"
            + "<li><b>Blue</b> — use when the fluorophore signal is in the blue channel</li>"
            + "<li><b>Maximum projection</b> — takes the brightest channel at every pixel; may combine signal and artifacts</li>"
            + "<li><b>Mean across channels</b> — averages all channels; may reduce signal contrast</li>"
            + "</ul>"
            + _warn(
                "Do not select a channel only because it appears brighter on screen. "
                "Select the channel based on the acquisition and fluorophore configuration."
            )
        )
        return _section("11. Channel Selection", html)

    def _section12(self) -> QWidget:
        """How to evaluate the preview"""
        html = (
            _p("The three preview images show:")
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>Original</b> — selected scientific channel before correction</li>"
            + "<li><b>Background Estimate</b> — intensity the method considers unwanted background</li>"
            + "<li><b>Corrected</b> — original minus estimated background</li>"
            + "</ul>"
            + _p(_bold("Checklist:"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Are faint axons still visible?</li>"
            + "<li>Has broad autofluorescence decreased?</li>"
            + "<li>Does the background estimate contain axon-shaped structures?</li>"
            + "<li>Are halos appearing around bright structures?</li>"
            + "<li>Are large regions becoming completely black?</li>"
            + "<li>Is the correction similar across low- and high-background images?</li>"
            + "</ul>"
            + _warn(
                "If the background estimate clearly contains axons, the radius "
                "or sigma is probably too small."
            )
        )
        return _section("12. How to evaluate the preview", html)

    def _section13(self) -> QWidget:
        """Recommended starting workflow"""
        steps = [
            "Select the correct fluorescence channel.",
            "Choose three representative images: low background, medium background, high background.",
            "Start with Morphological Opening.",
            "Choose a radius larger than the expected axon width.",
            "Preview the selected image.",
            "Inspect Original, Background Estimate, and Corrected.",
            "Increase the radius if axons appear in the background estimate.",
            "Compare the same settings across representative images.",
            "Use Apply to Included Dataset only after the result is acceptable.",
        ]
        html = "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
        for s in steps:
            html += f"<li>{s}</li>"
        html += "</ol>"

        tbl = _table([
            [
                _bold("Method"),
                _bold("Parameter"),
                _bold("Starting value"),
            ],
            ["Morphological Opening", "Radius", "20 px"],
            ["Gaussian Background", "Sigma", "15 px"],
            ["Percentile Background", "Percentile", "10%"],
        ])

        html += _warn(
            "These are starting points, not scientifically validated defaults "
            "for every dataset. Always preview and adjust."
        )

        return _section("13. Recommended starting workflow", html, tbl)

    def _section14(self) -> QWidget:
        """Common problems"""
        html = (
            _p(_h2("Axons disappear after correction"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Radius or sigma may be too small</li>"
            + "<li>Percentile may be too high</li>"
            + "</ul>"
            + _p(_h2("Background remains visible"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Radius or sigma may be too large</li>"
            + "<li>Percentile may be too low</li>"
            + "<li>Method may not match the background pattern</li>"
            + "</ul>"
            + _p(_h2("Bright halos appear"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Background estimate may be following sharp signal changes</li>"
            + "<li>Try a different method or larger scale</li>"
            + "</ul>"
            + _p(_h2("Correction differs strongly between images"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Verify channel selection</li>"
            + "<li>Compare acquisition conditions</li>"
            + "<li>Use the same method and rule across the experimental dataset</li>"
            + "</ul>"
            + _p(_h2("Processing is slow"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Large morphological radius can be expensive</li>"
            + "<li>Use Preview on one image before processing the full dataset</li>"
            + "</ul>"
        )
        return _section("14. Common problems", html)

    def _section15(self) -> QWidget:
        """Quick-reference table"""
        param_tbl = _table([
            [
                _bold("Parameter"),
                _bold("Lower value effect"),
                _bold("Higher value effect"),
                _bold("Starting point"),
            ],
            ["Morphological radius", "More local correction", "Broader correction", "20 px"],
            ["Gaussian sigma", "Follows finer structures", "Follows broad gradients", "15 px"],
            ["Percentile", "Subtracts less", "Subtracts more", "10%"],
        ])

        method_tbl = _table([
            [_bold("Method"), _bold("Choose when")],
            ["None", "Background is already low and uniform"],
            ["Morphological Opening", "Background is uneven or contains broad autofluorescence"],
            ["Gaussian Background", "Background changes smoothly across the image"],
            ["Percentile Background", "Background is approximately uniform"],
        ])

        return _section(
            "15. Quick-reference table",
            _p(_bold("Parameter guide:")),
            param_tbl,
            _p(_bold("Method guide:")),
            method_tbl,
        )


# Keep a single-instance reference
_help_dialog_instance: Optional[BackgroundCorrectionHelpDialog] = None


def show_bc_help(parent: Optional[QWidget] = None) -> None:
    global _help_dialog_instance
    if _help_dialog_instance is not None and _help_dialog_instance.isVisible():
        _help_dialog_instance.raise_()
        _help_dialog_instance.activateWindow()
        return
    _help_dialog_instance = BackgroundCorrectionHelpDialog(parent)
    _help_dialog_instance.finished.connect(_on_help_closed)
    _help_dialog_instance.show()


def _on_help_closed() -> None:
    global _help_dialog_instance
    _help_dialog_instance = None
