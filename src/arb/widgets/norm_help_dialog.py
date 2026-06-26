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

from arb.widgets.norm_help_diagrams import (
    diagram_histogram_matching,
    diagram_percentile_clip,
    diagram_reference_median,
    diagram_scope_shared_ref,
    diagram_z_score,
)

WINDOW_TITLE = "Intensity Normalization Help"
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


class IntensityNormalizationHelpDialog(QDialog):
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

        scroll.setWidget(content)
        root.addWidget(scroll)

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
        """What intensity normalisation does"""
        html = (
            _p(
                "Intensity normalisation adjusts pixel values across images so they "
                "become comparable. Without normalisation, differences in staining, "
                "exposure, or imaging depth can create artifactual variation."
            )
            + _p(
                "Normalisation does not change image content — it rescales or remaps "
                "intensities to a common reference scale."
            )
        )
        return _section("1. What intensity normalisation does", html)

    def _section02(self) -> QWidget:
        """Choosing a normalisation method"""
        tbl = _table([
            [_bold("Method"), _bold("Best for"), _bold("Key assumption")],
            [
                "None",
                "Already-normalised images",
                "No adjustment needed",
            ],
            [
                "Robust Percentile",
                "Most datasets; clips outliers",
                "Percentile range captures signal",
            ],
            [
                "Reference Median",
                "Matching median intensity",
                "Signal is proportional to median",
            ],
            [
                "Reference Percentiles",
                "Matching intensity spread",
                "Percentile range is comparable",
            ],
            [
                "Histogram Matching",
                "Matching full distribution",
                "Distributions differ only by gain/bias",
            ],
            [
                "Z-Score",
                "Statistical comparisons",
                "Distribution approximates normal",
            ],
        ])
        return _section("2. Choosing a normalisation method", tbl)

    def _section03(self) -> QWidget:
        """None"""
        html = (
            _p(
                "No normalisation is applied. The output array is simply converted "
                "to float32 with no intensity adjustment."
            )
            + _p(
                "Useful as a reference or when images are already on a common scale "
                "(e.g., from the same acquisition session with identical settings)."
            )
        )
        return _section("3. None — No normalisation", html)

    def _section04(self) -> QWidget:
        """Robust Percentile"""
        html = (
            _p(
                "Robust Percentile normalisation clips extreme intensities and rescales "
                "the remaining range to a common output range."
            )
            + _p("Steps:")
            + "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Compute the lower and upper percentiles of masked pixels</li>"
            + "<li>Clip all pixels to [lower, upper]</li>"
            + "<li>Rescale linearly to [output_min, output_max]</li>"
            + "</ol>"
            + _p(
                _bold("Shared reference mode:") + " When the scope covers multiple "
                "images, the percentile values are computed jointly from all masked "
                "pixels in the group, then each image is transformed using the same "
                "shared lower/upper reference."
            )
            + _p(
                "The lower percentile (default 1%) excludes dark outliers; the upper "
                "percentile (default 99.5%) excludes bright outliers."
            )
        )
        return _section(
            "4. Robust Percentile",
            html,
            _image(diagram_percentile_clip()),
        )

    def _section05(self) -> QWidget:
        """Scope"""
        html = (
            _p(
                "The normalisation scope determines <b>which images share reference values</b>."
            )
            + _p(
                _bold("Per-image (selected only):") + " Each image is normalised "
                "independently. This can make weak images appear as bright as strong ones."
            )
            + _p(
                _bold("All included / Per folder / Per rat / Per segment / Per group:") + " "
                "All images in the group contribute to a <b>shared reference</b> "
                "(percentiles, median, or histogram), and each image is transformed using "
                "the same reference."
            )
            + _p(
                _bold("Recommended:") + " Use group-level scope (Per rat, Per group, "
                "All included) unless you have a specific reason to normalise individually."
            )
            + _warn(
                "Per-image normalisation can distort biological comparisons by "
                "equalising intensity differences that reflect real variation."
            )
        )
        return _section(
            "5. Normalisation scope (reference sharing)",
            html,
            _image(diagram_scope_shared_ref()),
        )

    def _section06(self) -> QWidget:
        """Reference Median"""
        html = (
            _p(
                "Reference Median normalisation scales an image so its median masked "
                "intensity matches a reference image's median."
            )
            + _p("Formula:") + _p(
                "output = input × (reference_median / source_median)"
            )
            + _p(
                _bold("Best for:") + " Datasets where only overall brightness differs "
                "but the relative intensity distribution is similar."
            )
            + _p(
                _bold("Requires:") + " A reference image selected from the dataset "
                "whose intensity range is representative."
            )
            + _warn(
                "If the source median is zero, an error is reported because scaling "
                "is undefined."
            )
        )
        return _section(
            "6. Reference Median",
            html,
            _image(diagram_reference_median()),
        )

    def _section07(self) -> QWidget:
        """Reference Percentiles"""
        html = (
            _p(
                "Reference Percentiles normalisation matches both the location and spread "
                "of a reference image's percentile range."
            )
            + _p("Steps:")
            + "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Compute lower/upper percentiles of the reference image masked pixels</li>"
            + "<li>Compute the same percentiles of the source image masked pixels</li>"
            + "<li>Map source range to reference range linearly</li>"
            + "</ol>"
            + _p(
                "This method preserves the intensity ordering while matching both "
                "the centre (via lower percentile) and spread (via upper percentile)."
            )
        )
        return _section("7. Reference Percentiles", html)

    def _section08(self) -> QWidget:
        """Histogram Matching"""
        html = (
            _p(
                "Histogram Matching transforms the source image so its cumulative "
                "intensity distribution matches the reference image's distribution."
            )
            + _p(
                "This is the most flexible method: it can correct non-linear intensity "
                "differences between images."
            )
            + _p("Steps:")
            + "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Compute intensity histogram of reference masked pixels</li>"
            + "<li>Compute CDF (cumulative distribution function) of reference</li>"
            + "<li>Compute histogram and CDF of source masked pixels</li>"
            + "<li>Create a mapping function from source CDF to reference CDF</li>"
            + "<li>Apply mapping to all source pixels</li>"
            + "</ol>"
            + _warn(
                "Histogram matching assumes the pixel distributions differ only by "
                "a monotonic transformation. It may not be appropriate when images "
                "contain fundamentally different structures."
            )
        )
        return _section(
            "8. Histogram Matching",
            html,
            _image(diagram_histogram_matching()),
        )

    def _section09(self) -> QWidget:
        """Z-Score"""
        html = (
            _p(
                "Z-Score normalisation centres the intensity distribution and scales "
                "by its spread."
            )
            + _p("Formula:") + _p(
                "output = (input - center) / scale"
            )
            + _p(
                _bold("Center options:") + " Mean (arithmetic mean of masked pixels) "
                "or Median (robust to outliers). Default: Median."
            )
            + _p(
                _bold("Scale options:") + " Std Dev (standard deviation) or MAD "
                "(median absolute deviation, robust to outliers). Default: MAD."
            )
            + _p(
                "Z-score is useful when downstream analysis assumes zero-centred, "
                "unit-variance data (e.g., PCA, clustering)."
            )
            + _p(
                "Outside-mask pixels are restored to original values after normalisation."
            )
        )
        return _section(
            "9. Z-Score normalisation",
            html,
            _image(diagram_z_score()),
        )

    def _section10(self) -> QWidget:
        """Scope grouping details"""
        html = (
            _p(
                "The scope determines how records are grouped for shared reference computation:"
            )
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>Selected only</b> — only the currently selected record</li>"
            + "<li><b>All included</b> — all records with the Include checkbox checked</li>"
            + "<li><b>Per folder</b> — records from the same source folder</li>"
            + "<li><b>Per rat</b> — records with the same <i>rat_id</i></li>"
            + "<li><b>Per segment name</b> — records with the same <i>segment_name</i></li>"
            + "<li><b>Per group</b> — records with the same <i>experimental_group</i></li>"
            + "</ul>"
            + _p(
                "Within each group, masked pixels from all images are pooled together "
                "to compute shared percentile thresholds (or reference statistics)."
            )
        )
        return _section("10. Scope grouping details", html)

    def _section11(self) -> QWidget:
        """Quality control and output"""
        html = (
            _p(
                "After normalisation, the following QC metrics are available for each record:"
            )
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>min_before / max_before — original intensity range (masked region)</li>"
            + "<li>min_after / max_after — normalised intensity range</li>"
            + "<li>median_before / median_after — shift in central tendency</li>"
            + "<li>pct_clipped_low / pct_clipped_high — fraction of clipped pixels</li>"
            + "<li>lower_reference / upper_reference — shared reference values used</li>"
            + "<li>valid_pixel_count — number of masked pixels used</li>"
            + "</ul>"
            + _p("The normalised array is stored as float32 with original dtype resolution.")
        )
        return _section("11. Quality control and output", html)

    def _section12(self) -> QWidget:
        """Recommended workflow"""
        steps = [
            "Load the dataset (Phase 1 exported folders).",
            "Apply background correction first if needed.",
            "Inspect the dataset: check for outliers, intensity range variation.",
            "Select the normalisation method. Start with Robust Percentile.",
            "Choose a group-level scope (Per rat or All included) for shared references.",
            "Select a representative reference image if using reference-based methods.",
            "Preview on a single record to verify the result visually.",
            "Inspect QC metrics (min/max/median) to ensure no unexpected clipping.",
            "Apply to Selected, then Apply to Included for the full dataset.",
        ]
        html = "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
        for s in steps:
            html += f"<li>{s}</li>"
        html += "</ol>"
        return _section("12. Recommended workflow", html)

    def _section13(self) -> QWidget:
        """Common problems and quick reference"""
        html = (
            _p(_h2("Clipping too extreme"))
            + _p(
                "If pct_clipped_low or pct_clipped_high exceeds ~5%, consider "
                "widening the percentile range (e.g., 0.5% – 99.5%)."
            )
            + _p(_h2("Reference image too bright/dim"))
            + _p(
                "The reference median must be non-zero. Choose an image with "
                "typical intensity level."
            )
            + _p(_h2("Z-score produces negative values"))
            + _p(
                "Z-score output is centred at zero by design. Negative values are "
                "expected. Outside-mask pixels are restored to original values."
            )
            + _p(_h2("Per-image vs. shared reference"))
            + _p(
                "Per-image normalisation makes images individually look good but "
                "removes biological intensity variation. Use shared references "
                "when comparing across groups."
            )
            + _tip(
                "Always preview before applying to the full dataset. "
                "Normalisation cannot fix acquisition problems."
            )
        )

        quick_tbl = _table([
            [_bold("Parameter"), _bold("Effect of decreasing"), _bold("Effect of increasing")],
            ["Lower percentile", "More clipping, darker output", "Less clipping, brighter output"],
            ["Upper percentile", "More clipping, dimmer output", "Less clipping, brighter output"],
            ["Output min/max", "Narrower output range", "Wider output range"],
            ["Z-score center", "—", "—"],
            ["Z-score scale", "Larger spread", "Smaller spread"],
        ])
        html += _p(_bold("Quick-reference table:"))
        html += quick_tbl
        return _section("13. Common problems and quick reference", html)


_help_dialog_instance: Optional[IntensityNormalizationHelpDialog] = None


def show_norm_help(parent: Optional[QWidget] = None) -> None:
    global _help_dialog_instance
    if _help_dialog_instance is not None and _help_dialog_instance.isVisible():
        _help_dialog_instance.raise_()
        _help_dialog_instance.activateWindow()
        return
    _help_dialog_instance = IntensityNormalizationHelpDialog(parent)
    _help_dialog_instance.finished.connect(_on_help_closed)
    _help_dialog_instance.show()


def _on_help_closed() -> None:
    global _help_dialog_instance
    _help_dialog_instance = None
