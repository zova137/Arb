from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from arb.widgets.axon_threshold_diagrams import (
    diagram_accepted_rejected,
    diagram_axon_width_scales,
    diagram_curved_bridge,
    diagram_dashed_fragments,
    diagram_final_mask,
    diagram_observed_vs_predicted,
    diagram_orientation_coherence,
    diagram_parallel_fragments,
    diagram_punctum_vs_noise,
    diagram_ridge_vs_background,
)

WINDOW_TITLE = "Structure-Aware Axon Detection Help"
WINDOW_WIDTH = 840
WINDOW_HEIGHT = 720

_BODY_COLOR = "#cccccc"
_HEADING_COLOR = "#ccccff"
_SUBHEADING_COLOR = "#aaaadd"
_WARN_COLOR = "#ffcc88"
_TIP_COLOR = "#88ddbb"


def _h2(text: str) -> str:
    return f'<span style="color:{_SUBHEADING_COLOR}; font-size:13pt; font-weight:bold;">{text}</span>'


def _bold(text: str) -> str:
    return f"<b>{text}</b>"


def _p(text: str) -> str:
    return f'<p style="color:{_BODY_COLOR}; font-size:10pt; margin:4px 0;">{text}</p>'


def _warn(text: str) -> str:
    return f'<p style="color:{_WARN_COLOR}; font-size:10pt; margin:4px 0;">\u26a0 {text}</p>'


def _tip(text: str) -> str:
    return f'<p style="color:{_TIP_COLOR}; font-size:10pt; margin:4px 0;">\U0001f4a1 {text}</p>'


def _note(text: str) -> str:
    return f'<p style="color:#88aaff; font-size:10pt; margin:4px 0;">\U0001f4cc {text}</p>'


def _table(rows: list[list[str]]) -> str:
    html = '<table style="border-collapse:collapse; color:#cccccc; font-size:9pt; margin:8px 0; width:100%;" cellpadding="5">'
    for r in rows:
        html += "<tr>" + "".join(f"<td style='border:1px solid #444466;'>{c}</td>" for c in r) + "</tr>"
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


class AxonThresholdingHelpDialog(QDialog):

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
        layout.addWidget(self._section14())
        layout.addWidget(self._section15())
        layout.addWidget(self._section16())
        layout.addWidget(self._section17())
        layout.addWidget(self._section18())
        layout.addWidget(self._section19())
        layout.addWidget(self._section20())
        layout.addWidget(self._section21())
        layout.addWidget(self._section22())
        layout.addWidget(self._section23())
        layout.addWidget(self._section24())
        layout.addWidget(self._section25())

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
        """Overview"""
        html = (
            _p(
                "Structure-aware axon detection identifies axons using multiple "
                "properties simultaneously: <b>intensity</b>, <b>ridge-like shape</b>, "
                "<b>local orientation</b>, <b>directional coherence</b>, <b>elongation</b>, "
                "and <b>skeleton length</b>. It also detects <b>interrupted fragments</b> "
                "suitable for continuity prediction and <b>puncta</b> (cross-section dots)."
            )
            + _p(
                "The pipeline consists of several stages applied in sequence:"
            )
            + "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>Denoising</b> — optional Gaussian or median smoothing</li>"
            + "<li><b>Ridge enhancement</b> — multi-scale filter (Meijering, Frangi, or Sato)</li>"
            + "<li><b>Structure tensor</b> — local orientation and coherence</li>"
            + "<li><b>Observed-score map</b> — combines ridge response, coherence, and intensity</li>"
            + "<li><b>Fragment detection</b> — threshold the observed-score map</li>"
            + "<li><b>Component filtering</b> — accept/reject based on shape and evidence</li>"
            + "<li><b>Continuity prediction</b> — bridge compatible dashed fragments</li>"
            + "<li><b>Puncta detection</b> — detect cross-section dots</li>"
            + "<li><b>Cleanup</b> — final morphological refinement</li>"
            + "</ol>"
            + _p(
                "The goal is to reduce homogeneous autofluorescence while preserving "
                "elongated, curved, short, dashed, and transversely cut axons."
            )
        )
        return _section("1. Overview", html)

    def _section02(self) -> QWidget:
        """Recommended Workflow"""
        steps = [
            "Load normalized scientific TIFF segments.",
            "Start with light or no denoising (sigma 0.0\u20130.5).",
            "Select <b>Meijering</b> as the initial ridge filter.",
            "Set the axon-width range (e.g. 1\u20134 px).",
            "Click <b>Preview</b> and inspect <b>Ridge Response</b>.",
            "Preview <b>Orientation Coherence</b> to confirm directional organisation.",
            "Adjust the observed-score threshold to capture fragments.",
            "Inspect <b>Accepted</b> and <b>Rejected Components</b>.",
            "Enable <b>Continuity Prediction</b> if fragments are dashed.",
            "Review <b>Predicted Bridge Candidates</b> and <b>Accepted Bridges</b>.",
            "Enable <b>Puncta Detection</b> if cross-section dots are present.",
            "Inspect the <b>Final Overlay</b> for overall quality.",
            "Apply the same validated settings to the full dataset.",
        ]
        html = "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
        for s in steps:
            html += f"<li>{s}</li>"
        html += "</ol>"
        html += _tip(
            "Validate settings on 2\u20133 representative segments before "
            "batch processing."
        )
        return _section("2. Recommended Workflow", html)

    def _section03(self) -> QWidget:
        """Denoising"""
        html = (
            _p(
                "Denoising smooths the image before ridge enhancement. The goal "
                "is to reduce camera noise and shot noise without removing fine "
                "axon structures."
            )
            + _p(_h2("None (sigma = 0)"))
            + _p("Preserves all original detail. Use when your images are already "
                 "clean or when you need maximum sensitivity to thin axons.")
            + _p(_h2("Small Gaussian (sigma 0.5\u20131.5)"))
            + _p("Suppresses isolated noise pixels. Recommended starting point "
                 "for most datasets. Thin axons remain visible.")
            + _p(_h2("Moderate Gaussian (sigma 2.0\u20135.0)"))
            + _p("Stronger smoothing. Can remove thin axons or merge close "
                 "structures. Use only for very noisy images.")
            + _warn("Excessive denoising can remove fine axon branches and reduce "
                    "ridge response at axon boundaries. Inspect the Ridge Response "
                    "diagnostic output to verify.")
        )
        return _section("3. Denoising", html, _image(diagram_ridge_vs_background()))

    def _section04(self) -> QWidget:
        """Ridge Enhancement"""
        html = (
            _p(
                "Ridge enhancement applies a multi-scale filter that responds "
                "strongly to elongated, tube-like structures and suppresses "
                "homogeneous regions. Three filters are available."
            )
            + _p(_h2("Meijering (Neuriteness)"))
            + _p(
                "Designed for neurite-like ridge structures. "
                "Recommended initial choice for thin axons. "
                "Uses the Hessian matrix eigenvalues to identify "
                "bright ridge structures on dark background."
            )
            + _p(_h2("Frangi (Vesselness)"))
            + _p(
                "Enhances tube- or vessel-like structures. "
                "May behave differently at junctions and varying widths. "
                "Includes an additional blobness-suppression term."
            )
            + _p(_h2("Sato (Tubeness)"))
            + _p(
                "Emphasizes tubular structures. "
                "Uses a simplified second-order response. "
                "Useful as a comparison method."
            )
            + _tip("No single filter is universally best. Start with Meijering and "
                    "compare against Frangi if results are unsatisfactory.")
        )
        return _section("4. Ridge Enhancement", html)

    def _section05(self) -> QWidget:
        """Axon Width Range"""
        html = (
            _p(
                "The width range controls which spatial scales are enhanced "
                "by the multi-scale ridge filter."
            )
            + _p(_h2("Too narrow"))
            + _p("Wider axons may be missed entirely. The filter never sees "
                 "them at the right scale.")
            + _p(_h2("Too wide"))
            + _p("Background gradients or autofluorescent blobs may be "
                 "enhanced, producing false positives.")
            + _p(_h2("Recommended"))
            + _p("Set the range to reflect expected axon diameter in pixels. "
                 "For example, if axons are 2\u20136 pixels wide, set scales 1\u20137. "
                 "Include a margin of 1\u20132 pixels beyond your estimated range.")
            + _warn("Pixel width depends on microscope calibration and imaging "
                    "resolution. Use known magnification to estimate.")
        )
        return _section("5. Axon Width Range", html, _image(diagram_axon_width_scales()))

    def _section06(self) -> QWidget:
        """Number of Scales"""
        html = (
            _p(
                "The number of intermediate scales sampled between the minimum "
                "and maximum width."
            )
            + _p(_bold("More scales:"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Cover more axon widths</li>"
            + "<li>Increase processing time proportionally</li>"
            + "</ul>"
            + _p(_bold("Fewer scales:"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Faster processing</li>"
            + "<li>May miss axons of intermediate width</li>"
            + "</ul>"
            + _tip("4\u20138 scales is a good balance for typical axon images. "
                    "Use fewer for speed during preview, then increase for final batch.")
        )
        return _section("6. Number of Scales", html)

    def _section07(self) -> QWidget:
        """Ridge-Response Threshold (Alpha)"""
        html = (
            _p(
                "The alpha parameter controls how the ridge filter responds to "
                "structure vs. noise. Lower values make the filter more sensitive "
                "to faint ridge structures."
            )
            + _p(_bold("Low alpha (close to 0):"))
            + " Accepts weaker ridge structures \u2014 more sensitive but noisier."
            + _p(_bold("High alpha (close to 1):"))
            + " Keeps only stronger ridge structures \u2014 cleaner but may miss faint axons."
            + _tip("Start with alpha=0.5. Adjust based on Ridge Response preview.")
        )
        return _section("7. Ridge-Response Threshold (Alpha)", html)

    def _section08(self) -> QWidget:
        """Orientation Smoothing Scale (Tensor Sigma)"""
        html = (
            _p(
                "Controls the scale at which image gradients are computed "
                "for the structure tensor."
            )
            + _p(_bold("Small tensor sigma (0.5\u20131.5):"))
            + " Follows fine local direction changes. Good for curved axons."
            + _p(_bold("Large tensor sigma (3.0\u201310.0):"))
            + " Produces smoother direction estimates. May blur nearby "
            "axons together."
            + _tip("Start with tensor sigma = 1.0. Increase if orientation "
                    "maps appear noisy.")
        )
        return _section("8. Orientation Smoothing Scale", html)

    def _section09(self) -> QWidget:
        """Tensor Integration Scale (Coherence Sigma)"""
        html = (
            _p(
                "Controls the neighborhood size used to average orientation "
                "information into a coherent direction estimate."
            )
            + _p(_bold("Small coherence sigma (1\u20133):"))
            + " Preserves local curvature. Good for tightly curved regions."
            + _p(_bold("Large coherence sigma (5\u201320):"))
            + " Favors longer consistent structures. May reject short but "
            "real fragments."
            + _tip("Start with coherence sigma = 3.0. Larger values require "
                    "longer consistent structures.")
        )
        return _section("9. Tensor Integration Scale", html)

    def _section10(self) -> QWidget:
        """Minimum Orientation Coherence"""
        html = (
            _p(
                "The coherence value (0\u20131) measures how well local "
                "orientations agree within the integration neighborhood."
            )
            + _p(_bold("Low coherence threshold (0.1\u20130.3):"))
            + " Keeps weakly oriented structures. More sensitive but "
            "includes noise."
            + _p(_bold("High coherence threshold (0.5\u20131.0):"))
            + " Favors strongly directional structures. May reject "
            "junctions and curved axons."
            + _warn("Junctions are important biological structures. Do not "
                    "set coherence threshold so high that branching points are rejected. "
                    "Inspect the Coherence Map diagnostic.")
        )
        return _section("10. Minimum Orientation Coherence", html, _image(diagram_orientation_coherence()))

    def _section11(self) -> QWidget:
        """Observed-Score Threshold"""
        html = (
            _p(
                "The observed-score map combines ridge response, coherence, "
                "and intensity into a single score per pixel using the "
                "configured weights."
            )
            + _p(
                "The threshold determines which pixels become observed "
                "fragments."
            )
            + _p(_bold("Lower threshold:"))
            + " Detects more fragments, including faint ones. May capture noise."
            + _p(_bold("Higher threshold:"))
            + " Reduces noise but can miss faint or low-contrast axons."
            + _tip("Inspect the Observed Score and Observed Fragments diagnostic "
                    "outputs. Adjust until fragments match visible axon structures.")
        )
        return _section("11. Observed-Score Threshold", html)

    def _section12(self) -> QWidget:
        """Component Filtering"""
        html = (
            _p(
                "Component filtering accepts or rejects observed fragments "
                "based on shape, structural evidence, and directional "
                "consistency."
            )
            + _p(_h2("Minimum Skeleton Length"))
            + _p("Removes components whose skeleton (medial axis) is shorter "
                 "than the threshold. Favors components with measurable "
                 "directional extent.")
            + _p(_h2("Minimum Elongation"))
            + _p("Elongation = 1 \u2212 width/length. Low values allow rounder "
                 "objects; high values keep only narrow, elongated structures.")
            + _p(_h2("Maximum Orientation Variation"))
            + _p("Limits how much the direction changes along a component. "
                 "Low values favor straight objects; high values preserve curves "
                 "but may accept irregular noise.")
            + _p(_h2("Minimum Mean Ridge Response"))
            + _p("Requires structural (ridge) evidence on average across the "
                 "component. Prevents accepting fragments with low ridge support.")
            + _p(_h2("Minimum Mean Coherence"))
            + _p("Requires directional consistency on average. Use conservatively "
                 "for curved or branched structures.")
            + _p(_h2("Endpoint Direction Window"))
            + _p("Window size used to estimate direction at fragment endpoints. "
                 "Larger windows give smoother direction estimates.")
            + _tip("Component acceptance should use multiple evidence sources "
                    "rather than requiring every criterion simultaneously. "
                    "Inspect Accepted and Rejected diagnostic outputs.")
        )
        return _section("12. Component Filtering", html, _image(diagram_accepted_rejected()))

    def _section13(self) -> QWidget:
        """Continuity Prediction"""
        html = (
            _p(
                "Interrupted or dashed axons may consist of multiple fragments. "
                "Continuity prediction compares endpoint pairs and proposes "
                "bridges between compatible fragments."
            )
            + _p(_h2("Maximum Predicted Gap"))
            + _p("Maximum distance between endpoints that can be bridged. "
                 "Low values connect only close fragments. High values "
                 "increase false-link risk.")
            + _p(_h2("Maximum Angle Difference"))
            + _p("How much the fragment direction can differ. Low values "
                 "favor nearly collinear fragments.")
            + _p(_h2("Maximum Lateral Offset"))
            + _p("Sideways displacement from the predicted direction. "
                 "Parallel fragments close together should not be linked.")
            + _p(_h2("Maximum Path Curvature"))
            + _p("How much the predicted bridge can bend. Restricts "
                 "unrealistic curving paths.")
            + _p(_h2("Minimum Width Similarity"))
            + _p("Requires compatible widths between connected fragments.")
            + _p(_h2("Minimum Ridge Evidence in Gap"))
            + _p("Requires weak structural evidence along the gap. "
                 "Prevents bridging across completely empty tissue.")
            + _p(_h2("Minimum Connection Confidence"))
            + _p("Overall confidence score. Higher values produce safer, "
                 "fewer bridges. Lower values increase sensitivity.")
            + _p(_h2("Competing Candidate Ratio"))
            + _p("Rejects ambiguous matches when the best candidate is not "
                 "clearly better than the second-best.")
            + _p(_h2("One-to-One Endpoint Matching"))
            + _p("Each endpoint connects to at most one other endpoint. "
                 "Prevents a single fragment connecting to many others.")
            + _p(_h2("Crossing-Bridge Rejection"))
            + _p("Rejects bridges that would cross unrelated axon structures.")
            + _p(_h2("Predicted Loops"))
            + _p("Automatically inferred loops. Disabled by default because "
                 "loops are often incorrect.")
        )
        return _section(
            "13. Continuity Prediction",
            html,
            _image(diagram_dashed_fragments()),
            _image(diagram_parallel_fragments()),
            _image(diagram_curved_bridge()),
        )

    def _section14(self) -> QWidget:
        """Puncta Detection"""
        html = (
            _p(
                "Axons cut across the imaging plane may appear as small dots "
                "(puncta). Puncta are detected separately because they may "
                "not have measurable length, elongation, or strong directional "
                "coherence."
            )
            + _p(_h2("Puncta Threshold"))
            + _p("Noise-multiplier threshold. Lower values detect more puncta "
                 "and noise. Higher values retain only strong puncta.")
            + _p(_h2("Area Range (Min\u2013Max)"))
            + _p("Rejects single-pixel noise and oversized autofluorescent blobs. "
                 "Must be calibrated to image resolution.")
            + _p(_h2("Minimum Local Contrast"))
            + _p("Compares candidate intensity to nearby background. Helps "
                 "reject homogeneous autofluorescence.")
            + _p(_h2("Circularity (optional)"))
            + _p("4\u03c0\u00b7area/perimeter\u00b2. May help identify dot-like "
                 "objects. Not mandatory \u2014 true puncta may not be perfectly circular. "
                 "Disabled by default.")
            + _p(_h2("Solidity (optional)"))
            + _p("Area / convex hull area. Optional shape-quality measure. "
                 "Disabled by default unless validated.")
            + _tip("Enable puncta detection only when you expect true "
                    "cross-section dots. Inspect Accepted/Rejected Puncta outputs.")
        )
        return _section("14. Puncta Detection", html, _image(diagram_punctum_vs_noise()))

    def _section15(self) -> QWidget:
        """Cleanup"""
        html = (
            _p(
                "Cleanup must be conservative to avoid removing true axon "
                "structures."
            )
            + _p(_h2("Minimum Object Area"))
            + _p("Removes any connected component smaller than this threshold. "
                 "Use 0 to keep everything.")
            + _p(_h2("Fill Small Holes"))
            + _p("Fills background pixels fully surrounded by signal. "
                 "Useful for patchy staining.")
            + _p(_h2("Remove Isolated Pixels"))
            + _p("3\u00d73 morphological opening to remove single-pixel "
                 "noise. Light cleanup.")
            + _p(_h2("Opening / Closing"))
            + _p("Morphological operations with disk structuring element. "
                 "Opening removes thin protrusions; closing fills small gaps. "
                 "Start with 0 and increase conservatively.")
            + _p(_h2("Exclude Border Objects"))
            + _p("Remove objects touching the image edge. Useful for "
                 "morphometry; disable when counting all visible axons.")
            + _warn("Aggressive opening or size filtering can remove short "
                    "axons and puncta. Inspect the Cleaned Final Mask.")
        )
        return _section("15. Cleanup", html)

    def _section16(self) -> QWidget:
        """Diagnostic Outputs"""
        html = (
            _p(
                "The After viewer can display any of the following diagnostic "
                "outputs. The combo box selects which one is visible."
            )
        )
        tbl = _table([
            [_bold("Output"), _bold("What it shows")],
            ["Ridge Response", "Multi-scale ridge filter output"],
            ["Best Scale Map", "Scale that produced the strongest response per pixel"],
            ["Orientation Map", "Local direction estimate [0\u2013180\u00b0)"],
            ["Orientation Coherence", "Directional agreement [0\u20131]"],
            ["Observed Score", "Combined ridge\u00d7coherence\u00d7intensity"],
            ["Observed Fragments", "Thresholded score map (raw detection)"],
            ["Accepted Observed Axons", "Fragments passing component filters"],
            ["Rejected Components", "Fragments that failed component filters"],
            ["Skeleton and Endpoints", "Medial axis + endpoint locations"],
            ["Bridge Candidates", "All candidate predicted bridges"],
            ["Accepted Bridges", "Bridges passing confidence check"],
            ["Rejected Bridges", "Bridges rejected by one-to-one, crossing, or confidence"],
            ["Accepted Puncta", "Puncta passing area/contrast/shape filters"],
            ["Rejected Puncta", "Puncta candidates that failed filtering"],
            ["Combined Raw Mask", "Axons \u2228 bridges \u2228 puncta (before cleanup)"],
            ["Cleaned Final Mask", "After final morphological cleanup"],
            ["Final Overlay", "Green (axons) + Blue (puncta) + Yellow (bridges) on normalized"],
        ])
        html += tbl
        html += _p(
            "Clearly distinguish: <b>observed</b> signal (directly measured), "
            "<b>inferred</b> bridge pixels (predicted), and <b>accepted</b> "
            "puncta."
        )
        return _section("16. Diagnostic Outputs", html)

    def _section17(self) -> QWidget:
        """Quality-Control Measurements"""
        html = (
            _p(
                "The Quality Control panel displays live metrics after each "
                "preview:"
            )
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Pipeline name and version</li>"
            + "<li>Ridge filter method and scales</li>"
            + "<li>Denoise, tensor, and coherence sigma values</li>"
            + "<li>Score threshold used</li>"
            + "<li>Number of accepted/rejected fragments</li>"
            + "<li>Observed axon coverage percentage</li>"
            + "<li>Predicted bridge count and fraction</li>"
            + "<li>Puncta count (accepted/rejected)</li>"
            + "<li>Warnings (if any)</li>"
            + "</ul>"
            + _tip("Use QC metrics to compare settings across segments.")
        )
        return _section("17. Quality-Control Measurements", html)

    def _section18(self) -> QWidget:
        """Predicted Versus Observed Signal"""
        html = (
            _p(
                "Predicted bridge pixels are <b>inferred</b>, not directly "
                "measured from fluorescence. This distinction matters for "
                "quantitative analysis."
            )
            + _p(_bold("Rules:"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Predicted pixels must not silently count as observed fluorescence</li>"
            + "<li>Observed length and predicted length must be saved separately</li>"
            + "<li>The predicted fraction (predicted / total) should be reported</li>"
            + "<li>Bridge review is required when inference materially affects results</li>"
            + "</ul>"
            + _warn("Automatically accepting bridges without manual review can "
                    "introduce false positives. Always inspect the bridge overlay.")
        )
        return _section("18. Predicted Versus Observed Signal", html, _image(diagram_observed_vs_predicted()))

    def _section19(self) -> QWidget:
        """Common Problems"""
        html = (
            _p(_h2("No fragments detected"))
            + _p("Score threshold is too high, ridge response is too weak, or "
                 "denoising has removed the signal. Lower the score threshold, "
                 "reduce denoising, or check that normalization is correct.")
            + _p(_h2("Too many small fragments"))
            + _p("Score threshold is too low, or the image is noisy. Increase "
                 "score threshold, increase denoising sigma, or increase "
                 "minimum fragment area.")
            + _p(_h2("Components rejected incorrectly"))
            + _p("Component filtering criteria are too strict. Check the "
                 "Rejected Components diagnostic. Loosen Minimum Skeleton "
                 "Length, Minimum Elongation, or Maximum Orientation Variation.")
            + _p(_h2("Wrong bridges accepted"))
            + _p("Angle difference or lateral offset tolerances are too generous. "
                 "Reduce Max Angle Difference or Max Lateral Offset. "
                 "Enable/reduce Competing Candidate Ratio.")
            + _p(_h2("Correct bridges rejected"))
            + _p("Tolerances are too tight, or confidence threshold is too high. "
                 "Increase Max Predicted Gap and Max Angle Difference. "
                 "Lower Min Connection Confidence.")
            + _p(_h2("Puncta not detected"))
            + _p("Puncta threshold is too high, or min/max area excludes them. "
                 "Lower puncta threshold. Check area range against known "
                 "punctum size.")
            + _p(_h2("Autofluorescence mistaken for axons"))
            + _p("Autofluorescent blobs are round with smooth edges. "
                 "Increase Minimum Elongation or enforce Component Filtering "
                 "criteria. Check the Ridge Response diagnostic \u2014 blobs "
                 "produce weak ridge responses.")
            + _p(_h2("Per-segment inconsistency"))
            + _p("Some segments may need different parameters. Preview on "
                 "3\u20135 segments before batch processing.")
        )
        return _section("19. Common Problems", html)

    def _section20(self) -> QWidget:
        """Recommended Starting Values"""
        html = (
            _p(
                "The following are <b>example</b> starting values. They are "
                "not universal defaults. The correct values depend on:"
            )
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>Magnification and pixel size</li>"
            + "<li>Signal quality and signal-to-noise ratio</li>"
            + "<li>Expected axon diameter</li>"
            + "<li>Tissue preparation and staining quality</li>"
            + "<li>Acquisition settings</li>"
            + "</ul>"
        )
        tbl = _table([
            [_bold("Parameter"), _bold("Example starting value")],
            ["Denoising sigma", "0.0\u20131.0 (light or none)"],
            ["Ridge filter", "Meijering"],
            ["Axon width (min\u2013max)", "1\u20134 px"],
            ["Number of scales", "4"],
            ["Ridge-response alpha", "0.5"],
            ["Tensor sigma", "1.0"],
            ["Coherence sigma", "3.0"],
            ["Min orientation coherence", "0.2\u20130.4"],
            ["Observed-score threshold", "0.05\u20130.15"],
            ["Min fragment area", "5 px"],
            ["Max predicted gap", "10\u201330 px"],
            ["Max angle difference", "15\u201330\u00b0"],
            ["One-to-one matching", "Enabled"],
            ["Reject crossing bridges", "Enabled"],
            ["Puncta detection", "Depends on data"],
            ["Circularity filter", "Disabled initially"],
            ["Opening/closing", "Disabled initially"],
        ])
        html += tbl
        html += _tip(
            "Use the Preview button to test settings on a single segment "
            "before applying to all."
        )
        return _section("20. Recommended Starting Values", html)

    def _section21(self) -> QWidget:
        """Quick Reference"""
        tbl = _table([
            [_bold("Parameter"), _bold("Lower \u2192 effect"), _bold("Higher \u2192 effect")],
            ["Denoise sigma", "More detail, more noise", "Less noise, thinner axons"],
            ["Ridge method", "Meijering (default)", "Frangi/Sato alternatives"],
            ["Score threshold", "More fragments, noisier", "Fewer fragments, cleaner"],
            ["Min skeleton length", "Keeps short fragments", "Removes short fragments"],
            ["Min elongation", "Keeps rounder objects", "Keeps only narrow objects"],
            ["Max orientation var", "Straight only", "Curves included"],
            ["Max predicted gap", "Close-only bridges", "Long bridges possible"],
            ["Max angle diff", "Collinear only", "Bent bridges allowed"],
            ["Max lateral offset", "No sideways offset", "Permits offset links"],
            ["Min connection conf", "More bridges, riskier", "Fewer bridges, safer"],
            ["Puncta threshold", "More puncta, noisier", "Fewer puncta, cleaner"],
            ["Min object area", "Keeps small noise", "Removes small objects"],
            ["Morph opening", "Less smoothing", "More separation"],
            ["Morph closing", "Less gap filling", "Merges nearby objects"],
        ])
        html = tbl
        return _section("21. Quick Reference", html)

    def _section22(self) -> QWidget:
        """Intensity, Ridge, and Coherence Weights"""
        html = (
            _p(
                "These weights control how intensity, ridge response, and "
                "coherence combine into the observed-score map."
            )
            + _p(_h2("Intensity Weight"))
            + _p("Emphasises bright structures. Too high can include "
                 "autofluorescence. Lower for images with uneven brightness.")
            + _p(_h2("Ridge Weight"))
            + _p("Emphasises elongated structures. Should usually be the "
                 "strongest default influence for axon detection.")
            + _p(_h2("Coherence Weight"))
            + _p("Favours directional organisation. Too high can penalise "
                 "curved or branching regions.")
            + _tip("The weights are normalised internally. Their relative "
                    "ratios matter more than absolute values.")
        )
        return _section("22. Intensity, Ridge, and Coherence Weights", html)

    def _section23(self) -> QWidget:
        """Observed Fragment Detection"""
        html = (
            _p(
                "After the observed-score map is computed, a threshold "
                "converts it to a binary fragment mask. The Minimum "
                "Fragment Area filter then removes tiny noise blobs."
            )
            + _p(_bold("Score Threshold:"))
            + _p("Applied to the observed-score map. Lower values produce "
                 "more fragments. Inspect Observed Score diagnostic to see "
                 "the score distribution.")
            + _p(_bold("Min Fragment Area:"))
            + _p("Removes fragments smaller than this many pixels. Use "
                 "conservatively (start at 5 px) because true short axon "
                 "fragments may be small.")
            + _tip("If you see many tiny fragments in Observed Fragments, "
                    "increase Min Fragment Area or increase the Score Threshold.")
        )
        return _section("23. Observed Fragment Detection", html)

    def _section24(self) -> QWidget:
        """Cleaning and Final Output"""
        html = (
            _p(
                "The pipeline produces several mask outputs. The most "
                "important are:"
            )
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li><b>Combined Raw Mask</b> \u2014 all accepted components, "
            "bridges, and puncta OR'd together</li>"
            + "<li><b>Cleaned Final Mask</b> \u2014 after morphological cleanup</li>"
            + "<li><b>Final Overlay</b> \u2014 color-coded visualisation</li>"
            + "</ul>"
            + _warn("Bridge pixel predictions are inferred and should be "
                    "saved in a separate measurement channel. Do not merge "
                    "them into the observed-axon mask for quantitative analysis.")
        )
        return _section("24. Cleaning and Final Output", html, _image(diagram_final_mask()))

    def _section25(self) -> QWidget:
        """Local Shortest-Path Refinement"""
        html = (
            _p(
                "When enabled, the bridge path is refined by searching a "
                "bounded local corridor between endpoints and choosing "
                "the path that maximises ridge evidence and intensity "
                "while minimising curvature."
            )
            + _p(_bold("How it works:"))
            + "<ol style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>A search corridor is defined around the straight-line path</li>"
            + "<li>Each pixel in the corridor is scored by ridge response "
            "and intensity</li>"
            + "<li>The shortest weighted path through the corridor is found</li>"
            + "<li>The path must respect the maximum curvature constraint</li>"
            + "</ol>"
            + _p(_bold("When to disable:"))
            + "<ul style='color:#cccccc; font-size:10pt; margin:2px 0 2px 20px;'>"
            + "<li>When the straight-line bridge is more appropriate for your analysis</li>"
            + "<li>When processing time is critical (refinement adds computation)</li>"
            + "</ul>"
            + _tip("Enabled by default. Disable only if straight-line bridges "
                    "are preferred for your specific analysis.")
        )
        return _section("25. Local Shortest-Path Refinement", html)


_help_dialog_instance: Optional[AxonThresholdingHelpDialog] = None


def show_axon_threshold_help(parent: Optional[QWidget] = None) -> AxonThresholdingHelpDialog:
    global _help_dialog_instance
    if _help_dialog_instance is not None and _help_dialog_instance.isVisible():
        _help_dialog_instance.raise_()
        _help_dialog_instance.activateWindow()
        return _help_dialog_instance
    _help_dialog_instance = AxonThresholdingHelpDialog(parent)
    _help_dialog_instance.finished.connect(_on_help_closed)
    _help_dialog_instance.show()
    return _help_dialog_instance


def _on_help_closed() -> None:
    global _help_dialog_instance
    _help_dialog_instance = None
