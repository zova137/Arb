from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap

DIAGRAM_WIDTH = 380
DIAGRAM_HEIGHT = 180


def _make_painter(bg: str = "#2a2a3a") -> tuple[QPixmap, QPainter]:
    pix = QPixmap(DIAGRAM_WIDTH, DIAGRAM_HEIGHT)
    pix.fill(QColor(bg))
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    return pix, p


def _line(p: QPainter, x1: int, y1: int, x2: int, y2: int,
          color: str = "#8888cc", width: float = 2, style: Qt.PenStyle = Qt.SolidLine) -> None:
    pen = QPen(QColor(color), width, style)
    p.setPen(pen)
    p.drawLine(x1, y1, x2, y2)


def _text(p: QPainter, x: int, y: int, text: str, color: str = "#cccccc",
          size: int = 10) -> None:
    p.setPen(QColor(color))
    font = p.font()
    font.setPointSize(size)
    p.setFont(font)
    p.drawText(x, y, text)


# ---- Diagram 1: Ridge-like axon versus homogeneous background ----
def diagram_ridge_vs_background() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 15, 20, "Axon (ridge-like, elongated)", "#88ff88", 10)
    pen = QPen(QColor(80, 220, 80), 6)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(40, 60, 100, 60)
    p.drawLine(100, 60, 130, 85)
    p.drawLine(130, 85, 180, 85)
    _text(p, 15, 105, "Background (homogeneous, no structure)", "#ff8888", 10)
    p.setPen(QPen(QColor(100, 100, 100), 1))
    for i in range(25):
        x = 40 + (i % 8) * 20
        y = 130 + (i // 8) * 15
        p.drawPoint(x, y)
    _text(p, 15, 165, "Ridge filter enhances linear structures", "#ffcc66", 9)
    p.end()
    return pix


# ---- Diagram 2: Multiple axon-width scales ----
def diagram_axon_width_scales() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 10, 20, "Thin axon (small scale)", "#88ccff", 9)
    pen = QPen(QColor(100, 200, 255), 3)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 35, 150, 35)
    _text(p, 10, 60, "Medium axon (mid scale)", "#88ccff", 9)
    pen = QPen(QColor(100, 200, 255), 6)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 75, 150, 75)
    _text(p, 10, 100, "Thick axon (large scale)", "#88ccff", 9)
    pen = QPen(QColor(100, 200, 255), 10)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 115, 150, 115)
    _text(p, 10, 150, "Scale range must cover expected", "#aaaaaa", 9)
    _text(p, 10, 163, "axon diameter in pixels", "#aaaaaa", 9)
    _text(p, 200, 20, "Multi-scale filter", "#ffcc66", 11)
    _text(p, 200, 40, "applies several", "#ffcc66", 10)
    _text(p, 200, 60, "sigma values and", "#ffcc66", 10)
    _text(p, 200, 80, "picks the strongest", "#ffcc66", 10)
    _text(p, 200, 100, "response at each", "#ffcc66", 10)
    _text(p, 200, 120, "pixel", "#ffcc66", 10)
    p.end()
    return pix


# ---- Diagram 3: Orientation and coherence ----
def diagram_orientation_coherence() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 10, 20, "Well-organized axon (high coherence)", "#88ff88", 9)
    pen = QPen(QColor(100, 220, 100), 5)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 45, 180, 45)
    # Direction arrows
    for x in range(50, 180, 25):
        _line(p, x, 45, x + 10, 45, "#88ff88", 1.5)
    _text(p, 10, 80, "Curved axon (medium coherence)", "#cccc66", 9)
    pen = QPen(QColor(220, 220, 80), 5)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 95, 80, 95)
    p.drawLine(80, 95, 110, 110)
    p.drawLine(110, 110, 160, 110)
    _text(p, 10, 140, "Random noise (low coherence)", "#ff6666", 9)
    p.setPen(QPen(QColor(255, 100, 100), 2))
    p.drawEllipse(40, 150, 8, 8)
    p.drawEllipse(80, 145, 6, 6)
    p.drawEllipse(120, 152, 7, 7)
    p.drawEllipse(160, 148, 5, 5)
    _text(p, 200, 45, "Coherence = 1.0", "#88ff88", 9)
    _text(p, 200, 85, "Coherence ≈ 0.6", "#cccc66", 9)
    _text(p, 200, 150, "Coherence ≈ 0.1", "#ff6666", 9)
    p.end()
    return pix


# ---- Diagram 4: Accepted vs rejected component ----
def diagram_accepted_rejected() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 15, 20, "Accepted (elongated, ridge-like)", "#88ff88", 9)
    pen = QPen(QColor(80, 220, 80), 5)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 40, 180, 40)
    # Skeleton overlay
    _line(p, 30, 55, 180, 55, "#ffcc66", 1, Qt.DashLine)
    _text(p, 15, 75, "Skeleton length >= threshold ✓", "#ffcc66", 8)

    _text(p, 15, 100, "Rejected (too short, blob-like)", "#ff6666", 9)
    p.setPen(QPen(QColor(255, 100, 100), 2))
    p.drawEllipse(40, 120, 25, 20)
    _line(p, 50, 148, 55, 160, "#ff6666", 1, Qt.DashLine)
    _text(p, 15, 170, "Skeleton too short ✗", "#ff6666", 8)

    _text(p, 210, 40, "Min skeleton length", "#aaaaaa", 9)
    _text(p, 210, 55, "Min elongation", "#aaaaaa", 9)
    _text(p, 210, 70, "Max orientation variation", "#aaaaaa", 9)
    _text(p, 210, 85, "Min mean ridge response", "#aaaaaa", 9)
    _text(p, 210, 100, "Min mean coherence", "#aaaaaa", 9)
    p.end()
    return pix


# ---- Diagram 5: Compatible dashed fragments ----
def diagram_dashed_fragments() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 10, 20, "Two compatible fragments → predicted bridge", "#88ff88", 9)
    pen = QPen(QColor(80, 220, 80), 4)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 60, 100, 60)
    p.drawLine(140, 60, 210, 60)
    # Dashed predicted bridge
    _line(p, 100, 60, 140, 60, "#ffcc66", 2, Qt.DashLine)
    _text(p, 105, 55, "Predicted", "#ffcc66", 8)
    # Direction arrows on fragments
    _line(p, 50, 65, 60, 60, "#88ff88", 1.5)
    _line(p, 160, 65, 170, 60, "#88ff88", 1.5)
    _text(p, 10, 100, "Small angle diff ✓", "#88ff88", 9)
    _text(p, 10, 115, "Small lateral offset ✓", "#88ff88", 9)
    _text(p, 10, 130, "Small gap ✓", "#88ff88", 9)
    _text(p, 10, 145, "Similar width ✓", "#88ff88", 9)
    _text(p, 10, 165, "Ridge evidence in gap ✓", "#88ff88", 9)
    p.end()
    return pix


# ---- Diagram 6: Incorrect nearby parallel-fragment link ----
def diagram_parallel_fragments() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 10, 20, "Parallel fragments → DO NOT connect (rejected)", "#ff6666", 9)
    pen = QPen(QColor(80, 220, 80), 4)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(40, 50, 100, 50)  # top left
    p.drawLine(40, 90, 100, 90)  # bottom left
    p.drawLine(140, 50, 200, 50)  # top right
    p.drawLine(140, 90, 200, 90)  # bottom right
    # Attempted bridge (wrong)
    _line(p, 100, 50, 140, 90, "#ff6666", 2, Qt.DashLine)
    _text(p, 105, 55, "Wrong link ✗", "#ff6666", 8)
    # Correct link
    _line(p, 100, 50, 140, 50, "#88ff88", 1.5, Qt.DashLine)
    _text(p, 105, 40, "Correct link ✓", "#88ff88", 7)
    _text(p, 10, 130, "Lateral offset too large", "#ff6666", 9)
    _text(p, 10, 145, "Angle difference too large", "#ff6666", 9)
    _text(p, 10, 160, "Competing candidate detected", "#ff6666", 9)
    _text(p, 10, 175, "One-to-one matching rejects", "#ff6666", 9)
    p.end()
    return pix


# ---- Diagram 7: Predicted curved bridge ----
def diagram_curved_bridge() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 10, 20, "Curved bridge prediction", "#88ff88", 9)
    pen = QPen(QColor(80, 220, 80), 4)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 80, 80, 60)
    p.drawLine(160, 40, 210, 30)
    # Curved bridge
    path_pts = []
    for t in range(0, 101, 5):
        frac = t / 100.0
        x = 80 + frac * 80
        y = 60 - frac * 10 + frac * (1 - frac) * 30
        path_pts.append((int(x), int(y)))
    p.setPen(QPen(QColor(255, 200, 80), 2, Qt.DashLine))
    for i in range(1, len(path_pts)):
        p.drawLine(path_pts[i - 1][0], path_pts[i - 1][1],
                   path_pts[i][0], path_pts[i][1])
    _text(p, 95, 40, "Curved bridge", "#ffcc66", 8)
    _text(p, 10, 115, "Maximum path curvature", "#aaaaaa", 9)
    _text(p, 10, 130, "constrains how much", "#aaaaaa", 9)
    _text(p, 10, 145, "the bridge can bend", "#aaaaaa", 9)
    _text(p, 10, 165, "Local shortest-path used", "#aaaaaa", 9)
    p.end()
    return pix


# ---- Diagram 8: Punctum versus noise dot ----
def diagram_punctum_vs_noise() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 10, 20, "Accepted punctum", "#88ff88", 10)
    p.setPen(QPen(QColor(80, 220, 80), 2))
    p.drawEllipse(50, 35, 20, 22)
    p.fillRect(53, 38, 14, 16, QColor(80, 220, 80, 80))
    _text(p, 10, 72, "Good contrast ✓", "#88ff88", 8)
    _text(p, 10, 85, "Right area ✓", "#88ff88", 8)

    _text(p, 10, 110, "Rejected noise", "#ff6666", 10)
    p.setPen(QPen(QColor(255, 100, 100), 2))
    p.drawRect(50, 120, 5, 5)
    _line(p, 52, 132, 52, 145, "#ff6666", 1.5)
    _text(p, 10, 155, "Too small ✗", "#ff6666", 8)
    _text(p, 10, 168, "Low contrast ✗", "#ff6666", 8)

    _text(p, 200, 30, "Criteria used:", "#ffcc66", 10)
    _text(p, 200, 48, "Intensity / noise", "#cccccc", 9)
    _text(p, 200, 63, "Area range", "#cccccc", 9)
    _text(p, 200, 78, "Local contrast", "#cccccc", 9)
    _text(p, 200, 93, "Circularity (optional)", "#cccccc", 9)
    _text(p, 200, 108, "Solidity (optional)", "#cccccc", 9)
    p.end()
    return pix


# ---- Diagram 9: Observed signal versus predicted bridge ----
def diagram_observed_vs_predicted() -> QPixmap:
    pix, p = _make_painter()
    _text(p, 10, 20, "Observed signal (measured)", "#88ff88", 9)
    pen = QPen(QColor(80, 220, 80), 6)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(30, 45, 90, 45)
    p.drawLine(170, 45, 230, 45)
    # Predicted bridge (inferred)
    pen = QPen(QColor(255, 200, 80), 4, Qt.DashLine)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(90, 45, 170, 45)
    _text(p, 110, 40, "Inferred bridge", "#ffcc66", 8)
    # Labels
    _text(p, 10, 80, "Do NOT count inferred", "#ffcc66", 10)
    _text(p, 10, 95, "pixels as observed", "#ffcc66", 10)
    _text(p, 10, 110, "fluorescence.", "#ffcc66", 10)
    _text(p, 10, 130, "Report observed length", "#aaaaaa", 9)
    _text(p, 10, 145, "and predicted length", "#aaaaaa", 9)
    _text(p, 10, 160, "separately.", "#aaaaaa", 9)
    _text(p, 200, 80, "Observed = green", "#88ff88", 9)
    _text(p, 200, 95, "Predicted = yellow", "#ffcc66", 9)
    _text(p, 200, 115, "Puncta = blue", "#8888ff", 9)
    _text(p, 200, 135, "Rejected = red", "#ff6666", 9)
    p.end()
    return pix


# ---- Diagram 10: Final combined mask ----
def diagram_final_mask() -> QPixmap:
    pix = QPixmap(DIAGRAM_WIDTH, DIAGRAM_HEIGHT + 40)
    pix.fill(QColor("#2a2a3a"))
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)

    _text(p, 10, 20, "Final combined mask", "#ffffff", 12)
    # Observed axons (green)
    pen = QPen(QColor(80, 220, 80), 6)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(20, 55, 90, 55)
    p.drawLine(90, 55, 120, 70)
    p.drawLine(120, 70, 180, 70)
    _text(p, 20, 55, "", "#88ff88", 9)
    # Predicted bridge (yellow dashed)
    pen = QPen(QColor(255, 200, 80), 4, Qt.DashLine)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(180, 70, 230, 70)
    # Continue observed after bridge
    pen = QPen(QColor(80, 220, 80), 6)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(230, 70, 280, 60)
    p.drawLine(280, 60, 360, 60)
    # Puncta (blue)
    p.setPen(QPen(QColor(100, 100, 255), 2))
    p.drawEllipse(300, 90, 12, 12)
    p.fillRect(302, 92, 8, 8, QColor(100, 100, 255, 80))
    # Legend
    _text(p, 20, 110, "Observed axon (green)", "#88ff88", 9)
    _text(p, 20, 128, "Predicted bridge (yellow, dashed)", "#ffcc66", 9)
    _text(p, 20, 146, "Accepted puncta (blue)", "#8888ff", 9)
    _text(p, 20, 164, "Rejected (not shown)", "#ff6666", 9)
    _text(p, 20, 185, "Mask saved as combined raw + cleaned", "#aaaaaa", 9)
    p.end()
    return pix
