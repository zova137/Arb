from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap

DIAGRAM_WIDTH = 380
DIAGRAM_HEIGHT = 180


def _make_painter() -> tuple[QPixmap, QPainter]:
    pix = QPixmap(DIAGRAM_WIDTH, DIAGRAM_HEIGHT)
    pix.fill(QColor("#2a2a3a"))
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    return pix, p


def _finish(p: QPainter) -> None:
    p.end()


def diagram_percentile_clip() -> QPixmap:
    """Original distribution vs. clipped + rescaled."""
    pix, p = _make_painter()
    w, h = DIAGRAM_WIDTH, DIAGRAM_HEIGHT

    pen = QPen(QColor(100, 200, 255), 2)
    p.setPen(pen)
    y0 = h - 30
    p.scale(1, 1)

    # Original distribution (Gaussian-like)
    import numpy as np
    xs = np.linspace(0.15, 0.85, w)
    orig = y0 - 80 * np.exp(-((xs - 0.45) ** 2) / 0.01) - 20 * np.exp(-((xs - 0.6) ** 2) / 0.005)
    p.setPen(QPen(QColor(180, 200, 220), 2))
    for i in range(1, len(xs)):
        p.drawLine(int((i - 1) * w / len(xs)), int(orig[i - 1]),
                    int(i * w / len(xs)), int(orig[i]))

    # Clip lines
    clip_x1 = int(0.25 * w)
    clip_x2 = int(0.75 * w)
    p.setPen(QPen(QColor(255, 100, 100), 2, Qt.DashLine))
    p.drawLine(clip_x1, 20, clip_x1, y0)
    p.drawLine(clip_x2, 20, clip_x2, y0)

    # Labels
    p.setPen(QColor(255, 255, 255))
    p.drawText(clip_x1 - 20, y0 + 18, "LP")
    p.drawText(clip_x2 - 20, y0 + 18, "UP")
    p.drawText(10, 50, "Clipped tails")
    p.drawText(220, 140, "Rescaled range")
    _finish(p)
    return pix


def diagram_scope_shared_ref() -> QPixmap:
    """Multiple images sharing reference values."""
    pix, p = _make_painter()
    w, h = DIAGRAM_WIDTH, DIAGRAM_HEIGHT
    y0 = h - 30

    # Draw three small distributions and a horizontal line
    p.setPen(QPen(QColor(100, 200, 100), 1.5))
    for i, (mu, amp) in enumerate([(0.3, 40), (0.5, 50), (0.7, 45)]):
        cx = int((i + 1) * w / 4)
        p.drawEllipse(cx - 15, int(y0 - amp), 30, int(amp * 2))
        p.drawText(cx - 25, y0 + 18, f"Image {i + 1}")

    # Shared reference line
    p.setPen(QPen(QColor(255, 200, 100), 2, Qt.DashLine))
    ref_y = int(y0 - 45)
    p.drawLine(40, ref_y, w - 40, ref_y)
    p.drawText(int(w / 2) - 40, ref_y - 6, "Shared reference range")

    p.setPen(QColor(255, 255, 255))
    p.drawText(10, 30, "Per-group shared reference normalisation")
    _finish(p)
    return pix


def diagram_histogram_matching() -> QPixmap:
    """Source and target CDFs."""
    pix, p = _make_painter()
    import numpy as np
    xs = np.linspace(0, 1, w := DIAGRAM_WIDTH)
    y0 = DIAGRAM_HEIGHT - 30
    h = DIAGRAM_HEIGHT

    # Source CDF (steep)
    src_y = y0 - 100 * (xs ** 0.4)
    p.setPen(QPen(QColor(100, 200, 255), 2))
    for i in range(1, len(xs)):
        p.drawLine(int((i - 1) * 300 / len(xs) + 40), int(src_y[i - 1]),
                    int(i * 300 / len(xs) + 40), int(src_y[i]))
    p.drawText(45, 30, "Source CDF")

    # Target CDF (shallower)
    tgt_y = y0 - 100 * (xs ** 1.2)
    p.setPen(QPen(QColor(255, 200, 100), 2))
    for i in range(1, len(xs)):
        p.drawLine(int((i - 1) * 300 / len(xs) + 40), int(tgt_y[i - 1]),
                    int(i * 300 / len(xs) + 40), int(tgt_y[i]))
    p.drawText(45, 50, "Target CDF")

    # Arrow
    p.setPen(QPen(QColor(180, 180, 180), 1))
    mid = int(0.6 * 300 + 40)
    p.drawLine(mid, int(src_y[180]), mid + 40, int(src_y[180]))
    p.drawLine(mid + 40, int(src_y[180]), mid + 30, int(src_y[180]) - 5)
    p.drawText(mid + 5, int(src_y[180]) - 8, "match")
    _finish(p)
    return pix


def diagram_z_score() -> QPixmap:
    """Z-score center + spread."""
    pix, p = _make_painter()
    w, h = DIAGRAM_WIDTH, DIAGRAM_HEIGHT
    y0 = h - 30

    import numpy as np
    xs = np.linspace(-3, 3, w)
    gauss = y0 - 80 * np.exp(-xs * xs / 1.5)

    p.setPen(QPen(QColor(100, 200, 220), 2))
    for i in range(1, len(xs)):
        p.drawLine(int((i - 1) * w / len(xs)), int(gauss[i - 1]),
                    int(i * w / len(xs)), int(gauss[i]))

    # Center line
    center_x = int(w / 2)
    p.setPen(QPen(QColor(255, 100, 100), 2, Qt.DashLine))
    p.drawLine(center_x, 20, center_x, y0)
    p.drawText(center_x - 20, y0 + 18, "Center")

    # ±1 SD arrows
    p.setPen(QPen(QColor(255, 200, 100), 1.5))
    sd = int(w / 6)
    p.drawLine(center_x - sd, y0 - 30, center_x + sd, y0 - 30)
    p.drawText(center_x - 15, y0 - 34, "± Scale")

    p.setPen(QColor(255, 255, 255))
    p.drawText(10, 30, "Z-score normalisation")
    _finish(p)
    return pix


def diagram_reference_median() -> QPixmap:
    """Two images being scaled to a reference median."""
    pix, p = _make_painter()
    w, h = DIAGRAM_WIDTH, DIAGRAM_HEIGHT
    y0 = h - 40

    # Reference median line
    p.setPen(QPen(QColor(255, 200, 100), 2, Qt.DashLine))
    ref_y = int(y0 - 50)
    p.drawLine(40, ref_y, w - 40, ref_y)
    p.drawText(int(w / 2) - 40, ref_y - 5, "Reference median")

    # Source 1 (lower)
    p.setPen(QPen(QColor(100, 180, 255), 2))
    p.drawRect(80, ref_y + 20, 60, 15)
    p.drawText(80, ref_y + 50, "Source A (low)")

    # Source 2 (higher)
    p.drawRect(240, ref_y - 30, 60, 15)
    p.drawText(240, ref_y - 46, "Source B (high)")

    # Arrows showing scaling
    p.setPen(QPen(QColor(180, 180, 180), 1))
    p.drawLine(110, ref_y + 15, 110, ref_y + 2)
    p.drawLine(270, ref_y - 15, 270, ref_y - 2)

    p.setPen(QColor(255, 255, 255))
    p.drawText(10, 30, "Reference median scaling")
    _finish(p)
    return pix
