from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap

DIAGRAM_WIDTH = 480
DIAGRAM_HEIGHT = 160
PANEL_W = 140
PANEL_H = 120


def _rounded_rect(painter: QPainter, x: int, y: int, w: int, h: int, r: int) -> None:
    painter.drawRoundedRect(x, y, w, h, r, r)


def _label(painter: QPainter, text: str, x: int, y: int, w: int, font_size: int = 9) -> None:
    painter.save()
    f = painter.font()
    f.setPointSize(font_size)
    painter.setFont(f)
    painter.drawText(x, y, w, 18, Qt.AlignCenter, text)
    painter.restore()


def _draw_axons(painter: QPainter, cx: int, cy: int, scale: float = 1.0) -> None:
    """Draw bright thin axons on a dark panel."""
    pen = QPen(QColor(220, 200, 120), max(1, int(2 * scale)))
    painter.setPen(pen)
    for offset, length, angle in [(0, 35, 0), (-8, 25, 15), (6, 20, -10)]:
        ox = int(offset * scale)
        painter.save()
        painter.translate(cx + ox, cy)
        painter.rotate(angle)
        painter.drawLine(0, 0, int(length * scale), 0)
        painter.restore()


def _draw_broad_bg(painter: QPainter, x: int, y: int, w: int, h: int,
                   brightness: int = 80) -> None:
    """Fill panel with a gradient to simulate broad background."""
    for row in range(h // 2):
        v = brightness - int(row * 0.6)
        painter.setPen(QColor(v, v, v))
        painter.drawLine(x, y + row, x + w - 1, y + row)
    for row in range(h // 2, h):
        v = brightness - int((h - 1 - row) * 0.6)
        painter.setPen(QColor(v, v, v))
        painter.drawLine(x, y + row, x + w - 1, y + row)


# ---------------------------------------------------------------------------
# Public diagram generators
# ---------------------------------------------------------------------------


def diagram_original_minus_bg() -> QPixmap:
    """Original − Background = Corrected"""
    pix = QPixmap(DIAGRAM_WIDTH, DIAGRAM_HEIGHT)
    pix.fill(QColor(30, 30, 40))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    mid_y = DIAGRAM_HEIGHT // 2
    spacing = 12
    pw = PANEL_W
    ph = PANEL_H

    # Original panel
    ox, oy = spacing, mid_y - ph // 2
    _draw_broad_bg(painter, ox, oy, pw, ph, 100)
    _draw_axons(painter, ox + pw // 2, oy + ph // 2, 1.0)
    painter.setPen(QPen(QColor(255, 255, 255), 1))
    _rounded_rect(painter, ox, oy, pw, ph, 4)
    _label(painter, "Original", ox, oy + ph + 2, pw)

    # Minus sign
    sx = ox + pw + 12
    sig = QFont()
    sig.setPointSize(18)
    sig.setBold(True)
    painter.setFont(sig)
    painter.setPen(QColor(200, 200, 220))
    painter.drawText(sx, mid_y - 20, 24, 40, Qt.AlignCenter, "−")

    # Background panel
    bx = sx + 30
    _draw_broad_bg(painter, bx, oy, pw, ph, 100)
    painter.setPen(QPen(QColor(180, 180, 160), 1))
    _rounded_rect(painter, bx, oy, pw, ph, 4)
    _label(painter, "Background", bx, oy + ph + 2, pw, 8)

    # Equals sign
    ex = bx + pw + 12
    painter.setFont(sig)
    painter.setPen(QColor(200, 200, 220))
    painter.drawText(ex, mid_y - 20, 24, 40, Qt.AlignCenter, "=")

    # Corrected panel
    cx = ex + 30
    _draw_broad_bg(painter, cx, oy, pw, ph, 40)
    _draw_axons(painter, cx + pw // 2, oy + ph // 2, 1.0)
    painter.setPen(QPen(QColor(100, 220, 140), 1))
    _rounded_rect(painter, cx, oy, pw, ph, 4)
    _label(painter, "Corrected", cx, oy + ph + 2, pw)

    painter.end()
    return pix


def diagram_radius_comparison() -> QPixmap:
    """Too small / Appropriate / Too large, side by side."""
    pix = QPixmap(DIAGRAM_WIDTH, 180)
    pix.fill(QColor(30, 30, 40))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    panel_w = 140
    panel_h = 110
    gap = 16
    start_x = 12
    mid_y = 90

    scenarios = [
        ("Too small", 3, 5, QColor(220, 120, 120)),
        ("Appropriate", 1.5, 12, QColor(140, 220, 140)),
        ("Too large", 0.5, 30, QColor(200, 200, 140)),
    ]

    for i, (label, axon_alpha, radius, color) in enumerate(scenarios):
        x = start_x + i * (panel_w + gap)
        y = mid_y - panel_h // 2

        # Background gradient (broad)
        _draw_broad_bg(painter, x, y, panel_w, panel_h, 90)

        # Axons
        pen = QPen(QColor(220, 200, 120), max(1, int(2.5 * axon_alpha)))
        painter.setPen(pen)
        painter.save()
        painter.translate(x + panel_w // 2, y + panel_h // 2)
        for oxx, length, angle in [(0, 30, 0), (-6, 20, 12), (5, 16, -8)]:
            fact = axon_alpha
            painter.drawLine(0, 0, int(length * fact * 0.5), 0)
            painter.translate(int(length * fact * 0.3), 0)
        painter.restore()

        painter.setPen(QPen(color, 2))
        _rounded_rect(painter, x, y, panel_w, panel_h, 4)
        _label(painter, label, x, y + panel_h + 2, panel_w)
        _label(painter, f"r={radius}px", x, y + panel_h + 16, panel_w, 8)

    painter.end()
    return pix


def diagram_gaussian_correction() -> QPixmap:
    """Original → Blur (background) → Corrected"""
    pix = QPixmap(DIAGRAM_WIDTH, DIAGRAM_HEIGHT)
    pix.fill(QColor(30, 30, 40))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    mid_y = DIAGRAM_HEIGHT // 2
    pw = 130
    ph = 110

    # Original with smooth left→right gradient
    ox, oy = 15, mid_y - ph // 2
    for col in range(pw):
        v = 40 + int(col * 0.5)
        painter.setPen(QColor(v, v, v))
        painter.drawLine(ox + col, oy, ox + col, oy + ph - 1)
    _draw_axons(painter, ox + pw // 3, oy + ph // 2, 0.8)
    _draw_axons(painter, ox + pw * 2 // 3, oy + ph // 2, 0.8)
    painter.setPen(QPen(QColor(255, 255, 255), 1))
    _rounded_rect(painter, ox, oy, pw, ph, 4)
    _label(painter, "Original\n(gradient)", ox, oy + ph + 2, pw, 8)

    # Arrow
    arr_font = QFont()
    arr_font.setPointSize(16)
    painter.setFont(arr_font)
    painter.setPen(QColor(200, 200, 220))
    ax = ox + pw + 8
    painter.drawText(ax, mid_y - 20, 20, 40, Qt.AlignCenter, "→")

    # Blurred background
    bx = ax + 24
    for col in range(pw):
        v = 55 + int(col * 0.3)
        painter.setPen(QColor(v, v, v))
        painter.drawLine(bx + col, oy, bx + col, oy + ph - 1)
    painter.setPen(QPen(QColor(180, 180, 160), 1))
    _rounded_rect(painter, bx, oy, pw, ph, 4)
    _label(painter, "Blur\n(background)", bx, oy + ph + 2, pw, 8)

    # Arrow
    arr2x = bx + pw + 8
    painter.drawText(arr2x, mid_y - 20, 20, 40, Qt.AlignCenter, "→")

    # Corrected
    cx = arr2x + 24
    for col in range(pw):
        v = 20 + int(col * 0.1)
        painter.setPen(QColor(v, v, v))
        painter.drawLine(cx + col, oy, cx + col, oy + ph - 1)
    _draw_axons(painter, cx + pw // 3, oy + ph // 2, 0.8)
    _draw_axons(painter, cx + pw * 2 // 3, oy + ph // 2, 0.8)
    painter.setPen(QPen(QColor(100, 220, 140), 1))
    _rounded_rect(painter, cx, oy, pw, ph, 4)
    _label(painter, "Corrected", cx, oy + ph + 2, pw)

    painter.end()
    return pix


def diagram_histogram_percentile() -> QPixmap:
    """Histogram with background peak and percentile marker."""
    pix = QPixmap(DIAGRAM_WIDTH, DIAGRAM_HEIGHT)
    pix.fill(QColor(30, 30, 40))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    w, h = DIAGRAM_WIDTH - 60, 110
    ox, oy = 30, 25

    # Axes
    painter.setPen(QPen(QColor(180, 180, 180), 1))
    painter.drawLine(ox, oy + h, ox + w, oy + h)
    painter.drawLine(ox, oy, ox, oy + h)

    # Background distribution (tall, narrow)
    bg_vals = [2, 8, 20, 40, 65, 80, 80, 65, 40, 20, 8, 2]
    n = len(bg_vals)
    bw = w // n
    painter.setBrush(QBrush(QColor(80, 120, 200, 160)))
    painter.setPen(QPen(QColor(80, 120, 200), 1))
    for i, v in enumerate(bg_vals):
        bar_h = int(v * h / 80)
        painter.drawRect(ox + i * bw, oy + h - bar_h, bw - 2, bar_h)

    # Signal distribution (small, to the right)
    sig_vals = [5, 15, 30, 40, 30, 15, 5]
    sig_start = int(n * 0.6)
    painter.setBrush(QBrush(QColor(200, 120, 80, 160)))
    painter.setPen(QPen(QColor(200, 120, 80), 1))
    for i, v in enumerate(sig_vals):
        bar_h = int(v * h / 40)
        painter.drawRect(ox + (sig_start + i) * bw, oy + h - bar_h, bw - 2, bar_h)

    # Percentile marker
    perc_x = ox + int(n * 0.25) * bw
    painter.setPen(QPen(QColor(255, 200, 80), 2, Qt.DashLine))
    painter.drawLine(perc_x, oy, perc_x, oy + h)
    _label(painter, "10th %ile", perc_x - 20, oy - 18, 50, 8)

    # Labels
    _label(painter, "Background", ox + 20, oy + h + 4, 80, 8)
    _label(painter, "Signal", ox + sig_start * bw, oy + h + 4, 60, 8)

    painter.end()
    return pix


def diagram_clip_negative() -> QPixmap:
    """Numeric example: original − bg = unclipped → clipped."""
    pix = QPixmap(DIAGRAM_WIDTH, DIAGRAM_HEIGHT)
    pix.fill(QColor(30, 30, 40))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    f = QFont("Consolas", 14)
    f.setBold(True)
    painter.setFont(f)
    painter.setPen(QColor(220, 220, 220))

    lines = [
        ("Original pixel:", "80", QColor(180, 200, 255)),
        ("Estimated bg:",   "100", QColor(200, 180, 160)),
        ("────────────────", "────", QColor(100, 100, 100)),
        ("Unclipped:",      "-20", QColor(255, 180, 100)),
        ("Clipped:",         "0", QColor(120, 220, 140)),
    ]

    line_h = 24
    start_y = (DIAGRAM_HEIGHT - len(lines) * line_h) // 2

    for i, (label, val, color) in enumerate(lines):
        painter.setPen(QColor(200, 200, 200))
        painter.drawText(60, start_y + i * line_h, 200, line_h, Qt.AlignLeft, label)
        painter.setPen(color)
        painter.drawText(220, start_y + i * line_h, 100, line_h, Qt.AlignRight, val)

    painter.end()
    return pix


def diagram_none_correction() -> QPixmap:
    """Dark background with bright axons — no correction needed."""
    pix = QPixmap(DIAGRAM_WIDTH // 2 + 40, DIAGRAM_HEIGHT)
    pix.fill(QColor(30, 30, 40))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    pw, ph = 160, 120
    mid_y = DIAGRAM_HEIGHT // 2
    ox, oy = (pix.width() - pw) // 2, mid_y - ph // 2

    # Uniform dark background
    painter.setBrush(QBrush(QColor(25, 25, 35)))
    painter.setPen(QPen(QColor(150, 150, 150), 1))
    painter.drawRect(ox, oy, pw, ph)

    for offset, length, angle in [(0, 40, 0), (-12, 30, 18), (10, 25, -12), (-4, 35, 6)]:
        pen = QPen(QColor(240, 220, 140), 3)
        painter.setPen(pen)
        painter.save()
        painter.translate(ox + pw // 2 + offset, oy + ph // 2)
        painter.rotate(angle)
        painter.drawLine(0, 0, int(length * 0.8), 0)
        painter.restore()

    _label(painter, "Low, uniform bg", ox, oy + ph + 2, pw, 9)
    _label(painter, "bright axons visible", ox, oy + ph + 16, pw, 8)

    painter.end()
    return pix


def diagram_gaussian_sigma_comparison() -> QPixmap:
    """Small / Medium / Large sigma side by side."""
    pix = QPixmap(DIAGRAM_WIDTH, 170)
    pix.fill(QColor(30, 30, 40))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    pw, ph = 140, 110
    gap = 16
    start_x = 12
    mid_y = 85

    sigmas = [
        ("Sigma = 2", 0.8, QColor(220, 120, 120)),
        ("Sigma = 15", 1.5, QColor(140, 220, 140)),
        ("Sigma = 30", 0.4, QColor(200, 200, 140)),
    ]

    for i, (label, axon_fade, color) in enumerate(sigmas):
        x = start_x + i * (pw + gap)
        y = mid_y - ph // 2

        # Smooth gradient
        for col in range(pw):
            v = 40 + int(col * 0.6)
            painter.setPen(QColor(v, v, v))
            painter.drawLine(x + col, y, x + col, y + ph - 1)

        # Axons (more visible = higher fade factor)
        pen = QPen(QColor(220, 200, 120), max(1, int(2 * axon_fade)))
        painter.setPen(pen)
        painter.save()
        painter.translate(x + pw // 2, y + ph // 2)
        painter.drawLine(0, 0, int(25 * axon_fade * 0.4), 0)
        painter.translate(int(12 * axon_fade * 0.3), 0)
        painter.drawLine(0, 0, int(18 * axon_fade * 0.4), 0)
        painter.restore()

        painter.setPen(QPen(color, 2))
        _rounded_rect(painter, x, y, pw, ph, 4)
        _label(painter, label, x, y + ph + 2, pw, 9)
        effect = "follows axons" if i == 0 else ("good" if i == 1 else "too smooth")
        _label(painter, effect, x, y + ph + 16, pw, 8)

    painter.end()
    return pix
