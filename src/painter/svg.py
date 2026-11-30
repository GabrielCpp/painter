import math

import numpy as np

from painter.brushes import BRUSHES, Brush
from painter.engine import dabs
from painter.strokes import Color, Painting, Stroke

SAMPLE_EVERY = 1.5


def _number(value: float) -> str:
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def _pair(point: np.ndarray) -> str:
    return f"{_number(point[0])} {_number(point[1])}"


def _hex(color: Color) -> str:
    return "#" + "".join(f"{round(min(max(part, 0.0), 1.0) * 255):02x}" for part in color)


def _curve(points: np.ndarray) -> str:
    if len(points) < 2:
        return ""
    if len(points) == 2:
        return f"L{_pair(points[1])}"
    padded = np.vstack([points[0], points, points[-1]])
    parts = []
    for index in range(len(points) - 1):
        p0, p1, p2, p3 = padded[index : index + 4]
        parts.append(f"C{_pair(p1 + (p2 - p0) / 6)} {_pair(p2 - (p3 - p1) / 6)} {_pair(p2)}")
    return "".join(parts)


def _cap(brush: Brush, radius: float, angle: float, end: np.ndarray) -> str:
    turn = _number(math.degrees(angle))
    return f"A{_number(brush.along * radius)} {_number(radius)} {turn} 0 0 {_pair(end)}"


def opacity(brush: Brush, pressure: float, overlap: float) -> float:
    body = 1.0 - (1.0 - brush.hardness) / 2
    if brush.bristles:
        body *= (1.0 - brush.bristle_depth / 2) * (1.0 - 0.7 * brush.dryness)
    dab = brush.flow * (1.0 - brush.flow_by_pressure * (1.0 - pressure)) * body
    return 1.0 - (1.0 - dab) ** overlap


def outline(stroke: Stroke, width: int, height: int) -> tuple[str, float] | None:
    brush = BRUSHES[stroke.brush]
    radius = stroke.radius * width
    spacing = max(1.0, brush.spacing * radius)
    points = np.array(stroke.points, dtype=np.float64) * (width, height, 1.0)
    xs, ys, pressures, angles, _ = dabs(points, spacing)
    radii = radius * (1.0 - brush.size_by_pressure * (1.0 - pressures))
    kept = np.flatnonzero(radii >= 0.3)
    if not len(kept):
        return None
    stride = max(1, round(SAMPLE_EVERY * radius / spacing))
    picked = kept[sorted({*range(0, len(kept), stride), len(kept) - 1})]
    centres = np.column_stack([xs[picked], ys[picked]])
    across = np.column_stack([-np.sin(angles[picked]), np.cos(angles[picked])])
    reach = across * radii[picked, None]
    left, right = centres + reach, centres - reach
    path = (
        f"M{_pair(left[0])}"
        + _curve(left)
        + _cap(brush, radii[picked[-1]], angles[picked[-1]], right[-1])
        + _curve(right[::-1])
        + _cap(brush, radii[picked[0]], angles[picked[0]], left[0])
        + "Z"
    )
    overlap = min(len(kept), 2.0 * brush.along * radius / spacing)
    return path, opacity(brush, float(pressures[kept].mean()), overlap)


def to_svg(painting: Painting, width: int) -> str:
    height = round(width / painting.aspect)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
        f'<path fill="{_hex(painting.ground)}" d="M0 0H{width}V{height}H0Z"/>',
    ]
    for stroke in painting.strokes:
        drawn = outline(stroke, width, height)
        if drawn is None:
            continue
        path, alpha = drawn
        faded = f' fill-opacity="{alpha:.2f}"' if alpha < 0.995 else ""
        lines.append(f'<path fill="{_hex(stroke.color)}"{faded} d="{path}"/>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"
