import math

import numpy as np
from PIL import Image

from painter.brushes import BRUSHES
from painter.strokes import Painting, Stroke


def spline(points: np.ndarray, per_segment: int = 12) -> np.ndarray:
    if len(points) < 2:
        return points
    padded = np.vstack([points[0], points, points[-1]])
    t = np.linspace(0.0, 1.0, per_segment, endpoint=False)[:, None]
    pieces = []
    for index in range(len(points) - 1):
        p0, p1, p2, p3 = padded[index : index + 4]
        pieces.append(
            0.5
            * (
                2 * p1
                + (p2 - p0) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (3 * p1 - p0 - 3 * p2 + p3) * t**3
            )
        )
    pieces.append(points[-1:])
    return np.vstack(pieces)


def path(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dense = spline(points)
    steps = np.hypot(np.diff(dense[:, 0]), np.diff(dense[:, 1]))
    return dense, np.concatenate([[0.0], np.cumsum(steps)])


def dabs(points: np.ndarray, spacing: float) -> tuple[np.ndarray, ...]:
    dense, travelled = path(points)
    total = float(travelled[-1])
    if total < 1e-6:
        return dense[:1, 0], dense[:1, 1], dense[:1, 2], np.zeros(1), np.zeros(1)
    at = np.arange(0.0, total + spacing * 0.5, spacing)
    xs = np.interp(at, travelled, dense[:, 0])
    ys = np.interp(at, travelled, dense[:, 1])
    pressures = np.clip(np.interp(at, travelled, dense[:, 2]), 0.0, 1.0)
    ahead = np.minimum(at + spacing, total)
    behind = np.maximum(at - spacing, 0.0)
    angles = np.arctan2(
        np.interp(ahead, travelled, dense[:, 1]) - np.interp(behind, travelled, dense[:, 1]),
        np.interp(ahead, travelled, dense[:, 0]) - np.interp(behind, travelled, dense[:, 0]),
    )
    return xs, ys, pressures, angles, at / total


def paint_stroke(canvas: np.ndarray, stroke: Stroke) -> None:
    brush = BRUSHES[stroke.brush]
    height, width = canvas.shape[:2]
    rng = np.random.default_rng(stroke.seed)
    radius = stroke.radius * width
    points = np.array(stroke.points, dtype=np.float64) * (width, height, 1.0)
    xs, ys, pressures, angles, progress = dabs(points, max(1.0, brush.spacing * radius))
    count = max(brush.bristles, 1)
    streaks = 1.0 - brush.bristle_depth * rng.random(count)
    reach = 0.35 + 0.65 * rng.random(count)
    color = np.array(stroke.color, dtype=np.float64)
    carried = None
    for x, y, pressure, angle, done in zip(xs, ys, pressures, angles, progress, strict=True):
        r = radius * (1.0 - brush.size_by_pressure * (1.0 - pressure))
        if r < 0.3:
            continue
        flow = brush.flow * (1.0 - brush.flow_by_pressure * (1.0 - pressure))
        x0 = max(0, math.floor(x - r - 1))
        x1 = min(width, math.ceil(x + r + 2))
        y0 = max(0, math.floor(y - r - 1))
        y1 = min(height, math.ceil(y + r + 2))
        if x0 >= x1 or y0 >= y1:
            continue
        dx, dy = np.meshgrid(np.arange(x0, x1) + 0.5 - x, np.arange(y0, y1) + 0.5 - y)
        cos, sin = math.cos(angle), math.sin(angle)
        u = dx * cos + dy * sin
        v = dy * cos - dx * sin
        distance = np.hypot(u / (r * brush.along), v / r)
        edge = max(1.0 - brush.hardness, 1.5 / r)
        mask = np.clip((1.0 - distance) / edge, 0.0, 1.0)
        if brush.bristles:
            index = np.clip(((v / r + 1.0) * 0.5 * count).astype(int), 0, count - 1)
            mask = mask * streaks[index]
            if brush.dryness:
                mask = mask * np.clip(1.0 - brush.dryness * done / reach[index], 0.0, 1.0)
        patch = canvas[y0:y1, x0:x1]
        paint = color
        if brush.smudge:
            weight = float(mask.sum())
            if weight > 0.0:
                under = (patch * mask[..., None]).sum(axis=(0, 1)) / weight
                carried = under if carried is None else 0.6 * carried + 0.4 * under
                paint = color * (1.0 - brush.smudge) + carried * brush.smudge
        patch += ((paint - patch) * (mask * flow)[..., None]).astype(canvas.dtype)


def blank(painting: Painting, width: int) -> np.ndarray:
    height = round(width / painting.aspect)
    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:] = painting.ground
    return canvas


def render(painting: Painting, width: int) -> np.ndarray:
    canvas = blank(painting, width)
    for stroke in painting.strokes:
        paint_stroke(canvas, stroke)
    return canvas


def to_image(canvas: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


def from_image(image: Image.Image, width: int, height: int) -> np.ndarray:
    resized = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float32) / 255.0
