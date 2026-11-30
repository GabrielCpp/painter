import math
from collections.abc import Callable, Sequence

import numpy as np

from painter.strokes import Color, Sketch

Polygon = Sequence[tuple[float, float]]
Shade = Callable[[float, float], Color]


def mix(first: Sequence[float], second: Sequence[float], amount: float) -> Color:
    t = min(max(amount, 0.0), 1.0)
    return (
        first[0] + (second[0] - first[0]) * t,
        first[1] + (second[1] - first[1]) * t,
        first[2] + (second[2] - first[2]) * t,
    )


def vary(color: Sequence[float], rng: np.random.Generator, amount: float) -> Color:
    value = (rng.random() - 0.5) * 2.0 * amount
    hue = (rng.random(3) - 0.5) * amount
    return (
        min(max(color[0] + value + hue[0], 0.0), 1.0),
        min(max(color[1] + value + hue[1], 0.0), 1.0),
        min(max(color[2] + value + hue[2], 0.0), 1.0),
    )


def inside(polygon: Polygon, x: float, y: float) -> bool:
    hit = False
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[index - 1]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def hatch(
    sketch: Sketch,
    polygon: Polygon,
    *,
    angle: float,
    brush: str,
    radius: float,
    shade: Shade,
    rng: np.random.Generator,
    region: str,
    gap: float = 1.2,
    length: float = 0.25,
    wobble: float = 0.4,
    variation: float = 0.03,
) -> None:
    aspect = sketch.aspect
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    turned = [(x * aspect * cos + y * sin, y * cos - x * aspect * sin) for x, y in polygon]
    step = gap * radius * aspect
    low = min(v for _, v in turned)
    high = max(v for _, v in turned)
    made = []
    v = low + step * 0.5
    while v < high:
        crossings = sorted(
            u1 + (v - v1) * (u2 - u1) / (v2 - v1)
            for (u1, v1), (u2, v2) in zip(turned, [*turned[1:], turned[0]], strict=True)
            if (v1 > v) != (v2 > v)
        )
        for start, stop in zip(crossings[::2], crossings[1::2], strict=False):
            u = start
            while u < stop:
                end = min(u + length * (0.6 + 0.8 * rng.random()), stop)
                points = []
                for t in (0.0, 0.33, 0.66, 1.0):
                    uu = u + (end - u) * t
                    vv = v + wobble * step * (rng.random() - 0.5)
                    points.append(((uu * cos - vv * sin) / aspect, uu * sin + vv * cos))
                middle = points[1]
                made.append((vary(shade(middle[0], middle[1]), rng, variation), points))
                if end >= stop:
                    break
                u = end - step * 0.5
        v += step
    for index in rng.permutation(len(made)):
        color, points = made[index]
        sketch.stroke(brush, radius, color, points, region)


def scatter(
    sketch: Sketch,
    polygon: Polygon,
    *,
    count: int,
    direction: Callable[[float, float], float],
    brush: str,
    radius: float,
    shade: Shade,
    rng: np.random.Generator,
    region: str,
    length: float = 0.06,
    variation: float = 0.04,
) -> None:
    aspect = sketch.aspect
    xs = [x for x, _ in polygon]
    ys = [y for _, y in polygon]
    placed = 0
    while placed < count:
        x = min(xs) + (max(xs) - min(xs)) * rng.random()
        y = min(ys) + (max(ys) - min(ys)) * rng.random()
        if not inside(polygon, x, y):
            continue
        placed += 1
        angle = math.radians(direction(x, y) + (rng.random() - 0.5) * 16.0)
        reach = length * (0.6 + 0.8 * rng.random()) * 0.5
        dx, dy = math.cos(angle) * reach / aspect, math.sin(angle) * reach
        bend = (rng.random() - 0.5) * reach * 0.3
        points = [
            (x - dx, y - dy),
            (x - dy * bend / reach / aspect, y + dx * aspect * bend / reach),
            (x + dx, y + dy),
        ]
        sketch.stroke(brush, radius, vary(shade(x, y), rng, variation), points, region)
