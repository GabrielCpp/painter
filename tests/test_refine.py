import math
from itertools import pairwise

import numpy as np

from painter.engine import render
from painter.refine import refine, soft_render
from painter.strokes import Painting, Sketch, Stroke

WIDTH = 96
GROUND = (0.5, 0.5, 0.5)


def _one_of_each() -> Painting:
    sketch = Sketch(16 / 9, GROUND)
    rows = [
        ("wash", 0.06),
        ("flat_bristle", 0.04),
        ("round", 0.04),
        ("dry_brush", 0.04),
        ("liner", 0.015),
    ]
    for index, (brush, radius) in enumerate(rows):
        y = 0.12 + 0.19 * index
        path = [(0.15, y), (0.4, y + 0.03), (0.6, y - 0.03), (0.85, y)]
        sketch.stroke(brush, radius, (0.9, 0.2, 0.1), path)
    return sketch.painting()


def _single(
    color: tuple[float, float, float], path: list[tuple[float, float]], radius: float = 0.06
) -> Painting:
    sketch = Sketch(1.0, GROUND)
    sketch.stroke("round", radius, color, path)
    return sketch.painting()


def _run(stroke: Stroke) -> float:
    points = [(x * WIDTH, y * WIDTH) for x, y, _ in stroke.points]
    return sum(math.dist(a, b) for a, b in pairwise(points)) / (stroke.radius * WIDTH)


def test_the_soft_render_sits_close_to_the_brush_engine():
    painting = _one_of_each()
    exact = render(painting, 192)
    bare = np.full_like(exact, 0.5)

    soft = soft_render(painting, 192)

    assert np.abs(soft - exact).mean() < 0.15 * np.abs(bare - exact).mean()


def test_a_misplaced_stroke_moves_onto_its_target():
    wanted = render(_single((0.9, 0.1, 0.1), [(0.5, 0.3), (0.5, 0.7)]), WIDTH)
    start = _single((0.6, 0.3, 0.3), [(0.44, 0.3), (0.44, 0.7)])

    refined = refine(wanted, start, steps=150)

    before = np.abs(render(start, WIDTH) - wanted).mean()
    after = np.abs(render(refined, WIDTH) - wanted).mean()
    assert after < 0.3 * before
    assert abs(np.mean([x for x, _, _ in refined.strokes[0].points]) - 0.5) < 0.02


def _sharpest_turn(stroke: Stroke) -> float:
    legs = [(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(stroke.points)]
    headings = [math.atan2(dy, dx) for dx, dy in legs]
    return max(abs(math.remainder(b - a, math.tau)) for a, b in pairwise(headings))


def test_a_stroke_neither_shrinks_into_a_dab_nor_folds_into_a_scribble():
    wanted = render(_single((0.9, 0.1, 0.1), [(0.49, 0.5), (0.51, 0.5)], 0.11), WIDTH)
    start = _single((0.9, 0.1, 0.1), [(0.35, 0.5), (0.65, 0.5)])

    refined = refine(wanted, start, steps=150)

    assert _run(start.strokes[0]) > 4.9
    assert _run(refined.strokes[0]) >= 3.95
    assert _sharpest_turn(refined.strokes[0]) <= math.radians(46)
