import numpy as np

from painter import strokes
from painter.brushes import BRUSHES
from painter.engine import render
from painter.strokes import Sketch


def _sample() -> strokes.Painting:
    sketch = Sketch(aspect=2.0, ground=(1.0, 1.0, 1.0))
    for row, name in enumerate(BRUSHES):
        y = 0.1 + 0.18 * row
        sketch.stroke(name, 0.03, (0.123456, 0.3, 0.6), [(0.1, y), (0.4, y + 0.05), (0.9, y)])
    return sketch.painting()


def test_a_stroke_leaves_paint_on_its_path_and_none_far_from_it():
    sketch = Sketch(aspect=2.0, ground=(1.0, 1.0, 1.0))
    sketch.stroke("liner", 0.02, (0.0, 0.0, 0.0), [(0.2, 0.5, 1.0), (0.8, 0.5, 1.0)])

    canvas = render(sketch.painting(), 200)

    assert canvas[50, 100].max() < 0.2
    assert np.array_equal(canvas[10], np.ones((200, 3), dtype=np.float32))
    assert np.array_equal(canvas[90], np.ones((200, 3), dtype=np.float32))
    assert np.array_equal(canvas[:, 20], np.ones((100, 3), dtype=np.float32))


def test_a_saved_painting_replays_to_the_same_pixels(tmp_path):
    painting = _sample()
    path = tmp_path / "sample.strokes.json"

    strokes.save(painting, path)
    replayed = strokes.load(path)

    assert replayed == painting
    assert np.array_equal(render(replayed, 300), render(painting, 300))


def test_every_brush_leaves_a_different_mark():
    marks = []
    for name in BRUSHES:
        sketch = Sketch(aspect=2.0, ground=(1.0, 1.0, 1.0))
        sketch.stroke(name, 0.04, (0.0, 0.0, 0.0), [(0.1, 0.5), (0.5, 0.4), (0.9, 0.5)])
        marks.append(render(sketch.painting(), 300))

    for first in range(len(marks)):
        for second in range(first + 1, len(marks)):
            assert not np.array_equal(marks[first], marks[second])
