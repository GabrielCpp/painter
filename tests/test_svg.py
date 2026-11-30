import re
from xml.etree import ElementTree

from painter.brushes import BRUSHES
from painter.strokes import Sketch
from painter.svg import opacity, to_svg

WIDTH = 400
SIZES = {"M": 2, "L": 2, "C": 6, "A": 7, "Z": 0}


def _sketch() -> Sketch:
    sketch = Sketch(aspect=2.0, ground=(1.0, 1.0, 1.0))
    sketch.stroke("round", 0.02, (0.8, 0.1, 0.1), [(0.2, 0.3), (0.4, 0.5), (0.6, 0.3)])
    sketch.stroke("flat_bristle", 0.03, (0.1, 0.1, 0.8), [(0.3, 0.8), (0.7, 0.7)])
    sketch.stroke("liner", 0.004, (0.0, 0.0, 0.0), [(0.5, 0.5), (0.5005, 0.5)])
    return sketch


def _paths(document: str) -> list[ElementTree.Element]:
    return list(ElementTree.fromstring(document))


def _corners(path: str) -> list[tuple[float, float]]:
    tokens = re.findall(r"[MLCAZ]|-?\d+\.?\d*", path)
    found = []
    index = 0
    while index < len(tokens):
        size = SIZES[tokens[index]]
        numbers = [float(token) for token in tokens[index + 1 : index + 1 + size]]
        if size:
            found.append((numbers[-2], numbers[-1]))
        index += 1 + size
    return found


def test_the_document_holds_one_path_for_the_ground_and_one_per_stroke():
    painting = _sketch().painting()

    drawn = _paths(to_svg(painting, WIDTH))

    assert [element.tag for element in drawn] == ["{http://www.w3.org/2000/svg}path"] * 4
    assert drawn[0].get("fill") == "#ffffff"
    assert [element.get("fill") for element in drawn[1:]] == ["#cc1a1a", "#1a1acc", "#000000"]


def test_each_outline_wraps_its_stroke_and_stays_within_the_brush_radius():
    painting = _sketch().painting()

    drawn = _paths(to_svg(painting, WIDTH))[1:]

    for stroke, element in zip(painting.strokes, drawn, strict=True):
        corners = _corners(element.get("d"))
        columns = [x for x, _ in corners]
        rows = [y for _, y in corners]
        radius = stroke.radius * WIDTH
        xs = [point[0] * WIDTH for point in stroke.points]
        ys = [point[1] * WIDTH / 2 for point in stroke.points]
        assert min(columns) >= min(xs) - radius - 0.1
        assert max(columns) <= max(xs) + radius + 0.1
        assert min(rows) >= min(ys) - radius - 0.1
        assert max(rows) <= max(ys) + radius + 0.1
        span = max(max(columns) - min(columns), max(rows) - min(rows))
        assert span >= max(max(xs) - min(xs), max(ys) - min(ys)) - 1.0
        assert span >= radius * 0.3


def test_a_thin_wash_stays_more_transparent_than_a_liner():
    wash = opacity(BRUSHES["wash"], 0.8, 6.0)
    liner = opacity(BRUSHES["liner"], 0.8, 6.0)

    assert 0.1 < wash < 0.7
    assert liner > 0.95
    assert opacity(BRUSHES["round"], 0.8, 1.0) < opacity(BRUSHES["round"], 0.8, 8.0)
