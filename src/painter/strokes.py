import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

Color = tuple[float, float, float]
Point = tuple[float, float, float]


@dataclass(frozen=True)
class Stroke:
    brush: str
    radius: float
    color: Color
    points: tuple[Point, ...]
    seed: int = 0
    region: str = ""


@dataclass(frozen=True)
class Painting:
    aspect: float
    ground: Color
    strokes: tuple[Stroke, ...]


def _round(value: float) -> float:
    return round(float(value), 4)


def _tapered(points: Sequence[Sequence[float]]) -> tuple[Point, ...]:
    last = max(len(points) - 1, 1)
    out = []
    for index, point in enumerate(points):
        if len(point) >= 3:
            pressure = point[2]
        else:
            pressure = 0.45 + 0.55 * math.sin(math.pi * (0.15 + 0.7 * index / last))
        out.append((_round(point[0]), _round(point[1]), _round(pressure)))
    return tuple(out)


class Sketch:
    def __init__(self, aspect: float, ground: Sequence[float]) -> None:
        self.aspect = aspect
        self.ground: Color = (_round(ground[0]), _round(ground[1]), _round(ground[2]))
        self._strokes: list[Stroke] = []

    def stroke(
        self,
        brush: str,
        radius: float,
        color: Sequence[float],
        points: Sequence[Sequence[float]],
        region: str = "",
    ) -> Stroke:
        made = Stroke(
            brush=brush,
            radius=_round(radius),
            color=(_round(color[0]), _round(color[1]), _round(color[2])),
            points=_tapered(points),
            seed=len(self._strokes) + 1,
            region=region,
        )
        self._strokes.append(made)
        return made

    def painting(self) -> Painting:
        return Painting(aspect=self.aspect, ground=self.ground, strokes=tuple(self._strokes))


def save(painting: Painting, path: Path) -> None:
    data = {
        "aspect": painting.aspect,
        "ground": list(painting.ground),
        "strokes": [
            {
                "brush": stroke.brush,
                "radius": stroke.radius,
                "color": list(stroke.color),
                "points": [list(point) for point in stroke.points],
                "seed": stroke.seed,
                "region": stroke.region,
            }
            for stroke in painting.strokes
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")))


def load(path: Path) -> Painting:
    data = json.loads(path.read_text())
    return Painting(
        aspect=data["aspect"],
        ground=tuple(data["ground"]),
        strokes=tuple(
            Stroke(
                brush=item["brush"],
                radius=item["radius"],
                color=tuple(item["color"]),
                points=tuple(tuple(point) for point in item["points"]),
                seed=item["seed"],
                region=item["region"],
            )
            for item in data["strokes"]
        ),
    )
