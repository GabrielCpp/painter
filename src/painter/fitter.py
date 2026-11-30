import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from painter.engine import from_image, paint_stroke, to_image
from painter.marks import vary
from painter.strokes import Painting, Sketch

EDGE_STRENGTH = 0.05
MIN_STEPS = 4
COLOR_DRIFT = 0.35
COVER = 12
WIDEST = 0.2
FINEST = 0.002
LADDER = (
    ("wash", 0.3, 0.0, 1.0),
    ("round", 0.25, 0.03, 2.0),
    ("flat_bristle", 0.2, 0.03, 3.0),
    ("round", 0.15, 0.03, 3.0),
    ("liner", 0.1, 0.04, 3.0),
)
WHOLE = (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),)


@dataclass(frozen=True)
class Pass:
    brush: str
    radius: float
    length: float
    threshold: float
    flow: dict = field(default_factory=dict)
    gap: float = 1.0
    variation: float = 0.02
    share: float = 1.0


@dataclass(frozen=True)
class Region:
    name: str
    polygons: tuple[tuple[tuple[float, float], ...], ...]
    passes: tuple[Pass, ...]
    flow: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    ground: tuple[float, float, float]
    regions: tuple[Region, ...]
    strokes: int | None = None


def load_plan(path: Path) -> Plan:
    data = json.loads(path.read_text())
    return Plan(
        ground=tuple(data["ground"]),
        regions=tuple(
            Region(
                name=region["name"],
                polygons=tuple(
                    tuple((x, y) for x, y in polygon) for polygon in region["polygons"]
                ),
                passes=tuple(Pass(**item) for item in region["passes"]),
                flow=region.get("flow", {}),
            )
            for region in data["regions"]
        ),
        strokes=data.get("strokes"),
    )


def plain_plan(reference: Image.Image, strokes: int) -> Plan:
    aspect = reference.width / reference.height
    coarsest = min(math.sqrt(COVER / (strokes * aspect)), WIDEST)
    passes = tuple(
        Pass(brush, round(coarsest / 2**level, 4), length, threshold, share=share)
        for level, (brush, length, threshold, share) in enumerate(LADDER)
        if level == 0 or coarsest / 2**level >= FINEST
    )
    mean = from_image(reference, 64, 64).mean(axis=(0, 1))
    red, green, blue = (float(channel) for channel in mean)
    whole = Region("whole", WHOLE, passes, {"mode": "contour"})
    return Plan(ground=(red, green, blue), regions=(whole,), strokes=strokes)


def mask(region: Region, width: int, height: int) -> np.ndarray:
    image = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for polygon in region.polygons:
        draw.polygon([(x * width, y * height) for x, y in polygon], fill=1)
    return np.asarray(image, dtype=bool)


def blur(picture: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.3:
        return picture
    blurred = to_image(picture).filter(ImageFilter.GaussianBlur(sigma))
    return np.asarray(blurred, dtype=np.float32) / 255.0


class Flow:
    def __init__(self, spec: dict, target: np.ndarray) -> None:
        height, width = target.shape[:2]
        self.mode = spec["mode"]
        self.edges = 1.0 if self.mode == "contour" else spec.get("edges", 0.0)
        self.gy, self.gx = np.gradient(target @ np.array([0.299, 0.587, 0.114], dtype=np.float32))
        if self.mode == "angle":
            turn = math.radians(spec["degrees"])
            self.constant = (math.cos(turn), math.sin(turn))
        elif self.mode == "radial":
            self.center = (spec["center"][0] * width, spec["center"][1] * height)
        elif self.mode == "spine":
            starts, ends = [], []
            for path in spec["paths"]:
                points = [(x * width, y * height) for x, y in path]
                starts.extend(points[:-1])
                ends.extend(points[1:])
            self.starts = np.array(starts)
            self.spans = np.array(ends) - self.starts
            self.lengths = (self.spans**2).sum(axis=1)
        elif self.mode != "contour":
            raise ValueError(f"unknown flow mode {self.mode}")

    def _base(self, x: float, y: float) -> tuple[float, float] | None:
        if self.mode == "angle":
            return self.constant
        if self.mode == "radial":
            dx, dy = x - self.center[0], y - self.center[1]
            size = math.hypot(dx, dy)
            return (dx / size, dy / size) if size > 1e-6 else None
        if self.mode == "spine":
            offset = np.array([x, y]) - self.starts
            along = np.clip((offset * self.spans).sum(axis=1) / self.lengths, 0.0, 1.0)
            gaps = ((offset - self.spans * along[:, None]) ** 2).sum(axis=1)
            nearest = int(gaps.argmin())
            size = math.sqrt(self.lengths[nearest])
            return (self.spans[nearest, 0] / size, self.spans[nearest, 1] / size)
        return None

    def at(self, x: float, y: float) -> tuple[float, float] | None:
        base = self._base(x, y)
        gx, gy = float(self.gx[int(y), int(x)]), float(self.gy[int(y), int(x)])
        strength = math.hypot(gx, gy)
        if strength < 1e-4 or self.edges == 0.0:
            return base
        contour = (-gy / strength, gx / strength)
        if base is None:
            return contour
        if contour[0] * base[0] + contour[1] * base[1] < 0.0:
            contour = (-contour[0], -contour[1])
        pull = self.edges * min(strength / EDGE_STRENGTH, 1.0)
        dx = base[0] * (1.0 - pull) + contour[0] * pull
        dy = base[1] * (1.0 - pull) + contour[1] * pull
        size = math.hypot(dx, dy)
        return (dx / size, dy / size) if size > 1e-6 else base


def _starts(error: np.ndarray, inside: np.ndarray, cell: int, threshold: float):
    height, width = error.shape
    found = []
    for top in range(0, height, cell):
        for left in range(0, width, cell):
            allowed = inside[top : top + cell, left : left + cell]
            if not allowed.any():
                continue
            window = error[top : top + cell, left : left + cell]
            mean = float(window[allowed].mean())
            if mean < threshold:
                continue
            row, column = np.unravel_index(np.where(allowed, window, -1.0).argmax(), window.shape)
            found.append((mean, (left + int(column) + 0.5, top + int(row) + 0.5)))
    return [point for _, point in sorted(found, key=lambda item: item[0], reverse=True)]


def _walk(
    start: tuple[float, float],
    color: np.ndarray,
    canvas: np.ndarray,
    target: np.ndarray,
    flow: Flow,
    step: float,
    steps: int,
    lean: tuple[float, float],
    forced: int,
) -> list[tuple[float, float]]:
    height, width = canvas.shape[:2]
    x, y = start
    points = []
    last = None
    for index in range(steps):
        toward = last or lean
        heading = flow.at(x, y) or toward
        if heading[0] * toward[0] + heading[1] * toward[1] < 0.0:
            heading = (-heading[0], -heading[1])
        if last is not None:
            dx, dy = heading[0] + last[0], heading[1] + last[1]
            size = math.hypot(dx, dy)
            heading = (dx / size, dy / size) if size > 1e-6 else last
        nx, ny = x + heading[0] * step, y + heading[1] * step
        if not (0.0 <= nx < width and 0.0 <= ny < height):
            break
        wanted = target[int(ny), int(nx)]
        drift = np.abs(wanted - color).sum()
        if drift > COLOR_DRIFT:
            break
        if index >= forced and np.abs(wanted - canvas[int(ny), int(nx)]).sum() < drift:
            break
        x, y, last = nx, ny, heading
        points.append((x, y))
    return points


def _trace(
    start: tuple[float, float],
    color: np.ndarray,
    canvas: np.ndarray,
    target: np.ndarray,
    flow: Flow,
    step: float,
    steps: int,
    lean: tuple[float, float],
) -> list[tuple[float, float]]:
    ahead = _walk(start, color, canvas, target, flow, step, steps, lean, MIN_STEPS)
    back = (-lean[0], -lean[1])
    spare = steps - len(ahead)
    behind = _walk(start, color, canvas, target, flow, step, spare, back, MIN_STEPS - len(ahead))
    points = [*reversed(behind), start, *ahead]
    if len(points) == 1:
        points.append((start[0] + 0.5, start[1]))
    return points


def fit(
    reference: Image.Image,
    plan: Plan,
    width: int,
    report: Callable[[str], None] = lambda line: None,
) -> tuple[Painting, np.ndarray]:
    aspect = reference.width / reference.height
    height = round(width / aspect)
    picture = from_image(reference, width, height)
    sketch = Sketch(aspect=aspect, ground=plan.ground)
    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:] = sketch.ground
    rng = np.random.default_rng(0)
    unspent = plan.strokes
    shares = sum(step.share for region in plan.regions for step in region.passes)
    for region in plan.regions:
        inside = mask(region, width, height)
        for number, step in enumerate(region.passes, start=1):
            radius = step.radius * width
            target = blur(picture, radius * 0.5)
            error = np.abs(canvas - target).mean(axis=2)
            flow = Flow({**region.flow, **step.flow}, target)
            wanted = _starts(error, inside, max(2, round(step.gap * radius)), step.threshold)
            starts = wanted
            if unspent is not None:
                starts = wanted[: round(unspent * step.share / shares)]
                unspent -= len(starts)
            shares -= step.share
            reach = max(1, round(step.length * height / radius))
            for index in rng.permutation(len(starts)):
                x, y = starts[index]
                color = target[int(y), int(x)].astype(np.float64)
                turn = float(rng.random()) * math.tau
                lean = (math.cos(turn), math.sin(turn))
                points = _trace((x, y), color, canvas, target, flow, radius, reach, lean)
                stroke = sketch.stroke(
                    step.brush,
                    step.radius,
                    vary(color, rng, step.variation),
                    [(px / width, py / height) for px, py in points],
                    region.name,
                )
                paint_stroke(canvas, stroke)
            left = float(np.abs(canvas - picture).mean(axis=2)[inside].mean())
            report(
                f"{region.name:<12} pass {number} {step.brush:<12} "
                f"{len(starts):>5} of {len(wanted):>5} strokes  error {left:.3f}"
            )
    return sketch.painting(), canvas


def _error(reference: np.ndarray, painted: np.ndarray) -> np.ndarray:
    return np.abs(blur(painted, 2.0) - blur(reference, 2.0)).mean(axis=2)


def distance(reference: np.ndarray, painted: np.ndarray) -> float:
    return float(_error(reference, painted).mean())


def region_errors(reference: np.ndarray, painted: np.ndarray, plan: Plan) -> dict[str, float]:
    height, width = reference.shape[:2]
    error = _error(reference, painted)
    return {
        region.name: float(error[mask(region, width, height)].mean()) for region in plan.regions
    }
