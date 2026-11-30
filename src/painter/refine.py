import math
from collections.abc import Callable, Iterator
from dataclasses import replace

import numpy as np
import torch

from painter.brushes import BRUSHES, Brush
from painter.engine import path, spline
from painter.strokes import Painting, Stroke
from painter.svg import opacity

POINTS = 6
DETAIL = 3
NODES = ((0.1127, 5 / 18), (0.5, 8 / 18), (0.8873, 5 / 18))
SHORTEST_REACH = 0.35
MOVE = 0.02
TURN = 0.02
MAX_TURN = math.pi / 4
RESIZE = 0.01
RECOLOR = 0.005
SPAN = 2.0
MIN_RUN = 4.0
TILE = 48

Box = tuple[int, int, int, int]


def _resample(stroke: Stroke, width: int, height: int) -> np.ndarray:
    points = np.array(stroke.points, dtype=np.float64) * (width, height, 1.0)
    dense, travelled = path(points)
    if travelled[-1] < 1e-6:
        return np.repeat(dense[:1], POINTS, axis=0)
    at = np.linspace(0.0, travelled[-1], POINTS)
    return np.stack([np.interp(at, travelled, dense[:, axis]) for axis in range(3)], axis=1)


def _constants(brush: Brush) -> tuple[float, ...]:
    grain = 1.0 - brush.bristle_depth / 2 if brush.bristles else 1.0
    dryness = brush.dryness if brush.bristles else 0.0
    own = 0.7 * opacity(brush, 1.0, 2.0 * brush.along / brush.spacing) ** 2.5
    keep = 1.0 - brush.smudge * (1.0 - own) / (1.0 - brush.smudge * own)
    return (
        brush.hardness,
        brush.flow,
        brush.spacing,
        brush.along,
        grain,
        dryness,
        keep,
        brush.size_by_pressure,
        brush.flow_by_pressure,
    )


def _reach(ax, ay, bx, by, pa, pb, radius, size_by, xs, ys):
    ex, ey = bx - ax, by - ay
    dx, dy = xs - ax, ys - ay
    along = ((dx * ex + dy * ey) / (ex * ex + ey * ey + 1e-6)).clamp(0.0, 1.0)
    gap = torch.sqrt((dx - along * ex) ** 2 + (dy - along * ey) ** 2 + 1e-6)
    pressure = pa + along * (pb - pa)
    size = radius * (1.0 - size_by * (1.0 - pressure))
    return gap / size, pressure, size, along


def _over(alpha: torch.Tensor, color: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
    clear = torch.log1p(-alpha.clamp(max=0.9999))
    above = clear.flip(0).cumsum(0).flip(0) - clear
    return (alpha * torch.exp(above)).T @ color + torch.exp(clear.sum(0))[:, None] * ground


def _tiles(width: int, height: int, tile: int) -> Iterator[Box]:
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            yield left, top, min(left + tile, width), min(top + tile, height)


class Soft:
    def __init__(self, painting: Painting, width: int, height: int, device: str) -> None:
        def tensor(values) -> torch.Tensor:
            return torch.tensor(np.asarray(values), dtype=torch.float32, device=device)

        paths = np.stack([_resample(stroke, width, height) for stroke in painting.strokes])
        self.width = width
        self.height = height
        self.device = device
        legs = np.diff(paths[:, :, :2], axis=1)
        angles = np.arctan2(legs[:, :, 1], legs[:, :, 0])
        turns = np.angle(np.exp(1j * np.diff(angles, axis=1))) / MAX_TURN
        self.middle = tensor(paths[:, :, :2].mean(axis=1))
        self.step = tensor(np.hypot(legs[:, :, 0], legs[:, :, 1]).mean(axis=1)).clamp(min=1e-3)
        self.pressure = tensor(paths[:, :, 2]).clamp(0.0, 1.0)
        self.base = tensor([stroke.radius * width for stroke in painting.strokes])
        self.brush = tensor([_constants(BRUSHES[stroke.brush]) for stroke in painting.strokes])
        self.ground = tensor(painting.ground)
        self.curve = tensor(spline(np.eye(POINTS), DETAIL))
        self.shift = torch.zeros_like(self.middle, requires_grad=True)
        self.heading = tensor(angles[:, 0]).requires_grad_()
        self.bend = tensor(np.arctanh(np.clip(turns, -0.98, 0.98))).requires_grad_()
        self.stretch = torch.zeros_like(self.base, requires_grad=True)
        self.grow = torch.zeros_like(self.base, requires_grad=True)
        self.color = tensor([stroke.color for stroke in painting.strokes]).requires_grad_()
        self.floor = self.run().clamp(max=MIN_RUN)

    def points(self) -> torch.Tensor:
        turned = (MAX_TURN * torch.tanh(self.bend)).cumsum(1)
        angles = self.heading[:, None] + torch.nn.functional.pad(turned, (1, 0))
        legs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=2)
        legs = legs * (self.step * torch.exp(self.stretch))[:, None, None]
        path = torch.nn.functional.pad(legs.cumsum(1), (0, 0, 1, 0))
        middle = self.middle + self.base[:, None] * self.shift
        return middle[:, None] + path - path.mean(1, keepdim=True)

    def radius(self) -> torch.Tensor:
        return self.base * torch.exp(self.grow)

    def run(self) -> torch.Tensor:
        length = (POINTS - 1) * self.step * torch.exp(self.stretch.detach())
        return length / self.radius().detach()

    def tile(self, box: Box) -> torch.Tensor:
        left, top, right, bottom = box
        radius = self.radius()
        points = self.curve @ self.points()
        pressure = (self.pressure @ self.curve.T).clamp(0.0, 1.0)
        with torch.no_grad():
            low = points.amin(1) - radius[:, None] - 1.0
            high = points.amax(1) + radius[:, None] + 1.0
            touching = (high[:, 0] > left) & (low[:, 0] < right)
            touching &= (high[:, 1] > top) & (low[:, 1] < bottom)
            chosen = touching.nonzero().squeeze(1)
        rows = torch.arange(top, bottom, device=self.device) + 0.5
        columns = torch.arange(left, right, device=self.device) + 0.5
        ys, xs = (grid.reshape(-1) for grid in torch.meshgrid(rows, columns, indexing="ij"))
        alpha = self._alpha(points[chosen], pressure[chosen], radius[chosen], chosen, xs, ys)
        painted = _over(alpha, self.color[chosen], self.ground)
        return painted.reshape(bottom - top, right - left, 3)

    def _alpha(self, points, pressure, radius, chosen, xs, ys) -> torch.Tensor:
        constants = self.brush[chosen].unbind(1)
        hardness, flow, spacing, along, grain, dryness, keep, size_by, flow_by = (
            column[:, None] for column in constants
        )
        radius = radius[:, None]
        segments = points.shape[1] - 1
        ends = (
            points[:, :-1, 0],
            points[:, :-1, 1],
            points[:, 1:, 0],
            points[:, 1:, 1],
            pressure[:, :-1],
            pressure[:, 1:],
        )
        with torch.no_grad():
            each = (end[:, :, None] for end in ends)
            ratio, _, _, _ = _reach(*each, radius[:, :, None], size_by[:, :, None], xs, ys)
            nearest = ratio.argmin(1)
            del ratio
        near = (end.gather(1, nearest) for end in ends)
        ratio, pressure, size, progress = _reach(*near, radius, size_by, xs, ys)
        done = (nearest + progress) / segments
        edge = torch.maximum(1.0 - hardness, 1.5 / size)
        chord = torch.sqrt((1.0 - ratio**2).clamp(min=1e-4))
        worn = (dryness * done).clamp(SHORTEST_REACH, 1.0)
        dry = ((1.0 - worn) + dryness * done * torch.log(worn)) / (1.0 - SHORTEST_REACH)
        dab = flow * (1.0 - flow_by * (1.0 - pressure)) * grain * dry
        count = 2.0 * along * size * chord / (spacing * radius).clamp(min=1.0)
        depth = torch.zeros_like(ratio)
        for at, weight in NODES:
            mask = ((1.0 - torch.sqrt((at * chord) ** 2 + ratio**2)) / edge).clamp(0.0, 1.0)
            depth = depth + weight * torch.log1p(-(dab * mask).clamp(max=0.999))
        return (1.0 - torch.exp(count * depth)) * keep

    def settle(self) -> None:
        with torch.no_grad():
            self.color.clamp_(0.0, 1.0)
            self.grow.clamp_(-math.log(SPAN), math.log(SPAN))
            self.stretch.clamp_(-math.log(SPAN), math.log(SPAN))
            shortest = torch.log(self.floor * self.radius() / ((POINTS - 1) * self.step))
            self.stretch.copy_(torch.maximum(self.stretch, shortest))

    def canvas(self, tile: int = TILE) -> torch.Tensor:
        canvas = torch.empty(self.height, self.width, 3, device=self.device)
        with torch.no_grad():
            for box in _tiles(self.width, self.height, tile):
                left, top, right, bottom = box
                canvas[top:bottom, left:right] = self.tile(box)
        return canvas

    def painting(self, like: Painting) -> Painting:
        scale = np.array([self.width, self.height])
        points = self.points().detach().cpu().numpy() / scale
        pressure = self.pressure.cpu().numpy()
        radius = self.radius().detach().cpu().numpy() / self.width
        color = self.color.detach().cpu().numpy()
        strokes = []
        for index, stroke in enumerate(like.strokes):
            path = zip(points[index], pressure[index], strict=True)
            strokes.append(
                replace(
                    stroke,
                    radius=round(float(radius[index]), 5),
                    color=tuple(round(float(channel), 4) for channel in color[index]),
                    points=tuple(
                        (round(float(x), 5), round(float(y), 5), round(float(p), 4))
                        for (x, y), p in path
                    ),
                )
            )
        return replace(like, strokes=tuple(strokes))


def _device(device: str | None) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def soft_render(painting: Painting, width: int, device: str | None = None) -> np.ndarray:
    height = round(width / painting.aspect)
    return Soft(painting, width, height, _device(device)).canvas().cpu().numpy()


def refine(
    reference: np.ndarray,
    painting: Painting,
    steps: int = 200,
    report: Callable[[str], None] | None = None,
    device: str | None = None,
    tile: int = TILE,
) -> Painting:
    height, width = reference.shape[:2]
    soft = Soft(painting, width, height, _device(device))
    wanted = torch.tensor(reference, dtype=torch.float32, device=soft.device)
    optimizer = torch.optim.Adam(
        [
            {"params": [soft.shift], "lr": MOVE},
            {"params": [soft.heading, soft.bend], "lr": TURN},
            {"params": [soft.stretch, soft.grow], "lr": RESIZE},
            {"params": [soft.color], "lr": RECOLOR},
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=MOVE * 0.01)
    for step in range(steps):
        optimizer.zero_grad()
        total = 0.0
        for box in _tiles(width, height, tile):
            left, top, right, bottom = box
            miss = (soft.tile(box) - wanted[top:bottom, left:right]).abs().sum()
            loss = miss / (width * height * 3)
            loss.backward()
            total += float(loss.detach())
        optimizer.step()
        schedule.step()
        soft.settle()
        if report is not None and (step % 10 == 0 or step == steps - 1):
            report(f"step {step + 1} of {steps}: {total:.4f} from the reference")
    return soft.painting(painting)
