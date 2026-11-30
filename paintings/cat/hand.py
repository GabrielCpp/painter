import math

import numpy as np

from painter.marks import hatch, mix, scatter
from painter.strokes import Painting, Sketch

ASPECT = 16 / 9

WALL = [(0.0, 0.0), (0.05, 0.0), (0.2, 0.4), (0.24, 0.42), (0.2, 0.6), (0.0, 0.6)]
WINDOW = [(0.185, 0.385), (0.225, 0.42), (0.21, 0.5), (0.215, 0.565), (0.14, 0.575), (0.13, 0.52)]
BAND = [(0.04, 0.0), (0.14, 0.0), (0.268, 0.4), (0.19, 0.4)]
GLASS = [(0.15, 0.0), (0.545, 0.0), (0.545, 0.33), (0.5, 0.38), (0.27, 0.41)]
POST = [(0.545, 0.0), (0.605, 0.0), (0.605, 0.27), (0.545, 0.335)]
DOOR = [(0.605, 0.0), (0.7, 0.0), (0.705, 0.07), (0.61, 0.215)]
FLOOR = [(0.74, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0), (0.5, 0.4)]
SHADOW = [(0.5, 1.0), (0.6, 0.96), (0.79, 0.77), (0.82, 0.8), (0.8, 1.0)]
SOFA = [
    (0.0, 0.5),
    (0.04, 0.51),
    (0.14, 0.6),
    (0.17, 0.63),
    (0.13, 0.75),
    (0.1, 0.85),
    (0.1, 1.0),
    (0.0, 1.0),
]
SEAT = [(0.16, 0.85), (0.3, 0.87), (0.42, 0.94), (0.5, 1.0), (0.16, 1.0)]
BODY = [
    (0.26, 0.42),
    (0.3, 0.37),
    (0.35, 0.35),
    (0.4, 0.38),
    (0.5, 0.39),
    (0.62, 0.395),
    (0.64, 0.5),
    (0.62, 0.62),
    (0.68, 0.74),
    (0.78, 0.78),
    (0.7, 0.88),
    (0.6, 0.97),
    (0.52, 1.0),
    (0.46, 0.98),
    (0.4, 0.93),
    (0.3, 0.87),
    (0.18, 0.855),
    (0.165, 0.93),
    (0.165, 1.0),
    (0.1, 1.0),
    (0.095, 0.93),
    (0.1, 0.83),
    (0.13, 0.72),
    (0.17, 0.62),
    (0.22, 0.5),
]
HEAD = [
    (0.62, 0.4),
    (0.68, 0.375),
    (0.76, 0.36),
    (0.8, 0.42),
    (0.835, 0.48),
    (0.845, 0.56),
    (0.835, 0.63),
    (0.82, 0.69),
    (0.805, 0.74),
    (0.78, 0.765),
    (0.74, 0.76),
    (0.69, 0.74),
    (0.64, 0.69),
    (0.6, 0.62),
    (0.585, 0.52),
    (0.6, 0.44),
]
FAR_EAR = [(0.77, 0.375), (0.835, 0.33), (0.815, 0.42), (0.8, 0.45), (0.775, 0.43)]
NEAR_EAR = [
    (0.615, 0.48),
    (0.635, 0.46),
    (0.665, 0.475),
    (0.678, 0.52),
    (0.66, 0.565),
    (0.63, 0.55),
]

BELLY = [
    (0.17, 0.7),
    (0.62, 0.7),
    (0.7, 0.88),
    (0.6, 0.97),
    (0.52, 1.0),
    (0.4, 0.93),
    (0.3, 0.87),
    (0.18, 0.855),
]

FUR_LIGHT = (0.58, 0.55, 0.5)
FUR_MID = (0.45, 0.42, 0.38)
FUR_DARK = (0.27, 0.25, 0.22)
STRIPE = (0.25, 0.23, 0.21)
WHISKER = (0.96, 0.95, 0.91)

PLANK_ANGLE = 70.0
PLANK_TONES = [(0.8, 0.47, 0.2), (0.72, 0.4, 0.15), (0.86, 0.56, 0.27), (0.64, 0.33, 0.12)]


def _wall(x: float, y: float):
    return mix((0.88, 0.71, 0.4), (0.72, 0.5, 0.22), y / 0.6)


def _band(x: float, y: float):
    return mix((0.95, 0.92, 0.84), (0.8, 0.73, 0.58), y / 0.4)


def _glass(x: float, y: float):
    return mix((0.19, 0.16, 0.13), (0.42, 0.33, 0.24), (y - 0.1) / 0.3)


def _across(x: float, y: float) -> float:
    turn = math.radians(PLANK_ANGLE)
    return x * ASPECT * math.sin(turn) - y * math.cos(turn)


def _floor(x: float, y: float):
    tone = PLANK_TONES[int(_across(x, y) / 0.05 * 7) % len(PLANK_TONES)]
    dark = 1.2 - y - (1.0 - x) * 1.5
    return mix(tone, (0.4, 0.16, 0.06), dark * 0.6)


def _sofa(x: float, y: float):
    return mix((0.2, 0.27, 0.27), (0.1, 0.13, 0.14), (y - 0.5) / 0.5)


def _body(x: float, y: float):
    depth = (y - 0.4) / 0.55
    if depth < 0.5:
        return mix(FUR_LIGHT, FUR_MID, depth * 2.0)
    return mix(FUR_MID, FUR_DARK, depth * 2.0 - 1.0)


def _body_flow(x: float, y: float) -> float:
    if x < 0.2 and y > 0.7:
        return 95.0
    return 180.0 - 50.0 * min(max((y - 0.45) / 0.5, 0.0), 1.0)


def _head(x: float, y: float):
    return mix(
        (0.66, 0.63, 0.59), (0.42, 0.4, 0.37), (x - 0.62) / 0.22 * 0.7 + (y - 0.4) / 0.35 * 0.3
    )


def _head_flow(x: float, y: float) -> float:
    return math.degrees(math.atan2(y - 0.72, (x - 0.8) * ASPECT))


def _background(sketch: Sketch, rng: np.random.Generator) -> None:
    hatch(sketch, WALL, angle=75, brush="wash", radius=0.03, shade=_wall, rng=rng, region="wall")
    hatch(
        sketch,
        WALL,
        angle=75,
        brush="flat_bristle",
        radius=0.014,
        shade=_wall,
        rng=rng,
        region="wall",
        gap=1.6,
    )
    hatch(
        sketch,
        WINDOW,
        angle=82,
        brush="round",
        radius=0.01,
        shade=lambda x, y: mix((1.0, 0.96, 0.82), (0.96, 0.78, 0.45), abs(x - 0.18) / 0.05),
        rng=rng,
        region="wall",
        length=0.1,
    )
    sketch.stroke("liner", 0.008, (0.12, 0.1, 0.08), [(0.0, 0.36, 1), (0.15, 0.6, 1)], "wall")
    hatch(
        sketch, BAND, angle=58, brush="flat_bristle", radius=0.012, shade=_band, rng=rng,
        region="cabinet",
    )
    hatch(
        sketch, GLASS, angle=58, brush="wash", radius=0.03, shade=_glass, rng=rng,
        region="cabinet",
    )
    hatch(
        sketch,
        GLASS,
        angle=58,
        brush="flat_bristle",
        radius=0.014,
        shade=_glass,
        rng=rng,
        region="cabinet",
        gap=1.5,
        variation=0.05,
    )
    for row in range(7):
        x = 0.2 + 0.014 * row
        sketch.stroke(
            "flat_bristle",
            0.007,
            mix((0.42, 0.44, 0.42), (0.3, 0.3, 0.28), rng.random()),
            [(x, 0.04 + 0.02 * row), (x + 0.07, 0.03 + 0.02 * row)],
            "cabinet",
        )
    sketch.stroke(
        "round", 0.004, (0.6, 0.54, 0.44), [(0.19, 0.15), (0.4, 0.085), (0.545, 0.05)], "cabinet"
    )
    sketch.stroke(
        "round", 0.004, (0.55, 0.45, 0.33), [(0.3, 0.27), (0.42, 0.235), (0.545, 0.2)], "cabinet"
    )
    sketch.stroke(
        "round", 0.003, (0.45, 0.4, 0.33), [(0.4, 0.0, 0.8), (0.42, 0.39, 0.8)], "cabinet"
    )
    sketch.stroke(
        "round", 0.03, (0.62, 0.58, 0.5), [(0.468, 0.115, 1), (0.472, 0.117, 1)], "cabinet"
    )
    sketch.stroke(
        "round", 0.012, (0.4, 0.36, 0.3), [(0.468, 0.115, 1), (0.472, 0.117, 1)], "cabinet"
    )
    sketch.stroke(
        "liner", 0.004, (0.5, 0.5, 0.47), [(0.145, 0.0, 0.8), (0.268, 0.4, 0.8)], "cabinet"
    )
    hatch(
        sketch,
        POST,
        angle=90,
        brush="flat_bristle",
        radius=0.012,
        shade=lambda x, y: mix((0.93, 0.9, 0.83), (0.78, 0.72, 0.62), y / 0.33),
        rng=rng,
        region="cabinet",
    )
    hatch(
        sketch,
        DOOR,
        angle=58,
        brush="round",
        radius=0.012,
        shade=lambda x, y: mix((0.09, 0.08, 0.08), (0.2, 0.2, 0.2), (0.12 - y) / 0.2),
        rng=rng,
        region="cabinet",
    )


def _floor_and_seat(sketch: Sketch, rng: np.random.Generator) -> None:
    hatch(
        sketch,
        FLOOR,
        angle=PLANK_ANGLE,
        brush="round",
        radius=0.022,
        shade=_floor,
        rng=rng,
        region="floor",
        length=0.4,
    )
    hatch(
        sketch,
        FLOOR,
        angle=PLANK_ANGLE,
        brush="flat_bristle",
        radius=0.011,
        shade=_floor,
        rng=rng,
        region="floor",
        length=0.35,
        gap=1.5,
        variation=0.06,
    )
    hatch(
        sketch,
        FLOOR,
        angle=PLANK_ANGLE,
        brush="liner",
        radius=0.0012,
        shade=lambda x, y: (0.38, 0.17, 0.06),
        rng=rng,
        region="floor",
        length=0.5,
        gap=23.0,
        wobble=0.02,
    )
    sketch.stroke(
        "round", 0.02, (0.9, 0.88, 0.82), [(0.735, 0.0, 0.9), (0.52, 0.385, 0.9)], "cabinet"
    )
    sketch.stroke(
        "round", 0.004, (0.55, 0.42, 0.3), [(0.762, 0.0, 0.8), (0.545, 0.4, 0.8)], "cabinet"
    )
    hatch(
        sketch,
        SHADOW,
        angle=135,
        brush="round",
        radius=0.02,
        shade=lambda x, y: (0.05, 0.05, 0.06),
        rng=rng,
        region="sofa",
    )
    for part in (SOFA, SEAT):
        hatch(
            sketch, part, angle=35, brush="round", radius=0.02, shade=_sofa, rng=rng, region="sofa"
        )
        hatch(
            sketch,
            part,
            angle=35,
            brush="dry_brush",
            radius=0.012,
            shade=lambda x, y: (0.36, 0.43, 0.43),
            rng=rng,
            region="sofa",
            gap=4.0,
            length=0.12,
            wobble=0.1,
        )
    sketch.stroke(
        "round", 0.006, (0.42, 0.48, 0.47), [(0.02, 0.53), (0.08, 0.57), (0.13, 0.63)], "sofa"
    )
    sketch.stroke(
        "round", 0.006, (0.45, 0.5, 0.5), [(0.19, 0.9), (0.24, 0.93), (0.28, 0.99)], "sofa"
    )


def _cat_body(sketch: Sketch, rng: np.random.Generator) -> None:
    hatch(
        sketch, BODY, angle=170, brush="round", radius=0.028, shade=_body, rng=rng, region="cat",
        length=0.2,
    )
    scatter(
        sketch,
        BODY,
        count=900,
        direction=_body_flow,
        brush="flat_bristle",
        radius=0.012,
        shade=_body,
        rng=rng,
        region="cat",
        length=0.09,
        variation=0.05,
    )
    stripes = [
        [(0.47, 0.63), (0.49, 0.72), (0.53, 0.8)],
        [(0.42, 0.66), (0.44, 0.76), (0.48, 0.86)],
        [(0.52, 0.62), (0.545, 0.7), (0.58, 0.76)],
        [(0.36, 0.7), (0.38, 0.8), (0.42, 0.9)],
        [(0.56, 0.8), (0.6, 0.86), (0.63, 0.9)],
        [(0.3, 0.74), (0.305, 0.78), (0.31, 0.82)],
        [(0.19, 0.8), (0.26, 0.81), (0.32, 0.83)],
        [(0.18, 0.76), (0.25, 0.765), (0.31, 0.78)],
        [(0.12, 0.86), (0.14, 0.87), (0.16, 0.875)],
        [(0.11, 0.92), (0.13, 0.925), (0.155, 0.93)],
    ]
    for path in stripes:
        sketch.stroke("flat_bristle", 0.009, STRIPE, path, "cat")
        lighter = [(x + 0.022, y - 0.004) for x, y in path]
        sketch.stroke("dry_brush", 0.007, (0.6, 0.57, 0.52), lighter, "cat")
    scatter(
        sketch,
        BODY,
        count=700,
        direction=_body_flow,
        brush="dry_brush",
        radius=0.006,
        shade=lambda x, y: mix(_body(x, y), (0.75, 0.72, 0.67), 0.2),
        rng=rng,
        region="cat",
        length=0.05,
        variation=0.07,
    )


def _cat_shadows(sketch: Sketch, rng: np.random.Generator) -> None:
    scatter(
        sketch,
        BELLY,
        count=300,
        direction=_body_flow,
        brush="dry_brush",
        radius=0.008,
        shade=lambda x, y: (0.22, 0.2, 0.18),
        rng=rng,
        region="cat",
        length=0.06,
    )
    neck = [(0.605, 0.43), (0.588, 0.52), (0.6, 0.62), (0.64, 0.7)]
    sketch.stroke("flat_bristle", 0.016, (0.3, 0.28, 0.25), neck, "cat")


def _cat_head(sketch: Sketch, rng: np.random.Generator) -> None:
    hatch(
        sketch,
        FAR_EAR,
        angle=120,
        brush="round",
        radius=0.008,
        shade=lambda x, y: mix((0.52, 0.5, 0.47), (0.66, 0.58, 0.5), (x - 0.77) / 0.05),
        rng=rng,
        region="cat",
        length=0.06,
    )
    hatch(
        sketch, HEAD, angle=30, brush="round", radius=0.02, shade=_head, rng=rng, region="cat",
        length=0.12,
    )
    scatter(
        sketch,
        HEAD,
        count=500,
        direction=_head_flow,
        brush="flat_bristle",
        radius=0.007,
        shade=_head,
        rng=rng,
        region="cat",
        length=0.045,
        variation=0.05,
    )
    hatch(
        sketch,
        NEAR_EAR,
        angle=70,
        brush="round",
        radius=0.006,
        shade=lambda x, y: mix((0.72, 0.52, 0.46), (0.6, 0.42, 0.38), (0.56 - y) / 0.1),
        rng=rng,
        region="cat",
        length=0.05,
    )
    rim = [(0.612, 0.5), (0.622, 0.47), (0.64, 0.458), (0.665, 0.472), (0.68, 0.52), (0.662, 0.568)]
    sketch.stroke("round", 0.004, (0.72, 0.7, 0.66), [(x, y, 0.9) for x, y in rim], "cat")
    for tuft in range(5):
        x = 0.638 + tuft * 0.006
        sketch.stroke(
            "liner", 0.002, (0.9, 0.87, 0.82), [(x, 0.56, 0.9), (x + 0.012, 0.5, 0.2)], "cat"
        )
    dark = (0.3, 0.28, 0.26)
    for path in (
        [(0.7, 0.44), (0.74, 0.5), (0.775, 0.57)],
        [(0.73, 0.42), (0.765, 0.48), (0.79, 0.55)],
        [(0.76, 0.41), (0.79, 0.47), (0.805, 0.53)],
    ):
        sketch.stroke("flat_bristle", 0.005, dark, path, "cat")
    sketch.stroke(
        "flat_bristle", 0.005, (0.76, 0.73, 0.69), [(0.745, 0.46), (0.775, 0.53), (0.79, 0.6)],
        "cat",
    )
    sketch.stroke(
        "round", 0.009, (0.73, 0.71, 0.68), [(0.79, 0.6), (0.805, 0.66), (0.81, 0.71)], "cat"
    )
    sketch.stroke(
        "round", 0.013, (0.87, 0.85, 0.82), [(0.78, 0.67), (0.795, 0.705), (0.8, 0.735)], "cat"
    )
    sketch.stroke("round", 0.01, (0.85, 0.83, 0.8), [(0.768, 0.738), (0.785, 0.752)], "cat")
    sketch.stroke(
        "round", 0.009, (0.25, 0.25, 0.26), [(0.755, 0.675), (0.765, 0.7), (0.77, 0.725)], "cat"
    )
    sketch.stroke(
        "round", 0.006, (0.72, 0.7, 0.66), [(0.71, 0.678), (0.735, 0.688), (0.76, 0.688)], "cat"
    )
    sketch.stroke(
        "round",
        0.011,
        (0.07, 0.07, 0.06),
        [(0.715, 0.648, 0.5), (0.735, 0.652, 1.0), (0.757, 0.666, 0.5)],
        "cat",
    )
    sketch.stroke(
        "round", 0.004, (0.4, 0.38, 0.2), [(0.728, 0.661, 0.8), (0.746, 0.668, 0.8)], "cat"
    )
    sketch.stroke(
        "round",
        0.008,
        (0.08, 0.08, 0.07),
        [(0.805, 0.585, 0.5), (0.818, 0.6, 1.0), (0.822, 0.622, 0.5)],
        "cat",
    )
    sketch.stroke("round", 0.006, (0.62, 0.45, 0.42), [(0.804, 0.734, 1), (0.808, 0.737, 1)], "cat")
    sketch.stroke(
        "round", 0.007, (0.34, 0.32, 0.3), [(0.7, 0.745), (0.75, 0.765), (0.785, 0.772)], "cat"
    )
    whiskers = [
        [(0.785, 0.745), (0.75, 0.83), (0.7, 0.975)],
        [(0.78, 0.745), (0.735, 0.82), (0.675, 0.93)],
        [(0.79, 0.75), (0.77, 0.84), (0.745, 0.925)],
        [(0.775, 0.74), (0.72, 0.78), (0.655, 0.8)],
        [(0.79, 0.75), (0.785, 0.82), (0.775, 0.89)],
        [(0.815, 0.7), (0.85, 0.68), (0.88, 0.655)],
        [(0.815, 0.705), (0.85, 0.7), (0.885, 0.69)],
        [(0.812, 0.69), (0.84, 0.655), (0.865, 0.625)],
        [(0.79, 0.47), (0.815, 0.44), (0.835, 0.4)],
        [(0.8, 0.49), (0.825, 0.47), (0.845, 0.45)],
    ]
    for path in whiskers:
        pressed = [(x, y, 0.9 - 0.35 * index) for index, (x, y) in enumerate(path)]
        sketch.stroke("liner", 0.0016, WHISKER, pressed, "cat")


def paint() -> Painting:
    rng = np.random.default_rng(7)
    sketch = Sketch(aspect=ASPECT, ground=(0.55, 0.45, 0.35))
    _background(sketch, rng)
    _floor_and_seat(sketch, rng)
    _cat_body(sketch, rng)
    _cat_shadows(sketch, rng)
    _cat_head(sketch, rng)
    return sketch.painting()
