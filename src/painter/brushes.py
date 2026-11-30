from dataclasses import dataclass


@dataclass(frozen=True)
class Brush:
    hardness: float
    flow: float
    spacing: float
    along: float
    bristles: int
    bristle_depth: float
    dryness: float
    smudge: float
    size_by_pressure: float
    flow_by_pressure: float


BRUSHES: dict[str, Brush] = {
    "wash": Brush(
        hardness=0.1,
        flow=0.2,
        spacing=0.3,
        along=1.0,
        bristles=0,
        bristle_depth=0.0,
        dryness=0.0,
        smudge=0.3,
        size_by_pressure=0.2,
        flow_by_pressure=0.5,
    ),
    "flat_bristle": Brush(
        hardness=0.7,
        flow=0.55,
        spacing=0.2,
        along=0.45,
        bristles=14,
        bristle_depth=0.55,
        dryness=0.25,
        smudge=0.25,
        size_by_pressure=0.3,
        flow_by_pressure=0.4,
    ),
    "round": Brush(
        hardness=0.6,
        flow=0.6,
        spacing=0.2,
        along=1.0,
        bristles=0,
        bristle_depth=0.0,
        dryness=0.0,
        smudge=0.15,
        size_by_pressure=0.6,
        flow_by_pressure=0.3,
    ),
    "dry_brush": Brush(
        hardness=0.8,
        flow=0.5,
        spacing=0.2,
        along=0.4,
        bristles=22,
        bristle_depth=0.95,
        dryness=0.7,
        smudge=0.0,
        size_by_pressure=0.2,
        flow_by_pressure=0.6,
    ),
    "liner": Brush(
        hardness=0.85,
        flow=0.8,
        spacing=0.15,
        along=1.0,
        bristles=0,
        bristle_depth=0.0,
        dryness=0.0,
        smudge=0.0,
        size_by_pressure=0.8,
        flow_by_pressure=0.2,
    ),
}
