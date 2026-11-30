import numpy as np
from PIL import Image

from painter.engine import render
from painter.fitter import Flow, Pass, Plan, Region, _trace, fit, region_errors

WIDTH = 160


def _two_tone() -> Image.Image:
    pixels = np.zeros((80, WIDTH, 3), dtype=np.uint8)
    pixels[:, :80] = (220, 40, 30)
    pixels[:, 80:] = (20, 60, 200)
    return Image.fromarray(pixels)


def _whole(passes: tuple[Pass, ...], flow: dict, strokes: int | None = None) -> Plan:
    whole = (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),)
    regions = (Region("whole", whole, passes, flow),)
    return Plan(ground=(0.5, 0.5, 0.5), regions=regions, strokes=strokes)


def _plan(flow: dict) -> Plan:
    passes = (
        Pass(brush="round", radius=0.08, length=0.5, threshold=0.0),
        Pass(brush="round", radius=0.03, length=0.5, threshold=0.02),
    )
    return _whole(passes, flow)


def test_the_fitted_strokes_bring_the_canvas_to_the_reference():
    reference = _two_tone()
    plan = _plan({"mode": "contour"})
    wanted = np.asarray(reference, dtype=np.float32) / 255.0
    bare = np.full_like(wanted, 0.5)

    _, canvas = fit(reference, plan, WIDTH)

    before = region_errors(wanted, bare, plan)["whole"]
    after = region_errors(wanted, canvas, plan)["whole"]
    assert before > 0.3
    assert after < 0.06
    assert canvas[40, 30, 0] > 0.7 and canvas[40, 30, 2] < 0.3
    assert canvas[40, 130, 2] > 0.6 and canvas[40, 130, 0] < 0.25


def test_the_stroke_list_replays_to_the_canvas_the_fitter_painted():
    plan = _plan({"mode": "angle", "degrees": 30, "edges": 0.5})

    painting, canvas = fit(_two_tone(), plan, WIDTH)

    assert len(painting.strokes) > 10
    assert np.array_equal(render(painting, WIDTH), canvas)


def test_strokes_run_the_way_the_plan_points_them():
    flat = Image.fromarray(np.full((80, WIDTH, 3), 30, dtype=np.uint8))

    painting, _ = fit(flat, _plan({"mode": "angle", "degrees": 0}), WIDTH)

    long = [stroke for stroke in painting.strokes if len(stroke.points) > 2]
    assert long
    for stroke in long:
        rows = [point[1] for point in stroke.points]
        assert max(rows) - min(rows) < 1e-3


def test_a_budget_caps_the_strokes_and_splits_them_by_share():
    passes = (
        Pass(brush="round", radius=0.03, length=0.2, threshold=0.0, share=3.0),
        Pass(brush="round", radius=0.02, length=0.2, threshold=0.0),
    )

    painting, _ = fit(_two_tone(), _whole(passes, {"mode": "contour"}, strokes=40), WIDTH)

    radii = [stroke.radius for stroke in painting.strokes]
    assert radii.count(0.03) == 30
    assert radii.count(0.02) == 10


def test_a_budget_goes_to_the_worst_part_of_the_picture_first():
    pixels = np.full((80, WIDTH, 3), 128, dtype=np.uint8)
    pixels[:, 120:] = (20, 60, 200)
    passes = (Pass(brush="round", radius=0.03, length=0.1, threshold=0.0),)
    plan = _whole(passes, {"mode": "angle", "degrees": 90}, strokes=20)

    painting, _ = fit(Image.fromarray(pixels), plan, WIDTH)

    assert len(painting.strokes) == 20
    assert all(stroke.points[0][0] > 0.7 for stroke in painting.strokes)


def test_a_stroke_runs_on_over_paint_that_already_matches():
    grain = np.random.default_rng(3).integers(24, 37, size=(80, WIDTH, 1), dtype=np.uint8)
    speckled = Image.fromarray(np.repeat(grain, 3, axis=2))
    passes = (
        Pass(brush="round", radius=0.06, length=0.6, threshold=0.0),
        Pass(brush="round", radius=0.02, length=0.6, threshold=0.0),
    )

    painting, _ = fit(speckled, _whole(passes, {"mode": "angle", "degrees": 0}), WIDTH)

    fine = [stroke for stroke in painting.strokes if stroke.radius == 0.02]
    runs = sorted(abs(stroke.points[-1][0] - stroke.points[0][0]) for stroke in fine)
    assert runs[len(runs) // 2] >= 3 * 0.02


def test_a_stroke_stops_where_the_picture_changes_colour():
    passes = (Pass(brush="round", radius=0.03, length=1.0, threshold=0.0),)

    painting, _ = fit(_two_tone(), _whole(passes, {"mode": "angle", "degrees": 0}), WIDTH)

    assert painting.strokes
    for stroke in painting.strokes:
        columns = [point[0] for point in stroke.points]
        assert not (min(columns) < 0.44 and max(columns) > 0.56)


def test_a_stroke_that_starts_against_a_colour_change_runs_the_other_way():
    target = np.full((40, 200, 3), 0.5, dtype=np.float32)
    target[:, 100:] = (0.1, 0.2, 0.8)
    canvas = np.full_like(target, 0.3)
    flow = Flow({"mode": "angle", "degrees": 0}, target)

    points = _trace((97.0, 20.0), target[20, 97], canvas, target, flow, 5.0, 10, (1.0, 0.0))

    columns = [x for x, _ in points]
    assert min(columns) <= 97.0 - 3 * 5.0
    assert max(columns) < 100.0
