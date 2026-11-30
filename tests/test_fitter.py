import numpy as np
from PIL import Image

from painter.engine import render
from painter.fitter import Pass, Plan, Region, fit, region_errors

WIDTH = 160


def _two_tone() -> Image.Image:
    pixels = np.zeros((80, WIDTH, 3), dtype=np.uint8)
    pixels[:, :80] = (220, 40, 30)
    pixels[:, 80:] = (20, 60, 200)
    return Image.fromarray(pixels)


def _plan(flow: dict) -> Plan:
    whole = (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),)
    passes = (
        Pass(brush="round", radius=0.08, length=0.5, threshold=0.0),
        Pass(brush="round", radius=0.03, length=0.5, threshold=0.02),
    )
    return Plan(ground=(0.5, 0.5, 0.5), regions=(Region("whole", whole, passes, flow),))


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
