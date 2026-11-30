from pathlib import Path

import numpy as np
from PIL import Image

from painter import strokes
from painter.cli import main
from painter.engine import from_image

WIDTH = 160
HEIGHT = 80


def _flag(folder: Path) -> Path:
    pixels = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    pixels[:, :80] = (220, 40, 30)
    pixels[:, 80:] = (20, 60, 200)
    path = folder / "flag.png"
    Image.fromarray(pixels).save(path)
    return path


def _distance(image: Path, painted: Path) -> float:
    wanted = from_image(Image.open(image), WIDTH, HEIGHT)
    return float(np.abs(from_image(Image.open(painted), WIDTH, HEIGHT) - wanted).mean())


def test_paint_fits_any_image_within_its_stroke_budget(tmp_path):
    image = _flag(tmp_path)

    main(["paint", str(image), "--strokes", "300", "--width", str(WIDTH)])

    painting = strokes.load(tmp_path / "flag.greedy.strokes.json")
    assert 100 < len(painting.strokes) <= 300
    assert _distance(image, tmp_path / "flag.greedy.png") < 0.05
    assert not (tmp_path / "flag.descent.png").exists()


def test_paint_with_descent_brings_the_greedy_strokes_closer(tmp_path):
    image = _flag(tmp_path)
    out = tmp_path / "out"
    budget = ["--strokes", "300", "--width", str(WIDTH), "--steps", "20"]

    main(["paint", str(image), "--method", "descent", *budget, "--out", str(out)])

    greedy = strokes.load(out / "flag.greedy.strokes.json")
    descent = strokes.load(out / "flag.descent.strokes.json")
    assert len(descent.strokes) == len(greedy.strokes)
    assert _distance(image, out / "flag.descent.png") < _distance(image, out / "flag.greedy.png")
