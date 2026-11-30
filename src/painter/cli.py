import argparse
import importlib.util
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from painter import strokes, view
from painter.engine import from_image, render, to_image
from painter.fitter import distance, fit, load_plan, plain_plan, region_errors
from painter.svg import to_svg

WIDTH = 1280
STROKES = 6000
STEPS = 100


def _load_program(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _out(folder: Path, name: str) -> Path:
    out = folder / "out"
    out.mkdir(parents=True, exist_ok=True)
    return out / name


def _beside(listing: Path, suffix: str) -> Path:
    return listing.with_name(listing.name.removesuffix(".strokes.json") + suffix)


def _brushes(args: argparse.Namespace) -> None:
    target = _out(args.folder, "brushes.png")
    view.brush_sheet(1000).save(target)
    print(target)


def _grid(args: argparse.Namespace) -> None:
    target = _out(args.folder, "grid.png")
    view.grid(Image.open(args.folder / "reference.jpg"), 1600).save(target)
    print(target)


def _render(args: argparse.Namespace) -> None:
    painting = strokes.load(args.strokes)
    target = _beside(args.strokes, ".png")
    to_image(render(painting, WIDTH)).save(target)
    print(f"{target}: {len(painting.strokes)} strokes")


def _svg(args: argparse.Namespace) -> None:
    painting = strokes.load(args.strokes)
    target = _beside(args.strokes, ".svg")
    target.write_text(to_svg(painting, WIDTH))
    print(f"{target}: {len(painting.strokes)} strokes")


def _hand(args: argparse.Namespace) -> None:
    started = time.monotonic()
    painting = _load_program(args.folder / "hand.py").paint()
    strokes.save(painting, _out(args.folder, "hand.strokes.json"))
    target = _out(args.folder, "hand.png")
    to_image(render(painting, WIDTH)).save(target)
    print(f"{target}: {len(painting.strokes)} strokes, {time.monotonic() - started:.1f}s")


def _fit(args: argparse.Namespace) -> None:
    started = time.monotonic()
    plan = load_plan(args.folder / "plan.json")
    painting, canvas = fit(Image.open(args.folder / "reference.jpg"), plan, WIDTH, print)
    strokes.save(painting, _out(args.folder, "directed.strokes.json"))
    target = _out(args.folder, "directed.png")
    to_image(canvas).save(target)
    each = canvas.shape[0] * canvas.shape[1] / max(len(painting.strokes), 1)
    print(
        f"{target}: {len(painting.strokes)} strokes, {each:.0f} pixels per stroke, "
        f"{time.monotonic() - started:.1f}s"
    )


def _refine(args: argparse.Namespace) -> None:
    from painter.refine import refine

    started = time.monotonic()
    painting = strokes.load(_out(args.folder, "directed.strokes.json"))
    reference = Image.open(args.folder / "reference.jpg")
    wanted = from_image(reference, WIDTH, round(WIDTH / painting.aspect))
    refined = refine(wanted, painting, args.steps, print, args.device)
    strokes.save(refined, _out(args.folder, "refined.strokes.json"))
    target = _out(args.folder, "refined.png")
    to_image(render(refined, WIDTH)).save(target)
    print(f"{target}: {len(refined.strokes)} strokes, {time.monotonic() - started:.1f}s")


def _keep(
    painting: strokes.Painting, canvas: np.ndarray, wanted: np.ndarray, base: Path, started: float
) -> None:
    strokes.save(painting, base.with_name(base.name + ".strokes.json"))
    target = base.with_name(base.name + ".png")
    to_image(canvas).save(target)
    print(
        f"{target}: {len(painting.strokes)} strokes, "
        f"{distance(wanted, canvas):.3f} from the image, {time.monotonic() - started:.1f}s"
    )


def _paint(args: argparse.Namespace) -> None:
    started = time.monotonic()
    reference = Image.open(args.image)
    base = (args.out or args.image.parent) / args.image.stem
    painting, canvas = fit(reference, plain_plan(reference, args.strokes), args.width, print)
    wanted = from_image(reference, canvas.shape[1], canvas.shape[0])
    _keep(painting, canvas, wanted, base.with_name(base.name + ".greedy"), started)
    if args.method == "descent":
        from painter.refine import refine

        refined = refine(wanted, painting, args.steps, print, args.device)
        canvas = render(refined, args.width)
        _keep(refined, canvas, wanted, base.with_name(base.name + ".descent"), started)


def _compare(args: argparse.Namespace) -> None:
    plan = load_plan(args.folder / "plan.json")
    reference = Image.open(args.folder / "reference.jpg")
    made = ("hand", "directed", "refined")
    names = [name for name in made if _out(args.folder, f"{name}.png").exists()]
    pictures = [Image.open(_out(args.folder, f"{name}.png")) for name in names]
    width, height = pictures[0].size
    wanted = from_image(reference, width, height)
    errors = [
        region_errors(wanted, from_image(picture, width, height), plan) for picture in pictures
    ]
    print(f"{'region':<14}" + "".join(f"{name:>9}" for name in names))
    for region in errors[0]:
        print(f"{region:<14}" + "".join(f"{error[region]:>9.3f}" for error in errors))
    target = _out(args.folder, "sheet.png")
    view.sheet([reference, *pictures], ["reference", *names], 640).save(target)
    print(target)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="painter")
    commands = parser.add_subparsers(required=True)

    brushes = commands.add_parser("brushes", help="draw one sample of every brush")
    brushes.add_argument("folder", type=Path)
    brushes.set_defaults(run=_brushes)

    grid = commands.add_parser("grid", help="overlay a labelled grid on the reference")
    grid.add_argument("folder", type=Path)
    grid.set_defaults(run=_grid)

    replay = commands.add_parser("render", help="replay a stroke list into a picture beside it")
    replay.add_argument("strokes", type=Path)
    replay.set_defaults(run=_render)

    vector = commands.add_parser("svg", help="write a stroke list as SVG paths beside it")
    vector.add_argument("strokes", type=Path)
    vector.set_defaults(run=_svg)

    hand = commands.add_parser("hand", help="run the folder's hand-written stroke program")
    hand.add_argument("folder", type=Path)
    hand.set_defaults(run=_hand)

    fitted = commands.add_parser("fit", help="place strokes from the folder's plan")
    fitted.add_argument("folder", type=Path)
    fitted.set_defaults(run=_fit)

    refined = commands.add_parser("refine", help="move the fitted strokes by gradient descent")
    refined.add_argument("folder", type=Path)
    refined.add_argument("--steps", type=int, default=STEPS)
    refined.add_argument("--device", help="cpu or cuda, the graphics card when there is one")
    refined.set_defaults(run=_refine)

    paint = commands.add_parser("paint", help="paint any image, with no folder and no plan")
    paint.add_argument("image", type=Path)
    paint.add_argument(
        "--method",
        choices=("greedy", "descent"),
        default="greedy",
        help="greedy places the strokes one by one, descent then moves them all together",
    )
    paint.add_argument("--strokes", type=int, default=STROKES, help="the most strokes to place")
    paint.add_argument("--steps", type=int, default=STEPS, help="gradient steps under descent")
    paint.add_argument("--width", type=int, default=WIDTH, help="the working width in pixels")
    paint.add_argument("--device", help="cpu or cuda, the graphics card when there is one")
    paint.add_argument("--out", type=Path, help="where the results go, beside the image if unset")
    paint.set_defaults(run=_paint)

    compare = commands.add_parser("compare", help="score each painting against the reference")
    compare.add_argument("folder", type=Path)
    compare.set_defaults(run=_compare)

    args = parser.parse_args(argv)
    args.run(args)
