import argparse
import importlib.util
import time
from pathlib import Path

from PIL import Image

from painter import strokes, view
from painter.engine import from_image, render, to_image
from painter.fitter import fit, load_plan, region_errors
from painter.svg import to_svg

WIDTH = 1280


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


def main() -> None:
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
    refined.add_argument("--steps", type=int, default=300)
    refined.add_argument("--device", help="cpu or cuda, the graphics card when there is one")
    refined.set_defaults(run=_refine)

    compare = commands.add_parser("compare", help="score each painting against the reference")
    compare.add_argument("folder", type=Path)
    compare.set_defaults(run=_compare)

    args = parser.parse_args()
    args.run(args)
