import argparse
import importlib.util
import time
from pathlib import Path

from PIL import Image

from painter import strokes, view
from painter.engine import render, to_image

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
    target = args.strokes.with_name(args.strokes.name.removesuffix(".strokes.json") + ".png")
    to_image(render(painting, WIDTH)).save(target)
    print(f"{target}: {len(painting.strokes)} strokes")


def _hand(args: argparse.Namespace) -> None:
    started = time.monotonic()
    painting = _load_program(args.folder / "hand.py").paint()
    strokes.save(painting, _out(args.folder, "hand.strokes.json"))
    target = _out(args.folder, "hand.png")
    to_image(render(painting, WIDTH)).save(target)
    print(f"{target}: {len(painting.strokes)} strokes, {time.monotonic() - started:.1f}s")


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

    hand = commands.add_parser("hand", help="run the folder's hand-written stroke program")
    hand.add_argument("folder", type=Path)
    hand.set_defaults(run=_hand)

    args = parser.parse_args()
    args.run(args)
