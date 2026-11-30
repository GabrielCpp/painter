import math
from collections.abc import Sequence

from PIL import Image, ImageDraw

from painter.brushes import BRUSHES
from painter.engine import render, to_image
from painter.strokes import Sketch


def grid(image: Image.Image, width: int) -> Image.Image:
    height = round(width * image.height / image.width)
    out = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(out, "RGBA")
    for tick in range(1, 20):
        major = tick % 2 == 0
        fill = (255, 255, 255, 190) if major else (255, 255, 255, 70)
        x = round(width * tick / 20)
        y = round(height * tick / 20)
        draw.line([(x, 0), (x, height)], fill=fill, width=1)
        draw.line([(0, y), (width, y)], fill=fill, width=1)
        if major:
            label = f"{tick / 20:.1f}"
            for anchor in ((x + 3, 2), (x + 3, height - 14), (3, y + 2), (width - 24, y + 2)):
                draw.rectangle(
                    [anchor, (anchor[0] + 20, anchor[1] + 11)], fill=(0, 0, 0, 170)
                )
                draw.text(anchor, label, fill=(255, 255, 0, 255))
    return out


def sheet(images: Sequence[Image.Image], labels: Sequence[str], width: int) -> Image.Image:
    height = round(width * images[0].height / images[0].width)
    band = 22
    out = Image.new("RGB", (width * len(images), height + band), (20, 20, 20))
    draw = ImageDraw.Draw(out)
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        resized = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        out.paste(resized, (index * width, band))
        draw.text((index * width + 8, 5), label, fill=(240, 240, 240))
    return out


def brush_sheet(width: int) -> Image.Image:
    names = list(BRUSHES)
    sketch = Sketch(aspect=2.0, ground=(0.93, 0.9, 0.84))
    for row, name in enumerate(names):
        y = (row + 0.5) / len(names)
        wave = [
            (0.05 + 0.5 * t, y + 0.05 * math.sin(t * 9.0), 0.25 + 0.75 * math.sin(t * math.pi))
            for t in (i / 12 for i in range(13))
        ]
        sketch.stroke(name, 0.022, (0.12, 0.2, 0.42), wave)
        sketch.stroke(name, 0.022, (0.75, 0.3, 0.12), [(0.62, y), (0.78, y), (0.95, y)])
        sketch.stroke(name, 0.022, (0.15, 0.4, 0.2), [(0.7, y - 0.07), (0.72, y + 0.07)])
    out = to_image(render(sketch.painting(), width))
    draw = ImageDraw.Draw(out)
    for row, name in enumerate(names):
        draw.text((6, round(out.height * row / len(names)) + 4), name, fill=(0, 0, 0))
    return out
