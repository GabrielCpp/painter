# painter

An experiment: how well does a text model paint a photo with artist brushes?

The brush engine stamps dabs along a path, the way tablet painting software does.
Pressure sets the size and the flow. Each brush has its own bristle streaks, dryness
and smudge. A painting is a list of strokes, so it replays to the same pixels at any
size.

The same reference is painted twice.

- **hand**: the model writes every stroke itself in `hand.py`. It sees the reference
  only as a picture with a grid over it and never reads a pixel.
- **directed**: the model writes `plan.json`. The plan names the regions, the brush
  and size of each pass, and the way the strokes run. A fitter then places each
  stroke against the reference.

## Run it

```bash
uv sync
uv run painter grid paintings/cat
uv run painter hand paintings/cat
uv run painter fit paintings/cat
uv run painter compare paintings/cat
uv run painter svg paintings/cat/out/directed.strokes.json
```

Every command writes into `paintings/cat/out/`. `compare` prints how far each
painting sits from the reference per region and writes `sheet.png`, the three
pictures side by side.

`svg` writes a stroke list as a vector picture made of paths alone: one for the
ground and one filled outline per stroke, in painting order. An outline follows the
stroke and widens with the pressure. Its opacity stands for how much paint the brush
lays down. The bristle streaks, the soft edges and the smudge do not survive, so the
vector picture looks crisper than the painted one.

## The plan

A region is one or more polygons, in fractions of the picture. A polygon only says
where a stroke may start. A stroke stops where the canvas is already closer to the
reference than its own colour, so a rough polygon is enough.

A pass names a brush, a radius, a longest stroke and an error threshold. Its flow
says which way the strokes run. A region may carry a flow too. Its passes use it
and override only the keys they name.

| mode | strokes run |
| --- | --- |
| `angle` | at a fixed angle |
| `contour` | along the edges in the picture |
| `spine` | along the nearest line the plan draws |
| `radial` | away from a centre |

`edges` between 0 and 1 pulls any mode toward the contours where the picture has a
strong edge.

## First result

![reference, hand and directed](paintings/cat/out/sheet.png)

The hand painting gets the scene right and the cat wrong. The cat is a flat shape
with a face drawn on it. The directed painting is a likeness. It sits about eight
times closer to the photo over the whole picture, and about thirty times closer
around the eyes and nose.
