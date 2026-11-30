# painter

An experiment: how well does a text model paint a photo with artist brushes?

The brush engine stamps dabs along a path, the way tablet painting software does.
Pressure sets the size and the flow. Each brush has its own bristle streaks, dryness
and smudge. A painting is a list of strokes, so it replays to the same picture at any
size.

The same reference is painted twice.

- **hand**: the model writes every stroke itself in `hand.py`. It sees the reference
  only as a picture with a grid over it and never reads a pixel.
- **directed**: the model writes `plan.json`. The plan names the regions, the brush
  and size of each pass, and the way the strokes run. A fitter then places each
  stroke against the reference.

A third painting, **refined**, takes the directed strokes and moves all of them
together by gradient descent.

## Paint any image

```bash
uv run painter paint photo.jpg
uv run painter paint photo.jpg --method descent
```

`paint` needs no folder and no plan. It builds a plain plan from the stroke budget:
one region over the whole picture, with up to five passes whose brushes halve in
size from a wash down to a liner.

- `--method greedy` is the default. The fitter places the strokes one by one and
  writes `photo.greedy.png` and `photo.greedy.strokes.json`.
- `--method descent` paints the greedy picture first. Gradient descent then moves
  all those strokes together and writes `photo.descent.png` and
  `photo.descent.strokes.json` beside the greedy pair.

| option | default | sets |
| --- | --- | --- |
| `--strokes` | 6000 | the most strokes to place |
| `--steps` | 100 | the gradient steps under descent |
| `--width` | 1280 | the working width in pixels |
| `--device` | the card when there is one | `cpu` or `cuda` |
| `--out` | beside the image | the folder the results go to |

Each result prints its stroke count, its distance from the image and the time since
the command started. `painter svg photo.descent.strokes.json` turns either stroke list into a
vector picture.

## Run the cat

```bash
uv sync
uv run painter grid paintings/cat
uv run painter hand paintings/cat
uv run painter fit paintings/cat
uv run painter refine paintings/cat
uv run painter compare paintings/cat
uv run painter svg paintings/cat/out/directed.strokes.json
```

Each of these writes into `paintings/cat/out/`. `compare` prints how far each
painting sits from the reference per region and writes `sheet.png`, the pictures
side by side.

`refine` and `paint --method descent` need PyTorch. `uv sync` installs the processor
build, which is slow at this size. On a machine with a graphics card, install a CUDA
build of `torch` in the environment and run with `uv run --no-sync`. A plain `uv run`
puts the processor build back.

`svg` writes a stroke list as a vector picture made of paths alone: one for the
ground and one filled outline per stroke, in painting order. An outline follows the
stroke and widens with the pressure. Its opacity stands for how much paint the brush
lays down. The bristle streaks, the soft edges and the smudge do not survive, so the
vector picture looks crisper than the painted one.

## The plan

A region is one or more polygons, in fractions of the picture. A polygon only says
where a stroke may start. A stroke runs both ways from its start and ends where the
reference leaves its colour, so a rough polygon is enough. It travels four radii
before paint that already matches may stop it. Most strokes are then marks with a
direction. A stroke boxed in by colour changes stays a dab. At 6,000 strokes one in
ten runs under two radii.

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

`strokes` at the top of the plan caps the whole painting. Each pass takes a `share`
of what is left, 1 when it names none. Within a pass the budget goes to the spots
furthest from the reference. A pass that needs less than its share leaves the rest to
the passes after it. A plan with no `strokes` paints until every pass is content.

## Results

![reference, hand, directed and refined](paintings/cat/out/sheet.png)

The hand painting gets the scene right and the cat wrong. The cat is a flat shape
with a face drawn on it. The directed painting is a likeness in 6,000 strokes. It
sits about four times closer to the photo over the whole picture, and about thirteen
times closer around the eyes and nose.

## What the stroke budget showed

![the cat with no cap and at three budgets](paintings/cat/out/budgets.png)

The first directed painting had no cap. It took 38,942 strokes, and half of them
were five pixels long or less. That is closer to copying the photo dot by dot than to
painting it. Making every stroke run changed the look of the fur and not the score.

| strokes | distance from the photo |
| --- | --- |
| 3,000 | 0.042 |
| 6,000 | 0.036 |
| 12,000 | 0.031 |
| 47,370, no cap | 0.019 |

The cat is a likeness from 3,000 strokes on. Past 6,000 the extra strokes buy
floorboards and cabinet glass.

The plan does not bring the picture closer to the photo. At 6,000 strokes a plan
with one region and no directions scores 0.029 over the whole picture, against 0.036
for the cat's plan. Around the eyes and nose it scores 0.036 against 0.015. The plan
moves strokes from the background to the cat and lays the fur along the body.

## What gradient descent showed

![greedy and descent at 3,000 and 6,000 strokes](paintings/cat/out/descent.png)

The fitter is greedy. A stroke that is on the canvas never moves again, so every
later stroke works around the earlier ones. `refine` keeps the strokes, their order
and their brushes. It then moves, turns, bends, resizes and recolours all of them at
once, each step in the direction that brings the whole picture closer to the photo.

| strokes | greedy | after descent |
| --- | --- | --- |
| 3,000 | 0.042 | 0.017 |
| 6,000 | 0.036 | 0.014 |
| 47,370, no cap | 0.019 | 0.007 |

The plateau of the stroke budget came from the frozen strokes and not from their
number. After descent, 3,000 strokes sit closer to the photo than 47,370 greedy ones
over the whole picture. The fur is the exception. On the cat's body and whiskers the
47,370 greedy strokes still beat 6,000 strokes after descent, 0.016 against 0.019 and
0.008 against 0.016.

![greedy and descent at 47,370 strokes](paintings/cat/out/descent-47370.png)

Descent helps as much when the strokes are many and small. The uncapped cat goes
from 0.019 to 0.007, and the floorboards and the things behind the cabinet glass
come out.

Descent needs a picture it can take a slope of, and the brush engine stamps dabs one
by one. `refine.py` holds a second renderer in PyTorch that computes how much paint
a stroke leaves on each pixel from the same brush numbers. On the 6,000 stroke cat
the two renderers score the same against the photo. Every score on this page comes
from the brush engine.

Left free, descent folds a stroke into a scribble that fills a blob. A stroke is
therefore a heading, a length and four bounded turns of 45 degrees at most. It keeps
a run of four radii, or its own run where the fitter left it shorter, and its radius and length stay between half and double the ones the
fitter chose.

The gain is uneven. The wall goes from 0.047 to 0.009 and reads as a smooth gradient
more than as paint. The cat's body moves least, from 0.031 to 0.019. The dry brush
marks on the fur stay as the brush leaves them, because the second renderer sees
their average and not each bristle.

Descent costs far more than the fitter. On a graphics card with 4 GB of memory one
step takes about ten seconds over 6,000 strokes and about a minute over 47,370. Most
of the gain comes in the first 50 steps.
