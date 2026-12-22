# Bellsprout chibi (150 mm, INDX) and its glasses (XL 0.25)

A chibi man holding a Bellsprout, from Meshy project `5fe9d8e1` (`bellsprout-chibi-sculpt.glb`).
Both prints were started on 2026-12-21. How they came out is not recorded yet.

## Files to print from

| Part | Project | Printer | Slice |
|---|---|---|---|
| Figure | `jobs/bellsprout-chibi-150mm-indx-v11/` | INDX | 7h 57m, 119.1 g, 1,056 tool changes |
| Glasses | `jobs/bellsprout-chibi-glasses-150mm-xl/` | XL 0.25 | 8m, 0.64 g, 1 tool change |

`jobs/`, `manual/` and `overrides/` are not in git. On this Mac:
- The v11 3MF is the user's own save (2026-12-21 19:47) and is the version that was printed. Its paint and
  settings differ from what `report.json` describes. Copies of the v8, v9, v10 and v11 saves are in `manual/`.
- v10 is the project v11 was made from. v1 to v9, the cut builds and the hanging-ornament builds went to the
  Trash on 2026-12-21.

Spools on the INDX: T1 Black, T2 White, T3 Polymaker Matte Wood Brown (skin), T4 Dark Green, T5 Overture Red,
T6 Overture Chocolate (stem and roots), T7 Sunlu Blue (not used by this model), T8 Sunlu Yellow.

## How it got there

| Version | Change |
|---|---|
| ornament 90 / 150 mm | First runs, with the hanging loop. Replaced by the loop-free sculpt at 150 mm |
| v1 to v5 | Blush strokes kept, stubble shadow under the jaw removed, stem and roots one color, jeans and collar cleaned |
| v6 | Black on hidden arm and leaf sides fixed at the cause (`visibility.unify_enclosed`) |
| v7, v8 | Fist, thumb, leaf and chin specks fixed. Unreadable shirt logo removed (about 110 tool changes) |
| v9 | The user's hand cleanup of v8, plus the new `smooth-edges` |
| v10 | The user's save of v9 with the blush redrawn as bold strokes |
| v11 | The user's save of v10 with their organic support settings and the loaded spools, then their last touch-ups |

The user dropped the cut version (Bellsprout printed separately) after v6.

## Settings the user changed in the printed save
Compared with v11 as generated: gyroid infill (was grid), seam position nearest (was aligned) with scarf seams on
contours, avoid crossing perimeters on (max detour 2), support contact distance 0.22 mm (was 0.17), and 2
rectilinear support interface layers (was 1, auto).

## What we learned
Details are in the `enhance-paint-details` skill.
- **Contact gaps are not cavities.** An arm pressed on a shirt hides surfaces whose texture is right.
- **Ragged edges came from texture noise**, not a coarse mesh. `smooth-edges` fixes them. It holds 1 mm around
  hand paint, because cleaning one side of an edge makes the whole edge the user's.
- **Judge thin strokes on G-code.** The 0.3 to 0.6 mm blush hatching looked fine in renders and sliced into dashes.
  Each layer has to cross a stroke, and each gap, for about 1 mm.
- **Build from the user's newest save**, patching its paint, so their presets and settings survive.

## The glasses
The black browline glasses were too thin to print on the figure, so they are a separate part to glue on.
The scripts are in `jobs/_bellsprout/glasses/`. To rebuild after changing `design.py`:
```bash
.venv/bin/python jobs/_bellsprout/glasses/design.py
.venv/bin/python jobs/_bellsprout/glasses/render.py
.venv/bin/python jobs/_bellsprout/glasses/make_3mf.py jobs/NEW_FOLDER
```
- Colors: black (T4) brow bar, end pieces and temples; white (T5) lower rims in place of the clear ones.
- It prints upside down, with the brow bar and temples flat on the bed, a 3 mm brim and no supports.
- The rim stops where the Bellsprout's lips press on the cheek, and the temple on that side is a short stub.
- Smallest gap to the figure in the model: 0.17 mm. Glue at the bridge, the long temple's tip and the stub.

The method for any add-on part is in [WORKFLOW.md](WORKFLOW.md), "Parts printed separately".
