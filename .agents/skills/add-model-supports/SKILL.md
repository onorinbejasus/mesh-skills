---
name: add-model-supports
description: Add FDM-native modeled breakaway supports (cross-ribbed pillars with flat landing pads, contour-following breakaway fins, and X-truss cross-braces) directly into a painted 3MF as editable ModelPart sub-volumes instead of relying solely on slicer auto-supports. Use when a model has fragile overhangs, long wings/weapons/tails, or hanging tips where slicer organic supports fail, wobble, or scar surfaces, or when the user asks to add built-in/modeled support beams, fins, or braces.
---

# Add modeled FDM breakaway supports

`indx_pipeline.py add-supports SOURCE --out OUT.3mf` injects FDM-native modeled supports directly
into a painted 3MF project as separate named `ModelPart` sub-volumes (`indx/supports.py`).

Why use modeled FDM supports instead of (or alongside) PrusaSlicer's auto-supports:
- **Zero paint loss:** the model's mesh and exact `slic3rpe:mmu_segmentation` sub-triangle paint stay
  byte-for-byte untouched.
- **Built for FDM stiffness (no tall skinny sticks, zero floating parts):**
  - **Bed-grounded by default (`z = 0`):** Every support starts on the build plate so PrusaSlicer
    never flags `"Floating bridge anchors"`. Tight interior cavities (e.g., inside a mouth) stay
    clean for light paint-on organic supports, or pass `--allow-on-model` for seated cavity pillars.
  - **Cross-ribbed (`+`-profile) pillars** (`6.0 mm` span, `1.6 mm` 4-perimeter walls, `10 mm` Cryo
    bed feet) resist lateral Input Shaper nozzle forces without triggering `"Thin fragile part"`.
  - **Contour-following breakaway fins** trace elongated overhang ridges (hugging the bed-clear edge
    around lower limbs/paws) with a `1.6 mm` wall, `2.6 mm` flat beveled top shelf, flared bed foot,
    and perpendicular stabilizer ribs.
  - **Diagonal X-truss cross-braces (`<= 44°` from vertical, zero horizontal bridging) + bed tie-bars**
    lock nearby tall pillars into one rigid anchored tower.
  - Conservative lean limit (`<= 25°` from vertical, 8-ray symmetric clearance) so angled buttresses
    stay compact, mirror-symmetric, and curl-free.
- **Layer-matched clean release (`--contact`):**
  - `gap` (default, same-material PLA): flat beveled landing pads/shelves spaced **1 layer height**
    below the overhang (auto-read from the 3MF's `layer_height`: `0.20 mm` on INDX, `0.15 mm` on XL).
  - `clip-tab`: pads stop `1.4 mm` below with a `0.55 mm` serrated breakaway tooth that anchors sharp
    curling tips and clips cleanly with flush cutters.
  - `dissimilar`: `0.0 mm` flush cradle/fin for a dissimilar breakaway filament (e.g., PETG on a PLA
    model via `--slot N`).
- **Automatic color matching:** by default (no `--slot`), each support volume automatically matches
  the painted filament slot of the surface it touches (so any tiny interface mark blends in
  invisibly; cross-color trusses inherit the base extruder). Pass `--slot 0` for base extruder only,
  or `--slot N` for a dedicated/dissimilar breakaway filament (e.g. PETG).

## When to use this vs. `cut-for-printing`
- **Use `add-supports`** when the model stays one piece and needs reliable mechanical support under
  specific hanging tips, fangs, claws, wings, or weapons (or cross-braces stabilizing tall thin parts).
- **Use `cut-for-printing`** when a whole limb/head would require dense supports everywhere or trapped
  supports between limbs and torso.

## Workflow
1. **Locate the problem overhangs.** Check the job's `preview.png`, `inspect` close-ups, or ask the
   user which overhang failed/wobbled. Coordinates are in **centered print mm** (`XY` centered on `0`,
   `Z = height above the bed`, after any `--place-rot`, scaling, or intentional bed sink).
2. **Run `add-supports` into a new `.3mf` or folder** (never overwrite a saved project):
   - **Mid-air islands only (recommended when pairing with PrusaSlicer auto-supports):** uses 2D
     layer-union slicing to support *only* features that start disconnected in thin air (hanging
     fangs, mask points, mouth tips, dipping wing tips), leaving sloping overhangs to the slicer:
     ```bash
     .venv/bin/python indx_pipeline.py add-supports jobs/NAME --out jobs/NAME-sup --islands-only
     ```
   - Auto FDM supports (full bed-grounded fins + braced pillars, 1-layer Z-gap auto-detected):
     ```bash
     .venv/bin/python indx_pipeline.py add-supports jobs/NAME --out jobs/NAME-sup --auto
     ```
   - Same-material with clip-off sacrificial tabs (best for sharp curling fangs/tips):
     ```bash
     .venv/bin/python indx_pipeline.py add-supports SAVED.3mf --out SAVED-sup.3mf --auto --contact clip-tab
     ```
   - Dedicated dissimilar breakaway spool (e.g. PETG in INDX slot 8 on a PLA print, `0.0 mm` gap):
     ```bash
     .venv/bin/python indx_pipeline.py add-supports SAVED.3mf --out SAVED-sup.3mf --auto --contact dissimilar --slot 8
     ```
   - Targeted pillars under specific tips (use `--at=` when `x` is negative) or explicit braces:
     ```bash
     .venv/bin/python indx_pipeline.py add-supports SAVED.3mf --out SAVED-sup.3mf \
       --at=-38,5,48 --at=38,5,48 --strut=-20,-10,55:20,-10,35
     ```
   You can combine `--auto`, `--at`, and `--strut` in one run. Legacy SLA-style tapered round pins
   remain available via `--style pin`.
3. **Review `*_supports.png`** (grey = model, coral = overhangs steeper than `--overhang`,
   emerald = contour fins, teal = ribbed pillars, cyan = X-truss braces & bed tie-bars; 4th panel
   zooms in on support #1) and the printed fin/pillar/truss table.
4. **Tune if needed:**
   - **Nozzle sizing:** `0.4 mm` INDX uses `--wall 1.2 --pad 3.6 --span 5.6 --foot 10` (defaults);
     for `0.25 mm` XL try `--wall 0.9 --pad 2.8 --span 4.4 --foot 8`.
   - **Z-gap tuning:** override the auto-detected 1-layer gap with `--z-gap 0.22` (looser snap-off)
     or `--z-gap 0.16` (tighter underside).
   - **Pillars only / no cross-braces:** pass `--no-fins` and/or `--no-braces`.
   - **Avoid model-to-model marks:** pass `--bed-only` to skip overhangs that can't route to `z=0`
     within `--max-angle` (default `28°` in FDM mode).
5. **Hand off to the user.** They open the new `.3mf` in PrusaSlicer, inspect the fins/pads/trusses,
   delete or tweak any individual `modeled support` sub-part, turn slicer auto-supports off (or paint
   enforcers only where still needed), slice, and print. Never upload or start a print.
