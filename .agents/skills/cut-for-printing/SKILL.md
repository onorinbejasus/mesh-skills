---
name: cut-for-printing
description: >-
  Split a painted multicolor job into parts that print faster or cleaner (limbs,
  heads, wings, tails, or flat-backed backdrops/reliefs) with hidden seams, glue
  clearance, editable alignment-pin holes, and cross-printer XL 5T slot remapping.
  Use when a model needs heavy supports, prints too slowly as one piece, or the user
  asks to cut, split into plates, or speed up a multicolor print.
---

# Cut a model for printing

`indx_pipeline.py cut JOB` takes a painted job (from `prepare`, or the user's saved 3MF via `--project`) and
writes a new folder `JOB-cut/` with a multi-object project: each part has its paint, is already turned to its
print orientation, and has pin holes as **negative volumes** (editable in PrusaSlicer). The job folder and any
saved paint are never touched. Code: `indx/cut.py`; 3MF writer: `write_parts_3mf` in `indx/threemf.py`.

## Workflow
1. **Ask what is hard to print** if the user didn't say. Their judgment of what to detach beats the cost
   model (see "Limits"). Get a point on each piece: model mm, from `inspect` grids or the job's preview.
2. Run with targets (preferred):
   ```bash
   .venv/bin/python indx_pipeline.py cut jobs/roar-200mm-xl-v5 --detach=30,1,125 --detach=-30,1,125
   ```
   or let the AI on gojo find the pieces: `--find arm` (each found region becomes a target). Use `--avoid
   "face,hand"` on figurines so no seam crosses them. Both need gojo up (`gojo_status`).
3. Show the user `seams.png` (magenta = seams on the assembled figure; panel 4 = close-up of cut 1),
   `parts.png` (parts as laid out, red = needs support) and the CUT.md numbers: seams, visible seam mm,
   pins, support before/after, and the sliced time and grams with organic supports.
4. Iterate: to move a cut, edit `center`/`normal` in `JOB-cut/cut.json` and re-run with `--use` into a
   new `--out` (`-cut-v2`). `--use` skips the search (about 10 s instead of 2 min).
5. Hand off. The user checks seams, orientation and supports in PrusaSlicer and prints. Never print.

Without `--detach`/`--find` the tool runs in **auto mode**: it adds cuts only while they pay for themselves
and lists other options under "Other pieces that could come off". Treat auto output as suggestions and
review the seams before showing them. On roar, auto mode once preferred cutting the front of the face off
(to avoid supports in the open mouth); `--avoid face` prevents that.

## How it decides
- **Cut = one loop, not an infinite plane.** A plane through a limb cuts only the closed loop around its
  center point (faces within `radius`). Candidates come from medial points (the limb axis by PCA) with
  tilts up to 80°, which yields the steep shoulder planes.
- **Handles need two cuts.** If a limb touches the body twice (fist fused to the hip), single loops don't
  separate it, and the search tries pairs. Roar's arms turned out to be attached only at the shoulder.
- **Seam cost** = loop length x display visibility (viewers walking around the figure, front weighted 1.0,
  back 0.4), x0.4 where the seam runs along a paint boundary, +3 per filament it crosses, and a shape
  factor from `concavity()`: down to x0.4 in folds and creases, up to x1.5 on round bulges (a ring around a bicep).
- **Symmetric models get matching cuts.** If the model mirrors about x (median mismatch under 1.5% of its
  size), every move is paired with its mirror image, so both arms get the same seam.
- **Printability** per part, in its best orientation (64 directions + cut-face-down; the main part stays
  upright unless `--free-main`): overhang area weighted by visibility, supports that stand on the model
  (scar both surfaces), **trapped** supports (model within 6 mm on 3+ sides: hard to remove), support
  volume, and a bed-contact stability term.
- The objective adds `--seam-weight` (5) per visible mm and `--part-cost` (150) per extra part.
- Planning runs on an 80k-face copy; the chosen planes are re-made on the full mesh. Split triangles keep
  their parent's filament (sub-triangle brush detail on those few faces becomes whole-triangle);
  every other face keeps its exact paint code. Caps take the seam's majority filament.

## Reading the result
- **Recommend two plates** on tool changers. A part printed beside the main body adds two tool changes
  (plus purge) on every shared layer: roar's skin arms next to black pants took the one-plate print from
  489 to 948 changes (16h20 → 18h31). `*-plate1-main.3mf` + `*-plate2-parts.3mf`: 14h18 (361 changes) +
  2h47 (20 changes). (Those numbers used 0.12mm SPEED with a wipe tower; the user's XL setup is now
  0.15mm STRUCTURAL without one: roar 9h23 + 1h46.) Each detached part uses its majority filament as its base (infill), so a one-color
  part needs no changes.
- The win is quality more than time: on roar, support volume about halved, with no supports under the fists or
  in the gap between forearm and torso. Total time can go up slightly. Say so.
- A cut's body-side cap must not face down. A flat armpit cut leaves a downward stump that needs its
  own supports; the cost model catches this, so the search prefers steep sideways planes.
- `pin: cross-section too thin` means no hole fits (default Ø2 mm, 1 mm wall). Glue alone or add a pin by hand.
- Seams along creases (deltoid/pec line, waistband, collar, boot tops) hide best. A seam ring around
  a bare forearm does not.

## Other models (tested on roar and on the Meshy kneeling figurine `jobs/manfig-120mm-xl-cut-ai`)
- **Meshes that are split, open or dirty work.** Meshy often exports a figure as several overlapping meshes
  (head, body, cap), not watertight, with dozens of loose specks. Overlapping or touching meshes count as
  one solid (`contact_links`), loose uncut shells under 50 mm² ride with the main part (`LOOSE_MM2`), and
  loops that cross an open or flipped edge are skipped. Expect fewer usable loops (13.5k vs roar's 21k).
- **Targets take the smallest piece that holds them.** "arm" means the arm, not the upper body that also
  contains it (a cheap waist cut did exactly that on the figurine). A cut that another cut makes
  redundant is dropped, as long as every target still comes off.
- **Cutting doesn't always pay.** Where hands rest on the body (hand on chest, fist on hip), each arm is
  a closed loop that needs two cuts, and support gains are small (figurine: 53.6 → 49.5 cm³). Say so, and
  let the user decide whether a seam is worth it. Auto mode makes no cut in that case.
- **The AI may find only part of a limb** (figurine: 74 + 31 mm² on one arm, none on the arm across
  the chest). Check the `'arm': N target piece(s)` line, and add `--detach` points for anything missed.
- **Spools changed since the job was painted?** `--printer xl-025` writes current presets; `--remap 1=3,...`
  moves the paint (old=new).
- Size: thresholds are in mm (min cross-section 12 mm², 2 mm pins, radius 2·thickness + 6 mm), so they suit
  figures from about 80 mm up. On small models expect `pin: too shallow` and use `--pin 1.2` or glue.
- The model's front must face -y (as `prepare` orients it): visibility weights the front 2.5x the back.
- `--project` takes a single-object save. Delete extra objects you added in PrusaSlicer first.

## Limits
- **Where you point decides what comes off.** `--detach` takes the smallest piece that contains the point.
  Roar points at the elbow took forearm + fist off (ring above the elbow). To take the whole limb off, point
  near the shoulder, or use `--find arm` (the target must be 75% inside one piece).
- On roar's bare shoulders no cut runs in a real fold. The over-the-shoulder deltoid line is long and convex,
  so whole-arm cuts land as a ring under the deltoid. Show the user the options; they choose.
- The cost weights are judgment calls. When the user says a piece must come off, use `--detach`
  even if auto mode disagrees.
- Planar cuts only in `indx/cut.py` (no keyed, stepped or curved seams); one pin per cut, so the shape of the cut locks rotation.
- Parts are laid out on the bed in one pass. If one doesn't fit, CUT.md says so; press A in PrusaSlicer.

## Smooth seam-following relief/backdrop splits (non-planar)
When a figurine is fused to a **flat-backed relief or backdrop** (e.g., `chibi-duo-christmas-2026`: two kids fused to a flat-backed Christmas tree along a 4,548-edge crease whose `Y` varies 15 mm from base to head), a planar cut either slices ornaments/medallions or chops into the foreground subject. Instead:
1. **Smooth RBF heightfield + `manifold3d` boolean:** Fit a thin-plate-spline `Y(x, z)` to the exact color-crease loop (`MAE < 0.1 mm`) so the seam is 100% hidden from the front and each part keeps only its own colors (e.g., Tree = 5 colors, Kids = 7 colors with `0.0 g` Green).
2. **Front-of-backdrop air-gap clamp (prevents scragglers):** On a `0.25 mm` `(X, Z)` grid, clamp `YY <= Y_front_backdrop - 0.15 mm` across every front-facing backdrop triangle. Without this clamp, the spline bridges open air gaps behind ears/hair curls and bites off jagged backdrop fins (`41.68 -> 0.38 mm²`, `0.0 mm³` loose fragments). Verify with a scraggler audit (`total orig-backdrop area on foreground < 1 mm²`, `0.0 mm³` loose fragments).
3. **Smoothstep interior glue clearance:** Keep `0.00 mm` gap along the outer perimeter seam (zero visible gap) and smoothly ramp inward to `0.20 mm` (`0.6–3.2 mm` from the rim) so rigid PLA parts seat flush with glue room.
4. **Cyclic vertex-order alignment for sub-triangle paint:** `manifold3d` cyclically rotates `(v0, v1, v2)` on ~80% of untouched triangles, which rotates PrusaSlicer `mmu_segmentation` quadtree splits by 120°. Before transferring/remapping sub-triangle codes (`userpaint.explicit_code` / `remap_code`), match each untouched face to its original vertices and roll `(v0, v1, v2)` back to the original cyclic order.
5. **Coaxial `NegativeVolume` pin holes + printable pins:** Create two `Ø2.5 mm × 5.5 mm` cylinders along the assembly slide axis in the shared pre-transform frame, transform them identically to each part (preserving exact coaxial alignment across rotations like laying the backdrop flat on its back), and tuck two printable `Ø2.25 mm × 9.5 mm` chamfered pins (`1.5 mm` length reserve) onto the backdrop plate in base color.
6. **Parallel 2-printer speedup:** If the flat-backed backdrop uses `<= 5` colors, remap its slots onto `xl-025` (keeping existing XL spools in place via `remap_code`, `35 °C` BiQu Cryo bed, zero supports) and run it in parallel with the foreground plate on INDX (`21h 28m -> ~13h 25m` wall-clock on `chibi-duo-christmas-2026`).

## Multi-plate non-planar figurine splits (`Neck` / `Hat`) & INDX PETG support plates
When planar `indx/cut.py` reports `0 pieces can come off` because hair curls or a beard fuse into a collar (`chibi-gulpin` v18):
1. **Topological body/head classification:** Flood-fill from the base (`Z < 55`) across garment/collar slots so inner collar faces stay on the body while overhanging chin/hair faces stay on the head; extract the 360° seam loop and fit a thin-plate-spline `Z(x, y)` (`MAE ~ 0.04–0.19 mm`).
2. **Vertex-level air-gap clamping:** Rasterize `body_max_z` and `head_min_z` from triangle vertices (not just centroids) to clamp `ZZ` above outer collar bumps (`only_b`), below cantilevered beard/hair tips (`only_h`), and inside vertical gaps (`both_gap`), with `0.00 → 0.20 mm` smoothstep interior glue clearance.
3. **Preserve `slic3rpe:custom_supports` & zero disallowed sub-triangle slots:** After `manifold3d` booleans and cyclic `(v0, v1, v2)` vertex-order rollback, copy both `mmu_segmentation` and `custom_supports` verbatim, and remap minor sub-triangle slots on cut-border faces via `userpaint.remap_code(cd, base, remap)` so unused filaments stay strictly `0.00 g` on each plate.
4. **Coaxial `NegativeVolume` pins across chained splits:** Check `>= 3.0 mm` wall clearance against the original outer surface (`Ø4.0 × 10.0 mm` hole + printable chamfered `Ø3.75 × 9.0 mm` pin), and carry existing `NegativeVolume` meshes verbatim when splitting a previously cut part again (e.g., Head → Head-Only + Companion/Hat).
5. **Freeing an INDX slot for PETG zero-weld interface:** Splitting an 8-color figurine into Body (6 colors) + Head (4–6 colors) + Hat/Companion (3 colors) frees a toolhead (`T6`) for dedicated PETG interface (`contact_distance = 0`, `interface_layers = 2`, `interface_spacing = 0`, `interface_speed = 25`, `synchronize_layers = 1`, `bed_temperature = 35` on the PETG slot). Always lock `support_material_extruder` to a specific **PLA** slot (never `0`) and prefer `Snug` (`2.0 mm` spacing, `buildplate_only = 1`) on short plates.
