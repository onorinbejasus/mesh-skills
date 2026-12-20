# Paint pipeline v2: let the sculpt decide where colors change

Plan and proof of concept, 2026-12-18. Model: The Trails, 2026 (family plate). Built overnight from the v6
review: ragged eyes, peach and black blotches on the blanket, white fringes at Mom's neckline and cuff,
stray specks. The v6 result was called "slop".

**Result in one line:** three new label steps plus a mesh fix remove the blanket blotches, the neckline and
cuff fringes, the eye spikes and a whisker artifact that v6 already had. Print time and grams are unchanged.
The mouths, the palette and the eye shapes are not fixed yet; they are the phase 2 work below.

Files to look at first:
- `jobs/trails-2026-v7-150mm-indx-split/v6_vs_v7_closeups.png`: the screenshot areas, v6 top row, v7 bottom
  row, rendered from the 3MF paint codes as PrusaSlicer stores them.
- `jobs/trails-2026-v7-150mm-indx-split/audit_v7.png`: whole model.
- `jobs/_trails_v4/regions_before_after.png`: the label steps alone, on the full-resolution mesh.

## 1. Why v6 looked bad (measured, not guessed)

| Symptom in your screenshots | Cause | Evidence |
|---|---|---|
| Ragged, spiky eye outlines | (a) Meshy's texture is pixelated and offset from the sculpted eye socket. (b) Decimation to 650k faces leaves sliver triangles (8.7% of faces have aspect > 6, up to 3 mm long). PrusaSlicer's sub-triangle grid on a sliver is itself made of slivers, so one wrong cell becomes a 2 mm spike or whisker. | `diag_paint_vs_curvature.png`: paint edge sits 0.2 to 0.5 mm off the socket groove. Whisker trace: whiskers are absent from the full-resolution labels and present after projection onto sliver faces. |
| Peach and black blotches on the blanket | Baked shading. Shadowed tan quantizes to peach, deep folds to black. | 14 enclosed pieces under 12 mm², all within 35 L* of the blanket color, none following a sculpted line. |
| White fringe at the neckline and cuff | Texture highlights and color blending along an edge quantize to white. The fringe is 0.1 to 0.3 mm wide, below what a 0.4 mm nozzle can draw. | `thin_area` metric (regions narrower than 0.4 mm): 74.5 mm² over the model. |
| Red speck, small islands | Quantization noise. | 140 pieces under 1 mm² over the model. |
| Brown hair and tan clothes merge, tan T8 used for 5 browns | The palette has one tan for five browns. | Spool decision, not a code bug (section 6). |
| Mouths peach with white teeth | The new multi-view model's texture has no red mouth. | Phase 2: paint mouth interiors from the sculpt. |

The geometry is the cleaner source. The curvature map shows crisp line art (eye sockets, lash ridges,
mouth outlines, brows, the neckline groove, cuff ridges, penguin beak and eye), while the texture paint
ignores it. The strength of those lines varies tenfold, from |H| about 2 rad/mm at an eye socket to about
0.3 at the neckline, so no fixed curvature threshold finds them all.

## 2. Two shapes considered

**A. Keep the mesh, clean the per-face labels, project as today. Chosen.** Face order is unchanged, so
keep-paint, overrides and the fingerprint keep working. Each step is a function from labels to labels.

**B. Cut the mesh along a smooth label field (a conforming isoline cut).** This gives perfectly smooth
edges, but it re-triangulates, which breaks the fingerprint for hand paint and doubles the size of the
export path. Kept as the fallback if PrusaSlicer edges still look stepped after phase 2.

## 3. Execution flow

### Current (v6, Trails scripts)

```mermaid
flowchart LR
  CT[Meshy 12-color transfer 3MF] --> A[step_a_remap.py: 12 to 8 spools, eye, lash, beak rules, suppress_bridge_fringes]
  A --> B1[step_b_build.py: scale, place, decimate 1.68M to 650k]
  B1 --> B2[clean_seams.project_clean_subtri: depth-4 sub-triangle vote]
  B2 --> B3[pedestal, text, pins, carve tree, write_multivolume_3mf]
  B3 --> S[slice_plate.py: PrusaSlicer 2.9 CLI stats]
```

### Proposed (v7, as run tonight)

```mermaid
flowchart LR
  CT[Meshy 12-color transfer 3MF] --> A[step_a_remap.py: unchanged]
  A --> C0[regionpaint.sculpt_lines: line strength per face]
  C0 --> C1[merge_shading_blotches]
  C1 --> C2[clean_regions: crease-aware graph cut]
  C2 --> C3[remove_thin: nothing under 0.4 mm]
  C3 --> B1[decimate 1.68M to 650k]
  B1 --> R[meshrefine.split_long_edges: bisect slivers near paint edges, 650k to 809k]
  R --> B2[project_clean_subtri with ref_normals]
  B2 --> B3[pedestal, text, pins, tree, 3MF]
  B3 --> S[slice + compare_plates.py metrics]
```

What each new step does, and where it lives:

| Step | Function | What it changes | Trails numbers |
|---|---|---|---|
| Line strength | `indx/regionpaint.py: sculpt_lines(mesh, spec)` | Nothing. Per-face z-score of mean curvature against a 1.5 mm neighborhood, so a faint neckline groove and a deep eye socket both score as lines. | 2.4 s on 1.68M faces; 30% of faces score above 2.5 |
| Shading blotches | `merge_shading_blotches(mesh, labels, slot_l, spec, fixed, lines)` | A piece under 12 mm², at least 75% enclosed by one color, within 35 L* of it, with under 35% of its outline on a sculpted line, takes the enclosing color. | 14 pieces, 18.6 mm² |
| Boundary cleanup | `clean_regions(...)` | Alpha-expansion graph cut on faces within 1.6 mm of a boundary. Boundaries are cheap on sculpted lines and expensive on smooth skin, so edges move onto the grooves, wobble straightens and ribbons narrower than about 0.6 mm are absorbed. Small high-contrast pieces (catchlights, pupils, buttons) keep their core. `fixed` faces (your hand paint) never change. | 57,874 faces, 343 mm² relabeled (0.6% of faces) |
| Minimum width | `remove_thin(...)` | Regions narrower than the nozzle (0.4 mm) are repainted from their wider neighbors. A highlight line lying in a groove survives the graph cut (boundaries there are nearly free), so this has to be a separate rule. | 13.3 mm² |
| Sliver refinement | `indx/meshrefine.py: split_long_edges(V, F, select_fn, max_edge_mm)` | Conforming longest-edge bisection of faces within 0.6 mm of a paint boundary (center or any vertex). The mesh stays watertight and keeps its winding. | 649,906 to 808,828 faces; 3MF 12.3 to 15.0 MB |
| Projection vote | `clean_seams.project_clean_subtri(..., ref_normals=...)` | Optional: reference faces facing away from the target face do not vote. Little effect here; harmless. | |

## 4. Tests that prove the methods

`tests/test_regionpaint.py` (10 tests) and `tests/test_meshrefine.py` (1 test) run on synthetic meshes in
under a second. The full suite is 88 tests and passes.

| Test | What it proves |
|---|---|
| `Detector.test_groove_faces_score_far_above_flat_faces` | `sculpt_lines` finds a 0.25 mm groove: median score on the groove is more than 5x the flat surface. |
| `SnapAndBlotch.test_ragged_boundary_snaps_to_groove` | A ragged boundary 0.3 mm off a sculpted ring moves onto it (median radius 2.0 ± 0.06 mm), its wobble drops by more than 40%, and the share of boundary on the sculpt rises by more than 0.3. |
| `test_unsculpted_blotch_removed_sculpted_feature_kept` | A low-contrast blotch with no sculpt goes; a same-size feature with a sculpted outline stays. |
| `Protection.test_catchlight_survives_inside_pupil` | A 0.3 mm white catchlight in a black pupil survives the graph cut. |
| `Protection.test_fixed_faces_never_change` | Hand paint passed as `fixed` is untouched. |
| `Ribbons.test_thin_highlight_absorbed_wide_stripe_kept` | A 0.3 mm highlight is absorbed; a 1.5 mm stripe survives (the isoperimetric limit, handled by splitting the job into steps). |
| `MinimumWidth.*` (2 tests) | A 0.3 mm ribbon is removed; a 0.6 mm stripe and a protected 0.36 mm catchlight are kept. |
| `Metrics.*` (2 tests) | Fragment counts and the contour turning metric behave as specified. |
| `SplitLongEdges.test_selected_region_refined_mesh_stays_closed` | Refinement keeps the mesh watertight, winding-consistent, and the same area and volume; only the selected half is refined. |

## 5. Proof of concept on the Trails family

### Label steps, full-resolution mesh (`jobs/_trails_v4/regions_metrics.json`)

| Region | Pieces < 1 mm² | Pieces < 5 mm² | Under 0.4 mm wide (mm²) | Boundary on the sculpt |
|---|---|---|---|---|
| Boy face | 1 → 0 | 1 → 1 | 2.6 → 1.2 | 0.53 → 0.58 |
| Girl face | 0 → 0 | 0 → 0 | 1.4 → 1.2 | 0.48 → 0.54 |
| Penguin and blanket | 4 → 1 | 6 → 1 | 5.1 → 1.1 | 0.43 → 0.64 |
| Mom cuff and arm | 3 → 0 | 3 → 0 | 0.3 → 0.1 | 0.95 → 1.00 |
| Whole model | 140 → 12 | 161 → 17 | 74.5 → 41.8 | 0.66 → 0.78 |

Color area moves by at most 8.3 mm² per spool, so nothing grows or shrinks noticeably.

### As printed (v6 vs v7 plate 1)

| | v6 | v7 |
|---|---|---|
| Print time (PrusaSlicer 2.9 estimate) | 13h 18m | 13h 11m |
| Tool changes | 2,209 | 2,194 |
| Filament | 203.2 g | 202.3 g |
| Family faces | 649,906 | 808,828 |
| 3MF size | 12.3 MB | 15.0 MB |

What changed, as seen in `v6_vs_v7_closeups.png`:
- Neckline white fringe: gone. Cuff white fringe: gone.
- Blanket: the peach blotches and black streaks are gone.
- Girl's eyes: the spikes are gone and the catchlights are cleaner shapes.
- Penguin eye and beak: smooth outlines; the jagged black tongue under the beak is gone.
- Whiskers: v6 had black whiskers off the eye edges (also visible on Dad's eye in `audit_v6.png`). The sliver
  refinement removes them.

What did not change, honestly:
- The boy's eye outline is smoother but still follows the texture, not the full socket. The texture's black
  is smaller than the sculpted eye. This needs the eye fill rule (phase 2, item 1).
- The contour turning metric (radians per mm of boundary) barely moved at plate scale (0.62 → 0.62 on the
  boy's face). At this size it is dominated by the eyes' real curvature, so it is a poor judge; speck counts and
  the close-ups are the evidence. It stays in `paint_metrics.py` for the synthetic tests, where it does separate
  ragged from smooth (3.5 vs 1.2).
- Mom's neckline counts 11 tiny specks in v7 against 8 in v6 (in a 7.5 mm view). They are along the green/peach
  edge and smaller than 0.05 mm²; PrusaSlicer will not print them, but they are worth a look.

### How to reproduce

```bash
.venv/bin/python jobs/_trails_v4/step_a_remap.py
```
```bash
.venv/bin/python jobs/_trails_v4/step_c_regions.py
```
```bash
TRAILS_TAG=v7 TRAILS_LABELS=ref_regions.npz .venv/bin/python jobs/_trails_v4/step_b_build.py
```
```bash
.venv/bin/python jobs/_trails_v4/compare_plates.py
```
```bash
.venv/bin/python jobs/_trails_v4/slice_plate.py jobs/trails-2026-v7-150mm-indx-split/trails-2026-v7-plate1-family.3mf
```

v6 is untouched: `step_b_build.py` without `TRAILS_TAG` rebuilds v6 exactly (no refinement, no normal vote).

## 5b. Phase 2 started: eyes and mouths from the sculpt (v8)

`indx/outline.py`, run by `jobs/_trails_v4/step_d_features.py` after stage C. Seeds are the texture's black
eyes and white teeth (centers listed in the script, like `segment --center`).

| Step | Function | What it does |
|---|---|---|
| Refine | `meshrefine.split_long_edges` (now returns `parent`) | 0.12 mm edges within 6 mm of every seed, per-face data carried over |
| Eye outline | `eye_outline` | Ellipse fitted to the texture eye's outer outline (spikes down-weighted), then a polar dynamic-programming contour that follows the sculpted rim within 0.45 mm of it and the ellipse where the rim is faint (40-60% of each eye's rim scores as a line) |
| Eye paint | `paint_eye` | Iris circle fitted to texture black (skin inside the rim does not vote), catchlights = same-area moment ellipses (at least one per eye), sclera by angular sectors around the iris (never within 50 degrees of up), lash = texture black on the raised ridge, spikes outside the rim to skin |
| Mouth cavity | `mouth_recess` + `mouth_cavity` | A mouth is a cavity, not a flat patch: its edge is the convex lip ridge (mean curvature 2-2.5 rad/mm on Trails, skin ~0) and the walls under the lips face away from the viewer. A min cut on the surface between seeds surely inside (the deep recess, texture teeth sunk below the face) and the rim of a 7 mm patch, where crossing an edge costs its length x (0.03 + exp(-(H/0.8)^2)): the cheapest closed loop runs along the lip ridge, undercuts included |
| Mouth paint | `teeth_prior` + `paint_mouth` | Columns square to the mouth's long axis: teeth from the upper lip down to the highest convex ridge at least 0.3 mm under it and 0.25 mm inside the rim (the teeth's sculpted lower edge); texture white on surface open to view only says which columns have teeth. Corners without a ridge take the nearest ridge's height; heights over 1.5x the median are cut; the edge is smoothed across columns. Red for the rest |
| Specks | `drop_specks` | Black/white/red pieces under 0.6 mm² within 7 mm of a feature take their surroundings |

Tests (`tests/test_outline.py`, 9): ellipse fit, gap in a groove bridged, ragged undersized eye snaps to the rim,
eye fill + spikes + catchlight + side sclera + nothing under the lash, fixed faces, mouth cavity on a sunk
heightfield mouth (floor and walls inside, nothing past the lip; fails with the ridge term off), teeth from lip to
ridge with an undersized texture and a stray white patch (fails with the ridge off), specks. Full suite: 98 OK.

Rejected along the way (so nobody retries them): sculpt lines alone for eyes (the ellipse fit locks onto the lash
arc and brows); "inside the outermost closed line" for mouths (line bands merge with nose and cheek lines, area
swings 40 to 130 mm² with the gap-closing setting); recess depth alone for teeth (Dad's whole mouth slopes in,
teeth came out red); a global outward pull (escaped into smooth skin); a polar contour for mouths (the first v8:
a star-shaped outline in a projection can't reach the walls under the lips, the user saw large gaps); line-weighted
edges in the teeth/red cut (saw-toothed edge); any sculpted line as the teeth edge (the first one under the lip is
the concave groove where the lip rolls in); columns along world up (Dad's tilted mouth put a white wedge in a
corner).

Result: `jobs/trails-2026-v8-150mm-indx-split/` (REVIEW.md). Plate 1 13h 27m, 2254 tool changes, 204.9 g.

## 6. Phase 2: what is still wrong, in priority order

1. **Eyes from the sculpt.** (Done in v8, section 5b.) Fill each sculpted eye socket with black out to its rim, then put the iris and
   catchlight back from the texture inside it (`sculpt.fill_sculpt_regions` already implements your "fill each
   sculpted outline" rule; it needs the new `sculpt_lines` detector instead of a fixed |H| threshold). Test:
   synthetic socket with an undersized painted disc fills to the rim; catchlight preserved.
2. **Red mouths from the sculpt.** (Done in v8, section 5b, as a cavity cut along the lip ridge.) The mouth outline is a strong sculpted line on all four faces. Fill the
   region inside it below the teeth with red. Test: synthetic mouth groove; red fills inside, never crosses the lip.
3. **Palette and spools (your decision).** T8 tan stands in for five browns: Dad's and the girl's hair, the
   boy's pants, the blanket and the brows. A brown spool in place of one of the current eight would separate
   hair from clothes. I won't guess which slot; tell me what you can load and I'll update `config/filaments.yaml`.
4. **The girl's ponytail strand** where the removed hand was. A small targeted edit.
5. **Put the steps into `prepare`** so every model gets them. Eyes and mouths are done: a parts file's
   `features:` section, with `check.feature_regressions` in the check pass. Still open, the region cleanup: in
   `cmd_prepare`, after the labeling solver and before `merge_unprintable`, behind a flag such as
   `--clean-regions`, with `fixed` = exact overrides plus locked parts, documented in `docs/WORKFLOW.md`.
   `prepare` writes whole-face paint, so only the label steps apply there; `split_long_edges` matters wherever
   a job decimates (the Trails build, `cut`).
6. **Compare with the earlier model.** You said `trails-penguin-500k-for-bambu.glb` looked better. Run the same
   steps and metrics on it and put both side by side before deciding which geometry to keep.
7. **Shape B fallback**, only if PrusaSlicer edges still look stepped after 1 and 2.

## 7. Parameters (`RegionSpec` defaults)

| Parameter | Value | Meaning |
|---|---|---|
| `curvature_radius_mm` | 0.4 | Mean-curvature smoothing scale |
| `line_radius_mm`, `line_z` | 1.5, 2.5 | Neighborhood for the line z-score; score that counts as a sculpted line |
| `w_boundary`, `w_data`, `confidence_mm` | 1.0, 6.0, 0.3 | Graph-cut balance; ribbons below about 0.6 mm are absorbed |
| `sculpt_reach_mm`, `sculpt_trust` | 0.6, 0.2 | Texture edges within 0.6 mm of a line are trusted at 20% |
| `band_mm` | 1.6 | Only faces this close to a boundary may change |
| `blotch_*` | 12 mm², 0.75, 35 L*, 0.35 | Shading-blotch test |
| `protect_*` | 45 L*, 12 mm², 0.8, core 0.15 mm | Small high-contrast features keep their core |
| `min_width_mm` | 0.4 | Nozzle width |
