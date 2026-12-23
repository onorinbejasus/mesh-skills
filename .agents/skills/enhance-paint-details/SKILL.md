---
name: enhance-paint-details
description: >-
  Improve small painted details (eyes, brows, lashes, mouths, ears, embossed/engraved text,
  logos, trim) on multicolor 3MF jobs after prepare, color-transfer, or in per-model stage
  scripts (`jobs/_*/`). Use when painting eyes or mouths from the sculpt, when a model loses,
  under-colors, blurs, or miscolors sculpted features compared with 3D relief or references,
  hides sub-triangle confetti dust, bleeds on undersides, when lettering slices ragged, when
  small miscolorings add tool changes, when merging the user's PrusaSlicer saves into a newer
  version, or when the user asks to fix, audit, sharpen, or learn from hand-paint touch-ups.
---

# Enhance painted details

Automatic matching works on color distance per triangle. It can't tell that a pale blond stroke
is an eyebrow, and it can't know that the texture inside a mouth is a guess. This skill adds that
judgment: inspect from many angles and from inside, compare with references, and write fixes that
the pipeline re-applies every run. Never edit the 3MF by hand.

## The workflow for any model (follow in order; stop as soon as the result is good)
The user's guide with every command is `docs/WORKFLOW.md`. Each stage only fixes what the earlier
ones can't; most models stop after stage 2 or 3.

| Stage | Who | What | Output |
|---|---|---|---|
| 1. Auto | Claude | `prepare MODEL --height H --printer P --out jobs/<model>-<H>mm-<printer>` | job folder, PASS/FAIL, preview |
| 2. Review | both | preview.png + REVIEW.md + `qa JOB --no-vlm` (depth-peeled occluder-culled pockets, contact zones, AO cavities, 8-view exterior sweep; optional live Gemini VLM without `--no-vlm`) + `audit JOB`. Fix **inventory** first (a missing color is not a paint problem). | list of problem features + `qa_macro_sheet.png` |
| 3. Rules | Claude | Features the texture or shape **does** carry: `edits/` (reclassify, enclosure), `parts/` (segment, contour, band, shape features), `snap-seams` (valley-floor min-cut + sub-triangle smoothing), plus `checks:` written from the user's description. Re-run into `-v2`, `-v3`... | PASS + renders |
| 3b. AI (optional) | Claude | Faint features: `propose JOB --find "eyebrows=yellow"` on gojo. Review `inspect/propose/` with the user before `--overrides`. Not for no-signal features. | suggestions, checked like rules |
| 4. Strokes / Paint-Zoom | user | For no-signal features or fine touch-ups, run `paint-zoom FILE.3mf --scale 2.5 [--contrast]` to create an enlarged painting copy so tiny bleeds and creases are huge in PrusaSlicer without touching the printable 3MF's scale, pins, or pauses; paint and save. | saved 3MF |
| 5. Keep / Transfer paint | Claude | `keep-paint JOB SAVED.3mf --out overrides/<model>-strokes.npz [--as-seeds]` (now scale-aware!) OR `transfer-paint ZOOM_SAVED.3mf TARGET.3mf --out NEW.3mf` (copies exact sub-triangle paint back onto a printable/split 3MF while preserving scale, pins, and `M601` pauses). Re-run `qa JOB --no-vlm` (and `--verify` on any suspect tile) before handoff. | check PASS + `qa_macro_sheet.png` judged clean (`--no-vlm` says NEEDS REVIEW: you are the judge) |
| 6. Hand off | user | Open the newest job in PrusaSlicer, check, slice and print. Claude never prints. | |

What runs every time, with no setup: enclosed-cavity unification, merging of specks smaller than the
nozzle can draw, generic checks (specks and slivers over the whole surface; jags and box-edge cuts
inside parts and around strokes), and a guard that refuses to write into a job whose 3MF the user saved
over. Strokes work without a parts file (the solver tidies them between the colors involved).
Naming: `edits/` and `parts/` files are `<model>-<height>mm.yaml`. Coordinates are model mm at that height.

**Prefer named parts over rules, and geometry over texture for their boundaries.** Define each part
of a feature (mouth = lips, teeth, interior; eye = white, iris; logo = letters, outline) in a parts
file. Where the shape defines the part, take the boundary from **geometry**: a level set of smoothed
openness for a cavity rim, plus bands and flat cuts for teeth. Those edges are crisp. Texture patches
(`segment`) follow the texture's noise and give ragged, bleeding edges; use them for parts that only
the texture defines (a printed logo, a pupil). Rule edits (boxes, thresholds) cut across real parts;
on roar a "fully open white faces are lip" rule notched the teeth. Keep `reclassify` edits for pale
features like brows.

**The user's annotations beat the texture.** Meshy paints features onto the wrong surface. Roar's
texture had a white "teeth" band on the lower lip; the user's outline showed it is lip, with the real
lower teeth just inside. When the user marks up a screenshot, encode their parts exactly.

## Why details go wrong (diagnose before fixing)
1. **Low contrast to a neighbor filament.** Example: blond brows on skin. The texture has the
   feature but it matches the wrong filament.
2. **Texture guessed in hidden areas.** Meshy paints by projecting images from outside cameras,
   so mouth pouches, ear canals and nostrils get smeared, made-up color. Neither Meshy's
   multi-view check nor a front view can see in there. Openness (below) measures this.
3. **Front-only selection and checking.** Cavities are bigger than their openings: roar's mouth
   pouch is about 172 mm², but a polygon drawn on the front view reached only 43% of it. Anything
   checked from one angle is unverified.
4. **Palette or nozzle limits.** No filament near the color, or a feature under ~0.8 mm. Edits
   can't fix these; tell the user.

## Tools

**3-Stage Paint-QA Gate** (`indx_pipeline.py qa`, `indx/semantic_audit.py`, `indx/audit_vlm.py`). Run before handing any painted `.3mf` back to the user so hidden bleeds (e.g., forearm behind a held prop, grip contact bleeds, under-chin/sleeve cavities) never slip past:
```bash
# Agent-native / offline ($0 API, ~10s CPU — works in Antigravity, Claude Code, Codex, etc.)
indx_pipeline.py qa JOB --no-vlm                    # renders qa/qa_exterior_8views.png & qa/qa_macro_sheet.png
indx_pipeline.py qa JOB --verify M2,M6,M7           # ~1-2s offline Wide | Macro Paint | Macro Clay 3D strips

# Autonomous Gemini VLM mode (~$0.01-$0.02/model; Flash-Lite screen -> Boss Paint+Clay judge)
GEMINI_API_KEY="..." indx_pipeline.py qa JOB [--boss-model 3.8-flash]
```
Inspect `qa/qa_exterior_8views.png` and `qa/qa_macro_sheet.png` directly (pink-badged `OCC-CULLED` tiles strip foreground props over a slate-blue background = empty space, not white filament). Use `--verify` whenever you need Clay 3D relief alongside paint to distinguish real dark paint from shadows.

**Check pass** (`indx/check.py`). The automatic second pass. `prepare` runs it on every job (the
generic checks only, without a parts file), prints PASS/FAIL, writes it to REVIEW.md and report.json, and renders
`inspect/check_violations.png` (each problem close up, offending faces magenta, failures first).
Re-run anytime: `indx_pipeline.py check JOB` (exit code 1 on failure). Write expectations in the
parts file's `checks:` list:
```yaml
checks:
  - {name: ..., color: white, zone: {box: ...}, max_mm2: 0.05}          # color must NOT be here
  - {name: ..., color: white, zone: {...}, min_fraction: 0.9, max_gap_mm2: 0.03}   # zone must BE this color
  - {name: ..., part: lower teeth front, pieces: 1}                       # one connected piece
```
Zones use the same region keys as parts (box, sphere, normal, open, enclosed...) plus `part: name`.
Write them as **anatomy rules from the user's annotations, independent of how the parts are built**,
so they catch construction mistakes. Generic warnings run with no setup: specks (islands), slivers
thinner than the nozzle, and **straight cuts** (color edges along a constant x/y/z plane with no
texture change or fold, usually a region box edge showing).
**Make every check fail once.** Inject the defect it guards against into a copy of the labels and
confirm it fails. A percentage-only coverage rule missed a 0.07 mm² notch; `max_gap_mm2` caught it.

**Segment + parts** (`indx/segment.py`). The preferred fix for multi-part features:
```bash
segment JOB --center=X,Y,Z --radius R --label mouth     # numbered views + patch table, prints the parts header
prepare ... --parts parts/<model>-<height>mm.yaml        # applied last, after edits
```
The table gives each patch's area, **texture color** (the strongest naming clue: teeth were the only
near-white patches), current filament mix, center, normal and openness. The views show numbers from
front, above, below and both sides. A parts file maps names to patches and filaments:
```yaml
segment: {...exact line printed by segment...}
signature: db45813b6c82        # prepare refuses to apply if the patches drift
parts:
  upper teeth: {patches: [10], to: white}
  mouth interior: {patches: [...], to: red}
```
Parts can also be selected without patches (no `segment` section needed). Rules are applied in
order and can refer to earlier parts:
```yaml
parts:
  mouth opening: {region: {sphere: {center: [0,-10,177.5], radius: 6.5}},
                  contour: {smooth: 60, below: 0.5, largest: true}, to: red}   # crisp rim
  lips:          {region: {sphere: {...same...}}, not: [mouth opening], to: skin}
  upper teeth:   {region: {box: {min: [-2.1,-14,179.0], max: [2.1,-6,180.25]}},
                  band: {inside: lips, from: mouth opening, width: 2.6}, to: white}
  lower teeth:   {region: {box: {min: [-2.3,-14,170], max: [2.3,-6,175.95]}},
                  band: {inside: mouth opening, from: lips, width: 1.2}, to: white}
```
- `contour`: level set of openness smoothed N times. Pick the threshold by rendering 2-3 values
  against the texture opening (`render_closeup(..., labels=...)`); 0.5 fit roar.
- `band`: faces of one part within W mm (along the surface) of its edge with another. Pair it with a
  flat cut in the region box for the other edge. A band alone only reached the underside of the teeth
  ledge, not the visible front face.
- **Teeth fronts face forward, like lips.** The lip contour puts them on the lip side. Define a teeth
  row from the profile cut instead: a box over the strip behind the lip edge plus
  `normal: {dir: [0,-1,0], min: 0.5}` for the front, and a thin up- or down-facing box for the biting
  edge. Limit x to the teeth row's width. Roar's lower band along the contour sat on the floor shelf
  and ran up the cheek walls; the user caught it from a side angle.
- Check teeth and lips from the **side** (orbit az ±55) as well as the front: side angles show
  whether a band climbs the cheeks.
- `not`: exclude earlier parts, so small leftover pieces can't keep stale colors.
Name only what matters; unnamed faces keep their automatic color. Defaults (k=1.5, a0=0.5)
gave ~100 patches on a 5.5 mm mouth region, about 50 of them labeled. Raise `--k` for fewer, bigger patches.
Patch ids depend on the model, `--height`, texture and settings; re-segment after any of those changes.

**Openness / x-ray** (`indx/visibility.py`). `prepare` casts 48 rays from every face to measure
how much open space it can see (0 = fully enclosed, 1 = fully open). This takes ~12 s for 1.8M
faces with embreex. Enclosed patches (`--enclosed 0.15`, the default) automatically get their
majority filament: on roar this made the whole mouth pouch red with no edit. Only the patch's
noise changes: a same-color region that runs in from an open face of that color keeps it. An enclosed
patch can be a **contact gap**, not a cavity (arm on shirt, leaf on chest). There the texture is right on
both sides, and one majority painted bellsprout's hidden arm and leaf sides black (v4/v5, 2026-12-21).
Neither curvature sign nor gap width told the gap from roar's mouth. The patches are listed in
`report.json` → `enclosed_patches`.

**Inspect** (`indx_pipeline.py inspect JOB ...`):
```bash
inspect JOB --center X,Y,Z --size MM                          # texture | painted, axis view + mm grid
inspect JOB --center X,Y,Z --size MM --panels texture,painted,xray
inspect JOB --center X,Y,Z --size MM --section "y>-9"         # cutaway: keep y>-9, look inside from the front
inspect JOB --center X,Y,Z --size MM --view top|bottom|left|right|back
inspect JOB --center X,Y,Z --size MM --angles                  # 3x3 orbit (painted); --panels texture for the source
inspect JOB --view left --center=-0.3,-10.5,177.3 --size 9 --section "x>-0.3"   # profile (sagittal) cut
```
Use `--center=...` with an `=` when the first value is negative, or argparse rejects it.
For cavities, also cut from above and below (`--view bottom --section "z>Z"` shows the roof,
`--view top --section "z<Z"` the floor) and through the middle from the side. A profile cut
shows what is lip, teeth and tongue, which front views can't.
Each command prints the px-per-mm scale. **Use it when reading coordinates.** For a small
feature, trace on a tight close-up (`--size 10` = 90 px/mm). In the xray panel, red/orange means
enclosed and grey means open.

## Loop
1. **Look around the feature first.** Run an `--angles` orbit of each feature (painted, then
   texture), plus a `--section` cutaway and the `xray` panel for anything that goes into the model.
   Compare with the user's reference photo, then the Meshy render, then the texture panel, in that
   order of trust. Meshy textures are often wrong inside cavities; follow the reference and say so.
2. **Choose a fix per feature.** Multi-part feature: segment and name parts (above). Otherwise:

   | Symptom | Edit |
   |---|---|
   | Feature in texture, missing in paint (pale brows) | `reclassify` between 2 slots with a `bias`. Keeps the texture's own shape. Measure the dE gap first; roar's brows needed 18 and background skin sat at about -40. |
   | Cavity interior noisy or wrong (mouth, ear) | Region by **enclosure**, not by a drawn shape: `{sphere: {...}, enclosed: 0.35}` + `except: [white]` + `to: red`. Works from every angle. |
   | Partly visible surfaces near an opening (tongue tip, inner lip) | `box` or `sphere` **plus** an `enclosed:` limit. Measure the openness of the target faces against the faces you must keep (load with `indx.details.load_state`), then put the threshold between them. |
   | Patches inside a cavity at the same openness as the outer lips (roof, floor, walls near the opening) | `toward: {point: <middle of cavity>, min: 0.3}` selects faces that face the cavity's middle; outer lip surfaces face away. `normal: {dir, min}` selects by facing direction. |
   | "Teeth" bleeding onto lips, or lips onto teeth | Use **parts**. Meshy models often have **no teeth geometry**, only white texture on thin lip ledges (check with a profile cut). Teeth and lips both face forward and are fully open, so no threshold separates them; the texture edge does. |
   | Speckle on a clean area | `smooth: 1-2` on the region |
   | Wrong color everywhere for a material | Inventory, not an edit: suggest a filament |
   | Feature narrower than ~0.8 mm | Tell the user; suggest a larger print height |

   A drawn polygon or box without an `enclosed:` / `min_facing` limit paints its exact shape onto
   whatever surface it hits. On roar, a box for the tongue painted a red rectangle over the lip
   corners. Only `reclassify` with no openness limit is safe with loose shapes.
3. **Write edits** to `edits/<model>-<height>mm.yaml`. Coordinates are model mm and tied to that
   `--height`. The full syntax is in the `indx/details.py` docstring.
4. **Re-run** with the job's `rerun` command from `report.json`, plus `--edits FILE --out JOB-enhanced`.
   Keep the original job for comparison.
5. **Verify every edit.** First the check pass: it must PASS, and new straight-cut warnings deserve a
   look. When the user reports a problem the checks missed, **add a check for it first**, confirm it
   fails, then fix. Then the visual checks:
   - The edit log's `changed mm²` is plausible for the feature.
   - An `--angles` orbit of the feature: all 9 views, not just the front.
   - An orbit or close-up of the **whole head or part**, so a region that spilled onto the
     surface shows up.
   - A `--section` cutaway for cavities.
   - A **tight front close-up** (`--size 8`) of each feature, texture next to painted. Orbits at
     feature scale were too small to show notches in roar's teeth; the user caught them.
   Iterate at most ~3 times, then show the user the orbit sheets and let them decide.
6. **Report** what changed per feature, what remains and why, and the new time, grams and tool
   changes.

## Eyes and mouths from the sculpt (`indx/outline.py`)
From Trails v8 (2026-12-18, `jobs/_trails_v4/step_d_features.py`, method in `docs/paint-pipeline-v2.md` 5b).
**Use it from a parts file:** a `features:` section (`{name: {eye|mouth: [x, y, z], search: mm}}`, see
`docs/WORKFLOW.md` stage 3 and `parts/trails-2026-family-120mm.yaml`) makes `prepare` refine around the
features, paint them with `outline.paint_features` after parts and labeling, protect them from the speck merge,
and record them in `features.npz`; `check.feature_regressions` then fails the job if any later step takes back
more than max(0.3 mm², 15%) of a feature's color. Stage scripts call `paint_features` and `feature_record` directly.
- **Refine first.** Decimated meshes leave ~0.4 mm slivers, and circles or lip lines drawn on them come out as
  staircases and spikes. `meshrefine.split_long_edges` to 0.12 mm edges within ~6 mm of each feature, and carry
  every per-face array (labels, texture labels, line scores) over through `info["parent"]`.
- **Line strength is relative.** On one model, groove mean curvature ran from ~0.25 rad/mm (neckline) to ~2
  (eye sockets); any fixed |H| threshold misses lines or flags noise. Use `regionpaint.sculpt_lines` (z-score).
- **Eyes: texture for the shape, sculpt for the edge.** Eye rims are faint (only 40-60% of a rim scores as a
  line), and a fit to sculpt lines alone latches onto the lash arc and brows. `eye_outline` fits an ellipse
  to the texture eye's outer outline (spikes down-weighted), then lets the rim pull it within 0.45 mm.
  `paint_eye`: iris circle fitted to texture black (skin inside the rim doesn't vote), round catchlights
  (at least one), white beside the iris only and never within 50 degrees of up (under the lash), lash flicks
  kept only where texture black sits on a raised ridge, spikes outside the rim back to skin.
- **A mouth is a cavity with a lip edge, not a flat outline** (the user's correction). A star-shaped outline
  in a projection can't reach the walls under the lips: that left large gaps. The lip is a convex ridge
  (mean curvature ~2-2.5 rad/mm, skin ~0). `mouth_cavity` cuts on the surface between seeds surely inside (the
  deep recess from `mouth_recess`, plus texture teeth sunk below the face) and the rim of a 7 mm patch; crossing
  an edge costs its length x (0.03 + exp(-(H/0.8)^2)), so the cheapest loop runs along the lip ridge, undercuts
  included. Everything inside is red, red spilled onto the skin goes back to skin.
- **Teeth from the sculpt** (`teeth_prior`): columns square to the mouth's long axis (columns along world up
  put a white wedge in a tilted mouth's corner), from the upper lip down to the highest **convex** ridge at
  least 0.3 mm under it and 0.25 mm inside the rim. The first line under the lip is the concave groove where the
  lip rolls in, not the teeth edge. The texture only says which columns have teeth (white on open surface:
  Meshy whitened Dad's whole cavity). Corners without a ridge take the nearest ridge's height; columns over
  1.5x the median are cut. Don't weight the teeth/red cut by sculpted lines: the edge came out saw-toothed.
- **Check every mouth from the front, below and both sides on the final plate** (after projection onto the
  decimated print mesh), not just on the refined working mesh: `jobs/_trails_v4/render_plate_mouths.py`.
- **Model-wide cleanups can erase small features.** v7's crease-aware graph cut trusts the texture least
  next to sculpted lines, and the teeth sit between two of them: most of the teeth went, unnoticed until
  v8. Paint features after global cleanups, and run `check.feature_regressions` against the
  `feature_record` after any stage that comes later (prepare does this in its check pass).

## Shape features for hair and other sculpted detail
- `thin: MM` / `thick: MM` select by shape diameter (inward ray length). Hair locks and strands are
  thin (~1-4 mm); skull, forehead and cheeks are thick (11-27 mm on roar at 200 mm). Meshy often
  paints lock undersides and tips skin-colored; `thin` finds them.
- `close: {color, mm}` fills gaps narrower than ~2*mm in one color (scalp between locks, gaps
  between brow strokes) without reaching wide areas (the forehead).
- `closer: {to, than, by}` selects by texture color margin: pale hair over skin, faint brow strokes.
  Add `smooth: N` to average the margin over ~0.5-1 mm before thresholding. Per-face tests leave
  mottled edges and specks; the smoothed level set follows the texture's real shape (roar's brows:
  skin < -40, brow >= -35, threshold -33; fringe: threshold -25).
- **Rule order matters.** Gap closing and speck smoothing can bridge onto skin, so a "send stray
  color back to skin" rule must run after them, as the last rule for that feature.
- Texture-based checks must respect geometry. "Forehead stays skin" first flagged lock undersides
  (0.8 mm thick, facing down) as forehead; adding `thick: 5` fixed the check, not the paint.

## When the texture has no signal: ask for painted areas
Before writing rules for a feature the user says is missing, measure whether the texture or the
geometry carries it at all (compare the area's texture with neighboring skin and with the feature's
color, and check for a crease). Roar's sideburns matched cheek skin (dE 2.2) on smooth geometry; the
brows' texture already ended where the paint ended. **No rule or solver can invent that extent.**
Don't place seed lines or draw boxes for it; ask the user for a rough painted fill in PrusaSlicer
(keep-paint --as-seeds). The labeling solver then makes it solid and clean. Claude's seed lines only
produced thin strips and stray blobs.

## Checks and hand paint
Checks skip the user's paint (exact overrides and stroke faces): their intent is authoritative. Measure
generic pieces (specks/slivers) over **all** faces and skip pieces containing hand paint; excluding hand
faces first fragments ordinary areas into fake specks (roar showed 34 such false warnings).
Pieces with no other color around them are loose fragments of the mesh, not specks: Meshy's
part-split GLBs carry thousands (the ManFigurine had 11,513 under 1 mm²). They get one report warning.
To merge a save onto a newer version that has automatic fixes since, see "Merge a user's save in three
steps" in the Bosnia section below.

## Second model lessons (ManFigurine, no parts file)
- Multi-part GLBs load fine. dE 24.5 came from a navy hoodie with no navy loaded: the report's
  suggested filaments said so (#03092E, 76%). That's an inventory answer, not paint work.
- Before the speck merge, 17 contrasting specks under the 0.25 nozzle's footprint survived island
  cleanup (it keeps high-contrast detail on purpose). The unprintable merge removes only what can't print.
- A job's `rerun` must reproduce it. v5's had silently dropped `--edits`; reruns now carry every
  input as an absolute path. To verify a refactor, re-run the newest job into the scratchpad and diff
  labels against its state.npz (roar v5: 8 faces, 0.005 mm², all from the speck merge).

## Ragged edges on smooth skin (`smooth-edges`, `prepare --smooth-edges`, `indx/edge_smooth.py`)
Bellsprout v8 (2026-12-21): the user hand-cleaned 0.2-0.6 mm teeth along sideburns, brows and the mustache.
They come from texture noise, not coarse mesh (edge triangles were 0.2 mm). `snap-seams`' sub-triangle polish
only lets the ring of triangles touching the edge change: 5 passes left the teeth, 20-60 passes made chunks and
notches. `smooth-edges` smooths a per-color vertex field (screened Poisson, 0.35 mm) over every face within 1 mm
of an edge and splits faces where the colors cross, with a per-color shift that keeps each color's area
(changes stayed under 3 mm² per color on 32k mm²). Roughness on the face: 1.04 -> 0.85 rad/mm (snap-seams 0.82,
but it left the teeth); sideburn 0.64 -> 0.44.
- Don't pin vertices on "sharp" edges: ~1% of a Meshy mesh's edges bend over 35° from noise, and pinning them
  left specks along the edge.
- Blush hatching is one piece joined at its base, so a whole-piece thinness test misses it, and a medial-axis
  test also holds the ragged edge. What works: shrink each color 0.4 mm and grow it back; long (>= 1.5 mm)
  parts that don't come back are strokes or gaps and are held; short ones are teeth.
- **Hold a 1 mm zone around hand paint, not just the painted faces** (`zone_mm`). The user cleans an edge by
  painting one side; the faces on the other side are their edge too. The first v9 smoothed them: 1,664 of 1,717
  shoe changes and 1,205 of 2,276 head changes sat within 0.3 mm of their strokes, and the user judged their
  eyes and shoes better. Same rule as merge-save's 2 mm hand zone.
- Tests: `tests/test_edge_smooth.py` (square teeth 0.198 -> 0.037 mm wobble; comb of 0.6 mm strokes stays
  100%, 91% without the guard; held faces byte for byte).

## Drawn strokes must survive the slicer (blush hatching, bellsprout v10, 2026-12-21)
Meshy's blush hatching (0.3-0.6 mm strokes and gaps) looked right in paint renders but sliced into broken dashes:
per layer, a stroke crosses the outer wall for width / |sin(angle to the layers)|, and the median run was 0.57 mm
(under 0.8 mm for 72% of runs; the skin gaps between strokes the same). Measure runs on slice contours
(`jobs/_bellsprout/layer_runs.py`), not area. Fix that worked (`jobs/_bellsprout/blush.py`): keep the strokes'
angle and the blush's extent, draw 3-4 bold strokes sized so every layer crosses each stroke and each gap for
>= 1 mm, with ends cut along the layers (a tapered tip gives slivers), painted at 64 sub-triangles per face on
red/skin faces only. Median run 0.57 -> 1.11 mm; verify on G-code with `gcode-face` (continuous bars per layer).
Patch the user's latest save directly and make the job with `settings SAVE --out JOB` so their paint and
presets stay byte for byte (they had changed skin to Wood Brown).

## Part seams & sub-triangle splitting (`snap-seams`, `indx/seams.py`, `indx/subpaint.py`)
Color-transfer and dilated-groove fills routinely misplace seams between sculpted parts in two ways:
1. **Bevel bleed:** Symmetric groove dilation + equal-speed BFS places the seam partway up a raised
   part's rounded convex bevel (e.g., straps on a backpack) instead of the concave valley floor.
2. **AO shadow pullback:** Texture lightness (`L*`) thresholds stop short of the real groove wherever
   Meshy baked ambient occlusion into a crease (e.g., dark hairlines around white upper teeth or
   along raised strap edges).

Run valley-floor min-cut seam snapping after automatic or rule-based cleanup (writes a new 3MF,
patching only changed triangles and keeping printer config and hand-painted sub-triangle strokes
verbatim):
```bash
indx_pipeline.py snap-seams JOB_OR_3MF --out OUT.3mf --band 0.75 [--subpaint 3] [--state JOB/state.npz]
```
- **Valley-floor min-cut (`indx.seams.snap_seams_to_valleys`):** Solves a local PyMaxflow graph cut
  inside a narrow band (`--band 0.75` mm) around existing seams with three safety invariants:
  1. **Aligned concave valleys only:** Only concave dihedral edges roughly parallel to the nearby
     seam get discounted (`~33x` cheaper to cut); convex bevels are mildly penalized, and
     perpendicular decorative grooves (e.g., cap-panel seams crossing a painted stripe) are ignored.
  2. **Thin-island medial-core anchoring:** Thin features narrower than `2 * band` (eyebrows, eye
     catchlights, drawstrings, lettering strokes) keep their deepest interior spine hard-anchored
     so they never shrink or collapse.
  3. **Per-slot spatial reach restriction:** Every free face can only choose among slots already
     present within `1.2 * band` (resolution-independent per-slot KD-trees: 2 slots along normal
     seams, 3 at genuine triple junctions like lip/teeth/mouth corners), preventing non-adjacent
     colors from cross-bleeding while allowing trapped corner slivers to clear.
  Pass `--state JOB/state.npz` (auto-loaded when `JOB` is a job folder) to add shading-tolerant
  per-edge texture contrast so flat printed art (stripes, irises, logos) stays locked in place.
- **Sub-triangle border splitting (`--subpaint 3` default, `indx.seams.subpaint_seams` / `indx/subpaint.py`):**
  Splits boundary-straddling triangles along smooth and curved sculpted seams (`--subpaint-crease 35`,
  `--subpaint-iters 5`) into PrusaSlicer's native `TriangleSelector` quadtree (`depth=3` = 64
  leaves/face, `depth=2` = 16 leaves/face, `0` = off), turning triangle-edge staircases on teeth
  rims and backpack straps into silky curved lines without altering mesh geometry. Existing
  hand-painted sub-triangle faces are preserved verbatim unless `--no-preserve-subpaint` is passed.

## Sculpted-pad alignment, sub-triangle dust & underside checks (`indx/sculpt.py`, `indx/audit.py`)
Lessons from `chibi-duo-christmas-2026` (2026-12-15/16):
- **Measure paint against 3D sculpted shape (`indx/sculpt.py`):** Texture color alone routinely under-paints the tips and tails of sculpted eyebrows, eyelashes, and embossed lettering by 15–30%.
  - `local_bump_height(mesh, face_mask, smooth_radius_mm)` uses detrended screened-Poisson + IRLS quadratic background removal (unlike naive Laplacian smoothing, it does not shrink curved foreheads).
  - `extract_sculpted_pad(mesh, seed_mask, domain_mask, smooth_mask=...)` runs a concave-moat-discounted 2-label graph cut; pass a continuous `smooth_mask` across excluded regions (like eyeball sclera/iris) to avoid boundary edge artifacts.
  - `measure_shape_alignment` + `check_pair_symmetry` quantify coverage, spill, tip-to-tip span, and L/R symmetry. Verify with 3-panel **Clay 3D | Diff (`RED=Miss GRN=Match CYN=Spill`) | Paint** renders.
- **Embossed/debossed text & medallions:** Fit a local quadratic surface to the flat background disc, topologically lock the outer raised rim ring and any enclosed inner counters (Meshy often sculpts tiny raised islands inside `0`/`6` holes), run a concave-valley graph cut down the digit sidewalls, and smooth with depth-3 `subpaint_seams`. Never restore raw Meshy `v1` codes over a previously polished region, and always mask `subpaint_seams` back via `np.where(target_mask, new_sub, prev_codes)` + a per-region regression diff guard.
- **Floating sub-triangle dust (`indx/audit.py` Check #5):** Raw Meshy `color-transfer.3mf` exports hide thousands of `< 50%` sub-triangle confetti faces invisible to dominant-slot checks. Check #5 flags any sub-triangle face carrying a minor slot (`>= 1.5%`) absent from its 1-ring vertex neighbors' dominant slots.
- **Required extra inspection angles (from user hand-paint diffs):**
  1. **Below-eye upward-tilted views:** Front-only bump extraction stops at the outer lash ridge and misses the downward-facing **upper-eyelid overhanging underside** where skin peeks out between lash and eyeball.
  2. **Low upward-looking underside views:** Catch texture bleed on **limb-on-clothing contact undersides** (hands/forearms resting on sweaters, sleeves, or pants).
  3. **±60° three-quarter head views:** Catch side-hairline bleeds against cheeks/backdrops and confirm bangs sidewall pulls stop cleanly above the forehead concave crease.
  4. **Never stamp coarse axis-aligned boxes** onto features (they hit adjacent hair/props); always use connected components, concave-groove cuts, or `extract_sculpted_pad`.

## Print-time cleanup, merging the user's saves, engraved text (Bosnia, 2026-12-19)
Each step is a command for any painted 3MF: it writes a new file, rewriting only changed triangles
(docs/WORKFLOW.md stage 3).
The user approved the results: "Looks much better!", and only a few manual fixes after them.
- **Tool changes follow colors per layer, not painted area.** A small piece that is the only one of its
  color on a layer costs two swaps on every layer it spans. Merge pieces under 30 mm² that add their color
  to 3 or more layers into the surrounding color (`prepare --prune-layers`, or `layer-saver` on a saved 3MF).
  Exempt eye and mouth features, lettering, and high-contrast drawn details (|ΔL*| >= 40 against the surrounding
  color). Without that exemption the first run erased all four eyebrows. Count tool changes per 10 mm band
  (`indx_pipeline.py layer-tools`) to see where they come from before cutting color.
- **Move clothing edges into the sculpted folds with a weak texture term.** `regionpaint.clean_regions` at the
  default `w_data` only smooths an edge where Meshy put it. At `w_data 0.3` the edge moves into the fold,
  which fixed blue wedges on a hijab's underside, where Meshy's texture is a guess. Run it in overlapping
  tiles and hold the backdrop's own pattern, the base, logos, skin edges and pieces under 40 mm² (`fold-edges`
  `--hold`, `--keep-edges`, `--backdrop`). A first run without those holds erased most of the mountains' tan
  and gray and bloated the base letters.
- **Merge a user's save in three steps** (`merge-save SAVED --written WHAT_IT_WAS_PAINTED_ON --onto NEWER`).
  1. Diff the save against everything the job wrote, including earlier hand paint (`keep-paint` / `userpaint.extract_overrides`).
  2. Drop accidents (`--drop REGION`). A fill that turned a whole region one color with no brush detail is
     one (they are listed); say what you dropped.
  3. Within 2 mm of the user's strokes, take their save over any automatic fix made since (`userpaint.merge_hand_zone`).
     Copying only the faces they changed left white gaps and a tan blob beside their strokes.

  Then compare normalized codes: nothing may differ outside the area you meant to change.
- **Check the save's settings as well as its paint.** One save had another filament preset in a slot by
  mistake (orange, with the wrong temperatures, for a blue shirt). `keep-paint` now checks for slot preset drift,
  and `settings --restore-slots SLOTS --from-config FILE` (or `userpaint.restore_slot_settings`) restores a slot
  while keeping deliberate changes (layer height, brim, infill, seams); always say what you restored.
- **Engraved text: paint from depth, with the edge at half the engraving depth** (`engraved-text --box ...`).
  1. Measure depth behind a robust cubic fit of the base front.
  2. Draw the letters on a 25 µm image, keeping only pieces that connect to a letter floor.
  3. Paint the text area at 16 pieces per face.

  With the edge at the top of the walls, the slice printed bold letters with the counters of B, a, 0 and
  6 nearly closed. Judge text on the G-code, not the paint render: `indx_pipeline.py gcode-face` (`indx/engrave.py: render_gcode_face`)
  draws the frontmost outer wall per layer. The user saw the ragged letters only in the sliced preview.

## Concave-groove hardware, pipeline order & lighting-balanced details (`chibi-gulpin` v10–v18)
- **Buttons/rivets via 3D concave-groove flood-fill, not flat planes:** Flat-plane height fitting (`h > 0.14 mm`) spills halos and curved-placket tails around buttons. Compute local physical-scale signed mean curvature (`sculpt.mean_curvature_field(sub, radius_mm=0.22)`) and flood-fill from the button center stopping strictly at the 360° concave base groove (`H < -0.45 rad/mm`); track curved sculpted zipper teeth via oscillating high curvature (`|H| > 0.75`) while excluding smooth flat inner collar facings (`|H| < 0.45`).
- **Pipeline order is strict:** `semantic edits → valley-floor snap-seams → smooth-edges (protecting eyes/mouth/buttons) → gentle scoped micro-smooth → post-smooth isolated-speck sweep`. Running `snap-seams` after `smooth-edges` destroys screened-Poisson smoothing; running strong global `smooth-edges` without protecting eyes smears tiny `< 2 mm²` inner scleras onto eyelids and bleeds lighter colors across `< 35°` Meshy fillets (beard/cheek, ear/nape, shirt hem/pants, sherpa/yoke, hat/hair).
- **Mask new hardware/detail slots over a verified prior `.3mf`:** Introducing a neutral slot (like Gray) during global `prepare` contaminates dark AO creases on hands, mustaches, and eyebrows. Load the verified prior `.3mf`, apply targeted upgrades inside explicit masks (`np.where(allowed_scope, new_codes, prev_codes)`), and assert `0` changed faces outside scope.
- **Side-balanced lighting normalization:** Meshy GLB textures bake directional studio shadows (e.g., `L = 23–34` on one half of a chin vs `L = 35–55` on the other). Normalize lightness thresholds separately on left/right halves around the head's true centerline (`X_center`, not `X = 0`) and verify thin strokes (`>= 1 mm` runs) on `0.15 mm` sliced outer-wall G-code (`indx_pipeline.py gcode-face`).

## Contact seams, lower lids and lettering (chibi couple v3-v6, 2026-12-23)
Worked example: `docs/chibi-couple.md`; scripts `jobs/_couple/seamfix.py` and `lettering.py` (local only).
- **Rough strips at contact creases.** Where Meshy fused two parts (hair on a lapel, an arm on hair, a neck in a collar) it
  leaves a 0.2 to 0.5 mm strip of tiny jagged triangles. `smooth-edges` starts no band on edges over 35 degrees, so
  the color there alternates tooth by tooth. Give the whole strip to the darker neighbor, then smooth its edge with
  `crease_deg=181`. Hold lips, eyes, rings, glasses and thin straps, or they get wavy or are eaten.
- **Decide a patch's owner from the clay render, not from its neighbors' colors.** A skin-colored patch between her hair
  and his suit was first painted gray. The sculpt shows that it is hair.
- **Lower lids:** split skin from eye in 0.15 mm columns at the height that misclassifies the least paint, then fit a spline.
  Fitting the lid from the sculpt picked up his glasses frame instead.
- **After recoloring a patch, clean the split faces around its rim.** They keep crumbs of the old color.
- **Hand-off order:** `qa --no-vlm`, `audit`, then the `paint-judge` agent on every new painted version, including one that only
  fixes the judge's last findings: the v4 fixes caused new faults. Give it the previous version, the earlier
  findings by coordinate and the deliberate choices.
- **Raised lettering** goes in as separate volumes on top of the user's save (docs/WORKFLOW.md 5d).

## Don'ts
- Don't relax `--min-island`, `--regions` or the size thresholds globally to rescue one feature.
- Don't overwrite a project the user saved from PrusaSlicer; keep their paint with `keep-paint`.
  `prepare` refuses to write into such a folder; never work around it by deleting the folder.
- Don't upload or start prints. Opening the result in PrusaSlicer is fine when the user asks.
- Don't reuse an edits file at a different `--height` without rescaling its coordinates.

## Worked example
See [roar-worked-example.md](./references/roar-worked-example.md) for the full 9-round `roar-200mm` mouth and brows progression and orbit-sheet lessons.
