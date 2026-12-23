# Meshy → multi-tool color pipeline (CORE One+ INDX 8T, Prusa XL 5T)

Turns a textured model (usually from Meshy) into a PrusaSlicer project for the
Prusa CORE One+ INDX, with every triangle assigned to a filament that is
actually loaded. **A human reviews and starts every print. Uploading G-code to a
printer's storage (upload-only, never auto-start) is allowed only when the user
explicitly gives the okay. Never start a print on any printer from this project.**

## Printers
`--printer NAME` picks `config/printers/NAME.yaml` (printer preset, print preset, physical printer,
loaded slots). `indx` = CORE One+ INDX 8T HF0.4, physical printer "Indx"; `xl-025` = Prusa XL 5T with
0.25 nozzles ("Cryo"), physical printer "My Precious", print profile "0.15mm STRUCTURAL @XLIS 0.25" with
organic supports and **no wipe tower** (the user's choice, from their saved roar plate, 2026-11-25).
Both printers use BiQu Cryo plates: filament presets must have a 35 °C bed (the user's "@ XL - Cryo",
"@XL - Lower", "@XL - Reduced Wiping" and "- INDX" presets do; Generic and "Inland PLA - IDX" use 60 °C).
PrusaSlicer 3.0.0-alpha15 is installed too (`/Applications/PrusaSlicer-3.0.0-alpha15.app`, its own config in
`PrusaSlicer3-dev`); the pipeline stays on 2.9.7. 3.0 converts a 2.x project's config only when the model's
`Application` metadata is exactly `PrusaSlicer-2.9.7` (otherwise: geometry only, paint dropped, no message from the
CLI) and aborts on any filament option with fewer values than tools (`prusa_profiles.per_tool` pads them; 2.9's CLI
also mis-slices short vectors). Its CLI `--load` takes JSON, not .ini. A 3.0 save keeps `mmu_segmentation`
attributes (plus `Metadata/Slic3r_facets_annotation.json`), wraps the mesh in two component objects and puts the
object extruder in `Metadata/PrusaSlicer3_project.json`; `userpaint.saved_base_extruder` reads both formats.
Their presets and physical printers live in `~/Library/Application Support/PrusaSlicer` (bundle export:
~/Downloads/PrusaSlicer_config_bundle.ini). `printer_config()` writes `physical_printer_settings_id`, so
PrusaSlicer selects the physical printer when it opens a project. Only upload to storage with explicit user okay, and never start a print.
Parts and edits refer to slots by name, so they work on any printer. If a profile turns the wipe tower on,
it is parked at (20, 20): the default spot overlaps a centered model and the PrusaSlicer CLI
segfaults in its conflict check (the user then sees a "PrusaSlicer quit" dialog).
Print-setting trials: `prepare --set KEY=VALUE --layer-range ZMIN:ZMAX=H`, or `indx_pipeline.py settings JOB
--out NEW ...` to copy a job or a saved 3MF byte for byte with only the config and height ranges changed (no
source model needed; keeps hand paint). `settings --keep-above Z` (`indx/trim.py`) cuts off everything below Z mm for a
test print of the top, capped, with exact paint, painted supports, pin holes and shifted height ranges
(PrusaSlicer's CLI `--cut` drops paint and its CLI un-sinks sunk objects). PrusaSlicer refuses height ranges with organic supports (use snug).
Its time estimate ignores reheats: XL tool changes preheat the next tool ahead (`M104.1`), so `idle_temperature`
(70 in the user's presets; it overrides `standby_temperature_delta`) mostly affects the first extrusion after a swap.
When spools move between slots, jobs painted earlier keep the old slot numbers: `cut --printer xl-025
--remap 1=3,2=4` (old=new) moves the paint, brush detail included (`userpaint.remap_code`).
For PrusaSlicer 2.9 CLI stats on INDX (which defaults to `.bgcode`), pass `binary_gcode=0` in a temp `.ini`, and pass `--layer-height` explicitly whenever overriding a `.3mf`'s embedded profile height.
Parallel 2-printer splits: when a model separates into a `<= 5`-color flat-backed backdrop/plaque and a 6–8-color main subject (e.g., `chibi-duo-christmas-2026`: 5-color flat-back tree + 7-color kids), remap the backdrop onto `xl-025` (keeping existing XL spools like `T4` Black in place via `remap_code`) and run both printers in parallel (`21h 28m -> ~13h 25m` wall-clock, zero supports on the flat backdrop).

## Layout
- `config/printers/*.yaml`: active printer profiles & loaded spools (`indx.yaml`, `xl-025.yaml`; previous layouts in `config/printers/history/`). Ask the user to update when spools change; don't guess. `config/filament_library.yaml` holds calibrated spool specs.
- `indx_pipeline.py`: main CLI (`prepare`, `inspect`, `segment`, `propose`, `keep-paint`, `check`, `cut`, `settings`, `audit`, `qa`, `paint-zoom`, `transfer-paint`, `sculpt-panels`, `clean-paint`, `snap-seams`, `smooth-edges`, `mirror-paint`, `add-supports`, `halftone`, `remove-bg`, `layer-tools`, `gcode-face`, `layer-saver`, `fold-edges`, `merge-save`, `engraved-text`, `dashboard`, `scan-sheet`, `scan-measure`).
- `indx/colorize.py`: load, orient, scale, subdivide, sample texture, k-means color regions, filament choice, smoothing, island cleanup.
- `indx/regionpaint.py`, `indx/outline.py`, `indx/meshrefine.py`, `indx/paint_metrics.py`: relative sculpted-line detection, shading-blotch merge, crease-aware graph cut, sub-nozzle thin cleanup, solo-layer tool-change pruning (`merge_layer_savers`), sliver bisection, and sculpt-driven eye/mouth-cavity painting.
- `indx/edge_smooth.py`: ragged color edges on smooth surfaces -> smooth sub-triangle edges (`smooth-edges`, `prepare --smooth-edges`): screened-Poisson vertex field over a 1 mm band, area kept per color; holds hand paint and eyes/mouths plus 1 mm around them, pieces < 4 mm² and long strokes/gaps < 0.8 mm wide (blush hatching).
- `indx/clean_seams.py`, `indx/seams.py`, `indx/sculpt.py`, `indx/audit.py`, `indx/semantic_audit.py`, `indx/audit_vlm.py`: anti-aliasing bridge suppression, Gaussian sub-triangle projection, valley-floor min-cut seam snapping, detrended bump-height pads, macro/floating-dust audits, and the 3-stage Paint-QA Gate (depth-peeled occluder culling, contact-zone & AO cavity mining, Paint+Clay verification strips, and optional two-tier Gemini VLM judge).
- `indx/engrave.py`: depth-based half-depth engraved lettering (`paint_engraved_text`), per-layer tool-visit reports (`layer_tool_report`), and front-wall G-code verification renders (`render_gcode_face`).
- `indx/review_html.py`: self-contained offline `REVIEW.html` / `CUT.html` dashboard with live spool-swap diffs, before/after sliders, and 10 mm Z-band tool-change charts.
- `indx/scan_measure.py`: printable 1:1 calibration scan mat PDF/PNG (`scan-sheet`) and perspective-rectified photo metrology (`scan-measure`) outputting true-mm contours, circle fits, and 1:1 SVGs for Fusion 360.
- `indx/threemf.py`, `indx/userpaint.py`, `indx/subpaint.py`, `indx/prusa_profiles.py`: PrusaSlicer 2.x/3.0 `.3mf` I/O, `mmu_segmentation` codec, 2 mm hand-zone merging, slot-preset drift checks/restoration, and preset flattening.
- `indx/cut.py`, `indx/trim.py`, `indx/supports.py`, `indx/halftone.py`, `indx/blender_preview.py`: multi-part cutting, top-section test trims, FDM modeled breakaway supports, continuous-tone halftone G-code, and headless Blender previews.
- `.agents/skills/*`: canonical home for all project skills (`enhance-paint-details`, `cut-for-printing`, `add-model-supports`, `halftone-texture`, `calibrate-filament`, `reverse-engineer-part`); `.claude/skills/*` symlinks directly to them so Claude Code and Antigravity stay in sync.
- `jobs/<model>-<height>mm-<printer>[-vN]/`: one folder per run.

## Running
```bash
.venv/bin/python indx_pipeline.py prepare MODEL.glb --height 120
```
Useful flags: `--max-colors N` (fewer tool changes), `--slots 1,3,5` (restrict slots),
`--regions 16` (color regions; 0 = per triangle), `--min-island 4` (mm²),
`--max-edge 0.8` (subdivision target), `--base N` (infill slot), `--z-up` (CAD exports),
`--open` (open the result in PrusaSlicer, only when the user asks).
PrusaSlicer bakes that turn into the vertices when the user saves; `keep-paint` detects and undoes it (`userpaint.extract_overrides`). gouging-fire v8: the user painted the x<0 side of v7; `jobs/_gf/v8_build.py` snaps mostly-one-color groove panels, smooths edges at sub-triangle detail, mirrors part-to-twin-part, and `jobs/_gf/v8_checks.py` reports: user side unchanged %, mirror agreement, solid jutting triangles, colors per part. `--place-rot DEG` turns the object about Z in the 3MF build transform only, so edits keep working in the painted frame (gouging-fire: painted with the face on -y, placed with `--place-rot -47`; `jobs/_gf/make_edits.py` generates its edits, `jobs/_gf/colorize_shells.py` its per-shell colors from the OBJ's 23 shells).
Untextured models with sculpted panel lines: paint whole panels bounded by the mesh's own grooves, not drawn
polygons (the user rejected polygon paint that crossed the geometry's lines). `jobs/_gf/grooves.py` + `panels.py`
split shells along concave grooves, `semantic.py` picks panels and mirrors them into a per-face slot map, and an
edit region `labels: {file, ids}` (`indx/details.py`) paints it. Needs the same face order (no subdivision).
gouging-fire pose 2 (`~/Downloads/pokemon-gouging-fire-with-2-poses/gouging_fire_pose_2.stl`, one merged shell, Y-up):
`jobs/_gf2/` turns it z-up, decimates to 781k faces, then subdivides to 0.6 mm edges (`gf2_fine.ply`, 1.5M faces;
decimation leaves long slivers that make drawn edges ragged). Panels: `panels.py 50`, then `resplit.py 30 12740`
(splits the left shoulder fur off the body); `facefill.py` fills the face panels inside their sculpted rims;
`semantic.py` writes `paint_labels.npy` for `edits/gouging-fire-pose2-107mm.yaml`.

Each job writes `NAME.3mf` (open this in PrusaSlicer), `preview.png`, `REVIEW.md`, `REVIEW.html` (interactive offline dashboard with live spool-swap checklist against `config/printers/*.yaml`, 10 mm Z-band tool-change chart, and optional before/after slider via `indx_pipeline.py dashboard`), and `report.json`.
After a run, show the user the preview and the REVIEW.md / REVIEW.html numbers: time, grams per slot, tool changes, mean dE, spool swaps needed, and warnings.
After every job update, regenerate the dashboard against the previous version (`indx_pipeline.py dashboard JOB
--compare-job PREV --printer P`) and open its REVIEW.html in the browser pane for the user (the user's request, 2026-12-21).

**The workflow for any model** (6 stages: auto, review, rules, user strokes, keep-paint, hand off) is
the table at the top of the `enhance-paint-details` skill. The user's command guide is `docs/WORKFLOW.md`;
keep it in sync when commands or flags change. Name jobs `jobs/<model>-<height>mm-<printer>[-vN]`.
`report.json` → `rerun` reproduces a job exactly (every input, absolute paths).

**Which model does what:** routine runs whose command and flags are already decided go to the `job-runner`
subagent (`.claude/agents/job-runner.md`, Sonnet; can't edit files or spawn agents; stops and reports on any
failure). Debugging, code and config changes, choosing cut points or rules, and judging previews stay in the
main session. Check its numbers before passing them on; the user reads the result from you.

## Fixing small details (eyes, brows, mouths)
Use the `enhance-paint-details` skill (`.claude/skills/enhance-paint-details/SKILL.md`).
- `indx_pipeline.py inspect JOB` renders close-ups on a mm grid: texture, painted and xray
  (enclosure) panels; `--angles` for a 3x3 orbit; `--section "y>-9"` for a cutaway.
- `prepare` measures per-face openness (`indx/visibility.py`, needs embreex) and gives enclosed
  cavities one filament (`--enclosed 0.15`, 0 = off). Meshy's texture inside cavities is a guess.
  Color that runs in unbroken from the open surface is kept: hidden contact sides (an arm pressed on a shirt)
  have the right texture, and a patch-wide majority painted bellsprout's arms and leaves shirt-black.
- `prepare --edits edits/<model>-<height>mm.yaml` applies targeted region edits (`indx/details.py`).
- `indx_pipeline.py segment JOB --center=... --radius R` splits a feature into numbered patches along
  texture/shape edges (`indx/segment.py`). `prepare --parts parts/<model>-<height>mm.yaml` assigns named
  patches to filaments, applied last. Prefer this for multi-part features (mouths, eyes, logos).
- **Eyes and mouths from the sculpt** (`indx/outline.py`, Trails v8; method in `docs/paint-pipeline-v2.md` 5b,
  lessons in the skill): eyes = texture ellipse snapped to the sculpted rim; mouths = a cavity cut along the convex
  lip ridge (never a flat outline), teeth from the upper lip to the teeth's convex ridge. In `prepare`: a
  `features:` section in the parts file (`docs/WORKFLOW.md` stage 3); the check pass fails if a later step undoes them.
  Optional `prepare --clean-regions` (blotch merge + crease-aware graph cut + sub-nozzle removal) and `--prune-layers`
  (merges low-contrast solo-layer specks, `indx/regionpaint.py`). Depth-based engraved text + G-code verification:
  `indx/engrave.py` (`layer-tools`, `gcode-face`). User-save zone merge & slot preset check/restore: `indx/userpaint.py`
  (`keep-paint` warns on preset drift; `settings --restore-slots SLOTS --from-config FILE` restores them).
  The same steps run on any painted 3MF as commands that write a new file with only changed triangles
  (`indx/paintfile.py`, `regionpaint.clean_regions_tiled`, `userpaint.merge_save`; docs/WORKFLOW.md stage 3).
- **Second pass:** `prepare` runs `indx/check.py` on every job: written expectations (`checks:` in the
  parts file) plus generic warnings (specks and slivers everywhere; jags and straight box-edge cuts
  inside parts and around strokes). Specks smaller than the nozzle can draw are merged first.
  Results go into REVIEW.md, report.json and `inspect/check_violations.png`. `indx_pipeline.py check JOB`
  re-runs it. Don't call a paint job done while it says FAIL.

**Rule: fill each sculpted outline with its inside color** (the user's rule, 2026-11-28). An area enclosed by
grooves/sharp ridges (`jobs/_gf/body140/regions3.py 12 30 OUT 7`: groove faces, closed by a 7-ring dilation)
that is >= 80% one color with < 5 mm² of others is filled with that color out to the groove's middle
(`fillreg.py`); skipped when the mirror region has the same other paint (deliberate). Then `despeck.py`
(patches < 0.5 mm², 64 sub-triangles per face). What failed on gouging-fire's mask: color diffusion (frays the
brow line, warps pupils) and snapping paint edges to nearby grooves (slivers wherever outlines converge).
The user's newest strokes are restored verbatim after any rule.

**Repairing a failed print** (2026-11-28, gouging-fire body at 140%: supports under the face plate and cream
mustache wings failed): `jobs/_gf/body140/repair.py SRC.3mf OUT.3mf --cut 19=44 --cut 0,1=55` cuts each plate
shell flat at a print height, keeps what's below minus everything that printed (voxel boolean, since the mask
shell has pinched edges that manifold3d refuses), paints from the plate's own faces and flips each piece cut-face
down. The user sands the print's ragged edge to the same height and glues. `showrepair.py` renders them in place.

**Sculpted-pad alignment, sub-triangle dust & underside lessons** (2026-12-15/16, `chibi-duo-christmas-2026`):
- **Sculpted relief alignment (`indx/sculpt.py`):** `local_bump_height` (detrended screened-Poisson + IRLS quadratic background removal, avoiding spherical-forehead shrinkage), `extract_sculpted_pad` (pass `smooth_mask` continuous across excluded holes like sclera/iris), `measure_shape_alignment` (coverage/spill/span), and `check_pair_symmetry` prevent systematically under-colored sculpted brows, lashes, and embossed text. Always verify with Clay | Diff (`RED=Miss GRN=Match CYN=Spill`) | Paint renders.
- **Embossed/debossed text (`2026` medallion):** Fit a local quadratic surface to the flat background disc, topologically lock the outer raised rim and enclosed inner counters (e.g., raised islands inside `0`/`6`), run a concave-valley graph cut down the digit sidewalls, and apply depth-3 `subpaint_seams` (`83.9% -> 99.8%` coverage). Never restore raw Meshy `v1` codes over a previously polished feature, always mask `subpaint_seams` back via `np.where(target_mask, new_sub, prev_codes)`, and run a per-region regression diff guard on every rebuild.
- **Floating sub-triangle dust (`indx/audit.py` Check #5):** Raw Meshy `color-transfer.3mf` files hide thousands of `< 50%` sub-triangle confetti faces invisible to dominant-slot checks; Check #5 flags any sub-tri face with a minor slot (`>= 1.5%`) absent from its 1-ring vertex neighbors' dominant slots.
- **Four recurring blind spots from user `v8` hand-paint diffs:** (1) overhanging **upper-eyelid undersides** between lash ridge and eyeball need dark lash fill and upward-tilted below-eye inspection views; (2) **limb-on-clothing contact undersides** (hands/arms on sweaters/pants) need low upward-looking underside renders; (3) **bangs/hair sidewall pulls** must stop strictly above the forehead concave crease, with `±60°` three-quarter hairline checks; (4) never use coarse axis-aligned boxes to recolor features (they stamp onto adjacent hair/tree) — use connected components, concave cuts, or `extract_sculpted_pad`.
- **Sandbox rendering:** Headless Blender can segfault inside the sandbox; pure-Python Embreex raycasting (`indx.audit._render_sub_ortho`) renders exact sub-triangle paint cleanly in seconds.
- **Pre-delivery 3-Stage Paint-QA Gate (`indx_pipeline.py qa`, `indx/semantic_audit.py`, `indx/audit_vlm.py`):** Before handing any painted `.3mf` back to the user, run `.venv/bin/python indx_pipeline.py qa JOB --no-vlm` (~10s CPU, \$0 API) (its verdict is NEEDS REVIEW: no judge ran, you are the judge) and visually inspect `qa/qa_exterior_8views.png` + `qa/qa_macro_sheet.png` (pink-badged tiles strip blocking props like held staffs/limbs on a slate-blue background so hidden forearm/sleeve/grip bleeds jump out immediately). Run `indx_pipeline.py qa JOB --verify M2,M6` to render offline 3-panel `Wide | Macro Paint | Macro Clay 3D` strips on any suspect tile, or omit `--no-vlm` (with `GEMINI_API_KEY`) for autonomous Flash-Lite → Boss VLM gating (~$0.01–$0.02/model). `tools/swarm.py` runs evolutionary multi-round Gemini brainstorming swarms.

## The user's hand painting is authoritative
The user may repaint in PrusaSlicer and save over a job's 3MF. **Never overwrite that.** `prepare`
refuses to write into a job folder whose 3MF changed since it wrote it (sha256 in report.json). `indx_pipeline.py
keep-paint JOB SAVED.3mf --out overrides/<model>.npz` backs the save up to `manual/` and turns their
changes into an overrides file: exact per-triangle paint codes, including sub-triangle brush detail.
`prepare --overrides FILE` applies it last, after every rule; checks skip those faces. Overrides
only fit the same mesh (same model, --height, --max-edge); a fingerprint enforces it. Prepare new
results into a new job folder (e.g. `-v2`) so the user's saved file stays untouched.

## Features the texture doesn't have (sideburns, brow tips, ...)
Meshy's texture is a guess. Where it has **no signal** for a feature (roar's sideburns are skin-colored
and its geometry is smooth there), no rule or solver can infer the feature's extent: it must come
from the user as a painted **area** (a line stroke only yields a thin strip). Workflow:
1. User paints rough fills in PrusaSlicer on the latest job's 3MF and saves.
2. `indx_pipeline.py keep-paint JOB SAVED.3mf --out overrides/<model>-strokes.npz --as-seeds`
3. `prepare ... --overrides overrides/<model>.npz --overrides overrides/<model>-strokes.npz`
   (repeatable: exact paint is applied verbatim and last; --as-seeds strokes go to the solver).
Without a parts file, strokes are tidied between the slots they use and the slots they cover. The
`labeling:` solver in the parts file (`indx/labeling.py`, graph cut with color, crease-aware
distance and seeds) **tidies** the strokes. Outside the strokes nothing changes. Inside, it trims spikes
and wobble from the rims of large fills and merges unprintable pinholes. Stroke pieces under 1 mm² are
precise corrections and stay exact. It treats `lock_parts` results as fixed, is skipped when there are no
strokes, and reports "painted against the texture" mm² for review. Letting it grow strokes outward
added ~100 mm² of hair onto the forehead and eyelids: with no signal, growth just paints past the user's edge.
keep-paint skips faces whose paint the job already carried (earlier exact overrides), so a save over
a job that included overrides only yields the new strokes.

## AI suggestions on gojo (`propose`)
gojo = the user's Windows PC (Tailscale 100.83.95.11, `ssh gojo`, user tluci): Arc Pro B60 24 GB + Arc B580,
both on Intel Arc driver 32.0.101.9175 (the gaming driver; the Arc Pro driver doesn't support the B580, and
mixed versions put the B60 in error 31). Conda env `meshy-seg` (PyTorch XPU, transformers, Grounding DINO base
+ SAM 2.1 large) and `C:\Users\tluci\meshy-seg\serve.py` (source: `tools/gojo_seg/serve.py`; scp after edits).
`indx_pipeline.py propose JOB --find "eyebrows=yellow"` (`indx/propose.py`) ray-casts 24 views with a face-id
buffer, starts the service through an SSH tunnel, votes per face, and writes `overrides/JOB-ai.npz`
(`source: ai`). Masks are cached per job, so re-voting needs no GPU. Windows' SSH server doesn't stop a
session's programs on disconnect: the client stops every serve.py on start and exit. Never leave one running.
AI suggestions are tidied like strokes but **checked like rules** (not excluded as hand paint). It finds faint
features (roar brows: 79%, plus 56% of the user's painted brow ends); it can't find no-signal features
(sideburns: correctly 0), and it can mistake shading for a feature (brow tail on the brow-ridge shadow). The user
reviews `inspect/propose/` before suggestions go into a job. `jobs/roar-200mm-xl-v6-ai` is the experiment
(v3 + AI brows; fails 4 brow checks: eyelid spill and two pockets).

MCP server `gojo-seg` (`tools/gojo_mcp.py`, registered in `.mcp.json`, stdio): `gojo_status`, `segment_image`
(any image + prompts; overlay in `jobs/_segment/`), `propose_features` (wraps propose). Use `segment_image` to
turn the user's annotated screenshots or reference photos into regions. It must never print to stdout (protocol
channel): tool code runs under redirect_stdout(stderr), and every ssh call uses stdin=DEVNULL.

## Cutting into parts (`cut`)
`indx_pipeline.py cut JOB --detach=x,y,z` (or `--find arm`, AI on gojo) splits pieces that print badly
attached into separate painted objects, each turned to its print orientation, with pin holes as negative
volumes. It writes `JOB-cut/` and never touches the job. Search and scoring are in `indx/cut.py` (seam
visibility vs support scars, trapped supports and volume); the procedure is the `cut-for-printing` skill. The
user decides what comes off: auto mode (no targets) only cuts where the cost model clearly gains, and it
once proposed cutting the face off, so use `--avoid face` on figurines and review `seams.png`.
`--find` asks serve.py with `max_box: 0.2` (drops detector boxes over 20% of the image: "arm" also boxes the
whole figure, which swallowed the arm masks) and groups mask fragments within 4 mm into one target per limb.
Seams are scored for visibility and shape (cheaper in folds, dearer on round bulges), and mirror-symmetric
models get mirrored cut pairs. `--detach`/`--find` take the smallest piece holding the target (elbow point = forearm), and target mode drops
cuts another cut made redundant. Split, open Meshy meshes work: touching shells count as one solid
(`contact_links`), loose shells under 50 mm² ride with the main part, and loops over open edges are skipped.
Tested on roar and on the kneeling figurine (`jobs/manfig-120mm-xl-cut-ai`, where cutting gains little).
- **Non-planar smooth seam-following splits (flat-backed relief/backdrop separation, `chibi-duo-christmas-2026-150mm-indx-v9-split-v2`):** When a foreground subject meets a flat-backed relief along a curved 3D crease (e.g., 4,548-edge loop whose `Y` varies 15 mm top-to-bottom), planar cuts chop either the backdrop or the subject's back. Instead:
  1. Fit a smooth RBF heightfield `Y(x, z)` to the exact color-crease loop and cut with `manifold3d` booleans.
  2. **Front-of-backdrop clamp:** Clamp the cutter back surface `YY <= Y_front_backdrop - 0.15 mm` across every front-facing backdrop triangle on a `0.25 mm` grid. Without this clamp, the spline bridges open air gaps behind ears/hair curls and grabs jagged backdrop fins (`41.68 -> 0.38 mm²`, `0.0 mm³` loose fragments).
  3. **Smoothstep interior glue clearance:** Keep `0.00 mm` gap at the outer perimeter rim seam and smoothly recess the interior mating cap by `0.20 mm` (`0.6–3.2 mm` inward) so parts seat flush without binding.
  4. **Cyclic vertex alignment for sub-triangle paint:** `manifold3d` cyclically rotates `(v0, v1, v2)` on ~80% of untouched triangles, which would rotate PrusaSlicer `mmu_segmentation` quadtree splits by 120°. Roll each matched face's vertex indices back to the original `(v0, v1, v2)` order before copying/remapping sub-triangle codes.
  5. **Coaxial `NegativeVolume` pin holes + printable pins:** Build `Ø2.5 mm` cylinders along the assembly slide axis in the shared pre-transform frame, apply each part's rotation/shift, and print `Ø2.25 mm` chamfered pins `1.5 mm` shorter than total socket depth so pins never bottom out.

**Add-on parts printed separately** (glasses etc., too thin to print on the figure): fit them to the user's final save in
the feature's own axes, as extrusions along one axis so they lie flat without supports. Method in `docs/WORKFLOW.md` 5c,
worked example `docs/bellsprout-chibi.md` (scripts `jobs/_bellsprout/glasses/`, local only).

**Raised lettering on a base** (names, dates): separate volumes inside the same object, added to the user's newest save so their
paint stays exact. Method in `docs/WORKFLOW.md` 5d, worked example `docs/chibi-couple.md` (script `jobs/_couple/lettering.py`, local only).

**Before handing over any painted job**, also run the `paint-judge` agent (`.claude/agents/paint-judge.md`) against the previous
version, after `qa` and `audit` (the user's request, 2026-12-23).

## Getting models from Meshy
Use the `meshy` skill. Confirm paid stages with the user before spending credits.
- For standard `prepare` runs, a **textured GLB** (`geometry_resolution: "4k"`, `should_remesh: false` for multi-character figurines) is all you need—`prepare` segments colors directly against `config/printers/*.yaml`.
- For detailed multi-color stage builds (`jobs/_*/`), **Meshy Color Transfer** (`meshy_process_multicolor` at 12–16 colors, remapped to real spools + cleaned via `indx/clean_seams.py`, `indx/regionpaint.py`, and `indx/outline.py`) preserves sharper sub-triangle boundaries than raw per-triangle Lab matching on coarse meshes.

## Reverse-engineering real parts & Fusion 360 CAD
Use the `reverse-engineer-part` skill (`.agents/skills/reverse-engineer-part/SKILL.md`, symlinked in `.claude/skills/`):
- **Calibration scan mat & photo metrology (`indx/scan_measure.py`):** `indx_pipeline.py scan-sheet` generates a printable 300 DPI Letter/A4 calibration mat (`100.0 mm` caliper check bar + 4 concentric bullseye fiducials + orientation dot). `indx_pipeline.py scan-measure PHOTO.jpg` rectifies tilted/rotated/shaded photos into a true-scale mm orthophoto, fits circular bores/wheels, and outputs `measured_overlay.png`, `scan_report.json`, and a 1:1 mm `part_profile.svg`.
- **Autodesk Fusion 360 (native macOS local MCP):** Running locally at `http://127.0.0.1:27182/mcp`. Ask for missing Z heights, tolerances, and caliper overrides before modeling; remember Fusion's internal length unit is **centimeters (`cm`)**, register key dimensions as `userParameters`, inspect B-Rep/renders, and export `.STEP`/`.STL` for PrusaSlicer.

## Reading results
- Mean dE under ~10 is a good match. Over ~20, the palette is missing a color.
- "Suggested filaments" in the report lists colors the model wants that nothing loaded covers. Suggest loading one rather than accepting a poor match. Example: roar.glb went from dE 22.6 / 426 tool changes to 7.6 / 188 by adding a skin tone.
- Tool changes drive print time. `--max-colors` and a larger `--min-island` reduce them.
- Small details are protected on purpose. Island cleanup only merges small patches whose color is
  close to their surroundings (shading noise), and a filament is used if it is clearly the better
  match on at least 2 mm² of surface. Eyes, teeth and mouths survive. Check the close-up
  (4th panel of preview.png) on figurines. Don't "fix" this with percentage-of-surface thresholds:
  that is what removed roar's eyes and mouth in the first version.
- Only the outer skin is painted. Infill uses the `--base` slot (default: most-used color).

## Known limits
- Meshy textures can have lighting baked in; shadows can map to a darker filament.
- The preview render looks a bit desaturated next to the real filament colors. Judge colors in PrusaSlicer.
- Supports and orientation are not set. The user handles those in PrusaSlicer.

<!-- potetos-for-everyone:begin -->
## potetos-for-everyone

For non-trivial engineering work, use the Agent Skill at `.agents/skills/poteto-mode/SKILL.md`.
It routes the task to a playbook, loads supporting skills progressively, prefers simple changes,
and requires evidence against the real artifact. Canonical skills are adapted from Lauren Tan's pstack.
If native skill discovery is unavailable, read that SKILL.md and its selected playbook manually.
<!-- potetos-for-everyone:end -->
