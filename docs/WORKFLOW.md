# Meshy to multicolor print: command guide

Turn a textured Meshy model into a painted PrusaSlicer project for the XL (5 tools, 0.25 nozzles)
or the CORE One+ INDX (8 tools). You review and print. Nothing here sends anything to a printer.

All commands run from the project folder:
```bash
cd ~/Documents/Meshy-Claude
```
`PY` below is short for `.venv/bin/python indx_pipeline.py`. To type it that way, run this once per
terminal:
```bash
alias PY=".venv/bin/python indx_pipeline.py"
```

## The workflow at a glance

| # | Stage | You | Claude |
|---|---|---|---|
| 0 | Model | Pick or describe a model | Gets a **textured GLB** from Meshy (asks before spending credits) |
| 1 | Auto | | `prepare`: paint, checks, preview, print estimate |
| 2 | Review | Look at preview.png and REVIEW.md | Flags missing filament colors and warnings |
| 3 | Rules | Point at what's wrong (screenshots help) | Writes edits/parts for features the texture or shape carries; can ask the AI on gojo for suggestions (3b) |
| 4 | Strokes | Paint rough fills in PrusaSlicer, save | |
| 5 | Keep paint | | `keep-paint`, then `prepare` into a new version |
| 5b | Cut (optional) | Say which pieces are hard to print | `cut`: splits them off along hidden seams, with pin holes |
| 6 | Print | Open the newest job, slice, print | |

Most models are done after stage 2 or 3. Stage 4 is for features the texture doesn't show at all
(roar's sideburns were skin-colored in the texture, so only your paint could say where they go).

**Saying it to Claude works as well as typing commands.** For example: "Prepare ~/Downloads/dragon.glb
at 150 mm for the XL", "The eyes are missing", "I painted the sideburns and saved".

**Which model runs it.** Routine runs (a prepare, a re-run, a cut with points already chosen) go to the
`job-runner` helper, which runs on Sonnet (half the price of Opus). Fixing, deciding and changing code
stay with the main session's model. To change this, edit `model:` in `.claude/agents/job-runner.md`
(`sonnet`, `opus`, `haiku` or `inherit`).

## 0. Before you start
- **Loaded filaments:** edit `config/printers/xl-025.yaml` (XL) or `config/printers/indx.yaml` (INDX)
  when you change spools: slot number, name, hex color and PrusaSlicer filament preset. Colors are
  matched against these, so wrong hex values give wrong paint.
- **Model:** a textured GLB. From Meshy: text-to-3D preview, then refine (texture), or image-to-3D
  with texture. Skip Meshy's multi-color-print stage: this pipeline does that step.

## 1. Prepare
```bash
PY prepare ~/Downloads/MODEL.glb --height 150 --printer xl-025 --out jobs/MODEL-150mm-xl
```
| Flag | Use |
|---|---|
| `--height MM` | Final height (required) |
| `--printer xl-025` / `indx` | Which printer and slot list |
| `--out jobs/NAME` | Job folder. Use a new one per version (`-v2`, `-v3`...) |
| `--max-colors N` | Fewer colors, fewer tool changes |
| `--slots 1,3,5` | Only use these slots |
| `--min-island 4` | Merge low-contrast patches smaller than this (mm²) |
| `--max-edge 0.4` | Finer triangles for small details (slower; roar used 0.4) |
| `--regions 0` | Match every triangle on its own instead of 16 color regions (finer detail) |
| `--layer-range 93:120=0.08` | Finer layers between two heights (e.g. the head). Needs non-organic supports: PrusaSlicer refuses height ranges with Organic |
| `--set KEY=VALUE` | One PrusaSlicer setting for this job only, e.g. `--set idle_temperature=170` |
| `--place-rot DEG` | Turn the object on the bed (paint coordinates stay put). Gouging Fire is painted face-forward and printed with `--place-rot -47` so it fits diagonally |
| `--base N` | Slot for infill (default: most-used color) |
| `--z-up` | Model is already Z-up (CAD exports) |
| `--open` | Open the result in PrusaSlicer |
| `--no-slice` | Skip the print-time estimate (faster) |

The job folder holds:
- `NAME.3mf`: the project to open in PrusaSlicer (printer, filaments and paint included)
- `preview.png`: front, side, back and a face close-up
- `REVIEW.md`: time, grams per tool, tool changes, color error, check results, warnings
- `report.json`: everything, including `rerun`, the exact command that rebuilds this job

## 2. Review
| In REVIEW.md | Means | Do |
|---|---|---|
| Mean dE under ~10 | Good color match | |
| Mean dE over ~20, or "no close filament" | A color is missing from your spools | Load the suggested color and re-run |
| Checks: FAIL | A written expectation is broken | Ask Claude to fix it before printing |
| Checks: warnings | Specks, slivers or straight edges worth a look | See `inspect/check_violations.png` |
| Loose fragments | Tiny bits of geometry in the mesh | Usually harmless; PrusaSlicer drops them |
| Many tool changes | Longer print | `--max-colors`, larger `--min-island` |

Close-ups for a closer look (coordinates are in mm, shown on the grid):
```bash
PY inspect jobs/NAME                                         # head close-up: texture | painted
PY inspect jobs/NAME --center=-24,-4,105 --size 14 --view left
PY inspect jobs/NAME --center=0,-10,177 --size 10 --angles   # 3x3 orbit
PY inspect jobs/NAME --center=0,-10,177 --size 10 --section "y>-9" --panels painted,xray   # cutaway
```
Use `--center=` with `=` when the first number is negative.

### Pre-delivery 3-Stage Paint-QA Gate (`qa`)
Catches the exact defects that full-body previews and valley-only heuristics miss—large bleeds tucked behind held props/limbs (depth-peeled with the foreground occluder stripped), tight grip contact bleeds, and deep AO cavities under chins/collars/sleeves:
```bash
# 1. Agent-native / offline mode ($0 API, ~10s CPU) — for Antigravity, Claude Code, Codex, or manual review:
PY qa jobs/NAME --no-vlm                                     # writes qa_exterior_8views.png, qa_macro_sheet.png, QA_REPORT.md;
                                                             # verdict NEEDS REVIEW: no judge ran, so you (or the agent) judge the sheets
PY qa jobs/NAME --verify M2,M6,M7                            # renders offline 3-panel Wide | Macro Paint | Macro Clay 3D strips (~1-2s)

# 2. Autonomous Gemini VLM mode (~$0.01-$0.02/model; exits 1 on Boss-confirmed defects):
GEMINI_API_KEY="..." PY qa jobs/NAME                         # Flash-Lite tile screen -> Hydrogen Boss Paint+Clay verification
GEMINI_API_KEY="..." PY qa jobs/NAME --boss-model 3.8-flash  # faster/cheaper Boss tier
```
Tiles with a **pink badge** (`OCC-CULLED`) have foreground props intentionally stripped over a **slate-blue background** (empty space, never white filament). `qa` also accepts any standalone `.3mf` path in place of `jobs/NAME`.

### Macro paint audit & enlarged painting (`audit` / `paint-zoom` / `transfer-paint`)
Small bleeds on undersides, strap creases, and recessed joints are easy to miss at print scale and jump out immediately when enlarged:
```bash
PY audit jobs/NAME                                           # scans 100% of faces (incl. top/undersides), writes audit_macro.png & audit_6views.png
PY audit path/to/model.3mf --contrast                        # vivid high-contrast colors so dark-on-dark bleeds stand out
PY paint-zoom path/to/model.3mf --scale 2.5                  # writes a 2.5x enlarged copy for easy inspection & finer brush control in PrusaSlicer
PY transfer-paint model-paintzoom-250pct.3mf model.3mf --out model-v2.3mf   # copies exact sub-triangle paint back onto the printable 3MF (keeps scale, pins & M601 pauses!)
PY layer-tools jobs/NAME                                     # per-layer tool visits, cheap visits (< 20 mm extruded) & 10 mm Z bands
PY gcode-face v8.3mf v9.3mf --out text.png --x=-25,26 --z=0.3,9.6 --y-max=-20   # frontmost sliced outer walls for verifying engraved lettering
PY dashboard jobs/NAME [--compare-job jobs/OLD] [--slice-layers] [--embed-images] [--open]   # interactive offline REVIEW.html / CUT.html with live spool-swap checklist & before/after slider
PY scan-sheet --out calibration_scan_mat_letter.pdf --page letter   # printable 1:1 calibration scan mat (print at 100% Actual Size)
PY scan-measure PHOTO.jpg --out jobs/_scans/my_part [--scale-check 100.0]   # rectify photo on mat -> true-mm contours, hole fits & 1:1 SVG for Fusion 360
```
`keep-paint` also handles uniformly scaled saves automatically and warns if a filament slot preset drifted from the job's config.

## 3. Rules (Claude writes these)
For features the texture or shape does carry (eyes, mouths, logos, pale brows, cavities):
- `edits/MODEL-150mm.yaml`: targeted region edits (`--edits FILE`)
- `parts/MODEL-150mm.yaml`: named parts with geometric boundaries, plus `checks:` that must pass (`--parts FILE`)
- `PY segment jobs/NAME --center=X,Y,Z --radius 6` numbers texture patches to name in a parts file
- Sculpted eyes and mouths: a `features:` section in the parts file, one center per feature (the texture's
  black eye, or inside the open mouth). Eyes are painted black to their sculpted rim with a round catchlight;
  mouths red to the lip, with teeth from the upper lip to the teeth's edge. The mesh is refined around them
  first, and the check pass fails if a later step undoes their paint (`features.npz` in the job).
  ```yaml
  features:
    boy L eye: {eye: [-42.3, -3.6, 94], search: 4.0}   # search: mm around the center for the texture eye
    boy mouth: {mouth: [-34.6, -5.9, 87.4]}             # optional black:/white:/red: name other slots
  ```
  Example: `parts/trails-2026-family-120mm.yaml`.
- Crease-aware cleanup & layer pruning in `prepare`: `--clean-regions` removes low-contrast shading blotches, snaps boundaries onto sculpted lines (`indx/regionpaint.py`), and removes sub-nozzle fringes before `features:` runs; `--prune-layers` merges small low-contrast pieces (`<= 30 mm²`) that uniquely add a color to `>= 3` print layers (exempting `|ΔL*| >= 40` drawn details, features, and hand paint).
- Restoring an accidentally changed filament slot preset in a PrusaSlicer save without touching other edits: `PY settings SAVED.3mf --out jobs/NEW --restore-slots 7 --from-config jobs/OLD/config.ini`.

### Print-time cleanup, merging saves, lettering on any painted 3MF
These read a job or any painted 3MF (the user's saves too) and write a new `--out` file, rewriting only the
triangles whose paint changed; they refuse to overwrite an existing file. REGION is `box=X0,X1,Y0,Y1,Z0,Z1`
(`inf` allowed), `sphere=X,Y,Z,R`, `below=Z`, `above=Z` or `mask=FILE.npy`, joined with `&` to intersect.
```bash
PY layer-saver SAVED.3mf --out NEW.3mf --exempt sphere=X,Y,Z,R      # --prune-layers for an existing 3MF (hand paint stays exempt via --exempt)
PY fold-edges NEW.3mf --out NEW2.3mf --keep-edges 3 --hold mask=features.npy --hold below=10.8 --backdrop mask=backdrop.npy
                                                                    # garment edges onto sculpted folds (tiled, w_data 0.3)
PY merge-save SAVED.3mf --written jobs/OLD/OLD.3mf --onto jobs/NEW/NEW.3mf --out MERGED.3mf [--drop REGION] [--hand-out overrides/M.npz]
                                                                    # diff vs written, list accidental fills, drop, 2 mm zone
PY engraved-text NEW.3mf --out TEXT.3mf --box=-25,26,-inf,-27,0.3,9.6 --letters 6 --background 4 [--drop-above 9]
                                                                    # lettering from depth, edge at half depth, 16 pieces/face
```
`merge-save` backs the save up to `manual/`, prints one-color fills without brush detail as possible accidents
(it drops only what `--drop` names), and reports faces changed outside the strokes and zone (should be 0).
`--written` may also be a prepare job folder. Judge lettering on the slice with `gcode-face`.

Rule files are tied to the model and height. A different `--height` needs new coordinates.

## 3b. AI suggestions (optional, uses gojo)
For features the texture shows only faintly (pale brows, brow ends), the segmentation model on gojo
can find them by name and suggest strokes:
```bash
PY propose jobs/NAME --find "eyebrows=yellow"              # prompt=slot pairs, comma separated
PY propose jobs/NAME --find "eyes=white" --center=0,-8,188 --size 30   # another area of the model
```
It renders 24 views, sends them to gojo (Arc Pro B60, about 30 s), and writes
`overrides/NAME-ai.npz` plus review images in `jobs/NAME/inspect/propose/`: `masks_*.png` (what it
outlined in each view) and `proposed_orbit.png` (the result on the model). If they look right:
```bash
PY prepare ... --overrides overrides/NAME-ai.npz --out jobs/NAME-v2
```
Suggestions are tidied like your strokes but **checked like rules** (your paint skips checks; theirs
doesn't). What to expect, from roar:
- **Good at:** features the texture shows faintly. It found 79% of roar's brows and filled the inner
  brow ends the colors alone missed.
- **Can't do:** features with no trace in the texture (roar's sideburns are skin-colored). It reports
  "0 mm² found" rather than guessing. Those still need your strokes.
- **Watch for:** shading mistaken for the feature (roar's brow tail followed the brow ridge's shadow
  toward the eye). The checks flag that.

Settings: `--min-share 0.25` (looser voting finds more), `--max-cover 0.2` (drops whole-figure outlines),
`--device cpu` (no GPU, ~15x slower). Nothing stays running on gojo after a run.

**In conversation (MCP):** the `gojo-seg` MCP server gives Claude the same models directly. Ask things like
"Find the teeth and lips in this screenshot" (with an image path), "Remove the background from this photo",
"Is gojo up?", or "Propose eyebrows for the latest roar job". Tools: `gojo_status`, `segment_image`
(any image + names, returns an overlay saved in `jobs/_segment/`), `remove_background` (PramaLLC/BEN3
background removal, transparent or solid color, optional crop/square, saved in `jobs/_bgremove/`),
`propose_features` (the `propose` command). It's set up in `.mcp.json`; Claude Code asks
you to approve it the first time a new session starts in this folder.

## 4. Your strokes (in PrusaSlicer)
1. Open the **newest** job's `.3mf`.
2. Select the object, press **N** (multi-material painting), and use the brush or smart fill.
3. Paint rough **areas** (fill the whole feature, not an outline). Edges can be loose: they get tidied.
   Small precise touch-ups (under ~1 mm²) are kept exactly as you paint them.
4. Save (Cmd+S) over the same file. That's fine: the next step backs it up.

**PrusaSlicer 3.0 alpha** (installed next to 2.9.7): opens jobs written since 2026-11-26 with printer,
filaments and paint. Open the file from inside 3.0 (Cmd+O); opening it from Finder starts 3.0 without
loading it. Older jobs open as bare geometry with no paint: copy one first with `PY settings JOB/FILE.3mf
--out jobs/NEW`. `keep-paint` reads 3.0 saves. Keep slicing the job (stats, cut, settings, trim) on 2.9.7:
a project saved by 3.0 has no 2.x config in it.

## 5. Keep your paint
```bash
PY keep-paint jobs/NAME jobs/NAME/NAME.3mf --out overrides/MODEL-150mm-strokes.npz --as-seeds
```
- `--as-seeds`: rough fills. They're tidied, and nothing outside them changes.
- Without `--as-seeds`: exact paint, applied verbatim and last (use for careful hand cleanup).
- It backs up your save to `manual/` and keeps only paint that's new since the job was made.
- It prints the command for the next version. Run it:
```bash
PY prepare ... --overrides overrides/MODEL-150mm-strokes.npz --out jobs/NAME-v2
```
Keep every earlier `--overrides` file on the command line: each round adds one. Overrides only fit
the same model, `--height` and `--max-edge`.

`prepare` refuses to write into a job folder whose 3MF you saved over, so your paint can't be lost.

## 5b. Cut into parts (optional)
For limbs or other pieces that print badly attached (heavy supports, supports trapped between an arm and
the body), cut them off and print them separately:
```bash
PY cut jobs/NAME --detach=30,1,125 --detach=-30,1,125     # a point (model mm) on each piece
PY cut jobs/NAME --find arm --avoid "face,hand"           # or let the AI on gojo find them
PY cut jobs/NAME                                          # auto: cuts only where they clearly pay off
```
Symmetric models get matching left/right cuts. It writes `jobs/NAME-cut/` (your job folder is never changed): `NAME-cut.3mf` with every part painted and
turned to its print orientation, `seams.png` (magenta = seams on the assembled figure), `parts.png`
(red = needs support), and `CUT.md` (seam lengths, how much of each seam is visible, support before/after,
and a slice of both with organic supports). It also writes the parts as two plates (`-plate1-main`,
`-plate2-parts`): on a tool changer that's usually faster, because parts printed beside the body add tool
changes on every shared layer. Pin holes are negative volumes, so you can move or delete them
in PrusaSlicer. The default Ø2 mm fits a piece of 1.75 mm filament.

| Flag | Use |
|---|---|
| `--detach=X,Y,Z` | Take off the cheapest piece containing this point (repeatable). A point at the elbow may take only the forearm; point near the shoulder for the whole arm |
| `--find WHAT` / `--avoid WHAT` | AI on gojo: pieces to take off / regions seams must not cross |
| `--project SAVED.3mf` | Cut your saved project instead (keeps your hand paint) |
| `--use cut.json` | Make exactly these cuts (edit `center`/`normal` to move one) |
| `--printer xl-025` | Write the parts with the printer's current presets and slots (default: the settings saved in the job) |
| `--remap 1=3,2=4` | Spools moved between slots since the job was painted: move the paint (old=new) |
| `--seam-weight`, `--part-cost` | Trade seam visibility against supports and number of parts |
| `--pin D`, `--no-pins` | Pin hole diameter (mm), or none |
| `--free-main` | Let the main part rotate too (default: it stays upright) |
| `--out`, `--no-render`, `--no-slice` | As for prepare |

## 5c. Parts printed separately (optional)
For something too thin or fiddly to print on the figure, such as glasses, and better glued on afterwards.
There is no command for this yet. Copy the scripts of the worked example, `jobs/_bellsprout/glasses/`
(described in [bellsprout-chibi.md](bellsprout-chibi.md)):
1. **Fit to the final print file**, the user's last save. Its vertices are already in model mm.
2. **Work in the feature's own axes.** The bellsprout's head is tilted and turned, so the glasses are drawn across
   the eyes, up the face and out of the face, with both eye centers as the origin.
3. **Measure what is in the way** with a depth map and cross-sections, and cut the part back where the figure
   (or a prop pressed against it) already is.
4. **Design for the bed.** If every piece is a straight extrusion along one axis, it can lie flat with no
   supports. Check each layer for pieces that start in mid-air.
5. **Check collisions both ways:** no sampled point inside the figure, and a gap of about 0.15 mm at the glue points.
6. **Show it on the figure** from the front, above and both sides before printing.

## 5d. Raised lettering on a base (optional)
Names or a date on a flat base. There is no command for this yet: copy `jobs/_couple/lettering.py` and change the text
in `design()` (worked example: [chibi-couple.md](chibi-couple.md)).
1. **Start from the user's newest save.** The letters are extra volumes inside the same object, each with its own
   filament, so the figure's paint stays exact and each piece can be recolored or deleted in PrusaSlicer.
2. **Paint the base faces under the letters in the letter color** as well, so that the paint on the base agrees with the
   letters. If a letter is deleted later, that paint stays on the base.
3. **Sizes that sliced cleanly** with the 0.4 nozzle and 0.2 mm layers, in Arial Rounded Bold: 5 mm capitals raised
   0.3 mm on the wall with 0.35 mm extra letter spacing, and 5.6 mm capitals raised 0.7 mm (3 layers) on top with
   0.25 mm extra. Without the extra spacing, "ry" and "rs" were 0.13 to 0.20 mm apart.
4. **Check the slice**, not just the render: `gcode-face` for the wall, and the sliced layers from above for the top. `gcode-face`
   leaves curved (G2/G3) moves blank, so a white strip on the wall is not a missing wall by itself.
5. **Expect more tool changes.** Two colors on the wall and one on top added 51 changes, 21 minutes and 3.6 g.

## 6. Print
Open the newest job's `.3mf`, check the paint, orientation and supports, slice, and send it to the
printer yourself.

## Other commands
```bash
PY check jobs/NAME          # re-run the checks on a job (exit code 1 on FAIL)
# same paint, other print settings (works on a job or on your saved .3mf; paint is copied byte for byte):
PY settings jobs/NAME --out jobs/NAME-v2 --set idle_temperature=170 --set support_material_style=snug \
   --layer-range 93:120=0.08
# test print of the top only (e.g. the head): cuts at 100 mm on the bed, capped flat, paint and supports kept
PY settings jobs/NAME --out jobs/NAME-bust --keep-above 100
# sculpted / hand-painted 3MFs (patches paint in-place; keeps printer config and untouched brush strokes):
PY sculpt-panels SAVED.3mf --out panels.npy --groove-deg 12 --crease-deg 30 --dilate 7
PY clean-paint SAVED.3mf --out CLEAN.3mf --regions panels.npy --despeck 0.5 --keep-slots 1
PY snap-seams SAVED.3mf --out SNAPPED.3mf --band 0.75 --subpaint 3       # valley-floor min-cut + depth-3 sub-triangle polish
PY smooth-edges SAVED.3mf --out SMOOTH.3mf    # ragged texture edges -> smooth sub-triangle edges (keeps brush paint, strokes, eyes)
#   in prepare: --smooth-edges (hand paint from --overrides and eyes/mouths from features:, plus 1 mm around them, are held)
PY mirror-paint SAVED.3mf --out MIRRORED.3mf --from left --mirror-x 0
# FDM modeled breakaway supports (ribbed pillars, contour fins, X-trusses; keeps paint byte for byte):
PY add-supports jobs/NAME --out jobs/NAME-sup --islands-only         # only true mid-air starting islands (pair with PrusaSlicer auto-supports)
PY add-supports jobs/NAME --out jobs/NAME-sup --auto --contact gap   # full bed-grounded fins + braced pillars
PY add-supports SAVED.3mf --out SAVED-sup.3mf --at=-38,5,48 --at=38,5,48 --contact clip-tab
PY add-supports SAVED.3mf --out SAVED-sup.3mf --auto --contact dissimilar --slot 8   # 0-gap PETG on T8
# multi-color FDM halftone texture processor (column-locked basket-weave / grain-minimized N-spool mixing):
PY halftone --swatch --printer xl-025 --out jobs/xl-halftone-swatch  # calibration cylinder + rainbow test chart
PY halftone --vase-shape cylinder --height 110 --vase-diameter 74 --image photo.jpg --repeat 1 --rot 90 --frame-back "#1A1A1A" --white-balance --gamma 0.65 --smooth 0.45 --printer xl-025 --out jobs/cyl-halftone-xl
PY halftone vase.stl --image art.png --z-up --vase --perimeters 4 --screen weave --height 120 --printer xl-025 --out jobs/vase-halftone-xl
# filament calibration & PrusaSlicer 2.9 preset tuning (INDX HF0.4, XL 0.25 & 0.4 Cryo):
.venv/bin/python tools/filament_cal.py lookup --brand "Overture" --material "PLA" --printer indx
.venv/bin/python tools/filament_cal.py init --brand "Overture" --material "PLA Matte" --color "Sakura Pink" --temp-min 190 --temp-max 220 --printer indx
.venv/bin/python tools/filament_cal.py generate overture-pla-matte-sakura-pink --test temp --printer indx --slot 1 --slice
.venv/bin/python tools/filament_cal.py apply overture-pla-matte-sakura-pink --printer indx --temp 205 --em 0.97 --pa 0.024 --status tuned
# image background removal on gojo (PramaLLC/BEN3; for Meshy image-to-3D, halftone textures, general prep):
PY remove-bg photo.jpg                                          # transparent RGBA PNG -> photo_nobg.png
PY remove-bg photo.jpg --crop --pad 0.08 --square --out clean.png   # tight-cropped 1:1 cutout for Meshy
PY remove-bg photo.jpg --bg white --save-mask                   # composite on solid background + save alpha matte
PY remove-bg img1.jpg img2.jpg --out cleaned/                   # batch multiple images in one gojo session
```
Re-run any job exactly: copy `rerun` from its `report.json` and add a new `--out`.

## Where things live
| Path | What |
|---|---|
| `config/printers/*.yaml` | Printer, print profile, loaded spools |
| `config/filament_library.yaml` | Calibrated filament catalog (spool specs, real hex, TD, per-printer tuned values) |
| `jobs/` | One folder per run |
| `edits/`, `parts/` | Per-model rules (Claude writes these) |
| `overrides/` | Your paint, extracted by keep-paint |
| `manual/` | Backups of every project you saved (and `preset_backups/` for overwritten 2.9 `.ini` presets) |
| `tools/filament_cal.py` | Filament calibration & PrusaSlicer 2.9 preset CLI |
| `tools/gojo_seg/serve.py` | The segmentation service that runs on gojo (copied to `C:\Users\tluci\meshy-seg`) |
| `tools/gojo.sh` | Runs a PowerShell script on gojo over SSH |
| `tools/gojo_mcp.py`, `.mcp.json` | The `gojo-seg` MCP server and its registration |
| `.agents/skills/calibrate-filament/` | Filament onboarding & test-print calibration skill (`SKILL.md` + visual tuning guide) |
| `.agents/skills/enhance-paint-details/` | Sculpt-driven eyes/mouths, engraved text, layer-span tool changes, and hand-paint merge workflow |
| `.agents/skills/cut-for-printing/` | Planar and non-planar relief splitting with hidden seams and alignment pins |
| `.agents/skills/add-model-supports/` | FDM-native modeled breakaway support pillars, fins, and X-trusses |
| `.agents/skills/halftone-texture/` | Multi-color continuous-tone FDM halftone G-code processor |
| `.agents/skills/reverse-engineer-part/` | Printable calibration scan mat → photo metrology → live Autodesk Fusion 360 parametric CAD |
| `.claude/skills/*` | Symlinks pointing to `.agents/skills/*` (single source of truth across Claude Code & Antigravity) |

## Example: roar, start to finish
```bash
PY prepare ~/Downloads/roar.glb --height 200 --printer xl-025 --max-edge 0.4 --regions 0 \
   --edits edits/roar-200mm.yaml --parts parts/roar-200mm.yaml --out jobs/roar-200mm-xl
# you cleaned up the mouth by hand and saved:
PY keep-paint jobs/roar-200mm-xl jobs/roar-200mm-xl/roar-200mm-xl.3mf --out overrides/roar-200mm.npz
# you painted rough sideburns and brow tips on v3 and saved:
PY keep-paint jobs/roar-200mm-xl-v3 jobs/roar-200mm-xl-v3/roar-200mm-xl.3mf \
   --out overrides/roar-200mm-strokes.npz --as-seeds
# final version: rules + exact paint + tidied strokes
PY prepare ~/Downloads/roar.glb --height 200 --printer xl-025 --max-edge 0.4 --regions 0 \
   --edits edits/roar-200mm.yaml --parts parts/roar-200mm.yaml \
   --overrides overrides/roar-200mm.npz --overrides overrides/roar-200mm-teeth-touchups.npz \
   --overrides overrides/roar-200mm-strokes.npz --out jobs/roar-200mm-xl-v5
```
