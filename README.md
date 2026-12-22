# mesh-skills

A multi-tool FDM 3D-printing pipeline and agent-skill suite for turning textured or sculpted 3D models (e.g., Meshy GLBs, STLs, OBJs) into ready-to-slice **PrusaSlicer `.3mf` projects** for multi-extruder printers such as the **Prusa CORE One+ INDX (8T)** and **Prusa XL (5T)**.

> **Safety boundary:** A human always reviews and starts every print. Uploading sliced G-code to a printer's storage (upload-only, `Print-After-Upload: ?0`) is allowed only when the user explicitly gives the okay. Nothing in this repository ever starts a print on any printer.

---

## Features

- **Real-spool multicolor mapping (`prepare`)**
  - Maps mesh textures onto the exact filaments physically loaded in `config/printers/*.yaml` using shading-tolerant CIEDE2000 color matching, 7-point bilinear UV sampling, cavity enclosure detection (`embreex`), graph-cut tidying (`PyMaxflow`), and border-length island cleanup that protects fine details (eyes, teeth, mouths).
  - Embeds flattened PrusaSlicer printer, filament, and print presets directly into each `.3mf` (`slic3rpe:mmu_segmentation`) and renders headless Blender previews + `REVIEW.md` and interactive offline `REVIEW.html` dashboards (time, grams per slot, live spool-swap checklist against `config/printers/*.yaml`, 10 mm Z-band tool-change chart, and color error $\Delta E$).
- **Sculpt-driven eyes, mouth cavities, crease cleanup & engraved text (`indx/outline.py`, `indx/regionpaint.py`, `indx/meshrefine.py`, `indx/engrave.py`)**
  - Lets the 3D sculpt define color boundaries: relative curvature line detection (`sculpt_lines`), shading-blotch merging, crease-aware graph cuts (`prepare --clean-regions`), solo-layer tool-change pruning (`--prune-layers`, exempting `|ΔL*| >= 40` drawn details), and conforming sliver bisection (`split_long_edges`).
  - Paints eyes (ellipse fit snapped to sculpted rim, iris circle, round catchlights, side sclera) and 3D mouth cavities (cut along the convex lip ridge + corner-to-corner sculpted teeth) directly from a `features:` section in parts YAML, guarded by `check.feature_regressions`.
  - Paints engraved lettering at half engraving depth from a robust cubic surface fit (`indx/engrave.py`) and verifies directly on sliced outer-wall G-code (`gcode-face`, `layer-tools`).
- **Authoritative hand-paint preservation & preset safety (`keep-paint`, `inspect`, `segment`, `check`, `propose`)**
  - Never overwrites user-saved `.3mf` files. Extracts exact per-triangle and sub-triangle PrusaSlicer brush strokes into reusable `.npz` overrides and merges a save onto a newer version with 2 mm stroke-zone protection (`merge-save`), warns if a save accidentally swapped a filament slot preset (`check_slot_presets`), and restores slots without touching other edits (`settings --restore-slots SLOTS --from-config FILE`).
  - Close-up mm-grid renders (`inspect`), texture/shape patch segmentation (`segment`), automatic paint quality checks (`check`), and optional GPU-accelerated Grounding DINO + SAM 2.1 feature proposals (`propose` + `tools/gojo_mcp.py` MCP server).
- **Interactive offline print & spool-swap dashboards (`dashboard`, `indx/review_html.py`)**
  - Auto-written as `REVIEW.html` / `CUT.html` (or built for any custom stage job via `dashboard`) with a live spool-swap checklist, interactive before/after comparison slider, inline SVG 10 mm Z-band tool-change chart, check violations, and `--embed-images` portable mode for phone/iPad use next to the printer.
- **Printable calibration scan mat & photo-to-Fusion reverse engineering (`scan-sheet`, `scan-measure`, `indx/scan_measure.py`)**
  - Generates a 300 DPI printable US Letter/A4 calibration mat (`100.0 mm` caliper verification bar + 4 concentric bullseye fiducials + orientation dot), rectifies tilted/rotated/shaded phone photos into true-scale mm orthophotos, extracts silhouette/hole contours with circle fits and 1:1 mm SVGs, and pairs with native macOS **Autodesk Fusion 360** MCP for parametric modeling.
- **3-Stage Paint-QA Gate & evolutionary Gemini brainstorm swarm (`qa`, `indx/semantic_audit.py`, `indx/audit_vlm.py`, `tools/swarm.py`)**
  - Combines deterministic seam hotspots (Stage 1), zero-cost CPU **multi-hit Embreex depth peeling**, outward-normal **contact-zone ray mining**, and **hemisphere AO cavity mining** (Stage 2) with **occluder-culled `4×4` macro sheets** (`qa_macro_sheet.png` with slate-blue cutaway background + filament hex legend) and an **8-view exterior sweep** (`qa_exterior_8views.png`).
  - Works in **two modes**: (1) **Agent-native / offline (`--no-vlm`, \$0 API)** for Claude Code, Antigravity, or any vision agent to inspect the sheets directly and pull on-demand 3-panel `Wide | Macro Paint | Macro Clay 3D` strips (`--verify M2,M6`), or (2) **Autonomous Gemini VLM mode** (Flash-Lite tile screening → stronger Boss Paint+Clay arbitration, ~\$0.01–\$0.02/model).
  - Includes [`tools/swarm.py`](tools/swarm.py) for running multi-round Gemini Flash-Lite + Pro/Hydrogen "mass-layoff" engineering brainstorm swarms with explicit context caching and cost tracking.
- **Sculpted-mesh panel, relief-alignment & paint-audit tools (`sculpt-panels`, `clean-paint`, `mirror-paint`, `snap-seams`, `audit`)**
  - Segments untextured sculpted models along concave grooves/sharp creases, extracts raised sculpted features (eyebrows, eyelashes, embossed lettering) via detrended screened-Poisson bump height (`indx/sculpt.py`), and measures paint-vs-geometry coverage, spill, tip-to-tip span, and L/R symmetry.
  - Snaps misplaced seams onto concave valley floors with `PyMaxflow` min-cut and applies depth-3 PrusaSlicer sub-triangle border smoothing (`indx/seams.py`, `indx/subpaint.py`).
  - Runs automated hotspot & floating sub-triangle dust audits (`indx/audit.py`, catching hidden `< 50%` sub-triangle confetti from raw color transfers) and renders fast Embreex orthographic close-ups.
- **Smart multi-part cutting & smooth backdrop splits (`cut`)**
  - Splits hard-to-print limbs/heads along low-visibility planar seams with automatic mirror symmetry, print-bed reorientation, editable `NegativeVolume` alignment-pin holes, and separate main/parts plates — plus non-planar RBF seam-following splits (with front-surface air-gap clamping, smoothstep `0.20 mm` interior glue clearance, cyclic-vertex sub-triangle paint preservation, coaxial pins, and cross-printer XL 5T slot remapping for parallel printing).
- **FDM-native modeled breakaway supports (`add-supports`)**
  - Injects editable, watertight `ModelPart` support volumes directly into a painted `.3mf` while keeping all original vertices, triangles, MMU paint, and PrusaSlicer config byte-for-byte untouched.
  - **`--islands-only` mode:** Uses 2D layer-union slicing to support *only* features that truly start disconnected in mid-air (hanging fangs, mask tips, mouth teeth, dipping wing tips), leaving sloping overhangs open for PrusaSlicer's auto organic supports.
  - **Full FDM mode (`--auto`):** Combines bed-grounded cross-ribbed (`+`-profile) pillars (`1.6 mm` 4-perimeter walls, flat beveled landing pads), contour-following breakaway fins with perpendicular stabilizer ribs, and `≤ 44°` diagonal X-truss cross-braces + bed tie-bars.
  - **Automatic paint-color matching (default):** Samples the painted triangles each support touches and assigns that exact extruder slot to the support volume (or pass `--slot 0` for base extruder / `--slot N` for a dedicated dissimilar spool like PETG with `--contact dissimilar`).
  - **Layer-matched release (`--contact`):** `gap` (auto-reads `layer_height` from the `.3mf`, e.g. `0.20 mm` on INDX / `0.15 mm` on XL), `clip-tab` (serrated breakaway teeth), or `dissimilar` (`0.0 mm` flush cradle for PETG/PVA).
- **Multi-color FDM halftone texture processor (`halftone`, `tools/halftone_postprocess.py`)**
  - Maps continuous-tone 2D images (cylindrical/planar) or 3D UV textures onto any PrusaSlicer print using **1 tool per layer** (zero mid-layer tool changes, zero wipe tower — inner perimeters prime each toolhead cleanly).
  - Combines **Reiner et al. (2014)** phase-shifted radial perimeter wave modulation with **Murray-Davies linear-RGB simplex optical mixing** for any 2–8 loaded spools (CMYKW, RYGKW, or your real XL/INDX spools) plus analytic **RGB → CMYKW** separation.
  - Embeds PrusaSlicer's native `Prusa_Slicer_custom_gcode_per_print_z.xml` for authentic XL / INDX tool changes and `M104.1` lookahead preheats, and includes a built-in `--swatch` calibration cylinder generator and 3-panel optical/halftone preview.
- **Filament onboarding & PrusaSlicer 2.9 calibration suite (`tools/filament_cal.py`)**
  - Searches user/vendor PrusaSlicer 2.9 presets, tracks spool specs + measured `#RRGGBB` + backlit transmission distance in `config/filament_library.yaml`, generates parametric `.3mf` calibration prints (`temp`, Ellis `flow` patches, `flow-cube`, `M572` `pa` tower, post-processed `G1 E` `retract` tower, `mvs` staircase, and 6-step `swatch`, plus multi-spool sequential XL plates), injects 3D QOI/PNG thumbnails into `.bgcode`, and writes validated `.ini` presets with automatic backups.
- **GPU background removal (`remove-bg`, `gojo-seg` MCP)**
  - Runs `PramaLLC/BEN3` on `gojo` for clean transparent RGBA cutouts, 1:1 padded Meshy reference crops, or solid-background composites.
- **Print-setting trials & top-section test trims (`settings`)**
  - Copy any job or saved `.3mf` byte-for-byte with updated print settings, variable layer-height ranges (`--layer-range`), or `--keep-above Z` capped top-only test prints.

---

## Agent Skills

Canonical project skills live under [`.agents/skills/`](.agents/skills/) and are symlinked into [`.claude/skills/`](.claude/skills/) so Antigravity and Claude Code always share one source of truth:

| Skill / Agent | Purpose |
|---|---|
| [`.agents/skills/enhance-paint-details/`](.agents/skills/enhance-paint-details/SKILL.md) | Six-stage workflow for sharpening eyes, brows, mouths, engraved text, layer-span tool changes, and hand-paint merges |
| [`.agents/skills/cut-for-printing/`](.agents/skills/cut-for-printing/SKILL.md) | Splitting models into printable parts (planar or non-planar relief splits) with hidden seams and alignment pins |
| [`.agents/skills/add-model-supports/`](.agents/skills/add-model-supports/SKILL.md) | Adding FDM-native modeled breakaway supports (`--islands-only` or full fins + trusses) |
| [`.agents/skills/halftone-texture/`](.agents/skills/halftone-texture/SKILL.md) | Multi-color FDM halftone texture mapping (Reiner 2014 + CMYKW / N-spool optical mixing) |
| [`.agents/skills/calibrate-filament/`](.agents/skills/calibrate-filament/SKILL.md) | Filament onboarding, test-print generation, `.bgcode` thumbnail/upload tooling, and PrusaSlicer 2.9 `.ini` preset calibration |
| [`.agents/skills/reverse-engineer-part/`](.agents/skills/reverse-engineer-part/SKILL.md) | Printable calibration scan mat → rectified mm orthophoto/SVG → parametric Autodesk Fusion 360 model → 3D print |
| [`.claude/agents/job-runner.md`](.claude/agents/job-runner.md) | Delegated subagent for routine pipeline runs with pre-decided flags |

---

## Setup

### Requirements
- **Python 3.11+**
- **PrusaSlicer 2.9.7** (used via CLI for profile flattening and slice stats; presets live in `~/Library/Application Support/PrusaSlicer`)
- **Blender** *(optional)* — used headlessly for multi-angle and close-up preview renders
- **Remote GPU server** *(optional)* — Grounding DINO + SAM 2.1 service in [`tools/gojo_seg/serve.py`](tools/gojo_seg/serve.py) and MCP bridge in [`tools/gojo_mcp.py`](tools/gojo_mcp.py) (copy `.mcp.json.example` to `.mcp.json` and set your local paths)

### Install
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Edit [`config/printers/indx.yaml`](config/printers/indx.yaml) or [`config/printers/xl-025.yaml`](config/printers/xl-025.yaml) to match the filament colors and PrusaSlicer presets currently loaded on your printer.

---

## Quick Start

```bash
# 1. Colorize a textured GLB for your loaded spools
.venv/bin/python indx_pipeline.py prepare model.glb --height 140 --printer indx --out jobs/model-140mm-indx

# 2. Run the 3-stage Paint-QA Gate (offline $0 for any vision agent, or live Gemini VLM)
.venv/bin/python indx_pipeline.py qa jobs/model-140mm-indx --no-vlm
.venv/bin/python indx_pipeline.py qa jobs/model-140mm-indx --verify M2,M6   # offline Wide|Paint|Clay strips
GEMINI_API_KEY="..." .venv/bin/python indx_pipeline.py qa jobs/model-140mm-indx

# 3. Inspect details up close on a mm grid
.venv/bin/python indx_pipeline.py inspect jobs/model-140mm-indx --angles

# 4. Preserve hand-painting edits made in PrusaSlicer
.venv/bin/python indx_pipeline.py keep-paint jobs/model-140mm-indx jobs/model-140mm-indx/model-140mm-indx.3mf \
  --out overrides/model-140mm.npz

# 5. Add color-matched FDM modeled supports for true mid-air starting islands only
.venv/bin/python indx_pipeline.py add-supports jobs/model-140mm-indx --out jobs/model-140mm-sup --islands-only

# 6. Or add full bed-grounded contour fins + braced pillars (or 0-gap PETG on slot 8)
.venv/bin/python indx_pipeline.py add-supports jobs/model-140mm-indx --out jobs/model-140mm-sup --auto --contact gap
.venv/bin/python indx_pipeline.py add-supports saved.3mf --out saved-sup.3mf --auto --contact dissimilar --slot 8

# 7. Cut difficult limbs into pinned parts
.venv/bin/python indx_pipeline.py cut jobs/model-140mm-indx --detach=30,1,95 --detach=-30,1,95

# 8. Clean and mirror sub-triangle paint on sculpted models
.venv/bin/python indx_pipeline.py sculpt-panels saved.3mf --out panels.npy --groove-deg 12 --crease-deg 30
.venv/bin/python indx_pipeline.py clean-paint saved.3mf --out clean.3mf --regions panels.npy --despeck 0.5
.venv/bin/python indx_pipeline.py mirror-paint clean.3mf --out mirrored.3mf --from left --mirror-x 0
```

See [`docs/WORKFLOW.md`](docs/WORKFLOW.md) for the full command reference and end-to-end walkthrough.

---

## Testing

The unit test suite runs completely hermetically (no printer, GPU, or Blender required):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## Repository Layout

| Path | Description |
|---|---|
| `indx_pipeline.py` | Main CLI entry point (`prepare`, `inspect`, `segment`, `propose`, `keep-paint`, `check`, `cut`, `settings`, `audit`, `qa`, `paint-zoom`, `transfer-paint`, `sculpt-panels`, `clean-paint`, `snap-seams`, `smooth-edges`, `mirror-paint`, `add-supports`, `halftone`, `remove-bg`, `layer-tools`, `gcode-face`, `layer-saver`, `fold-edges`, `merge-save`, `engraved-text`, `dashboard`, `scan-sheet`, `scan-measure`) |
| `indx/colorize.py` | Mesh loading, subdivision, UV sampling, shading-tolerant CIEDE2000 matching, smoothing, and island cleanup |
| `indx/regionpaint.py`, `indx/outline.py`, `indx/meshrefine.py`, `indx/paint_metrics.py` | Crease-aware region cleanup, solo-layer tool-change pruning, sculpt-driven eyes & mouth cavities, conforming sliver bisection, and quantitative paint metrics |
| `indx/clean_seams.py`, `indx/sculpt.py`, `indx/seams.py`, `indx/details.py`, `indx/segment.py`, `indx/labeling.py` | Bridge-color suppression, depth-4 Gaussian sub-triangle projection, groove-panel & bump-height pad extraction, valley-floor min-cut seam snapping, region edits, and labeling |
| `indx/engrave.py`, `indx/review_html.py`, `indx/scan_measure.py` | Half-depth engraved text painting, G-code outer-wall & layer-tool auditing, offline `REVIEW.html` / `CUT.html` dashboards, and printable calibration scan mat + photo metrology |
| `indx/supports.py`, `indx/cut.py`, `indx/trim.py`, `indx/halftone.py` | FDM modeled supports, multi-part cutting with alignment pins, Z-height top test trims, and continuous-tone halftone G-code |
| `indx/threemf.py`, `indx/userpaint.py`, `indx/subpaint.py`, `indx/prusa_profiles.py` | PrusaSlicer 2.x/3.0 `.3mf` I/O, `mmu_segmentation` codec, hand-zone merge & slot-preset checks, and preset flattening |
| `indx/audit.py`, `indx/semantic_audit.py`, `indx/audit_vlm.py`, `indx/check.py`, `indx/visibility.py`, `indx/propose.py`, `indx/bgremove.py` | Paint-hotspot & floating sub-triangle dust audits, 3-stage Paint-QA Gate (depth-peeled occluder culling, contact-zone & AO mining, Paint+Clay strips, optional Gemini VLM triage), automated paint/feature regression checks, cavity openness ray-casting, and GPU AI proposals / background removal |
| `indx/filament_catalog.py`, `indx/filament_cal_tests.py`, `indx/bgcode_thumb.py`, `indx/prusalink.py` | Filament calibration test generators, `.bgcode` 3D thumbnails, and PrusaLink upload-only helpers |
| `indx/blender_preview.py`, `indx/blender_closeup.py` | Headless Blender preview and mm-grid close-up renderers |
| `config/` | Printer profiles (`printers/*.yaml`) and calibrated spool catalog (`filament_library.yaml`) |
| `edits/`, `parts/` | Per-model YAML paint edit, `features:`, and part-check rules |
| `tools/` | Filament calibration CLI (`filament_cal.py`), evolutionary Gemini brainstorm swarm (`swarm.py`), G-code post-processors, and remote GPU segmentation service/MCP (`gojo_seg/serve.py`, `gojo_mcp.py`) |
| `tests/` | Hermetic unit test suite (`128` tests) |
| `.agents/skills/`, `.claude/` | Unified agent skills (symlinked into `.claude/skills/`) and `job-runner` subagent |
