# mesh-skills

A multi-tool FDM 3D-printing pipeline and agent-skill suite for turning textured or sculpted 3D models (e.g., Meshy GLBs, STLs, OBJs) into ready-to-slice **PrusaSlicer `.3mf` projects** for multi-extruder printers such as the **Prusa CORE One+ INDX (8T)** and **Prusa XL (5T)**.

> **Safety boundary:** A human always reviews and starts every print. Uploading sliced G-code to a printer's storage (upload-only, `Print-After-Upload: ?0`) is allowed only when the user explicitly gives the okay. Nothing in this repository ever starts a print on any printer.

---

## Features

- **Real-spool multicolor mapping (`prepare`)**
  - Maps mesh textures onto the exact filaments physically loaded in `config/printers/*.yaml` using shading-tolerant CIEDE2000 color matching, 7-point bilinear UV sampling, cavity enclosure detection (`embreex`), graph-cut tidying (`PyMaxflow`), and border-length island cleanup that protects fine details (eyes, teeth, mouths).
  - Embeds flattened PrusaSlicer printer, filament, and print presets directly into each `.3mf` (`slic3rpe:mmu_segmentation`) and renders headless Blender previews + a `REVIEW.md` report with time, grams per slot, tool changes, and color error ($\Delta E$).
- **Authoritative hand-paint preservation (`keep-paint`, `inspect`, `segment`, `check`, `propose`)**
  - Never overwrites user-saved `.3mf` files. Extracts exact per-triangle and sub-triangle PrusaSlicer brush strokes into reusable `.npz` overrides (either applied verbatim or tidied as labeling seeds).
  - Close-up mm-grid renders (`inspect`), texture/shape patch segmentation (`segment`), automatic paint quality checks (`check`), and optional GPU-accelerated Grounding DINO + SAM 2.1 feature proposals (`propose` + `tools/gojo_mcp.py` MCP server).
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

Designed to work with Claude Code / Antigravity agent workflows under [`.claude/skills/`](.claude/skills/):

| Skill / Agent | Purpose |
|---|---|
| [`.claude/skills/enhance-paint-details/`](.claude/skills/enhance-paint-details/SKILL.md) | Six-stage workflow for sharpening eyes, brows, mouths, logos, and hand-painted details |
| [`.claude/skills/cut-for-printing/`](.claude/skills/cut-for-printing/SKILL.md) | Splitting models into printable parts with hidden seams and alignment pins |
| [`.claude/skills/add-model-supports/`](.claude/skills/add-model-supports/SKILL.md) | Adding FDM-native modeled breakaway supports (`--islands-only` or full fins + trusses) |
| [`.claude/skills/halftone-texture/`](.claude/skills/halftone-texture/SKILL.md) | Multi-color FDM halftone texture mapping (Reiner 2014 + CMYKW / N-spool optical mixing) |
| [`.agents/skills/calibrate-filament/`](.agents/skills/calibrate-filament/SKILL.md) | Filament onboarding, test-print generation, `.bgcode` thumbnail/upload tooling, and PrusaSlicer 2.9 `.ini` preset calibration |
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

# 2. Inspect details up close on a mm grid
.venv/bin/python indx_pipeline.py inspect jobs/model-140mm-indx --angles

# 3. Preserve hand-painting edits made in PrusaSlicer
.venv/bin/python indx_pipeline.py keep-paint jobs/model-140mm-indx jobs/model-140mm-indx/model-140mm-indx.3mf \
  --out overrides/model-140mm.npz

# 4. Add color-matched FDM modeled supports for true mid-air starting islands only
.venv/bin/python indx_pipeline.py add-supports jobs/model-140mm-indx --out jobs/model-140mm-sup --islands-only

# 5. Or add full bed-grounded contour fins + braced pillars (or 0-gap PETG on slot 8)
.venv/bin/python indx_pipeline.py add-supports jobs/model-140mm-indx --out jobs/model-140mm-sup --auto --contact gap
.venv/bin/python indx_pipeline.py add-supports saved.3mf --out saved-sup.3mf --auto --contact dissimilar --slot 8

# 6. Cut difficult limbs into pinned parts
.venv/bin/python indx_pipeline.py cut jobs/model-140mm-indx --detach=30,1,95 --detach=-30,1,95

# 7. Clean and mirror sub-triangle paint on sculpted models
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
| `indx_pipeline.py` | Main CLI entry point (`prepare`, `inspect`, `segment`, `propose`, `keep-paint`, `check`, `cut`, `settings`, `sculpt-panels`, `clean-paint`, `mirror-paint`, `add-supports`) |
| `indx/colorize.py` | Mesh loading, subdivision, UV sampling, shading-tolerant CIEDE2000 matching, smoothing, and island cleanup |
| `indx/supports.py` | FDM modeled supports: 2D mid-air island detection, ribbed pillars, contour fins, X-trusses, and automatic paint-color matching |
| `indx/cut.py`, `indx/trim.py` | Multi-part cutting with alignment pins, print reorientation, and Z-height top test trims |
| `indx/sculpt.py`, `indx/seams.py`, `indx/details.py`, `indx/segment.py`, `indx/labeling.py` | Sculpted groove-panel segmentation, detrended bump-height pad extraction & shape-alignment checks, valley-floor min-cut seam snapping, region edits, and sub-triangle paint cleaning/mirroring |
| `indx/threemf.py`, `indx/userpaint.py`, `indx/subpaint.py`, `indx/prusa_profiles.py` | PrusaSlicer 2.x/3.0 `.3mf` I/O, `mmu_segmentation` codec, and preset flattening |
| `indx/audit.py`, `indx/check.py`, `indx/visibility.py`, `indx/propose.py` | Paint-hotspot & floating sub-triangle dust audits, automated paint checks, cavity openness ray-casting, and multi-view AI feature voting |
| `indx/blender_preview.py`, `indx/blender_closeup.py` | Headless Blender preview and mm-grid close-up renderers |
| `config/` | Printer profiles and loaded filament inventories |
| `edits/`, `parts/` | Example per-model YAML paint edit and part-check rules |
| `tools/` | Optional remote GPU segmentation service (`gojo_seg/serve.py`) and MCP server (`gojo_mcp.py`) |
| `tests/` | Hermetic unit test suite (`77` tests) |
| `.claude/` | Agent skills (`enhance-paint-details`, `cut-for-printing`, `add-model-supports`) and `job-runner` subagent |
