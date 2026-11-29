# mesh-skills

A multi-tool FDM 3D-printing pipeline and agent-skill suite for turning textured or sculpted 3D models (e.g., Meshy GLBs, STLs, OBJs) into ready-to-slice **PrusaSlicer `.3mf` projects** for multi-extruder printers such as the **Prusa CORE One+ INDX (8T)** and **Prusa XL (5T)**.

> **Safety boundary:** A human always reviews, slices, and starts every print in PrusaSlicer. Nothing in this repository ever uploads G-code to or starts a printer.

---

## Features

- **Real-spool multicolor mapping (`prepare`)**
  - Maps mesh textures onto the exact filaments physically loaded in `config/printers/*.yaml` using shading-tolerant CIEDE2000 color matching, 7-point bilinear UV sampling, cavity enclosure detection (`embreex`), graph-cut tidying (`PyMaxflow`), and border-length island cleanup that protects fine details (eyes, teeth, mouths).
  - Embeds flattened PrusaSlicer printer, filament, and print presets directly into each `.3mf` (`slic3rpe:mmu_segmentation`) and renders headless Blender previews + a `REVIEW.md` report with time, grams per slot, tool changes, and color error ($\Delta E$).
- **Authoritative hand-paint preservation (`keep-paint`, `inspect`, `segment`, `check`, `propose`)**
  - Never overwrites user-saved `.3mf` files. Extracts exact per-triangle and sub-triangle PrusaSlicer brush strokes into reusable `.npz` overrides (either applied verbatim or tidied as labeling seeds).
  - Close-up mm-grid renders (`inspect`), texture/shape patch segmentation (`segment`), automatic paint quality checks (`check`), and optional GPU-accelerated Grounding DINO + SAM 2.1 feature proposals (`propose` + `tools/gojo_mcp.py` MCP server).
- **Sculpted-mesh panel & paint tools (`sculpt-panels`, `clean-paint`, `mirror-paint`)**
  - Segments untextured sculpted models along concave grooves/sharp creases, fills stray pixels inside sculpted outlines while respecting protected spheres and bilateral symmetry, despeckles sub-triangle brush paint, and mirrors paint across symmetric models while patching only changed triangles byte-for-byte.
- **Smart multi-part cutting (`cut`)**
  - Splits hard-to-print limbs/heads along low-visibility seams with automatic mirror symmetry, print-bed reorientation, alignment-pin negative volumes (`Ø 2.0 mm` for `1.75 mm` filament), and separate main/parts plates — keeping exact sub-triangle paint intact.
- **FDM-native modeled breakaway supports (`add-supports`)**
  - Injects editable, watertight `ModelPart` support volumes directly into a painted `.3mf` while keeping all original vertices, triangles, MMU paint, and PrusaSlicer config byte-for-byte untouched.
  - **`--islands-only` mode:** Uses 2D layer-union slicing to support *only* features that truly start disconnected in mid-air (hanging fangs, mask tips, mouth teeth, dipping wing tips), leaving sloping overhangs open for PrusaSlicer's auto organic supports.
  - **Full FDM mode (`--auto`):** Combines bed-grounded cross-ribbed (`+`-profile) pillars (`1.6 mm` 4-perimeter walls, flat beveled landing pads), contour-following breakaway fins with perpendicular stabilizer ribs, and `≤ 44°` diagonal X-truss cross-braces + bed tie-bars.
  - **Automatic paint-color matching (default):** Samples the painted triangles each support touches and assigns that exact extruder slot to the support volume (or pass `--slot 0` for base extruder / `--slot N` for a dedicated dissimilar spool like PETG with `--contact dissimilar`).
  - **Layer-matched release (`--contact`):** `gap` (auto-reads `layer_height` from the `.3mf`, e.g. `0.20 mm` on INDX / `0.15 mm` on XL), `clip-tab` (serrated breakaway teeth), or `dissimilar` (`0.0 mm` flush cradle for PETG/PVA).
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
| `indx/sculpt.py`, `indx/details.py`, `indx/segment.py`, `indx/labeling.py` | Sculpted groove-panel segmentation, region edits, graph-cut tidying, and sub-triangle paint cleaning/mirroring |
| `indx/threemf.py`, `indx/userpaint.py`, `indx/subpaint.py`, `indx/prusa_profiles.py` | PrusaSlicer 2.x/3.0 `.3mf` I/O, `mmu_segmentation` codec, and preset flattening |
| `indx/check.py`, `indx/visibility.py`, `indx/propose.py` | Automated paint checks, cavity openness ray-casting, and multi-view AI feature voting |
| `indx/blender_preview.py`, `indx/blender_closeup.py` | Headless Blender preview and mm-grid close-up renderers |
| `config/` | Printer profiles and loaded filament inventories |
| `edits/`, `parts/` | Example per-model YAML paint edit and part-check rules |
| `tools/` | Optional remote GPU segmentation service (`gojo_seg/serve.py`) and MCP server (`gojo_mcp.py`) |
| `tests/` | Hermetic unit test suite (`54` tests) |
| `.claude/` | Agent skills (`enhance-paint-details`, `cut-for-printing`, `add-model-supports`) and `job-runner` subagent |
