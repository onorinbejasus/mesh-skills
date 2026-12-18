---
name: calibrate-filament
description: >-
  Onboard and calibrate a new 3D printing filament for PrusaSlicer 2.9 on CORE One+ INDX (HF0.4)
  and Prusa XL (0.25mm or 0.4mm Cryo). Looks up existing user/vendor presets as a starting point,
  registers the spool in config/filament_library.yaml, generates ready-to-slice calibration 3MF
  projects (temperature tower, Ellis extrusion multiplier patches, single-wall flow cube, M572
  Pressure Advance tower, native G1 E retraction tower, Max Volumetric Speed tower, and color/opacity
  swatch), slices/uploads .bgcode with 3D thumbnails, and writes tuned PrusaSlicer 2.9 .ini presets.
  Use when the user wants to dial in, tune, add, or calibrate a new filament spool or brand.
---

# Filament Calibration & PrusaSlicer 2.9 Preset Workflow

Dial in new filaments cleanly before using them in multicolor projects. **A human reviews and starts every print. Uploading sliced G-code to a printer's storage (upload-only, `Print-After-Upload: ?0`) is allowed only when the user explicitly gives the okay. Never start a print on any printer.**

## Supported Printers (BiQu Cryo Defaults)
- `indx`: Prusa CORE One+ INDX 8T (HF0.4 nozzle, slots 1–8, physical printer `Indx`)
- `xl-025`: Prusa XL 5T Input Shaper (0.25 mm nozzle, slots 1–5, physical printer `My Precious`)
- `xl-04`: Prusa XL 5T Input Shaper (0.4 mm nozzle, slots 1–5, physical printer `My Precious`)

BiQu Cryo bed defaults applied automatically unless overridden with `--bed-temp`: PLA `35 °C`, PETG `55 °C`, TPU/FLEX `35 °C`, ABS/ASA `95 °C`.

On Prusa XL (`xl-025`, `xl-04`), single-object calibration prints default to the **back-left modular bed tile** (`(45, 315)` inside `[0..90, 270..360]`) so only 1 heatbed tile heats and travel from the rear docks stays short.

---

## Stage 1 — Intake (Capture Spool Details)

Gather from the user (ask briefly for any missing essentials, don't block on optional fields):

| Field | Required? | Notes |
|---|---|---|
| **Brand** | Yes | e.g. `Overture`, `Sunlu`, `Elegoo`, `eSUN`, `Polymaker`, `Bambu` |
| **Material / Finish** | Yes | e.g. `PLA`, `PLA+`, `PLA Matte`, `PLA Silk`, `PETG`, `TPU`, `ABS`, `ASA` |
| **Color Name** | Yes | e.g. `Sakura Pink`, `Matte Black`, `Cyan` (optional initial `#RRGGBB` if known) |
| **Recommended Nozzle Temp** | Yes | Spool label min–max °C (e.g. `195–220`) |
| **Target Printer & Slot** | Yes | `indx` (slot 1–8), `xl-025` (slot 1–5), or `xl-04` (slot 1–5) |
| **Recommended Bed Temp** | Optional | Recorded for reference; Cryo bed default is used unless user overrides |
| **Spool Extras** | Optional | Cost/kg (`$`), empty spool tare weight (`g`), measured diameter (`mm`), abrasive (`CF/GF/Glow/Wood`), drying status, notes |
| **Preset Scope** | Optional | Brand+material preset (default, e.g. `Overture PLA - INDX`) vs per-color preset (`--per-color-preset` when a pigment behaves differently, e.g. matte white or silk) |

---

## Stage 2 — Look Up Starting Preset & Register Spool

1. **Search existing PrusaSlicer 2.9 presets first** (checks `~/Library/Application Support/PrusaSlicer/filament/*.ini` first, then `PrusaResearch.ini` vendor presets):
   ```bash
   .venv/bin/python tools/filament_cal.py lookup --brand "BRAND" --material "MATERIAL" --printer PRINTER
   ```
   Show the user the top match (user preset if brand already exists in their PrusaSlicer setup, otherwise vendor or Generic fallback) and confirm whether to bootstrap from it.

2. **Register in `config/filament_library.yaml` and create the draft 2.9 `.ini` preset** (existing `.ini` files with the same name are automatically backed up to `manual/preset_backups/` before writing):
   ```bash
   .venv/bin/python tools/filament_cal.py init \
     --brand "BRAND" --material "MATERIAL" --color "COLOR" \
     --temp-min MIN --temp-max MAX --printer PRINTER \
     [--hex "#RRGGBB"] [--cost 19.99] [--spool-weight 235] [--abrasive] \
     [--per-color-preset] [--preset-name "Custom Name"] [--base-preset "Existing Preset"]
   ```
   Note the returned Filament ID (`fid`, e.g. `overture-pla-matte-sakura-pink`) and preset name.

---

## Stage 3 — Ordered Calibration Sequence

**Run tests in this order** because each parameter affects the next (temperature affects viscosity/flow and stringing; flow affects Pressure Advance corners; temperature + flow determine Max Volumetric Speed). Generate **one stage at a time**, apply the winning value to the preset, then generate the next stage so every subsequent test prints with your newly tuned values!

*(If the user prefers to queue a batch upfront, `--test all` generates the full suite in `jobs/cal-<fid>-<printer>/`.)*

| Order | Test (`--test`) | What it tunes | Native PrusaSlicer 2.9 mechanism |
|---:|---|---|---|
| 1 | `temp` | Nozzle & first-layer temperature | `Prusa_Slicer_custom_gcode_per_print_z.xml` (`M104`) across `[temp_max → temp_min]` (hottest at bottom) |
| 2 | `flow` *(or `flow-cube`)* | Extrusion multiplier (`EM`) | Sequential printing (`complete_objects=1`) + `between_objects_gcode` (`M221` per chip); optional 1-wall caliper cube |
| 3 | `pa` | Pressure Advance (`M572 S`) | `Prusa_Slicer_custom_gcode_per_print_z.xml` (`M572 S...`) on sharp 90°/60° corner tower (`--pa-descending` puts highest PA at bottom if high PA frays upper thin corners) |
| 4 | `retract` | Retraction length & speed | Native slicer `G1 E` + wipe + ramping lift scaled per Z band via `tools/retract_postprocess.py` when sliced to `.bgcode` via `filament_cal.py upload --slice-only` (raw `.3mf` alone stays at `0.8 mm`) |
| 5 | `mvs` | Max Volumetric Speed (`mm³/s`) | Native `Prusa_Slicer_layer_config_ranges.xml` speed staircase (`cooling=0`, uncapped MVS) |
| 6 | `swatch` | Real printed `#RRGGBB` & opacity (TD) | 2.0 mm solid color zone + 6-step opacity strip (`0.2`–`1.6 mm`) for Meshy/halftone palettes |

### Generating & Verifying a Test Print
Always pass `--slice` to verify the `.3mf` slices cleanly in PrusaSlicer 2.9 CLI, and inspect the generated G-code yourself before reporting: confirm the active tool (`T<n>`), nozzle/bed temperatures, per-band markers (`M104`/`M221`/`M572`/scaled `G1 E` retracts), and that `mvs` bands actually reach their target speeds. Only pass `--open` when the user asks to open it in PrusaSlicer:

```bash
.venv/bin/python tools/filament_cal.py generate <FID> --test temp --printer <PRINTER> --slot <SLOT> --slice
# Optional: reverse PA tower (highest PA at bottom) if upper thin corners fray at high PA:
.venv/bin/python tools/filament_cal.py generate <FID> --test pa --pa-min 0.02 --pa-max 0.12 --pa-descending --printer <PRINTER> --slot <SLOT> --slice
```

> **Important for `--test retract`:** Always produce the `.bgcode` via `tools/filament_cal.py upload <FILE>.3mf --printer <PRINTER> --slice-only`. Slicing the raw `.3mf` directly in PrusaSlicer GUI skips `retract_postprocess.py` and prints every band at `0.8 mm`.

After generating, report:
1. Path to the `.3mf` and `*_CARD.md` lookup table.
2. Verified print time and filament grams from PrusaSlicer 2.9.
3. Exact visual inspection criteria from [tuning-guide.md](./references/tuning-guide.md) (what makes a floor/patch win).

### Multi-Spool Sequential XL Plates (`generate-multi`)
On the Prusa XL (`xl-025` / `xl-04`, 360×360 bed), Stages 2–6 (`flow`, `pa`, `retract`, `mvs`, `swatch`) can run **multiple spools sequentially on one plate** (`complete_objects=1`, max Z ≤ 20 mm < 21 mm XL clearance, ONLY 1 tool swap per extra spool, each spool using its own tuned preset & color in the `.bgcode` thumbnail):
```bash
.venv/bin/python tools/filament_cal.py generate-multi <FID1>:<SLOT1> <FID2>:<SLOT2> --test flow --printer xl-025 --slice
```
*(Temperature towers stay single-tool since they exceed the 21 mm sequential clearance.)*

### Optional: Upload to Printer USB Storage (Only with Explicit User Okay)
When the user explicitly asks to upload the test print to the printer's memory card (never starts the print — hardcodes `Print-After-Upload: ?0`; upload multiple files **sequentially**, never in parallel, to avoid PrusaLink `HTTP 409`):
```bash
# Step 1: Slice locally to compressed .bgcode with embedded PNG (PrusaLink) + QOI (printer LCD) previews
.venv/bin/python tools/filament_cal.py upload jobs/cal-<FID>-<PRINTER>/<TEST>-<FID>-<PRINTER>.3mf --printer <PRINTER> --slice-only
# Step 2: Upload .bgcode to PrusaLink USB storage (never auto-starts)
.venv/bin/python tools/filament_cal.py upload jobs/cal-<FID>-<PRINTER>/<TEST>-<FID>-<PRINTER>.bgcode --printer <PRINTER>
```

---

## Stage 4 — Photo Review, Apply Results & Finalize

### Photo Evaluation & Turn Cadence
Users typically run one test at a time and send photos with little or no text:
1. **Crop and zoom first** before judging — especially on white, yellow, or low-contrast prints. If lighting/contrast cannot resolve subtle differences (e.g. slight PA bulges or flow smoothness on white), say clearly which bands can't be judged from the photo and ask for a quick fingernail / by-hand check rather than guessing. *(Never mention unrelated background items or papers visible on the desk.)*
2. **Recommend one single value** supported by a short band/chip table.
3. **End on one clear yes/no question** (e.g. *"Apply `0.98` and slice the PA tower next?"*).
4. Once approved, run `apply`, slice the next test (`--slice` / `--slice-only`), verify the G-code, and report.

> **Same-brand sibling colors:** When onboarding additional colors of an already-tuned filament line (same brand + process, e.g. Overture PLA or Elegoo PLA), ask if the user wants to copy the tuned print settings (`init --per-color-preset`, `apply` with the sibling's tuned values) and print **only `--test swatch`** to measure real `#RRGGBB` and backlit TD before `assign-slot`.

### Applying Tuned Values

1. **If calculating flow from calipers or an Ellis patch:**
   ```bash
   .venv/bin/python tools/filament_cal.py calc-flow --current-em 1.0 --patch-pct 97
   # or single-wall caliper cube:
   .venv/bin/python tools/filament_cal.py calc-flow --current-em 1.0 --expected 0.45 --measured 0.46 0.47 0.46 0.46
   ```
   *(Optional second pass: run `generate <FID> --test flow --flow-pass fine ...` after applying the coarse winner to dial EM within ±1%.)*

2. **Record the tuned value(s) into `config/filament_library.yaml` AND update the PrusaSlicer 2.9 `.ini` preset:**
   ```bash
   .venv/bin/python tools/filament_cal.py apply <FID> --printer <PRINTER> \
     [--temp 205 --first-layer-temp 215] \
     [--em 0.97] \
     [--pa 0.024] \
     [--retract-length 0.6 --retract-speed 40] \
     [--mvs 18.5] \
     [--color-hex "#E89EB8" --td 1.2] \
     [--status tuned] \
     [--note "Clean matte finish at 205C, zero stringing at 0.6mm"]
   ```
   `apply` automatically updates `M572 S...` inside `start_filament_gcode` (preserving `M573 R` on INDX and per-nozzle `{if nozzle_diameter...}` branches on XL), backs up the previous `.ini`, and validates resolution through `indx.prusa_profiles`.

3. **When all desired tests are done:**
   - Mark status `--status tuned`.
   - Remind the user to **restart PrusaSlicer 2.9** (or reload presets) if it was already open so the updated `.ini` appears in the dropdown.
   - Optionally assign the calibrated spool to a loaded slot in `config/printers/<printer>.yaml`:
     ```bash
     .venv/bin/python tools/filament_cal.py assign-slot <FID> --printer <PRINTER> --slot <SLOT>
     ```

## Quick Reference
- List all tracked filaments: `.venv/bin/python tools/filament_cal.py list`
- Inspect one filament's full specs & history: `.venv/bin/python tools/filament_cal.py show <FID>`
- Detailed visual diagnosis & troubleshooting: [references/tuning-guide.md](./references/tuning-guide.md)
