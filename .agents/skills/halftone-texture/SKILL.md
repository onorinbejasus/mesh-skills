---
name: halftone-texture
description: Process multi-tool FDM G-code with continuous-tone halftone color mixing (Reiner et al. 2014 radial wave modulation + RGB-to-CMYKW or arbitrary N-spool optical separation) for Prusa XL 5T (0.25 mm) and CORE One+ INDX 8T (0.4 mm). Use when the user wants photographic/gradient 5-color or 8-color image mapping on vases, swatches, or textured 3D models via PrusaSlicer post-processing without Rhino/Grasshopper.
---

# Multi-color FDM halftone texture processor

`indx_pipeline.py halftone` and `tools/halftone_postprocess.py` map continuous-tone 2D images or
3D UV textures onto any multi-tool PrusaSlicer print using **1 tool per layer** (zero mid-layer tool
changes, zero wipe tower).

## How it works
1. **Native cyclic tool changes:** Embeds `Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml` into
   the `.3mf` so PrusaSlicer itself generates authentic Prusa XL / CORE One+ INDX tool changes,
   `M104.1` lookahead preheats, Pressure Advance (`M572`), and inner-perimeter priming.
2. **RGB -> N-spool separation (grain-minimizing):**
   - `--mode palette` *(default)*: Murray-Davies linear-RGB simplex least-squares with **perceptual
     chromaticity-grain minimization** (eliminates opponent-hue confetti like Cyan dots in warm skin
     and keeps whites/blacks spotless) for **any** 2–8 loaded spools (`--max-cell-colors 4` default).
   - `--mode cmykw`: analytic IS&T Electronic Imaging CMYKW separation (5 spools in C, M, Y, K, W order).
3. **Photo pre-conditioning & front framing:**
   - `--white-balance`: neutralizes cool/warm highlight casts so whites print pure white.
   - `--gamma 0.65`: FDM dot-gain midtone lift compensating for recessed cavity darkening.
   - `--smooth 0.45`: fast edge-preserving guided filter to melt skin/shadow grain while keeping eyes crisp.
   - `--frame-back "#1A1A1A"` (or `auto`) + `--repeat 1 --rot 90`: single front-facing 1:1 portrait with
     clean solid-color wrap-around back that hides the rear Z-seam completely.
4. **Geometric halftoning (`;TYPE:External perimeter` only):** Subdivides outer perimeter moves into
   `~0.30 mm` micro-segments and displaces each point along the true contour outward normal: proud
   (`+0.08 mm`) where the active layer's filament is wanted, recessed (`-0.42 mm` on XL 0.25 /
   `-0.58 mm` on INDX 0.4) where hidden behind neighboring layers, with proportional `E` scaling and
   seamless hidden-recess loop closure (no outer-wall Z-seam zipper).
   - `--screen weave` *(default)*: fixed angular column-locked basket-weave checkerboard with
     non-overlapping smoothstep slot partitions (exact partition of unity, zero circumference-stretch
     Moiré on curved vases, spotless pure blacks/whites). Use `--columns N` to pin an exact column count.
   - `--screen wave`: Reiner et al. (2014) smooth sine-wave carrier.
   - `--screen ign` / `dither` / `amplitude`: blue-noise, Bayer 4×4, or smooth radial amplitude.

## Quick workflow
1. **Generate a fast calibration swatch** (36 mm × 30 mm hollow cylinder + built-in rainbow/grayscale
   chart) targeting Prusa XL 5T `0.25 mm` (`0.08 mm` layers):
   ```bash
   .venv/bin/python indx_pipeline.py halftone --swatch --printer xl-025 --out jobs/xl-halftone-swatch
   ```
   Or specify explicit CMYKW / RYGKW spools:
   ```bash
   .venv/bin/python indx_pipeline.py halftone --swatch --printer xl-025 \
     --colors "#00A6D6,#E6007E,#FFD500,#1A1A1A,#F5F5F5" --mode palette --out jobs/xl-cmykw-swatch
   ```
2. **Use a built-in halftone-ready vase silhouette (`--vase-shape bottle|cylinder|tumbler`, gentle <= 15° walls) or your own STL/GLB:**
   ```bash
   .venv/bin/python indx_pipeline.py halftone --vase-shape bottle --height 160 --image art.png \
     --rot 90 --repeat 2 --printer xl-025 --out jobs/bottle-halftone-xl
   .venv/bin/python indx_pipeline.py halftone vase.stl --image art.png --z-up --vase --perimeters 4 \
     --mapping cylinder --height 120 --printer xl-025 --out jobs/vase-halftone-xl
   .venv/bin/python indx_pipeline.py halftone model.glb --height 100 --printer indx --out jobs/model-halftone-indx
   ```
3. **Use directly inside PrusaSlicer GUI** (*Print Settings -> Output options -> Post-processing
   scripts*, with `binary_gcode = 0` and cyclic layer tool changes):
   ```
   /path/to/.venv/bin/python /path/to/tools/halftone_postprocess.py --image /path/to/photo.png --printer xl-025 --mapping cylinder
   ```
4. **Inspect before printing:** Review `*_preview.png` (Original | Palette Gamut Mix | Simulated
   Halftone) and open `*.gcode` in **PrusaSlicer G-code Viewer** to verify the modulated external
   perimeters. Never upload G-code to or start any printer.
