---
name: reverse-engineer-part
description: >-
  Reverse-engineer a real-world object from a photo on the printable calibration scan mat into a
  parametric Autodesk Fusion 360 model and print-ready STL/3MF for CORE One+ INDX or Prusa XL.
  Use when the user wants to model a replacement part, custom cover (TPU wheel cover, bumper),
  wall mount, stand, clip, jig, or parametric pedestal from a photo and caliper measurements.
---

# Reverse-Engineer a Part (Calibration Mat → Fusion 360 → 3D Print)

Turn a physical object photographed on a printed calibration sheet plus a couple of caliper checks
into a clean, editable parametric model in **Autodesk Fusion** (via local MCP at `127.0.0.1:27182/mcp`).

## 1. Print the calibration mat (one-time)
```bash
.venv/bin/python indx_pipeline.py scan-sheet --out calibration_scan_mat_letter.pdf --page letter
```
- Print at **100% Actual Size** (never "Fit to Page").
- Measure the **100.0 mm Caliper Scale Check** bar once with calipers. If your printer prints it at e.g.
  `99.4 mm`, pass `--scale-check 99.4` on every scan from that sheet.

## 2. Photograph & rectify (`scan-measure`)
Place the object inside the light gray grid (keep all 4 corner bullseyes + the top-left orientation dot visible;
photograph roughly overhead in even light to minimize lens parallax on tall parts):
```bash
.venv/bin/python indx_pipeline.py scan-measure PHOTO.jpg --out jobs/_scans/<part-name> [--scale-check 100.0]
```
Outputs:
- `rectified.png` — true-scale orthographic view (`10 px/mm`)
- `measured_overlay.png` — detected outer silhouette, interior holes/bores, circularity fits, and mm bounding box
- `part_profile.svg` — 1:1 true-mm profile ready for reference or direct Fusion import
- `scan_report.json` — exact centered mm polygons, bounding boxes, and fitted hole/outer diameters

Always view `measured_overlay.png` with `read_file` to verify the outline before touching CAD.

## 3. Ask for missing 3D dimensions BEFORE modeling
Photos only capture the 2D footprint (and tall objects suffer slight perspective parallax at their top edge).
Before building in Fusion, ask the user for any missing numbers:
- Critical mating **caliper overrides** (outer diameter, bore ID, wall thickness — calipers beat camera parallax on tight fits)
- **Z height / thickness** and any stepped lips, ribs, or retention tabs
- **Material & clearance** (e.g. rigid PLA press-fit `0.15–0.20 mm` clearance vs. slip-fit `0.30 mm` vs. TPU stretch `-0.3 to -0.5 mm` interference)

## 4. Build parametrically in Autodesk Fusion (live MCP)
1. Load the `gemcad-autodesk` playbook and verify `autodesk_entitlement_audit(configure_fusion_mcp=False)` shows `fusion_mcp.online: true`.
2. **Remember Fusion's internal unit is CENTIMETERS (`cm`):**
   - Pass all `userParameters` via `adsk.core.ValueInput.createByString("42.5 mm")` and divide raw `Point3D.create(x_mm / 10.0, y_mm / 10.0, z_mm / 10.0)` by `10.0`.
3. Register every key dimension (`outer_d`, `wall_t`, `height`, `lip_w`, `clearance`, etc.) as named Fusion `userParameters` so tweaking after a test print takes 1 parameter update (`autodesk_optimize_parameters`).
4. Verify with `autodesk_inspect_brep_and_dfm` + `autodesk_control_viewport_and_render` (inspect render with `read_file`) before exporting `.STEP` and `.STL` via `autodesk_export_release_package`.

## 5. Fast test-print loop
- For mating covers/mounts, slice a thin **3–5 mm tall fit-check ring/slice** first (`settings --keep-above` or a Fusion test parameter) so you validate caliper fit in 10 minutes before committing to the full print.
- Remember BiQu Cryo bed presets (`35 °C` bed) and never auto-start a print.
