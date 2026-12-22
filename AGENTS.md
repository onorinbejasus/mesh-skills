---
description: Core paint-quality, sub-triangle preservation, split-geometry, and PrusaSlicer CLI guardrails for Meshy-Claude.
---

# Painting, Splitting & Slicing Guardrails

## Meshy Generation & Concept Art Rules
- **Solid single-color hair by default:** Keep each character's hair a clean, uniform single color (no highlights, streaks, or strong baked lighting shifts) unless the user specifies otherwise.
- **Simplify micro-details on small objects:** Avoid intricate multi-color patterns on small features (shoe stripes/laces, tiny plaid checks, micro-trim) in concept art and color mapping—favor clean, bold solid-color shapes to conserve filament slots, cut tool changes, and print cleanly.
- **Stylized smooth backdrops (flat-backed for relief dioramas):** For Christmas trees and foliage backdrops, use smooth, chunky, layered scalloped matte-vinyl boughs (like `chibi-duo-christmas-2026`) rather than realistic spiky pine needles, with bold solid-color ornaments and a flat back when splitting into plates—prints cleanly with minimal/no supports and keeps triangle density on the faces.
- **High-resolution geometry for figurines:** Default to `geometry_resolution: "4k"` (Ultra) with `should_remesh: false` for multi-character figurines and detailed keepsakes so faces stay glass-smooth (always confirm credit cost first).
- **Prefer global sub-triangle color transfer over whole-triangle RGB matching:** Use Meshy Color Transfer (`meshy_process_multicolor` at `max_colors: 12`–`16`, then remap/merge redundant shadow clusters to the real loaded spools via `userpaint.remap_code`) rather than raw per-triangle Lab matching on coarse meshes.
- **Never uniformly decimate a figurine fused to a high-frequency backdrop (e.g., pine tree):** Curvature-based decimation spends ~90% of triangles on spiky needles and crushes smooth faces into blocky facets. Split off the backdrop first or decimate selectively while keeping face/detail triangle density high.

## Painting & Visual Quality
- **Visual quality and 3D relief beat raw GLB textures.** Never treat Meshy's GLB texture as sole ground truth when it under-paints sculpted features (eyebrows, eyelashes, embossed text) or bleeds across creases.
- **Never stamp coarse axis-aligned bounding boxes** onto features to recolor them; boxes bleed onto adjacent hair, clothes, and props. Use connected components, concave-valley cuts, or `indx.sculpt.extract_sculpted_pad`.
- **Never revert a previously polished feature** by restoring raw `v1` / Meshy color-transfer codes during a rebuild.
- **Preserve untouched sub-triangle paint verbatim:** Whenever running `indx.seams.subpaint_seams`, mask results back via `np.where(target_mask, new_sub, prev_codes)` so hand-painted or previously smoothed regions outside `target_mask` never change.
- **Mandatory regression diff guard:** Before accepting any programmatic paint edit or rebuild, diff every changed face against the prior version, report every changed cluster `> 0.5 mm²`, and assert zero unintended changes outside the target region.
- **Automatic clean-seam & bridge-color suppression (`indx/clean_seams.py`):** After Meshy Color Transfer or quantization, always run `suppress_bridge_fringes` (removes anti-aliasing bridge halos like blue eye/penguin rings and gold collar/brow/mouth crusts while protecting extreme-lightness catchlights/teeth/eyelashes), `clean_flat_bottom` (clears underside AI gibberish), and $C^\infty$ Gaussian-kernel depth-4 `project_clean_subtri` (`k=40, sigma=0.30 mm`, adaptive `0.09 mm` on tiny catchlights) instead of raw nearest-neighbor triangle lookup.
- **Sculpt-driven eyes, mouth cavities & engraved text (`indx/outline.py`, `indx/regionpaint.py`, `indx/engrave.py`):** Refine decimation slivers (`indx/meshrefine.py`) near face features, paint eyes/mouths from the sculpt (`features:` in parts YAML, guarded by `check.feature_regressions`), prune low-contrast solo-layer specks (`regionpaint.merge_layer_savers` / `--prune-layers`, exempting `|ΔL*| >= 40` drawn details), and paint engraved lettering at half engraving depth (`engrave.paint_engraved_text`) verified on sliced outer-wall G-code (`gcode-face`), not just mesh renders.
- **Verify user-save settings & 2 mm stroke zones (`indx/userpaint.py`):** When merging a PrusaSlicer save onto newer automatic fixes, revert automatic changes within 2 mm of kept strokes (`merge_hand_zone`) and check saved per-slot filament presets against the printer layout (`check_slot_presets` / `settings --restore-slots`) so accidental slot swaps never ship.
- **Inspect beyond straight-on front views:** For figurines, always check (1) `14–25 mm` zoomed macro crops of eyes, brows, mouths, collars, and small props, (2) upward-tilted below-eye angles and low limb-on-clothing undersides, (3) `±60°` hairlines, rear limbs, and the flat base bottom (`Z=0`), and (4) Clay 3D vs. Paint alignment diffs for sculpted features.
- **Mandatory pre-delivery Paint-QA Gate (`indx_pipeline.py qa`):** Before handing any painted `.3mf` back to the user, run `.venv/bin/python indx_pipeline.py qa JOB --no-vlm` (~10s CPU, \$0 API) (its verdict is NEEDS REVIEW: no judge ran, you are the judge) and visually inspect both `qa/qa_exterior_8views.png` and `qa/qa_macro_sheet.png` (depth-peeled occluder-culled pockets, contact zones, AO cavities, and sculpted features). For any suspect tile (e.g., distinguishing dark paint from shading), run `indx_pipeline.py qa JOB --verify M2,M6` to inspect the 3-panel `Wide | Macro Paint | Macro Clay 3D` strip. Omit `--no-vlm` (with `GEMINI_API_KEY`) for autonomous two-tier Gemini Flash-Lite → Boss verification in headless/batch runs.

## Boolean Splits & Sub-Triangle Preservation
- **Align cyclic vertex order after `manifold3d` booleans:** `manifold3d` cyclically rotates `(v0, v1, v2)` on ~80% of untouched triangles, which rotates PrusaSlicer `mmu_segmentation` quadtree splits by 120°. Roll each matched face's vertex indices back to the original `(v0, v1, v2)` order before copying or remapping sub-triangle codes (`explicit_code` / `remap_code`).
- **Clamp non-planar backdrop cutters in front of front-facing backdrop surfaces:** Clamp `YY <= Y_front_backdrop - 0.15 mm` across every front-facing backdrop triangle so the cutting surface never bridges open air gaps (behind ears or hair curls) and grabs jagged backdrop fins.

## Slicing & Sandbox Rendering
- **PrusaSlicer 2.9 CLI stats:** INDX profiles default to `.bgcode`; write a temporary `.ini` with `binary_gcode=0` for `slice_stats()`, and pass `--layer-height` explicitly whenever overriding a `.3mf`'s embedded profile height.
- **Sandbox rendering fallback:** If headless Blender segfaults in the sandbox (Metal/GPU), render exact sub-triangle orthographic views with pure-Python Embreex (`indx.audit._render_sub_ortho`).
- **Offline review dashboards & live spool-swap checks (`indx/review_html.py`):** `prepare`, `settings`, and `cut` auto-write `REVIEW.html` / `CUT.html` (and `indx_pipeline.py dashboard JOB` builds one for any stage job) with a live spool-swap checklist against `config/printers/*.yaml`, 10 mm Z-band tool-change chart, and before/after slider.
- **Photo-to-Fusion reverse engineering (`indx/scan_measure.py`, `reverse-engineer-part` skill):** Use `scan-sheet` + `scan-measure` for caliper-verified 2D orthophoto/SVG metrology, ask for missing 3D dimensions/clearances first, and drive native macOS Autodesk Fusion MCP (`127.0.0.1:27182/mcp`, internal unit = `cm`) with named `userParameters`.
- **Canonical project skills:** Keep all project skills under `.agents/skills/*` (with `.claude/skills/*` symlinked to `../../.agents/skills/*`) so Antigravity and Claude Code always share one source of truth.

<!-- potetos-for-everyone:begin -->
## potetos-for-everyone

For non-trivial engineering work, use the Agent Skill at `.agents/skills/poteto-mode/SKILL.md`.
It routes the task to a playbook, loads supporting skills progressively, prefers simple changes,
and requires evidence against the real artifact. Canonical skills are adapted from Lauren Tan's pstack.
If native skill discovery is unavailable, read that SKILL.md and its selected playbook manually.
<!-- potetos-for-everyone:end -->
