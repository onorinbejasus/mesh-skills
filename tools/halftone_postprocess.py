#!/usr/bin/env python3
"""PrusaSlicer post-processing script for multi-color FDM halftone texture mapping.

Usage inside PrusaSlicer (Print Settings -> Output options -> Post-processing scripts):
    /path/to/.venv/bin/python /path/to/tools/halftone_postprocess.py \
        --image /path/to/photo.png --printer xl-025 --mapping cylinder

Or run directly on any exported ASCII .gcode (`binary_gcode = 0`):
    .venv/bin/python tools/halftone_postprocess.py --image photo.png --printer xl-025 model.gcode

PrusaSlicer appends the exported .gcode file path as the final positional argument and edits
the file in-place (unless `--out` is specified).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from indx import halftone as HT


def _load_colors(printer: str | None, colors_arg: str | None, slots_arg: str | None) -> list[str]:
    if colors_arg:
        return [c.strip() for c in colors_arg.split(",") if c.strip()]
    p_name = printer or "xl-025"
    inv_path = ROOT / "config" / "printers" / f"{p_name}.yaml"
    if not inv_path.exists():
        raise SystemExit(f"printer inventory not found: {inv_path}")
    inv = yaml.safe_load(inv_path.read_text())
    slots_map = inv.get("slots") or {}
    if slots_arg:
        wanted = [int(x) for x in slots_arg.split(",") if x.strip()]
    else:
        wanted = sorted(int(k) for k, v in slots_map.items() if v.get("loaded", True))
    return [str(slots_map[s]["color"]) for s in wanted]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gcode", help="input ASCII G-code path (passed automatically by PrusaSlicer)")
    ap.add_argument("--out", help="output G-code path (default: modify input in-place for PrusaSlicer)")
    ap.add_argument("--image", required=True, help="2D image (PNG/JPG) to map onto the outer surface")
    ap.add_argument("--mapping", choices=["cylinder", "planar"], default="cylinder")
    ap.add_argument("--printer", default="xl-025", help="printer inventory in config/printers/ (xl-025, indx)")
    ap.add_argument("--slots", help="comma-separated loaded slots to use in tool order (default: all loaded)")
    ap.add_argument("--colors", help="explicit comma-separated hex palette in tool order (overrides --printer)")
    ap.add_argument("--mode", choices=["palette", "cmykw"], default="palette",
                    help="palette = optical simplex mixing for any N spools; cmykw = analytic CMYKW")
    ap.add_argument("--max-cell-colors", type=int, default=4, help="max spools mixed per cell (default 4; 0 = all)")
    ap.add_argument("--screen", choices=["weave", "wave", "amplitude", "ign", "dither"], default="weave",
                    help="halftone screen (weave = column-locked non-overlapping knit [default]; wave; amplitude; ign; dither)")
    ap.add_argument("--pitch", type=float, default=None, help="halftone cell/wave pitch in mm (default 1.25 xl, 1.8 indx)")
    ap.add_argument("--columns", type=int, default=0, help="fixed angular column count for --screen weave (0 = auto)")
    ap.add_argument("--recess", type=float, default=None, help="inward recess depth in mm (default 0.42 xl, 0.58 indx)")
    ap.add_argument("--protrude", type=float, default=0.08, help="outward protrusion in mm when color is ON")
    ap.add_argument("--softness", type=float, default=0.16, help="transition shoulder softness")
    ap.add_argument("--proud-flow", type=float, default=1.06, help="flow multiplier on proud outer ridges")
    ap.add_argument("--recess-flow", type=float, default=0.78, help="flow multiplier on buried moves")
    ap.add_argument("--step", type=float, default=0.30, help="perimeter subdivision step in mm")
    ap.add_argument("--rot", type=float, default=0.0, help="cylindrical wrap rotation in degrees")
    ap.add_argument("--repeat", type=float, default=1.0, help="horizontal image repeat count")
    ap.add_argument("--contrast", type=float, default=1.0, help="image contrast multiplier")
    ap.add_argument("--saturation", type=float, default=1.0, help="image saturation multiplier")
    ap.add_argument("--sharpen", type=float, default=0.0, help="unsharp-mask strength")
    ap.add_argument("--gamma", type=float, default=1.0, help="FDM dot-gain midtone lift (< 1.0 brightens)")
    ap.add_argument("--white-balance", action="store_true", help="neutralize highlight tint")
    ap.add_argument("--smooth", type=float, default=0.0, help="edge-preserving guided smoothing strength")
    ap.add_argument("--frame-back", default=None, help="solid back fill (#RRGGBB or 'auto') for single-wrap front framing")
    ap.add_argument("--frame-arc", type=float, default=0.0, help="front image arc in degrees for --frame-back (0 = auto)")
    ap.add_argument("--z-pad", type=float, default=0.0, help="vertical margin fraction at bottom & top rim")
    a = ap.parse_args()

    in_gc = Path(a.gcode)
    out_gc = Path(a.out) if a.out else in_gc
    colors = _load_colors(a.printer, a.colors, a.slots)
    is_xl025 = (a.printer or "").startswith("xl")
    spec = HT.HalftoneSpec(
        mode=a.mode,
        screen=a.screen,
        step_mm=a.step,
        pitch_mm=a.pitch if a.pitch is not None else (1.25 if is_xl025 else 1.8),
        columns=a.columns,
        max_cell_colors=a.max_cell_colors,
        recess_mm=a.recess if a.recess is not None else (0.42 if is_xl025 else 0.58),
        protrude_mm=a.protrude,
        softness=a.softness,
        proud_flow=a.proud_flow,
        recess_flow=a.recess_flow,
    )
    raw_lines = in_gc.read_text(errors="ignore").splitlines()
    ext = HT.scan_gcode_extents(raw_lines)
    sampler = HT.ImageSampler(
        Path(a.image),
        mapping=a.mapping,
        center_xy=(ext["cx"], ext["cy"]),
        z_range=(ext["z_min"], ext["z_max"]),
        x_range=(ext["x_min"], ext["x_max"]),
        rot_deg=a.rot,
        repeat_u=a.repeat,
        contrast=a.contrast,
        saturation=a.saturation,
        sharpen=a.sharpen,
        z_pad_frac=a.z_pad,
        gamma=a.gamma,
        white_balance=a.white_balance,
        smooth=a.smooth,
        frame_back=a.frame_back,
        frame_arc_deg=a.frame_arc,
        circumference_mm=float(ext.get("ref_circ_mm", 0.0)),
    )
    sep = HT.PaletteSeparator(colors, mode=spec.mode, max_colors=spec.max_cell_colors)
    res = HT.process_gcode(in_gc, out_gc, sampler=sampler, separator=sep, spec=spec)
    print(f"halftone_postprocess: modulated {res['loops_modulated']} loops "
          f"({res['segments_generated']} segments, tools={res['tools_modulated']}) -> {out_gc}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
