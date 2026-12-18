#!/usr/bin/env python3
"""Filament calibration & PrusaSlicer 2.9 preset manager CLI.

Subcommands:
  lookup      Search existing PrusaSlicer 2.9 user & vendor presets for a brand/material/printer.
  init        Register a new filament in config/filament_library.yaml & create its starting 2.9 preset.
  generate    Generate calibration test `.3mf` projects (temp, flow, flow-cube, pa, retract, mvs, swatch, all).
  apply       Record tuned measurements into config/filament_library.yaml & update the 2.9 `.ini` preset.
  calc-flow   Compute new extrusion multiplier from single-wall caliper measurements or Ellis patch %.
  list        List all filaments in config/filament_library.yaml.
  show        Show full details and calibration history for one filament.
  assign-slot Update a printer inventory slot (`config/printers/<printer>.yaml`) with a calibrated filament.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from indx import filament_catalog as FC
from indx import filament_cal_tests as FT
from indx import prusalink as PL

ALL_TESTS = ("temp", "flow", "flow-cube", "pa", "retract", "mvs", "swatch")
STANDARD_SUITE = ("temp", "flow", "pa", "retract", "mvs", "swatch")


def cmd_lookup(args: argparse.Namespace) -> int:
    matches = FC.find_matching_presets(args.brand, args.material, args.printer, limit=args.limit)
    base, src, meta = FC.choose_base_preset(args.brand, args.material, args.printer)
    print(f"Recommended base preset for {args.brand} {args.material} on {args.printer}:")
    print(f"  -> {base} ({src})")
    if meta:
        print(f"  -> Brand metadata carried from user presets: {meta}")
    print("\nTop candidates:")
    for m in matches:
        print(f"  [{m.score:3d}] {m.name:<42} | {m.source:<6} | {m.family:<6} | T={m.temperature} B={m.bed_temperature} EM={m.extrusion_multiplier} | {m.reason}")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    fid, entry, preset_path = FC.register_filament(
        brand=args.brand,
        material=args.material,
        color_name=args.color,
        printer=args.printer,
        nozzle_min=args.temp_min,
        nozzle_max=args.temp_max,
        bed_min=args.bed_min,
        bed_max=args.bed_max,
        color_hex=args.hex,
        cost_per_kg=args.cost,
        spool_weight_g=args.spool_weight,
        density=args.density,
        diameter_mm=args.diameter,
        abrasive=args.abrasive,
        preset_name=args.preset_name,
        base_preset=args.base_preset,
        per_color_preset=args.per_color_preset,
        bed_temp_override=args.bed_temp,
        notes=args.notes or "",
        write_preset=not args.no_write_preset,
    )
    cal = entry["calibrations"][args.printer]
    t = cal["tuned"]
    print(f"Registered filament ID: {fid}")
    print(f"  Printer:       {args.printer} ({FC.PRINTER_TARGETS[args.printer]['label']})")
    print(f"  Base preset:   {cal['base_preset']} ({cal['base_source']})")
    print(f"  Target preset: {cal['preset_name']}")
    if preset_path:
        print(f"  Preset file:   {preset_path}")
    print(
        f"  Starting vals: nozzle={t['temperature']}C (1st={t['first_layer_temperature']}C), "
        f"bed={t['bed_temperature']}C (Cryo), EM={t['extrusion_multiplier']}, "
        f"PA={t['pressure_advance']}, retract={t['retract_length']}mm, MVS={t['max_volumetric_speed']} mm3/s"
    )
    print(f"  Library file:  {FC.LIBRARY_PATH}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    tests = list(STANDARD_SUITE) if args.test == "all" else [t.strip() for t in args.test.split(",") if t.strip()]
    params = {}
    if args.temp_min is not None:
        params["temp_min"] = args.temp_min
    if args.temp_max is not None:
        params["temp_max"] = args.temp_max
    if args.temp_step is not None:
        params["temp_step"] = args.temp_step
    if args.flow_pass:
        params["flow_pass"] = args.flow_pass
    if getattr(args, "flow_pcts", None):
        params["flow_pcts"] = [int(x.strip()) for x in args.flow_pcts.split(",") if x.strip()]
    if args.pa_min is not None:
        params["pa_min"] = args.pa_min
    if args.pa_max is not None:
        params["pa_max"] = args.pa_max
    if args.pa_step is not None:
        params["pa_step"] = args.pa_step
    if getattr(args, "pa_descending", False):
        params["pa_descending"] = True
    if args.retract_min is not None:
        params["retract_min"] = args.retract_min
    if args.retract_max is not None:
        params["retract_max"] = args.retract_max
    if args.retract_step is not None:
        params["retract_step"] = args.retract_step
    if args.retract_speed is not None:
        params["retract_speed"] = args.retract_speed
    if args.mvs_min is not None:
        params["mvs_min"] = args.mvs_min
    if args.mvs_max is not None:
        params["mvs_max"] = args.mvs_max
    if args.mvs_step is not None:
        params["mvs_step"] = args.mvs_step

    out_dir = Path(args.out).resolve() if args.out else None
    results = []
    any_fail = False
    for tk in tests:
        res = FT.generate_test(
            tk,
            fid=args.fid,
            printer=args.printer,
            slot=args.slot,
            out_dir=out_dir,
            slice_verify=args.slice,
            params=params,
        )
        results.append(res)
        line = f"[{tk:9s}] {res['threemf']}"
        if "slice_verify" in res:
            sv = res["slice_verify"]
            status = "OK" if sv["ok"] else "FAIL"
            if not sv["ok"]:
                any_fail = True
            line += f" | slice={status} time={sv.get('time')} (wall={sv.get('wall_clock')}) grams={sv.get('grams')}g"
            if sv.get("missing"):
                line += f" MISSING={sv['missing']}"
            if sv.get("stderr"):
                line += f"\n  stderr: {sv['stderr'].strip()}"
        print(line)
        print(f"            card: {res['card']}")
        if args.open:
            subprocess.run(["open", "-a", "/Applications/Original Prusa Drivers/PrusaSlicer.app", res["threemf"]], check=False)

    if args.json:
        print(json.dumps(results, indent=2))
    return 1 if any_fail else 0


def cmd_generate_multi(args: argparse.Namespace) -> int:
    targets_list: list[tuple[str, int]] = []
    for spec in args.spools:
        if ":" not in spec:
            print(f"Expected FID:SLOT (e.g. sunlu-pla-cyan:1), got {spec!r}", file=sys.stderr)
            return 2
        fid, sl_s = spec.rsplit(":", 1)
        targets_list.append((fid.strip(), int(sl_s)))

    tests = [t.strip() for t in args.test.split(",") if t.strip()]
    params = {}
    if args.flow_pass:
        params["flow_pass"] = args.flow_pass
    if getattr(args, "flow_pcts", None):
        params["flow_pcts"] = [int(x.strip()) for x in args.flow_pcts.split(",") if x.strip()]
    if args.pa_min is not None:
        params["pa_min"] = args.pa_min
    if args.pa_max is not None:
        params["pa_max"] = args.pa_max
    if args.pa_step is not None:
        params["pa_step"] = args.pa_step
    if getattr(args, "pa_descending", False):
        params["pa_descending"] = True
    if args.retract_min is not None:
        params["retract_min"] = args.retract_min
    if args.retract_max is not None:
        params["retract_max"] = args.retract_max
    if args.retract_step is not None:
        params["retract_step"] = args.retract_step
    if args.retract_speed is not None:
        params["retract_speed"] = args.retract_speed
    if args.mvs_min is not None:
        params["mvs_min"] = args.mvs_min
    if args.mvs_max is not None:
        params["mvs_max"] = args.mvs_max
    if args.mvs_step is not None:
        params["mvs_step"] = args.mvs_step

    out_dir = Path(args.out).resolve() if args.out else None
    any_fail = False
    for tk in tests:
        res = FT.generate_multi_test(
            tk,
            targets_list=targets_list,
            printer=args.printer,
            out_dir=out_dir,
            slice_verify=args.slice,
            params=params,
        )
        line = f"[multi:{tk:7s}] {res['threemf']}"
        if "slice_verify" in res:
            sv = res["slice_verify"]
            status = "OK" if sv["ok"] else "FAIL"
            if not sv["ok"]:
                any_fail = True
            line += f" | slice={status} time={sv.get('time')} (wall={sv.get('wall_clock')}) grams={sv.get('grams')}g"
            if sv.get("missing"):
                line += f" MISSING={sv['missing']}"
            if sv.get("stderr"):
                line += f"\n  stderr: {sv['stderr'].strip()}"
        print(line)
        print(f"                card: {res['card']}")
    return 1 if any_fail else 0


def cmd_apply(args: argparse.Namespace) -> int:
    entry, preset_path = FC.apply_calibration(
        args.fid,
        args.printer,
        temperature=args.temp,
        first_layer_temperature=args.first_layer_temp,
        bed_temperature=args.bed_temp,
        extrusion_multiplier=args.em,
        pressure_advance=args.pa,
        retract_length=args.retract_length,
        retract_speed=args.retract_speed,
        max_volumetric_speed=args.mvs,
        idle_temperature=args.idle_temp,
        color_hex=args.color_hex,
        transmission_distance_mm=args.td,
        status=args.status,
        note=args.note,
    )
    cal = entry["calibrations"][args.printer]
    t = cal["tuned"]
    print(f"Updated {args.fid} ({args.printer}) -> status={cal['status']}")
    print(f"  Preset written: {preset_path}")
    print(
        f"  Tuned values:   T={t['temperature']}C (1st={t['first_layer_temperature']}C), "
        f"bed={t['bed_temperature']}C, EM={t['extrusion_multiplier']}, PA={t['pressure_advance']}, "
        f"retract={t['retract_length']}mm, MVS={t['max_volumetric_speed']} mm3/s"
    )
    if entry.get("color_hex"):
        print(f"  Color / TD:     {entry['color_hex']} (measured={entry.get('color_measured')}) | TD={entry['physical'].get('transmission_distance_mm')} mm")
    return 0


def cmd_calc_flow(args: argparse.Namespace) -> int:
    if args.patch_pct is not None:
        new_em = round(args.current_em * (args.patch_pct / 100.0), 4)
        print(f"Ellis patch {args.patch_pct}% on EM={args.current_em} -> new extrusion_multiplier = {new_em:.4f}")
        return 0
    if not args.measured:
        print("Provide either --patch-pct or --measured W1 W2 ...", file=sys.stderr)
        return 2
    avg = sum(args.measured) / len(args.measured)
    new_em = round(args.current_em * (args.expected / avg), 4)
    print(f"Measured walls: {args.measured} (avg = {avg:.4f} mm vs expected {args.expected:.4f} mm)")
    print(f"Recommended extrusion_multiplier = {new_em:.4f} (was {args.current_em:.4f})")
    return 0


def cmd_list(_args: argparse.Namespace) -> int:
    lib = FC.load_library()
    fils = lib.get("filaments", {})
    if not fils:
        print(f"No filaments registered yet in {FC.LIBRARY_PATH}.")
        return 0
    for fid, e in fils.items():
        printers = ", ".join(f"{p}:{c['status']}" for p, c in (e.get("calibrations") or {}).items())
        hex_s = e.get("color_hex") or "unmeasured"
        print(f"  {fid:<36} | {e['brand']} {e['material']} ({e['color_name']}) | {hex_s} | [{printers}]")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    lib = FC.load_library()
    if args.fid not in lib.get("filaments", {}):
        print(f"Filament {args.fid!r} not found.", file=sys.stderr)
        return 1
    import yaml
    print(yaml.safe_dump({args.fid: lib["filaments"][args.fid]}, sort_keys=False, allow_unicode=True))
    return 0


def cmd_assign_slot(args: argparse.Namespace) -> int:
    p = FC.assign_filament_to_slot(args.fid, args.printer, args.slot)
    print(f"Assigned {args.fid} to {args.printer} slot {args.slot} in {p}")
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    src = Path(args.file).resolve()
    target = FC.get_printer_target(args.printer)
    pp_name = args.physical_printer or target["physical_printer"]
    if src.suffix.lower() == ".3mf":
        gcode_path = PL.slice_3mf_to_gcode(
            src,
            binary=not args.ascii,
            embed_thumbnails=not args.no_thumbnails,
        )
        print(f"Sliced locally -> {gcode_path} ({gcode_path.stat().st_size:,} bytes)")
    else:
        gcode_path = src
    if args.slice_only:
        return 0
    res = PL.upload_gcode(gcode_path, pp_name, remote_name=args.remote_name)
    print(
        f"Uploaded (storage only, Print-After-Upload=false) -> "
        f"{res['printer']} ({res['host']}) [{res['storage']}/{res['remote_path']}] "
        f"({res['bytes']:,} bytes, HTTP {res['status']})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Filament calibration & PrusaSlicer 2.9 preset CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("lookup", help="Find matching PrusaSlicer 2.9 starting presets")
    s.add_argument("--brand", required=True)
    s.add_argument("--material", default="PLA")
    s.add_argument("--printer", choices=list(FC.PRINTER_TARGETS), default="indx")
    s.add_argument("--limit", type=int, default=8)
    s.set_defaults(func=cmd_lookup)

    s = sub.add_parser("init", help="Register filament and create starting 2.9 preset")
    s.add_argument("--brand", required=True)
    s.add_argument("--material", required=True, help="e.g. PLA, PLA+, PLA Matte, PLA Silk, PETG, TPU")
    s.add_argument("--color", required=True, help="Human color name, e.g. 'Matte Black'")
    s.add_argument("--temp-min", type=int, required=True, help="Spool recommended min nozzle temp (C)")
    s.add_argument("--temp-max", type=int, required=True, help="Spool recommended max nozzle temp (C)")
    s.add_argument("--bed-min", type=int, default=None)
    s.add_argument("--bed-max", type=int, default=None)
    s.add_argument("--bed-temp", type=int, default=None, help="Override Cryo bed temp default")
    s.add_argument("--printer", choices=list(FC.PRINTER_TARGETS), default="indx")
    s.add_argument("--hex", default=None, help="Initial hex color if known (#RRGGBB)")
    s.add_argument("--cost", type=float, default=None, help="Price per kg ($)")
    s.add_argument("--spool-weight", type=float, default=None, help="Empty spool tare weight (g)")
    s.add_argument("--density", type=float, default=None)
    s.add_argument("--diameter", type=float, default=1.75)
    s.add_argument("--abrasive", action="store_true")
    s.add_argument("--preset-name", default=None, help="Custom PrusaSlicer 2.9 preset name")
    s.add_argument("--base-preset", default=None, help="Explicit base preset name to inherit/copy from")
    s.add_argument("--per-color-preset", action="store_true", help="Include color in PrusaSlicer preset name")
    s.add_argument("--notes", default="")
    s.add_argument("--no-write-preset", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("generate", help="Generate calibration test .3mf project(s)")
    s.add_argument("fid", help="Filament ID from config/filament_library.yaml")
    s.add_argument("--test", required=True, help="temp|flow|flow-cube|pa|retract|mvs|swatch|all (or comma list)")
    s.add_argument("--printer", choices=list(FC.PRINTER_TARGETS), default="indx")
    s.add_argument("--slot", type=int, default=1, help="Toolhead slot (1..8 on INDX, 1..5 on XL)")
    s.add_argument("--out", default=None, help="Output directory (default: jobs/cal-<fid>-<printer>)")
    s.add_argument("--slice", action="store_true", help="Verify by slicing in PrusaSlicer 2.9 CLI")
    s.add_argument("--open", action="store_true", help="Open generated .3mf in PrusaSlicer 2.9 (only when user asks)")
    s.add_argument("--json", action="store_true")
    s.add_argument("--temp-min", type=int, default=None)
    s.add_argument("--temp-max", type=int, default=None)
    s.add_argument("--temp-step", type=int, default=None)
    s.add_argument("--flow-pass", choices=["coarse", "fine"], default="coarse")
    s.add_argument("--flow-pcts", default=None, help="Explicit comma-separated flow percentages (e.g. 97,98,99,100,101)")
    s.add_argument("--pa-min", type=float, default=None)
    s.add_argument("--pa-max", type=float, default=None)
    s.add_argument("--pa-step", type=float, default=None)
    s.add_argument("--pa-descending", action="store_true", help="Highest PA at the bottom, decreasing upward")
    s.add_argument("--retract-min", type=float, default=None)
    s.add_argument("--retract-max", type=float, default=None)
    s.add_argument("--retract-step", type=float, default=None)
    s.add_argument("--retract-speed", type=int, default=None)
    s.add_argument("--mvs-min", type=float, default=None)
    s.add_argument("--mvs-max", type=float, default=None)
    s.add_argument("--mvs-step", type=float, default=None)
    s.set_defaults(func=cmd_generate)

    s = sub.add_parser("generate-multi", help="Generate sequential multi-spool XL calibration plate(s)")
    s.add_argument("spools", nargs="+", help="FID:SLOT pairs, e.g. sunlu-pla-cyan:1 sunlu-pla-yellow:3")
    s.add_argument("--test", required=True, help="flow|pa|retract|mvs|swatch (or comma list)")
    s.add_argument("--printer", choices=["xl-025", "xl-04"], default="xl-025")
    s.add_argument("--out", default=None)
    s.add_argument("--slice", action="store_true")
    s.add_argument("--flow-pass", choices=["coarse", "fine"], default="coarse")
    s.add_argument("--flow-pcts", default=None, help="Explicit comma-separated flow percentages (e.g. 97,98,99,100,101)")
    s.add_argument("--pa-min", type=float, default=None)
    s.add_argument("--pa-max", type=float, default=None)
    s.add_argument("--pa-step", type=float, default=None)
    s.add_argument("--pa-descending", action="store_true", help="Highest PA at the bottom, decreasing upward")
    s.add_argument("--retract-min", type=float, default=None)
    s.add_argument("--retract-max", type=float, default=None)
    s.add_argument("--retract-step", type=float, default=None)
    s.add_argument("--retract-speed", type=int, default=None)
    s.add_argument("--mvs-min", type=float, default=None)
    s.add_argument("--mvs-max", type=float, default=None)
    s.add_argument("--mvs-step", type=float, default=None)
    s.set_defaults(func=cmd_generate_multi)

    s = sub.add_parser("apply", help="Apply tuned results to library and PrusaSlicer 2.9 preset")
    s.add_argument("fid")
    s.add_argument("--printer", choices=list(FC.PRINTER_TARGETS), default="indx")
    s.add_argument("--temp", type=int, default=None)
    s.add_argument("--first-layer-temp", type=int, default=None)
    s.add_argument("--bed-temp", type=int, default=None)
    s.add_argument("--em", type=float, default=None, help="Extrusion multiplier (e.g. 0.97)")
    s.add_argument("--pa", type=float, default=None, help="Pressure advance M572 S value (e.g. 0.025)")
    s.add_argument("--retract-length", type=float, default=None)
    s.add_argument("--retract-speed", type=int, default=None)
    s.add_argument("--mvs", type=float, default=None, help="Max volumetric speed (mm3/s)")
    s.add_argument("--idle-temp", type=int, default=None)
    s.add_argument("--color-hex", default=None, help="Measured printed hex color (#RRGGBB)")
    s.add_argument("--td", type=float, default=None, help="Measured Transmission Distance (mm)")
    s.add_argument("--status", choices=["draft", "in_progress", "tuned"], default=None)
    s.add_argument("--note", default=None)
    s.set_defaults(func=cmd_apply)

    s = sub.add_parser("calc-flow", help="Compute new extrusion multiplier")
    s.add_argument("--current-em", type=float, required=True)
    s.add_argument("--patch-pct", type=float, default=None, help="Winning Ellis patch % (e.g. 97)")
    s.add_argument("--expected", type=float, default=0.45, help="Expected single-wall thickness (mm)")
    s.add_argument("--measured", type=float, nargs="*", help="Measured wall thicknesses (mm)")
    s.set_defaults(func=cmd_calc_flow)

    s = sub.add_parser("list", help="List tracked filaments")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("show", help="Show details for one filament")
    s.add_argument("fid")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("assign-slot", help="Assign calibrated filament to a printer inventory slot")
    s.add_argument("fid")
    s.add_argument("--printer", choices=list(FC.PRINTER_TARGETS), required=True)
    s.add_argument("--slot", type=int, required=True)
    s.set_defaults(func=cmd_assign_slot)

    s = sub.add_parser("upload", help="Slice (if .3mf, to .bgcode + thumbnails) and upload to PrusaLink storage (never starts print)")
    s.add_argument("file", help="Path to .3mf, .bgcode, or .gcode")
    s.add_argument("--printer", choices=list(FC.PRINTER_TARGETS), required=True)
    s.add_argument("--physical-printer", default=None, help="Override PrusaSlicer physical printer name")
    s.add_argument("--remote-name", default=None, help="Filename on printer USB storage")
    s.add_argument("--ascii", action="store_true", help="Slice to plain ASCII .gcode instead of binary .bgcode")
    s.add_argument("--no-thumbnails", action="store_true", help="Skip rendering/injecting PNG+QOI preview thumbnails")
    s.add_argument("--slice-only", action="store_true", help="Only slice .3mf locally without uploading")
    s.set_defaults(func=cmd_upload)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
