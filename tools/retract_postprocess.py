#!/usr/bin/env python3
"""PrusaSlicer post-processing script for retraction calibration towers.

Prusa Buddy firmware (XL / CORE One) does not enable Marlin's `FWRETRACT` (`G10`/`M207`),
so firmware-retraction towers print with 0 mm retraction. Instead, PrusaSlicer slices the
retraction tower normally (`use_firmware_retraction = 0`, keeping real `wipe` and ramping lift)
at a known `base_retract` (e.g. 0.8 mm) and invokes this script via `post_process` before
compressing to `.bgcode`.

For each Z band, every retract (`G1 E-<v>`), wipe-retract (`;WIPE_START..;WIPE_END` negative E),
and matching unretract (`G1 E<v>`) is scaled proportionally by `target / base_retract`, preserving
exact zero net E across every travel move.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_RE_Z = re.compile(r"^;Z:([0-9.]+)")
_RE_PURE_E = re.compile(r"^(G1\s+E)([+-]?(?:\d+\.?\d*|\.\d+))(\s+F[0-9.]+)?(\s*;.*)?$")
_RE_WIPE_E = re.compile(r"(\sE)(-(?:\d+\.?\d*|\.\d+))")


def process_gcode(
    path: Path,
    *,
    base_h: float,
    band_h: float,
    base_retract: float,
    values: list[float],
    retract_speed: int | None = None,
) -> dict[str, int]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
    out: list[str] = []
    cur_z = 0.0
    in_wipe = False
    in_config = False
    in_print_body = False
    current_band = -1
    stats = {"retracts": 0, "unretracts": 0, "wipes": 0}
    f_retract = f" F{retract_speed * 60}" if retract_speed else None

    for line in lines:
        if line.startswith("; prusaslicer_config = begin"):
            in_config = True
        if in_config:
            out.append(line)
            continue

        mz = _RE_Z.match(line)
        if mz:
            cur_z = float(mz.group(1))
            in_print_body = True
            if cur_z >= base_h:
                b = min(len(values) - 1, max(0, int((cur_z - base_h + 1e-6) // band_h)))
                if b != current_band:
                    current_band = b
                    out.append(f"; RETRACT_BAND {b + 1}: {values[b]:.2f}mm\n")
            out.append(line)
            continue

        if line.startswith(";WIPE_START"):
            in_wipe = True
            out.append(line)
            continue
        if line.startswith(";WIPE_END"):
            in_wipe = False
            out.append(line)
            continue

        if in_print_body and cur_z >= base_h and current_band >= 0:
            target = values[current_band]
            scale = target / base_retract

            if in_wipe and " E-" in line:
                if target <= 1e-6:
                    # 0.00 mm baseline: strip negative wipe-retract E while keeping XY path valid
                    new_line = _RE_WIPE_E.sub("", line)
                else:
                    def _scale_wipe(m: re.Match[str]) -> str:
                        val = float(m.group(2)) * scale
                        return f"{m.group(1)}{val:.5f}"
                    new_line = _RE_WIPE_E.sub(_scale_wipe, line)
                if new_line != line:
                    stats["wipes"] += 1
                out.append(new_line)
                continue

            mp = _RE_PURE_E.match(line.rstrip("\r\n"))
            if mp:
                e_val = float(mp.group(2))
                # Only scale slicer retractions (negative E <= 1.25 * base_retract, including small post-wipe remainders)
                if -1.25 * base_retract <= e_val < -0.0001:
                    if target <= 1e-6:
                        out.append("; [retract 0.00mm suppressed]\n")
                    else:
                        new_e = e_val * scale
                        f_part = f_retract if f_retract else (mp.group(3) or "")
                        cmt = mp.group(4) or ""
                        out.append(f"{mp.group(1)}{new_e:.5f}{f_part}{cmt}\n")
                    stats["retracts"] += 1
                    continue
                if 0.85 * base_retract <= e_val <= 1.15 * base_retract:
                    if target <= 1e-6:
                        out.append("; [unretract 0.00mm suppressed]\n")
                    else:
                        new_e = e_val * scale
                        f_part = mp.group(3) or ""
                        cmt = mp.group(4) or ""
                        out.append(f"{mp.group(1)}{new_e:.5f}{f_part}{cmt}\n")
                    stats["unretracts"] += 1
                    continue

        out.append(line)

    path.write_text("".join(out), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Scale G1 E retractions per Z band for retraction calibration")
    p.add_argument("--base-h", type=float, required=True)
    p.add_argument("--band-h", type=float, required=True)
    p.add_argument("--base-retract", type=float, default=0.8)
    p.add_argument("--values", required=True, help="Comma-separated retract lengths in mm per band")
    p.add_argument("--retract-speed", type=int, default=None)
    p.add_argument("gcode", type=Path)
    args = p.parse_args(argv)
    vals = [float(x) for x in args.values.split(",") if x.strip()]
    process_gcode(
        args.gcode,
        base_h=args.base_h,
        band_h=args.band_h,
        base_retract=args.base_retract,
        values=vals,
        retract_speed=args.retract_speed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
