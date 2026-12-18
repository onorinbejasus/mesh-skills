"""Resolve PrusaSlicer presets (vendor bundle + user presets) into one flat config.

The PrusaSlicer CLI does not follow `inherits`, so a user preset like
"Prusa CORE One INDX 8T HF0.4 nozzle - Home" must be flattened against the
vendor bundle before the CLI can slice with it.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PRUSA_DIR = Path.home() / "Library/Application Support/PrusaSlicer"
DROP_KEYS = {"inherits", "renamed_from", "alias"}
# Filament keys that are scalars, not per-extruder vectors.
FILAMENT_SCALAR_KEYS = {
    "compatible_printers", "compatible_printers_condition",
    "compatible_prints", "compatible_prints_condition",
}

_SECTION = re.compile(r"^\[(\w+):(.+)\]\s*$")
STRING_VECTOR_KEYS = {"filament_type", "filament_vendor", "filament_colour",
                      "filament_settings_id", "filament_notes",
                      "start_filament_gcode", "end_filament_gcode",
                      "filament_ramming_parameters"}


def _parse_ini(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if not line or line.startswith(("#", ";")) or "=" not in line:
            continue                          # ";" lines are settings the user commented out
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


@lru_cache(maxsize=None)
def _vendor_sections() -> dict[tuple[str, str], dict[str, str]]:
    sections: dict[tuple[str, str], dict[str, str]] = {}
    for ini in sorted((PRUSA_DIR / "vendor").glob("*.ini")):
        cur = None
        for line in ini.read_text(encoding="utf-8").splitlines():
            m = _SECTION.match(line)
            if m:
                cur = sections.setdefault((m.group(1), m.group(2)), {})
                continue
            if cur is None or not line or line.startswith(("#", ";")) or "=" not in line:
                continue
            k, _, v = line.partition("=")
            cur[k.strip()] = v.strip()
    return sections


def _lookup(kind: str, name: str) -> dict[str, str]:
    user = PRUSA_DIR / kind / f"{name}.ini"
    if user.exists():
        return _parse_ini(user.read_text(encoding="utf-8"))
    sec = _vendor_sections().get((kind, name))
    if sec is None:
        raise KeyError(f"No {kind} preset named {name!r} (user or vendor)")
    return sec


def resolve(kind: str, name: str, _depth: int = 0) -> dict[str, str]:
    """Return the fully inherited key/value map for a preset."""
    if _depth > 20:
        raise RuntimeError(f"inherits loop at {kind}:{name}")
    raw = _lookup(kind, name)
    merged: dict[str, str] = {}
    parents = [p.strip().strip('"') for p in raw.get("inherits", "").split(";") if p.strip()]
    for parent in parents:
        merged.update(resolve(kind, parent, _depth + 1))
    merged.update({k: v for k, v in raw.items()})
    return {k: v for k, v in merged.items() if k not in DROP_KEYS}


def _user_inherits(kind: str, name: str) -> str:
    """Return the raw `inherits` parent of a user preset (empty for system presets)."""
    user = PRUSA_DIR / kind / f"{name}.ini"
    if not user.exists():
        return ""
    raw = _parse_ini(user.read_text(encoding="utf-8"))
    return raw.get("inherits", "").strip().strip('"')


def _quote_cummulative(vals: list[str]) -> str:
    parts = []
    for v in vals:
        v = v.strip()
        if v:
            parts.append('"' + v.replace('\\', '\\\\').replace('"', '\\"') + '"')
        else:
            parts.append("")
    return ";".join(parts)


def build_config(printer: str, print_preset: str, filaments: list[str],
                 filament_colours: list[str], overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Combine printer + print + one filament per toolhead into a flat config."""
    cfg: dict[str, str] = {}
    print_cfg = resolve("print", print_preset)
    printer_cfg = resolve("printer", printer)
    cfg.update(print_cfg)
    cfg.update(printer_cfg)

    fil = [resolve("filament", f) for f in filaments]
    keys = sorted(set().union(*fil))
    for k in keys:
        if k in FILAMENT_SCALAR_KEYS:
            continue
        fallback = next((f[k] for f in fil if k in f), "")
        vals = []
        for f in fil:
            v = f.get(k, fallback)
            # Each filament preset holds a single value for a vector option.
            vals.append(v)
        # Always one value per extruder, as PrusaSlicer itself saves them. 2.9 pads a single value
        # out, but 3.0 converting a 2.x project aborts on a short enum vector (cooling_slowdown_logic).
        # String vectors are joined with ";", everything else (numbers, bools, enums) with ",".
        is_string = k in STRING_VECTOR_KEYS or any(v.startswith(('"', "#")) for v in vals)
        cfg[k] = (";" if is_string else ",").join(vals)

    # Preserve PrusaSlicer's cumulative inheritance & compatibility vectors so opening a
    # generated 3MF keeps the printer's vendor (PrusaResearch) and shows all compatible
    # system & user filament/print presets instead of hiding them as incompatible.
    for k in FILAMENT_SCALAR_KEYS:
        cfg.pop(k, None)
    cfg["inherits_cummulative"] = _quote_cummulative(
        [_user_inherits("print", print_preset)]
        + [_user_inherits("filament", f) for f in filaments]
        + [_user_inherits("printer", printer)]
    )
    cfg["compatible_printers_condition_cummulative"] = _quote_cummulative(
        [print_cfg.get("compatible_printers_condition", "")]
        + [f.get("compatible_printers_condition", "") for f in fil]
    )

    cfg["filament_colour"] = ";".join(filament_colours)
    cfg["extruder_colour"] = ";".join(filament_colours)
    cfg["print_settings_id"] = print_preset
    cfg["printer_settings_id"] = printer
    cfg["filament_settings_id"] = ";".join(f'"{f}"' for f in filaments)
    if overrides:
        cfg.update(overrides)
    return cfg


@lru_cache(maxsize=None)
def filament_keys() -> frozenset[str]:
    """Options that live in filament presets: PrusaSlicer stores one value per extruder for each."""
    keys = {k for (kind, _), sec in _vendor_sections().items() if kind == "filament" for k in sec}
    return frozenset(keys - FILAMENT_SCALAR_KEYS - DROP_KEYS)


_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')


def _split_semicolon(v: str) -> list[str]:
    """Split a PrusaSlicer semicolon vector without breaking on semicolons inside double quotes."""
    parts, buf, in_q, esc = [], [], False, False
    for ch in v:
        if esc:
            buf.append(ch); esc = False
        elif ch == "\\" and in_q:
            buf.append(ch); esc = True
        elif ch == '"':
            buf.append(ch); in_q = not in_q
        elif ch == ";" and not in_q:
            parts.append("".join(buf)); buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def per_tool(cfg: dict[str, str]) -> dict[str, str]:
    """Normalize a flat config the way PrusaSlicer saves one: every filament option holds one value per
    extruder, and keys that came from commented-out preset lines ("; perimeters", "external perimeter_speed")
    are dropped. PrusaSlicer 2.9 pads a single value itself; 3.0 converting a 2.x project aborts on a short
    enum vector (cooling_slowdown_logic), so projects must carry the full lists."""
    out = {k: v for k, v in cfg.items() if k and not k.startswith(";") and " " not in k}
    if "nozzle_diameter" not in out:
        return out
    n = len(out["nozzle_diameter"].split(","))
    for k in filament_keys() & out.keys():
        v = out[k]
        if v.startswith('"') or k in STRING_VECTOR_KEYS or v.startswith("#"):
            items, sep = _split_semicolon(v), ";"
        else:
            items, sep = v.split(","), ","
        if len(items) == 1 and n > 1:
            out[k] = sep.join([items[0]] * n)
    return out


def config_text(cfg: dict[str, str]) -> str:
    """The Metadata/Slic3r_PE.config body of a 3MF project."""
    return ("; generated by PrusaSlicer 2.9.7 (meshy-indx-pipeline)\n\n"
            + "".join(f"; {k} = {v}\n" for k, v in sorted(per_tool(cfg).items())))


def write_ini(cfg: dict[str, str], path: Path) -> Path:
    path.write_text("".join(f"{k} = {v}\n" for k, v in sorted(per_tool(cfg).items())), encoding="utf-8")
    return path
