"""Filament library management and PrusaSlicer 2.9 preset lookup/writer.

Manages:
- `config/filament_library.yaml`: catalog of user filaments, recommended spool specs,
  real printed hex color, transmission distance, and per-printer calibration results.
- PrusaSlicer 2.9 user presets (`~/Library/Application Support/PrusaSlicer/filament/*.ini`):
  smart lookup (user presets first, then vendor bundles) and safe preset creation/updates
  with automatic backups to `manual/preset_backups/`.
"""
from __future__ import annotations

import datetime as _dt
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from indx import prusa_profiles as P

ROOT = Path(__file__).resolve().parent.parent
LIBRARY_PATH = ROOT / "config" / "filament_library.yaml"
BACKUP_DIR = ROOT / "manual" / "preset_backups"
USER_FILAMENT_DIR = P.PRUSA_DIR / "filament"

# Target printers supported by the filament calibration workflow.
PRINTER_TARGETS: dict[str, dict[str, Any]] = {
    "indx": {
        "family": "INDX",
        "label": "CORE One+ INDX 8T (HF0.4)",
        "printer_preset": "Prusa CORE One INDX 8T HF0.4 nozzle - Home",
        "print_preset": "0.20mm Balanced ★ @COREONEINDX HF0.4",
        "physical_printer": "Indx",
        "nozzle_mm": 0.4,
        "high_flow": True,
        "n_tools": 8,
        "bed_size": (248.0, 205.0),
        "clearance_radius": 75.0,
        "clearance_height": 33.0,
        "preset_suffix": "- INDX",
        "vendor_tags": ("@COREONEINDX HF0.4",),
        "compatible_printers_condition": (
            "printer_model=~/(COREONE_INDX8T|COREONE_INDX4T|COREONEL_INDX8T|COREONEL_INDX4T)/ "
            "and nozzle_diameter[0]==0.4 and nozzle_high_flow[0]"
        ),
        "default_pa": 0.027,
        "default_retract": 0.8,
        "default_mvs": 17.0,
        "default_idle_temp": None,
        "inventory_yaml": ROOT / "config" / "printers" / "indx.yaml",
    },
    "xl-025": {
        "family": "XL",
        "label": "Prusa XL 5T (0.25mm Cryo)",
        "printer_preset": "Original Prusa XL - 5T Input Shaper 0.25 nozzle - Cryo",
        "print_preset": "0.15mm STRUCTURAL @XLIS 0.25",
        "physical_printer": "My Precious",
        "nozzle_mm": 0.25,
        "high_flow": False,
        "n_tools": 5,
        "bed_size": (360.0, 360.0),
        "clearance_radius": 67.0,
        "clearance_height": 21.0,
        "preset_suffix": "@XL - Cryo",
        "vendor_tags": ("@XLIS", "@XL"),
        "compatible_printers_condition": (
            "printer_model=~/(XL|XL2|XL5|XLIS|XL2IS|XL5IS)/ "
            "and nozzle_diameter[0]!=0.8 and nozzle_diameter[0]!=0.6 "
            "and printer_notes!~/.*HF_NOZZLE.*/"
        ),
        "default_pa": 0.10,
        "default_retract": 0.8,
        "default_mvs": 5.0,
        "default_idle_temp": 70,
        "inventory_yaml": ROOT / "config" / "printers" / "xl-025.yaml",
    },
    "xl-04": {
        "family": "XL",
        "label": "Prusa XL 5T (0.4mm Cryo)",
        "printer_preset": "Original Prusa XL - 5T Input Shaper 0.4 nozzle - Cryo",
        "print_preset": "0.20mm STRUCTURAL @XLIS 0.4",
        "physical_printer": "My Precious",
        "nozzle_mm": 0.4,
        "high_flow": False,
        "n_tools": 5,
        "bed_size": (360.0, 360.0),
        "clearance_radius": 67.0,
        "clearance_height": 21.0,
        "preset_suffix": "@XL - Cryo",
        "vendor_tags": ("@XLIS", "@XL"),
        "compatible_printers_condition": (
            "printer_model=~/(XL|XL2|XL5|XLIS|XL2IS|XL5IS)/ "
            "and nozzle_diameter[0]!=0.8 and nozzle_diameter[0]!=0.6 "
            "and printer_notes!~/.*HF_NOZZLE.*/"
        ),
        "default_pa": 0.032,
        "default_retract": 0.8,
        "default_mvs": 12.0,
        "default_idle_temp": 70,
        "inventory_yaml": ROOT / "config" / "printers" / "xl-04.yaml",
    },
}

# BiQu Cryo plate default bed temperatures (°C) by base material.
CRYO_BED_TEMPS: dict[str, int] = {
    "PLA": 35,
    "PETG": 55,
    "PET": 55,
    "PCTG": 55,
    "TPU": 35,
    "FLEX": 35,
    "ABS": 95,
    "ASA": 95,
    "PA": 85,
    "PC": 100,
    "PVA": 35,
}

# Standard density (g/cm³) and drying guidance by base material.
MATERIAL_DEFAULTS: dict[str, dict[str, Any]] = {
    "PLA": {"filament_type": "PLA", "density": 1.24, "drying": "45-50°C for 4-6h", "nozzle": (195, 220)},
    "PETG": {"filament_type": "PETG", "density": 1.27, "drying": "60-65°C for 4-6h", "nozzle": (230, 250)},
    "PCTG": {"filament_type": "PETG", "density": 1.23, "drying": "60-65°C for 4-6h", "nozzle": (245, 265)},
    "ABS": {"filament_type": "ABS", "density": 1.04, "drying": "75-80°C for 4-6h", "nozzle": (240, 260)},
    "ASA": {"filament_type": "ASA", "density": 1.07, "drying": "75-80°C for 4-6h", "nozzle": (245, 265)},
    "TPU": {"filament_type": "FLEX", "density": 1.21, "drying": "50-55°C for 6-8h", "nozzle": (215, 235)},
    "FLEX": {"filament_type": "FLEX", "density": 1.21, "drying": "50-55°C for 6-8h", "nozzle": (215, 235)},
    "PA": {"filament_type": "PA", "density": 1.15, "drying": "80°C for 8-12h", "nozzle": (265, 290)},
    "PC": {"filament_type": "PC", "density": 1.20, "drying": "80°C for 8-12h", "nozzle": (270, 290)},
}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return re.sub(r"-+", "-", s)


def normalize_material(material: str) -> tuple[str, str]:
    """Return (base_material, subtype_token) e.g. ('PLA', 'silk') or ('PETG', '')."""
    up = material.strip().upper()
    subtype = ""
    for kw in ("SILK", "MATTE", "RAPID", "HIGH SPEED", "HS", "WOOD", "CF", "GF", "GLOW", "PLA+", "PLUS", "PRO", "TOUGH"):
        if kw in up:
            subtype = kw.lower().replace(" ", "-")
            break
    for base in ("PETG", "PCTG", "PLA", "ASA", "ABS", "TPU", "FLEX", "PA", "PC", "PVA"):
        if base in up:
            return base, subtype
    return "PLA", subtype


def cryo_bed_temp(material: str) -> int:
    base, _ = normalize_material(material)
    return CRYO_BED_TEMPS.get(base, 35)


def get_printer_target(printer: str) -> dict[str, Any]:
    if printer not in PRINTER_TARGETS:
        raise ValueError(f"Unknown printer {printer!r}; choose from {', '.join(PRINTER_TARGETS)}")
    return PRINTER_TARGETS[printer]


def _norm_brand(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _printer_family_of_preset(name: str, data: dict[str, str]) -> str:
    cond = data.get("compatible_printers_condition", "")
    upper_name = name.upper()
    if "INDX" in upper_name or "COREONE_INDX" in cond or "@COREONEINDX" in upper_name:
        return "INDX"
    if "@XL" in upper_name or " XL" in upper_name or "XLIS" in cond or "XL5" in cond or "printer_notes=~/.*XL" in cond:
        return "XL"
    if "COREONE" in upper_name or "COREONE" in cond:
        return "COREONE"
    return "OTHER"


@dataclass
class PresetMatch:
    name: str
    source: str          # "user" or "vendor"
    family: str          # "INDX", "XL", "COREONE", "OTHER"
    score: int
    reason: str
    filament_type: str
    temperature: str
    bed_temperature: str
    extrusion_multiplier: str
    inherits: str


def find_matching_presets(brand: str, material: str, printer: str = "indx", limit: int = 8) -> list[PresetMatch]:
    """Search user PrusaSlicer 2.9 presets and vendor bundle for the best starting preset.

    Priority:
      1. User preset matching brand + material + target printer family (INDX / XL)
      2. Vendor preset matching brand + material + target printer tag
      3. User preset matching brand + material on another printer (for metadata reference)
      4. Generic vendor preset for material + target printer
    """
    target = get_printer_target(printer)
    target_family = target["family"]
    base_mat, subtype = normalize_material(material)
    ftype = MATERIAL_DEFAULTS.get(base_mat, MATERIAL_DEFAULTS["PLA"])["filament_type"]
    b_norm = _norm_brand(brand)
    matches: list[PresetMatch] = []

    def _score_candidate(name: str, raw: dict[str, str], source: str) -> PresetMatch | None:
        resolved = P.resolve("filament", name) if source == "user" else P.resolve("filament", name)
        cand_ftype = resolved.get("filament_type", "").upper()
        cand_vendor = _norm_brand(resolved.get("filament_vendor", ""))
        name_norm = _norm_brand(name)
        fam = _printer_family_of_preset(name, resolved)

        # Filter out clearly incompatible nozzle variants (e.g., 0.6/0.8/HF on XL non-HF)
        if target_family == "XL" and any(bad in name for bad in (" 0.6", " 0.8", " HF0.", "@XL+")):
            return None
        if target_family == "INDX" and source == "vendor" and "@COREONEINDX HF0.4" not in name:
            return None

        name_brand_hit = bool(b_norm) and (b_norm in name_norm)
        vendor_brand_hit = bool(b_norm) and bool(cand_vendor) and (b_norm in cand_vendor)
        # Handle common brand aliases (eSun / E-Sun, Polymaker / PolyTerra / PolyLite / Panchroma, Overture typo)
        if not name_brand_hit:
            if b_norm in ("polymaker", "polyterra", "polylite", "panchroma") and any(
                a in name_norm for a in ("polyterra", "polylite", "polymaker", "polymax", "panchroma")
            ):
                name_brand_hit = True
            elif b_norm == "esun" and "esun" in name_norm:
                name_brand_hit = True
            elif b_norm == "overture" and "overature" in name_norm:
                name_brand_hit = True

        brand_hit = name_brand_hit or vendor_brand_hit
        mat_hit = cand_ftype == ftype or base_mat.lower() in name.lower()
        is_generic = name.lower().startswith("generic ")

        if not brand_hit and not is_generic:
            return None
        if not mat_hit:
            return None

        score = 0
        reasons = []
        if source == "user":
            score += 40
            reasons.append("user preset")
        else:
            reasons.append("vendor preset")

        if name_brand_hit:
            score += 60
            reasons.append(f"brand match ({brand})")
        elif vendor_brand_hit:
            score += 30
            reasons.append(f"vendor field ({resolved.get('filament_vendor')})")
        elif is_generic:
            score += 10
            reasons.append("generic fallback")

        if fam == target_family:
            score += 35
            reasons.append(f"{target_family} compatible")
        else:
            score -= 20
            reasons.append(f"other printer ({fam})")

        if subtype and subtype.replace("-", "") in name_norm:
            score += 20
            reasons.append(f"subtype ({subtype})")
        elif subtype != "silk" and "silk" in name.lower():
            score -= 18
        elif not subtype and any(s in name.lower() for s in ("wood", "cf", "gf")):
            score -= 15

        # Prefer Cryo / tuned presets on XL
        if target_family == "XL" and source == "user":
            if any(k in name.lower() for k in ("cryo", "lower", "reduced wiping")):
                score += 8
                reasons.append("Cryo-tuned")

        # Prefer @XLIS over @XL for vendor XL presets
        if target_family == "XL" and source == "vendor":
            if "@XLIS" in name:
                score += 6
            elif "@XL" in name:
                score += 3

        return PresetMatch(
            name=name,
            source=source,
            family=fam,
            score=score,
            reason=", ".join(reasons),
            filament_type=cand_ftype or ftype,
            temperature=resolved.get("temperature", ""),
            bed_temperature=resolved.get("bed_temperature", ""),
            extrusion_multiplier=resolved.get("extrusion_multiplier", "1"),
            inherits=raw.get("inherits", ""),
        )

    # 1. Scan user presets in PrusaSlicer 2.9
    if USER_FILAMENT_DIR.exists():
        for ini in sorted(USER_FILAMENT_DIR.glob("*.ini")):
            name = ini.stem
            raw = P._parse_ini(ini.read_text(encoding="utf-8", errors="ignore"))
            try:
                m = _score_candidate(name, raw, "user")
            except Exception:
                continue
            if m is not None:
                matches.append(m)

    # 2. Scan vendor presets in PrusaSlicer 2.9
    for (kind, name), raw in P._vendor_sections().items():
        if kind != "filament":
            continue
        if name.startswith("*") or name.endswith("*"):
            continue
        if not any(tag in name for tag in target["vendor_tags"]):
            continue
        try:
            m = _score_candidate(name, raw, "vendor")
        except Exception:
            continue
        if m is not None:
            matches.append(m)

    matches.sort(key=lambda m: (-m.score, m.name))
    return matches[:limit]


def choose_base_preset(brand: str, material: str, printer: str) -> tuple[str, str, dict[str, str]]:
    """Return (base_preset_name, source, extra_brand_metadata) guaranteed compatible with `printer`.

    If the brand has a user preset on *another* printer (e.g. XL) but not yet on INDX,
    picks the best compatible INDX base preset and carries over brand metadata (cost, density, spool weight).
    """
    target = get_printer_target(printer)
    target_family = target["family"]
    matches = find_matching_presets(brand, material, printer, limit=15)

    same_fam = [m for m in matches if m.family == target_family]
    other_user = [m for m in matches if m.source == "user" and m.family != target_family and "brand match" in m.reason]

    extra_meta: dict[str, str] = {}
    if not (same_fam and same_fam[0].source == "user") and other_user:
        # Prefer XL/INDX user presets over legacy OTHER presets when borrowing brand metadata
        other_user.sort(key=lambda m: (0 if m.family in ("INDX", "XL") else 1, -m.score))
        other_resolved = P.resolve("filament", other_user[0].name)
        for k in ("filament_cost", "filament_density", "filament_spool_weight", "filament_vendor"):
            val = other_resolved.get(k, "").strip()
            if val and val not in ("0", "0.0", "(Unknown)", "Generic"):
                extra_meta[k] = val

    if same_fam:
        best = same_fam[0]
        return best.name, best.source, extra_meta

    # Guaranteed Generic vendor fallback
    base_mat, subtype = normalize_material(material)
    ftype = MATERIAL_DEFAULTS.get(base_mat, MATERIAL_DEFAULTS["PLA"])["filament_type"]
    secs = P._vendor_sections()
    candidates = []
    if target_family == "INDX":
        if subtype == "silk":
            candidates.append("Generic PLA Silk @COREONEINDX HF0.4")
        candidates.append(f"Generic {ftype} @COREONEINDX HF0.4")
        candidates.append("Generic PLA @COREONEINDX HF0.4")
    else:
        if subtype == "silk":
            candidates.append("Generic PLA Silk @XLIS")
        candidates.extend([f"Generic {ftype} @XLIS", f"Generic {ftype} @XL", "Generic PLA @XLIS", "Generic PLA @XL"])

    for c in candidates:
        if ("filament", c) in secs:
            return c, "vendor", extra_meta
    raise RuntimeError(f"Could not locate any compatible base filament preset for {material} on {printer}")


def update_pa_in_start_gcode(start_gcode: str, pa: float, printer: str) -> str:
    """Surgically update the M572 Pressure Advance value inside PrusaSlicer start_filament_gcode.

    Preserves quotes, `M573 R` on INDX, and per-nozzle conditional blocks (`0.25` vs `0.4`) on XL.
    """
    target = get_printer_target(printer)
    nozzle = target["nozzle_mm"]
    pa_str = f"{pa:.4f}".rstrip("0").rstrip(".")
    if pa_str in ("", "-0"):
        pa_str = "0"

    raw = start_gcode.strip()
    quoted = raw.startswith('"') and raw.endswith('"')
    body = raw[1:-1] if quoted else raw

    # Case 1: XL conditional M572 block with nozzle_diameter[...] == 0.4 / 0.25 ... {endif}
    m572_block = re.search(r"(M572\s+S\{.*?\{endif\})", body)
    if m572_block:
        blk = m572_block.group(1)
        noz_pat = rf"(nozzle_diameter\[[^\]]+\]=={re.escape(str(nozzle))}\}})([0-9.]+)"
        if re.search(noz_pat, blk):
            new_blk = re.sub(noz_pat, rf"\g<1>{pa_str}", blk, count=1)
            body = body[:m572_block.start(1)] + new_blk + body[m572_block.end(1):]
            return f'"{body}"' if quoted else body

    # Case 2: Simple M572 S<num> (INDX style: "M572 S0.027 ; Pressure advance\nM573 R")
    if re.search(r"M572\s+S[0-9.]+", body):
        body = re.sub(r"(M572\s+S)[0-9.]+", rf"\g<1>{pa_str}", body, count=1)
        return f'"{body}"' if quoted else body

    # Case 3: No M572 present yet — prepend cleanly
    prefix = f"M572 S{pa_str} ; Pressure advance"
    body = f"{prefix}\\n{body}" if body else prefix
    return f'"{body}"' if quoted else body


def extract_pa_from_start_gcode(start_gcode: str, printer: str) -> float | None:
    target = get_printer_target(printer)
    nozzle = target["nozzle_mm"]
    m572_block = re.search(r"M572\s+S(\{.*?\{endif\})", start_gcode)
    if m572_block:
        m = re.search(rf"nozzle_diameter\[[^\]]+\]=={re.escape(str(nozzle))}\}}([0-9.]+)", m572_block.group(1))
        if m:
            return float(m.group(1))
    m = re.search(r"M572\s+S([0-9.]+)", start_gcode)
    return float(m.group(1)) if m else None


def suggest_preset_name(brand: str, material: str, printer: str, color_name: str | None = None,
                        per_color: bool = False) -> str:
    """Return a clean PrusaSlicer 2.9 preset filename stem matching the user's naming convention."""
    target = get_printer_target(printer)
    parts = [brand.strip(), material.strip()]
    if per_color and color_name:
        parts.append(color_name.strip())
    base = " ".join(parts)
    if target["family"] == "INDX":
        return f"{base} - INDX"
    return f"{base} @XL - Cryo"


def _resolve_inherits_root(base_preset: str, base_source: str) -> str:
    """For PrusaSlicer 2.9 `.ini`, `inherits` should point to a vendor preset (not another user preset)."""
    if base_source == "vendor":
        return base_preset
    user_ini = USER_FILAMENT_DIR / f"{base_preset}.ini"
    if user_ini.exists():
        raw = P._parse_ini(user_ini.read_text(encoding="utf-8", errors="ignore"))
        inh = raw.get("inherits", "").strip().strip('"')
        if inh:
            return inh
    return base_preset


def write_prusaslicer_preset(
    preset_name: str,
    base_preset: str,
    base_source: str,
    printer: str,
    updates: dict[str, Any],
    *,
    pressure_advance: float | None = None,
    backup: bool = True,
) -> Path:
    """Write a clean PrusaSlicer 2.9 filament preset `.ini` and verify it resolves."""
    target = get_printer_target(printer)
    resolved = P.resolve("filament", base_preset)

    # Start from a complete set of keys (matching PrusaSlicer's own saved filament .ini files)
    data = dict(resolved)
    data["inherits"] = _resolve_inherits_root(base_preset, base_source)
    data["compatible_printers"] = ""
    data["compatible_printers_condition"] = target["compatible_printers_condition"]
    data["compatible_prints"] = ""
    data["compatible_prints_condition"] = ""
    data["filament_settings_id"] = ""

    for k, v in updates.items():
        if v is None:
            continue
        if isinstance(v, bool):
            data[k] = "1" if v else "0"
        elif isinstance(v, float):
            data[k] = f"{v:.4f}".rstrip("0").rstrip(".") or "0"
        else:
            data[k] = str(v)

    if pressure_advance is not None:
        sg = data.get("start_filament_gcode", '""')
        data["start_filament_gcode"] = update_pa_in_start_gcode(sg, pressure_advance, printer)

    # Ensure string fields that PrusaSlicer expects quoted stay quoted
    for qk in ("start_filament_gcode", "end_filament_gcode", "filament_notes",
               "filament_ramming_parameters", "custom_parameters_filament"):
        val = data.get(qk, "")
        if val == "":
            data[qk] = '""'
        elif not (val.startswith('"') and val.endswith('"')):
            esc = val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            data[qk] = f'"{esc}"'

    USER_FILAMENT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = USER_FILAMENT_DIR / f"{preset_name}.ini"

    if backup and out_path.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(out_path, BACKUP_DIR / f"{ts}-{preset_name}.ini")

    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d at %H:%M:%S UTC")
    lines = [f"# generated by PrusaSlicer 2.9.7 (filament-cal) on {stamp}"]
    for k in sorted(data.keys()):
        lines.append(f"{k} = {data[k]}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Verify the written preset resolves cleanly through prusa_profiles
    check = P.resolve("filament", preset_name)
    if "temperature" not in check:
        raise RuntimeError(f"Written preset {preset_name!r} failed validation (missing temperature)")
    return out_path


# ---------- Filament Library YAML (`config/filament_library.yaml`) ----------

def load_library(path: Path | None = None) -> dict[str, Any]:
    target = path or LIBRARY_PATH
    if not target.exists():
        return {"version": 1, "filaments": {}}
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    data.setdefault("version", 1)
    data.setdefault("filaments", {})
    return data


def save_library(data: dict[str, Any], path: Path | None = None) -> Path:
    target = path or LIBRARY_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Calibrated filament library (managed by calibrate-filament skill & tools/filament_cal.py).\n"
        "# Tracks spool specs, real measured colors, transmission distances, and per-printer\n"
        "# PrusaSlicer 2.9 tuned presets.\n\n"
    )
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    target.write_text(header + body, encoding="utf-8")
    return target


def register_filament(
    *,
    brand: str,
    material: str,
    color_name: str,
    printer: str,
    nozzle_min: int,
    nozzle_max: int,
    bed_min: int | None = None,
    bed_max: int | None = None,
    color_hex: str | None = None,
    cost_per_kg: float | None = None,
    spool_weight_g: float | None = None,
    density: float | None = None,
    diameter_mm: float = 1.75,
    abrasive: bool = False,
    preset_name: str | None = None,
    base_preset: str | None = None,
    per_color_preset: bool = False,
    bed_temp_override: int | None = None,
    notes: str = "",
    write_preset: bool = True,
) -> tuple[str, dict[str, Any], Path | None]:
    """Register (or update) a filament in `config/filament_library.yaml` and create its starting 2.9 preset."""
    target = get_printer_target(printer)
    base_mat, _ = normalize_material(material)
    mat_def = MATERIAL_DEFAULTS.get(base_mat, MATERIAL_DEFAULTS["PLA"])

    fid = slugify(f"{brand}-{material}-{color_name}")
    lib = load_library()

    if base_preset:
        user_ini = USER_FILAMENT_DIR / f"{base_preset}.ini"
        base_source = "user" if user_ini.exists() else "vendor"
        extra_meta: dict[str, str] = {}
    else:
        base_preset, base_source, extra_meta = choose_base_preset(brand, material, printer)

    resolved_base = P.resolve("filament", base_preset)

    if not preset_name:
        preset_name = suggest_preset_name(brand, material, printer, color_name=color_name, per_color=per_color_preset)

    # Determine starting temperatures:
    # - If base preset is an already-tuned user preset for the same brand & printer, respect its temp
    #   when it falls inside [nozzle_min, nozzle_max]; otherwise start near midpoint.
    mid_temp = int(round((nozzle_min + nozzle_max) / 2.0 / 5.0) * 5)
    base_temp = int(float(resolved_base.get("temperature", mid_temp)))
    if base_source == "user" and nozzle_min <= base_temp <= nozzle_max:
        start_temp = base_temp
    else:
        start_temp = mid_temp
    first_layer_temp = min(nozzle_max, max(start_temp + 5, min(start_temp + 10, nozzle_max)))

    bed_t = bed_temp_override if bed_temp_override is not None else cryo_bed_temp(material)
    em = float(resolved_base.get("extrusion_multiplier", 1.0))
    pa = extract_pa_from_start_gcode(resolved_base.get("start_filament_gcode", ""), printer)
    if pa is None:
        pa = target["default_pa"]
    mvs = float(resolved_base.get("filament_max_volumetric_speed", target["default_mvs"]))
    retract_raw = resolved_base.get("filament_retract_length", "nil")
    retract_len = target["default_retract"] if retract_raw in ("nil", "") else float(retract_raw)

    eff_cost = cost_per_kg if cost_per_kg is not None else float(
        extra_meta.get("filament_cost") or resolved_base.get("filament_cost", 20)
    )
    eff_density = density if density is not None else float(
        extra_meta.get("filament_density") or resolved_base.get("filament_density", mat_def["density"])
    )
    eff_spool_wt = spool_weight_g if spool_weight_g is not None else float(
        extra_meta.get("filament_spool_weight") or resolved_base.get("filament_spool_weight", 0)
    )

    hex_clean = None
    if color_hex:
        h = color_hex.strip().lstrip("#").upper()
        if re.fullmatch(r"[0-9A-F]{6}", h):
            hex_clean = f"#{h}"

    entry = lib["filaments"].get(fid, {})
    now_iso = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    entry.update({
        "brand": brand.strip(),
        "material": material.strip(),
        "base_material": base_mat,
        "color_name": color_name.strip(),
        "color_hex": hex_clean or entry.get("color_hex"),
        "color_measured": entry.get("color_measured", False),
        "recommended": {
            "nozzle_min_c": int(nozzle_min),
            "nozzle_max_c": int(nozzle_max),
            "bed_min_c": int(bed_min) if bed_min is not None else bed_t,
            "bed_max_c": int(bed_max) if bed_max is not None else max(bed_t, 60 if base_mat == "PLA" else bed_t + 15),
        },
        "physical": {
            "diameter_mm": round(float(diameter_mm), 3),
            "density_g_cm3": round(float(eff_density), 3),
            "cost_per_kg": round(float(eff_cost), 2),
            "spool_weight_g": round(float(eff_spool_wt), 1),
            "abrasive": bool(abrasive),
            "drying": entry.get("physical", {}).get("drying", mat_def["drying"]),
            "transmission_distance_mm": entry.get("physical", {}).get("transmission_distance_mm"),
        },
        "notes": notes or entry.get("notes", ""),
        "updated_at": now_iso,
    })
    entry.setdefault("created_at", now_iso)
    cals = entry.setdefault("calibrations", {})
    cal_rec = {
        "preset_name": preset_name,
        "base_preset": base_preset,
        "base_source": base_source,
        "status": "draft",
        "tuned": {
            "temperature": start_temp,
            "first_layer_temperature": first_layer_temp,
            "bed_temperature": bed_t,
            "first_layer_bed_temperature": bed_t,
            "extrusion_multiplier": round(em, 4),
            "pressure_advance": round(pa, 4),
            "retract_length": round(retract_len, 2),
            "retract_speed": None,
            "max_volumetric_speed": round(mvs, 1),
            "idle_temperature": target["default_idle_temp"],
        },
        "history": cals.get(printer, {}).get("history", []) + [
            {"at": now_iso, "event": "init", "detail": f"Bootstrapped from {base_preset} ({base_source})"}
        ],
    }
    cals[printer] = cal_rec
    lib["filaments"][fid] = entry
    save_library(lib)

    preset_path = None
    if write_preset:
        updates = {
            "temperature": start_temp,
            "first_layer_temperature": first_layer_temp,
            "bed_temperature": bed_t,
            "first_layer_bed_temperature": bed_t,
            "extrusion_multiplier": round(em, 4),
            "filament_max_volumetric_speed": round(mvs, 1),
            "filament_vendor": brand.strip(),
            "filament_type": mat_def["filament_type"],
            "filament_cost": round(eff_cost, 2),
            "filament_density": round(eff_density, 3),
            "filament_diameter": round(float(diameter_mm), 3),
            "filament_spool_weight": round(eff_spool_wt, 1),
            "filament_abrasive": bool(abrasive),
        }
        if hex_clean:
            updates["filament_colour"] = hex_clean
        if target["default_idle_temp"] is not None:
            updates["idle_temperature"] = target["default_idle_temp"]
        preset_path = write_prusaslicer_preset(
            preset_name, base_preset, base_source, printer, updates, pressure_advance=pa
        )

    return fid, entry, preset_path


def apply_calibration(
    fid: str,
    printer: str,
    *,
    temperature: int | None = None,
    first_layer_temperature: int | None = None,
    bed_temperature: int | None = None,
    extrusion_multiplier: float | None = None,
    pressure_advance: float | None = None,
    retract_length: float | None = None,
    retract_speed: int | None = None,
    max_volumetric_speed: float | None = None,
    idle_temperature: int | None = None,
    color_hex: str | None = None,
    transmission_distance_mm: float | None = None,
    status: str | None = None,
    note: str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Apply measured calibration values to both `config/filament_library.yaml` and the 2.9 `.ini` preset."""
    lib = load_library()
    if fid not in lib["filaments"]:
        raise KeyError(f"Filament {fid!r} not found in {LIBRARY_PATH}")
    entry = lib["filaments"][fid]
    if printer not in entry.get("calibrations", {}):
        raise KeyError(f"Filament {fid!r} has no calibration record for printer {printer!r}")

    cal = entry["calibrations"][printer]
    tuned = cal["tuned"]
    changes = []

    def _set(key: str, val: Any) -> None:
        if val is not None:
            old = tuned.get(key)
            tuned[key] = val
            changes.append(f"{key}: {old} -> {val}")

    _set("temperature", temperature)
    _set("first_layer_temperature", first_layer_temperature)
    if bed_temperature is not None:
        _set("bed_temperature", bed_temperature)
        _set("first_layer_bed_temperature", bed_temperature)
    _set("extrusion_multiplier", round(extrusion_multiplier, 4) if extrusion_multiplier is not None else None)
    _set("pressure_advance", round(pressure_advance, 4) if pressure_advance is not None else None)
    _set("retract_length", round(retract_length, 2) if retract_length is not None else None)
    _set("retract_speed", retract_speed)
    _set("max_volumetric_speed", round(max_volumetric_speed, 1) if max_volumetric_speed is not None else None)
    _set("idle_temperature", idle_temperature)

    if color_hex:
        h = "#" + color_hex.strip().lstrip("#").upper()
        entry["color_hex"] = h
        entry["color_measured"] = True
        changes.append(f"color_hex: {h} (measured)")
    if transmission_distance_mm is not None:
        entry["physical"]["transmission_distance_mm"] = round(float(transmission_distance_mm), 2)
        changes.append(f"TD: {transmission_distance_mm:.2f} mm")
    if status:
        cal["status"] = status
    elif cal.get("status") == "draft" and changes:
        cal["status"] = "in_progress"

    now_iso = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    detail = "; ".join(changes) + (f" | {note}" if note else "")
    cal.setdefault("history", []).append({"at": now_iso, "event": "apply", "detail": detail or "update"})
    if note:
        entry["notes"] = (entry.get("notes", "").rstrip() + ("\n" if entry.get("notes") else "") + f"[{now_iso} {printer}] {note}").strip()
    entry["updated_at"] = now_iso

    preset_name = cal["preset_name"]
    existing_ini = USER_FILAMENT_DIR / f"{preset_name}.ini"
    base_for_write = preset_name if existing_ini.exists() else cal["base_preset"]
    base_src = "user" if existing_ini.exists() else cal["base_source"]

    updates: dict[str, Any] = {
        "temperature": tuned["temperature"],
        "first_layer_temperature": tuned["first_layer_temperature"],
        "bed_temperature": tuned["bed_temperature"],
        "first_layer_bed_temperature": tuned["first_layer_bed_temperature"],
        "extrusion_multiplier": tuned["extrusion_multiplier"],
        "filament_max_volumetric_speed": tuned["max_volumetric_speed"],
        "filament_vendor": entry["brand"],
    }
    if tuned.get("retract_length") is not None:
        updates["filament_retract_length"] = tuned["retract_length"]
    if tuned.get("retract_speed") is not None:
        updates["filament_retract_speed"] = tuned["retract_speed"]
    if tuned.get("idle_temperature") is not None:
        updates["idle_temperature"] = tuned["idle_temperature"]
    if entry.get("color_hex"):
        updates["filament_colour"] = entry["color_hex"]

    preset_path = write_prusaslicer_preset(
        preset_name,
        base_for_write,
        base_src,
        printer,
        updates,
        pressure_advance=tuned.get("pressure_advance"),
    )
    save_library(lib)
    return entry, preset_path


def assign_filament_to_slot(fid: str, printer: str, slot: int) -> Path:
    """Update a slot in `config/printers/<printer>.yaml` with the filament's preset and color."""
    target = get_printer_target(printer)
    inv_path: Path = target["inventory_yaml"]
    if not inv_path.exists():
        raise FileNotFoundError(f"Printer inventory file does not exist: {inv_path}")
    if not (1 <= slot <= target["n_tools"]):
        raise ValueError(f"Slot {slot} out of range 1..{target['n_tools']} for {printer}")

    lib = load_library()
    entry = lib["filaments"][fid]
    cal = entry["calibrations"][printer]
    preset_name = cal["preset_name"]
    display_name = f"{entry['color_name']} {entry['base_material']}"
    color_hex = entry.get("color_hex") or "#808080"

    text = inv_path.read_text(encoding="utf-8")
    new_line = f'  {slot}: {{ name: "{display_name}", color: "{color_hex}", preset: "{preset_name}", loaded: true }}'
    pat = re.compile(rf"^\s*{slot}:\s*\{{.*?\}}\s*$", re.MULTILINE)
    if pat.search(text):
        text = pat.sub(new_line, text, count=1)
    else:
        text = text.rstrip() + "\n" + new_line + "\n"
    inv_path.write_text(text, encoding="utf-8")
    return inv_path
