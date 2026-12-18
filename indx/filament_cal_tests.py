"""Parametric calibration 3MF test-print generators for PrusaSlicer 2.9.

Generates ready-to-open, ready-to-slice `.3mf` projects (never uploads to or starts a printer)
for tuning filaments on CORE One+ INDX (HF0.4) and Prusa XL (0.25 / 0.4 Cryo):

  - temp      : Temperature tower (bridge, 45°/60° overhangs, stringing cone, embossed temps, M104)
  - flow      : Ellis-style multi-patch flow plate (sequential printing + M221 per object)
  - flow-cube : Single-wall hollow caliper cube (1 perimeter, 0% infill, 0 top layers)
  - pa        : Pressure Advance corner tower (sharp 90°/60° corners, M572 per height)
  - retract   : Dual-post stringing/retraction tower (firmware retraction G10/G11 + M207 per height)
  - mvs       : Max Volumetric Speed tower (native PrusaSlicer height-range speed modifiers)
  - swatch    : Color & opacity (Transmission Distance) stepped swatch chip
"""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

import numpy as np
import trimesh

from indx import filament_catalog as FC
from indx import prusa_profiles as P

PRUSASLICER = Path("/Applications/Original Prusa Drivers/PrusaSlicer.app/Contents/MacOS/PrusaSlicer")

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"""

RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""

# 3x5 pixel bitmap font for crisp embossed labels on calibration prints.
_FONT_3X5: dict[str, list[str]] = {
    "0": ["111", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"],
    "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"],
    "7": ["111", "001", "001", "010", "010"],
    "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "111"],
    "+": ["000", "010", "111", "010", "000"],
    "-": ["000", "000", "111", "000", "000"],
    ".": ["000", "000", "000", "000", "010"],
    "C": ["111", "100", "100", "100", "111"],
}


def _xattr(s: str) -> str:
    return _xml_escape(str(s), {'"': "&quot;", "'": "&apos;"})


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    ext = [x1 - x0, y1 - y0, z1 - z0]
    m = trimesh.creation.box(extents=ext)
    m.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return m


def _prism_xy(poly_xy: list[tuple[float, float]], z0: float, z1: float) -> trimesh.Trimesh:
    """Build a watertight vertical prism from a CCW 2D polygon `poly_xy` from `z0` to `z1`."""
    pts = np.asarray(poly_xy, dtype=float)
    n = len(pts)
    # Ensure CCW winding
    area = 0.5 * sum(pts[i, 0] * pts[(i + 1) % n, 1] - pts[(i + 1) % n, 0] * pts[i, 1] for i in range(n))
    if area < 0:
        pts = pts[::-1]
    cx, cy = pts.mean(axis=0)
    verts = []
    for x, y in pts:
        verts.append([x, y, z0])
    for x, y in pts:
        verts.append([x, y, z1])
    c_bot = len(verts)
    verts.append([cx, cy, z0])
    c_top = len(verts)
    verts.append([cx, cy, z1])

    faces = []
    for i in range(n):
        j = (i + 1) % n
        # Side quad (outward CCW)
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        # Bottom cap (downward normal)
        faces.append([c_bot, j, i])
        # Top cap (upward normal)
        faces.append([c_top, n + i, n + j])
    return trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=False)


def _emboss_front_text(text: str, cx: float, y_front: float, z_center: float,
                       pixel: float = 0.7, depth: float = 0.45) -> list[trimesh.Trimesh]:
    """Create small raised pixel boxes protruding in -Y on the front face of a tower."""
    chars = [c for c in text if c in _FONT_3X5]
    if not chars:
        return []
    total_w = len(chars) * 4 - 1
    x_start = cx - 0.5 * total_w * pixel
    z_top = z_center + 2.5 * pixel
    parts: list[trimesh.Trimesh] = []
    for ci, ch in enumerate(chars):
        bmp = _FONT_3X5[ch]
        for row_i, row in enumerate(bmp):
            for col_i, bit in enumerate(row):
                if bit == "1":
                    x0 = x_start + (ci * 4 + col_i) * pixel
                    z1 = z_top - row_i * pixel
                    parts.append(_box(x0, x0 + pixel * 0.96, y_front - depth, y_front + 0.15, z1 - pixel * 0.96, z1))
    return parts


def _emboss_top_text(text: str, cx: float, cy: float, z_top: float,
                     pixel: float = 0.85, height: float = 0.45) -> list[trimesh.Trimesh]:
    """Create crisp raised pixel boxes on a horizontal top face (+Z)."""
    chars = [c for c in text if c in _FONT_3X5]
    if not chars:
        return []
    total_w = len(chars) * 4 - 1
    x_start = cx - 0.5 * total_w * pixel
    y_top = cy + 2.5 * pixel
    parts: list[trimesh.Trimesh] = []
    for ci, ch in enumerate(chars):
        bmp = _FONT_3X5[ch]
        for row_i, row in enumerate(bmp):
            for col_i, bit in enumerate(row):
                if bit == "1":
                    x0 = x_start + (ci * 4 + col_i) * pixel
                    y1 = y_top - row_i * pixel
                    parts.append(_box(x0, x0 + pixel * 0.95, y1 - pixel * 0.95, y1, z_top - 0.1, z_top + height))
    return parts


def _concat(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    m = trimesh.util.concatenate(meshes)
    m.vertices[:, 2] -= m.vertices[:, 2].min()
    return m


# ---------- Procedural calibration meshes ----------

def build_temp_tower_mesh(temps: list[int], floor_h: float = 8.0, base_h: float = 1.2) -> trimesh.Trimesh:
    """Multi-story temperature tower: base plate + N floors with bridge, 45°/60° overhang wing,
    stringing cone, and embossed temperature label on the front face."""
    parts: list[trimesh.Trimesh] = []
    # Base plate: X in [-20, 20], Y in [-6, 6]
    parts.append(_box(-20.0, 20.0, -6.0, 6.0, 0.0, base_h))

    for i, temp in enumerate(temps):
        z0 = base_h + i * floor_h
        z1 = z0 + floor_h
        # Left & right pillars (10x10 mm, 16 mm bridge gap between x=-8 and x=+8)
        parts.append(_box(-18.0, -8.0, -5.0, 5.0, z0, z1))
        parts.append(_box(8.0, 18.0, -5.0, 5.0, z0, z1))
        # Top bridge span (1.6 mm thick deck across x=-8..+8)
        parts.append(_box(-8.2, 8.2, -5.0, 5.0, z1 - 1.6, z1))
        # Overhang test bevel on right side (45°/60° stepped cantilever wing)
        wing_pts = [
            (17.8, -4.0), (22.5, -4.0), (22.5, 4.0), (17.8, 4.0)
        ]
        # Build angled prism wing by lofting bottom (x=17.8..18.6) to top (x=17.8..23.2)
        v_wing = np.array([
            [17.8, -4.0, z0 + 1.0], [18.4, -4.0, z0 + 1.0], [18.4, 4.0, z0 + 1.0], [17.8, 4.0, z0 + 1.0],
            [17.8, -4.0, z1 - 0.8], [23.2, -4.0, z1 - 0.8], [23.2, 4.0, z1 - 0.8], [17.8, 4.0, z1 - 0.8],
        ])
        f_wing = np.array([
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ])
        parts.append(trimesh.Trimesh(vertices=v_wing, faces=f_wing, process=False))
        # Stringing cone rising in center of bridge opening
        cone = trimesh.creation.cone(radius=2.1, height=4.8, sections=16)
        cone.apply_translation([0.0, 0.0, z0 - 0.1])
        parts.append(cone)
        # Embossed temperature digits on front of left/center bridge fascia
        parts.extend(_emboss_front_text(str(temp), cx=-13.0, y_front=-5.0, z_center=z0 + floor_h * 0.5, pixel=0.65, depth=0.45))

    return _concat(parts)


def build_flow_patch_mesh(pct: int, size_mm: float = 24.0, height_mm: float = 2.8) -> trimesh.Trimesh:
    """Single Ellis-style flow calibration chip with raised embossed flow % tab along front edge."""
    h = size_mm * 0.5
    parts = [_box(-h, h, -h, h, 0.0, height_mm)]
    # Emboss the percentage on the front 6 mm strip so the back 18x24 mm stays pure monotonic top surface
    parts.extend(_emboss_top_text(str(pct), cx=0.0, cy=-h + 3.2, z_top=height_mm, pixel=0.8, height=0.45))
    return _concat(parts)


def build_flow_cube_mesh(size_mm: float = 25.0, height_mm: float = 20.0) -> trimesh.Trimesh:
    h = size_mm * 0.5
    return _concat([_box(-h, h, -h, h, 0.0, height_mm)])


def build_pa_tower_mesh(n_bands: int, band_h: float = 5.0, base_h: float = 1.0) -> trimesh.Trimesh:
    """Chevron / corner Pressure Advance tower with sharp 90° and 60° corners and band ledges."""
    parts: list[trimesh.Trimesh] = []
    # Base footprint slightly wider for Cryo adhesion
    base_poly = [(-26.0, -20.0), (26.0, -20.0), (26.0, 12.0), (0.0, 26.0), (-26.0, 12.0)]
    parts.append(_prism_xy(base_poly, 0.0, base_h))

    # Keep all 5 walls 100% pure vertical (no overhang steps on 0.25mm nozzles);
    # bands are indexed cleanly by the small tick marks on the front face.
    poly = [
        (-24.0, -18.0),
        (24.0, -18.0),
        (24.0, 10.0),
        (0.0, 24.0),
        (-24.0, 10.0),
    ]
    parts.append(_prism_xy(poly, base_h, base_h + n_bands * band_h))
    for i in range(n_bands):
        z0 = base_h + i * band_h
        # Small index tick on the front straight face (away from the corners being inspected)
        parts.append(_box(-10.0, -8.5, -18.4, -17.8, z0 + 0.6, z0 + 1.4))

    return _concat(parts)


def build_retract_tower_mesh(n_bands: int, band_h: float = 5.0, base_h: float = 1.2) -> trimesh.Trimesh:
    """Wide-gap dual-post stringing/retraction tower (41.6 mm open-air jump) with 5 mm collar rings."""
    parts: list[trimesh.Trimesh] = []
    # 64x16 mm base plate (fits cleanly inside a single 90x90 mm XL modular bed tile)
    parts.append(_box(-32.0, 32.0, -8.0, 8.0, 0.0, base_h))
    total_h = n_bands * band_h
    for sx in (-25.0, 25.0):
        post = trimesh.creation.cylinder(radius=4.2, height=total_h, sections=28)
        post.apply_translation([sx, 0.0, base_h + total_h * 0.5])
        parts.append(post)
        for i in range(1, n_bands):
            z = base_h + i * band_h
            ring = trimesh.creation.cylinder(radius=4.45, height=0.45, sections=28)
            ring.apply_translation([sx, 0.0, z])
            parts.append(ring)
    return _concat(parts)


def build_mvs_tower_mesh(n_bands: int, band_h: float = 4.0, base_h: float = 1.2) -> trimesh.Trimesh:
    """Rounded-stadium Max Volumetric Speed tower (76x24 mm) for clean high-speed flow transitions."""
    parts: list[trimesh.Trimesh] = []

    def _stadium_poly(half_straight: float, radius: float, segs: int = 20) -> list[tuple[float, float]]:
        pts = []
        for k in range(segs + 1):
            a = -math.pi * 0.5 + math.pi * k / segs
            pts.append((half_straight + radius * math.cos(a), radius * math.sin(a)))
        for k in range(segs + 1):
            a = math.pi * 0.5 + math.pi * k / segs
            pts.append((-half_straight + radius * math.cos(a), radius * math.sin(a)))
        return pts

    parts.append(_prism_xy(_stadium_poly(27.0, 12.5), 0.0, base_h))
    # Pure vertical stadium wall (no overhang ledges on 0.25mm nozzles) + small front tick markers per band
    parts.append(_prism_xy(_stadium_poly(26.0, 11.2), base_h, base_h + n_bands * band_h))
    for i in range(n_bands):
        z0 = base_h + i * band_h
        parts.append(_box(-1.0, 1.0, -11.55, -11.0, z0 + 0.4, z0 + 1.0))
    return _concat(parts)


def build_swatch_mesh(steps_mm: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.2, 1.6)) -> trimesh.Trimesh:
    """46x24 mm color & opacity swatch chip: left solid 2.0 mm color zone + right 6-step opacity strip."""
    parts: list[trimesh.Trimesh] = []
    # Left solid zone: x in [-23, -1], y in [-12, 12], z in [0, 2.0]
    # Split around a 3.2 mm square keyring slot near (-19.5, 8.5) to stay purely watertight without boolean ops
    parts.append(_box(-23.0, -1.0, -12.0, 6.5, 0.0, 2.0))       # main body below hole
    parts.append(_box(-23.0, -21.0, 6.5, 12.0, 0.0, 2.0))       # left of hole
    parts.append(_box(-17.8, -1.0, 6.5, 12.0, 0.0, 2.0))        # right of hole
    parts.append(_box(-21.0, -17.8, 9.7, 12.0, 0.0, 2.0))       # top of hole

    # Right stepped opacity strip: x in [-1, 23], 6 steps of 4 mm width each
    step_w = 24.0 / len(steps_mm)
    for i, h in enumerate(steps_mm):
        x0 = -1.0 + i * step_w
        x1 = x0 + step_w + (0.05 if i < len(steps_mm) - 1 else 0.0)
        parts.append(_box(x0, x1, -12.0, 12.0, 0.0, h))
        # Tiny 1.0 mm frame rail along top & bottom edges of the thin steps so 0.2 mm step doesn't flex off bed
        parts.append(_box(x0, x1, 10.2, 12.0, 0.0, 2.0))
        parts.append(_box(x0, x1, -12.0, -10.2, 0.0, 2.0))
    return _concat(parts)


# ---------- 3MF Writer (multi-object, height ranges, custom per-Z G-code) ----------

@dataclass
class CalObject:
    name: str
    mesh: trimesh.Trimesh
    bed_xy: tuple[float, float]
    extruder: int = 1
    layer_overrides: list[tuple[float, float, dict[str, str]]] | None = None


def build_custom_gcode_per_z_xml(events: list[tuple[float, str]]) -> str:
    """Build PrusaSlicer 2.9 `Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml` (`type="4"` custom G-code)."""
    lines = ['<?xml version="1.0" encoding="utf-8"?>', '<custom_gcodes_per_print_z>']
    lines.append(' <mode value="SingleAsCustom"/>')
    for z, gcode in sorted(events, key=lambda e: e[0]):
        # PrusaSlicer escapes newlines inside `gcode` as &#10; or literal; single-line commands are safest
        g_esc = _xattr(gcode.strip())
        lines.append(f' <code print_z="{z:.4f}" type="4" extruder="1" color="" extra="{g_esc}"/>')
    lines.append('</custom_gcodes_per_print_z>')
    return "\n".join(lines) + "\n"


def write_calibration_3mf(
    path: Path,
    objects: list[CalObject],
    config: dict[str, str],
    *,
    title: str,
    custom_gcode_per_z: list[tuple[float, str]] | None = None,
) -> Path:
    """Write a PrusaSlicer 2.9 `.3mf` containing 1..N objects, flat config, optional height-range
    modifiers, and optional per-Z custom G-code."""
    obj_xml_parts: list[str] = []
    build_items: list[str] = []
    model_cfg_parts: list[str] = ['<?xml version="1.0" encoding="UTF-8"?>', '<config>']

    for idx, obj in enumerate(objects, start=1):
        v = np.asarray(obj.mesh.vertices, dtype=float)
        f = np.asarray(obj.mesh.faces, dtype=int)
        # Center XY locally around 0 and ground Z=0
        v = v.copy()
        v[:, 0] -= 0.5 * (v[:, 0].min() + v[:, 0].max())
        v[:, 1] -= 0.5 * (v[:, 1].min() + v[:, 1].max())
        v[:, 2] -= v[:, 2].min()

        v_lines = "\n".join(f'     <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
        t_lines = "\n".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f.tolist())
        obj_xml_parts.append(
            f'  <object id="{idx}" type="model">\n'
            f'   <mesh>\n'
            f'    <vertices>\n{v_lines}\n    </vertices>\n'
            f'    <triangles>\n{t_lines}\n    </triangles>\n'
            f'   </mesh>\n'
            f'  </object>'
        )
        bx, by = obj.bed_xy
        build_items.append(f'  <item objectid="{idx}" transform="1 0 0 0 1 0 0 0 1 {bx:.4f} {by:.4f} 0" printable="1"/>')

        xname = _xattr(obj.name)
        model_cfg_parts.append(f' <object id="{idx}" instances_count="1">')
        model_cfg_parts.append(f'  <metadata type="object" key="name" value="{xname}"/>')
        model_cfg_parts.append(f'  <metadata type="object" key="extruder" value="{obj.extruder}"/>')
        model_cfg_parts.append(f'  <volume firstid="0" lastid="{len(f) - 1}">')
        model_cfg_parts.append(f'   <metadata type="volume" key="name" value="{xname}"/>')
        model_cfg_parts.append('   <metadata type="volume" key="volume_type" value="ModelPart"/>')
        model_cfg_parts.append('   <metadata type="volume" key="extruder" value="0"/>')
        model_cfg_parts.append('  </volume>')
        model_cfg_parts.append(' </object>')

    model_cfg_parts.append('</config>')

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06">\n'
        ' <metadata name="slic3rpe:Version3mf">1</metadata>\n'
        f' <metadata name="Title">{_xml_escape(title)}</metadata>\n'
        ' <metadata name="Application">PrusaSlicer-2.9.7</metadata>\n'
        ' <resources>\n'
        + "\n".join(obj_xml_parts) + "\n"
        ' </resources>\n'
        ' <build>\n'
        + "\n".join(build_items) + "\n"
        ' </build>\n'
        '</model>\n'
    )

    # Layer config ranges XML (for MVS height-range speed overrides)
    has_ranges = any(obj.layer_overrides for obj in objects)
    layer_cfg_xml = None
    if has_ranges:
        default_lh = config.get("layer_height", "0.20")
        lr_lines = ['<?xml version="1.0" encoding="utf-8"?>', '<objects>']
        for idx, obj in enumerate(objects, start=1):
            if not obj.layer_overrides:
                continue
            lr_lines.append(f' <object id="{idx}">')
            for zmin, zmax, kv in obj.layer_overrides:
                # PrusaSlicer 2.9.7 dereferences option("layer_height") without a null check in
                # layer_height_profile_from_ranges(), causing a SIGSEGV if any <range> omits it.
                safe_kv = {"extruder": "0", "layer_height": default_lh, **kv}
                lr_lines.append(f'  <range min_z="{zmin:.4f}" max_z="{zmax:.4f}">')
                for k, val in sorted(safe_kv.items()):
                    lr_lines.append(f'   <option opt_key="{_xattr(k)}">{_xml_escape(str(val))}</option>')
                lr_lines.append('  </range>')
            lr_lines.append(' </object>')
        lr_lines.append('</objects>')
        layer_cfg_xml = "\n".join(lr_lines) + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model_xml)
        z.writestr("Metadata/Slic3r_PE.config", P.config_text(config))
        z.writestr("Metadata/Slic3r_PE_model.config", "\n".join(model_cfg_parts) + "\n")
        if layer_cfg_xml is not None:
            z.writestr("Metadata/Prusa_Slicer_layer_config_ranges.xml", layer_cfg_xml)
        if custom_gcode_per_z:
            z.writestr("Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml",
                       build_custom_gcode_per_z_xml(custom_gcode_per_z))
    return path


# ---------- Config builder for single-tool calibration prints ----------

def build_calibration_config(
    printer: str,
    preset_name: str,
    slot: int = 1,
    color_hex: str = "#808080",
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    target = FC.get_printer_target(printer)
    n_tools = target["n_tools"]
    if not (1 <= slot <= n_tools):
        raise ValueError(f"slot {slot} out of range 1..{n_tools} for {printer}")
    presets = [preset_name] * n_tools
    colours = [color_hex or "#808080"] * n_tools
    cfg = P.build_config(target["printer_preset"], target["print_preset"], presets, colours)
    # Single-tool calibration prints never need a wipe tower or auto-supports
    cfg["wipe_tower"] = "0"
    cfg["support_material"] = "0"
    cfg["binary_gcode"] = "0"  # Plain-text G-code so verification & inspection are easy
    cfg["physical_printer_settings_id"] = target["physical_printer"]
    if overrides:
        cfg.update({k: str(v) for k, v in overrides.items()})
    return cfg


def estimate_wall_clock(slice_time_str: str | None, printer: str) -> str:
    """Add measured startup overhead (+8m on XL Cryo, +3m on INDX) to PrusaSlicer's estimate."""
    if not slice_time_str or slice_time_str == "unknown":
        return "unknown"
    target = FC.get_printer_target(printer)
    extra_min = 8 if target["family"] == "XL" else 4
    total_sec = 0
    for val, unit in re.findall(r"(\d+)\s*([dhms])", slice_time_str):
        n = int(val)
        total_sec += n * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
    if total_sec == 0:
        return slice_time_str
    total_sec += extra_min * 60
    hrs, rem = divmod(total_sec, 3600)
    mins = int(round(rem / 60.0))
    if mins == 60:
        hrs += 1
        mins = 0
    return f"~{hrs}h {mins}m" if hrs else f"~{mins}m"


def build_multi_calibration_config(
    printer: str,
    slot_presets: dict[int, tuple[str, str]],
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a PrusaSlicer 2.9 config loading each spool's own preset & color into its exact slot."""
    target = FC.get_printer_target(printer)
    n_tools = target["n_tools"]
    if not slot_presets:
        raise ValueError("slot_presets must not be empty")
    fallback_preset, fallback_hex = next(iter(slot_presets.values()))
    presets = [slot_presets.get(i, (fallback_preset, fallback_hex))[0] for i in range(1, n_tools + 1)]
    colours = [slot_presets.get(i, (fallback_preset, fallback_hex))[1] for i in range(1, n_tools + 1)]
    cfg = P.build_config(target["printer_preset"], target["print_preset"], presets, colours)
    cfg["wipe_tower"] = "0"
    cfg["support_material"] = "0"
    cfg["binary_gcode"] = "0"
    cfg["physical_printer_settings_id"] = target["physical_printer"]
    if overrides:
        cfg.update({k: str(v) for k, v in overrides.items()})
    return cfg


def _append_gcode(existing: str, extra: str) -> str:
    """Append lines to a PrusaSlicer single-line escaped G-code string (`\\n` separated)."""
    ex = existing.strip()
    if ex.startswith('"') and ex.endswith('"'):
        ex = ex[1:-1]
    extra_esc = extra.replace("\n", "\\n")
    return f"{ex}\\n{extra_esc}" if ex else extra_esc


# ---------- Test suite generators ----------

def generate_test(
    test_kind: str,
    *,
    fid: str,
    printer: str,
    slot: int = 1,
    out_dir: Path | None = None,
    slice_verify: bool = False,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a single calibration `.3mf` + `CALIBRATION_CARD.md` (and optionally slice-verify it)."""
    params = params or {}
    lib = FC.load_library()
    if fid not in lib["filaments"]:
        raise KeyError(f"Filament {fid!r} not in library ({FC.LIBRARY_PATH})")
    entry = lib["filaments"][fid]
    cal = entry["calibrations"][printer]
    preset_name = cal["preset_name"]
    tuned = cal["tuned"]
    rec = entry["recommended"]
    color_hex = entry.get("color_hex") or "#808080"
    target = FC.get_printer_target(printer)
    bed_w, bed_d = target["bed_size"]
    if target["family"] == "XL":
        # Prusa XL 360x360 modular bed (4x4 grid of 90x90 mm tiles): place single-object
        # tests centered inside the back-left tile [0..90, 270..360] to heat only 1 tile
        # and stay close to the rigid rear-left corner / tool docks.
        bed_cx, bed_cy = 45.0, 315.0
    else:
        bed_cx, bed_cy = bed_w * 0.5, bed_d * 0.5
    nozzle = target["nozzle_mm"]

    if out_dir is None:
        out_dir = FC.ROOT / "jobs" / f"cal-{fid}-{printer}"
    out_dir.mkdir(parents=True, exist_ok=True)

    lh = 0.20 if nozzle >= 0.4 else 0.15
    flh = 0.20 if nozzle >= 0.4 else 0.15
    card_lines = [
        f"# Calibration Card: {entry['brand']} {entry['material']} ({entry['color_name']})",
        f"- **Printer:** {target['label']} (`{printer}`, Slot {slot})",
        f"- **Preset:** `{preset_name}`",
        f"- **Test:** `{test_kind}`",
        "",
    ]
    verify_patterns: list[str] = []
    custom_z: list[tuple[float, str]] | None = None
    objects: list[CalObject] = []
    cfg_overrides: dict[str, str] = {"layer_height": f"{lh:.2f}", "first_layer_height": f"{flh:.2f}"}

    if test_kind == "temp":
        t_min = int(params.get("temp_min", rec["nozzle_min_c"]))
        t_max = int(params.get("temp_max", rec["nozzle_max_c"]))
        step = int(params.get("temp_step", 5))
        # Hottest at bottom -> coolest at top (prevents cold-clogging mid-print)
        temps = list(range(t_max, t_min - 1, -step))
        if len(temps) < 3:
            temps = [t_max + step, t_max, t_min]
        floor_h, base_h = 8.0, 1.2
        mesh = build_temp_tower_mesh(temps, floor_h=floor_h, base_h=base_h)
        objects = [CalObject(f"TempTower_{temps[0]}-{temps[-1]}C", mesh, (bed_cx, bed_cy), extruder=slot)]
        # Set base temperature to hottest floor; step down at every subsequent floor via custom_gcode_per_print_z
        cfg_overrides.update({
            "temperature": ",".join([str(temps[0])] * target["n_tools"]),
            "first_layer_temperature": ",".join([str(min(temps[0] + 5, t_max + 5))] * target["n_tools"]),
            "perimeters": "2",
            "fill_density": "15%",
            "seam_position": "rear",
        })
        custom_z = []
        card_lines.append("| Floor | Z range (mm) | Temp (°C) | Look for |")
        card_lines.append("|---:|---:|---:|---|")
        for i, t in enumerate(temps):
            z0 = base_h + i * floor_h
            z1 = z0 + floor_h
            if i > 0:
                custom_z.append((z0 + lh, f"M104 S{t} ; TempTower {t}C"))
                verify_patterns.append(f"M104 S{t}")
            card_lines.append(f"| {i + 1} | {z0:.1f}–{z1:.1f} | **{t}°C** | Clean bridge, minimal stringing on cone, smooth 60° wing, strong layer bond |")
        card_lines += [
            "",
            "**How to choose:** Pick the lowest temperature that still gives crisp bridges, strong layer adhesion (try snapping the overhang wings), and the desired sheen (glossy vs matte).",
            f"**Apply result:** `.venv/bin/python tools/filament_cal.py apply {fid} --printer {printer} --temp <BEST> --first-layer-temp <BEST+5_to_10>`",
        ]

    elif test_kind == "flow":
        flow_pass = params.get("flow_pass", "coarse")
        if params.get("flow_pcts"):
            pcts = [int(p) for p in params["flow_pcts"]]
            deltas = [p - 100 for p in pcts]
            flow_pass = "custom"
        else:
            if flow_pass == "fine":
                deltas = [-4, -2, 0, 2, 4] if target["family"] == "INDX" else [-4, -2, -1, 0, 1, 2, 4]
            else:
                deltas = [-6, -3, 0, 3, 6] if target["family"] == "INDX" else [-9, -6, -3, 0, 3, 6, 9]
            pcts = [100 + d for d in deltas]

        # Collision-free sequential coordinates respecting extruder_clearance_radius
        if target["family"] == "INDX":
            # Bed 248x205, clearance_radius=75: quincunx (4 corners + center), all gaps > 94 mm
            coords = [(28.0, 28.0), (220.0, 28.0), (124.0, 102.5), (28.0, 177.0), (220.0, 177.0)]
        elif len(pcts) <= 5:
            # Prusa XL back-left 2x2 modular tile quadrant [0..180, 180..360] (heats only 4 tiles):
            # quincunx with 93.3 mm corner-to-center & 132 mm corner-to-corner clearance (>> 67 mm)
            coords = [(24.0, 204.0), (156.0, 204.0), (90.0, 270.0), (24.0, 336.0), (156.0, 336.0)]
        else:
            # Bed 360x360, clearance_radius=67: spacious 3-row staggered layout (all gaps > 105 mm)
            coords = [
                (55.0, 55.0), (180.0, 55.0), (305.0, 55.0),
                (117.5, 180.0), (242.5, 180.0),
                (55.0, 305.0), (180.0, 305.0), (305.0, 305.0),
            ]
        coords = coords[:len(pcts)]

        for i, (pct, xy) in enumerate(zip(pcts, coords)):
            mesh = build_flow_patch_mesh(pct, size_mm=24.0, height_mm=2.8)
            objects.append(CalObject(f"Flow_{pct}pct", mesh, xy, extruder=slot))

        # Sequential printing with per-object M221 flow multiplier
        base_cfg_tmp = build_calibration_config(printer, preset_name, slot=slot, color_hex=color_hex)
        # Object 0 flow set at end of start_gcode; subsequent objects via between_objects_gcode
        # Note: PrusaSlicer runs between_objects_gcode BEFORE each object after the first with
        # current_object_idx = index of the NEXT object (1, 2, ...).
        branches = []
        for idx, pct in enumerate(pcts):
            kw = "if" if idx == 0 else "elsif"
            branches.append(f"{{{kw} current_object_idx == {idx}}}M221 S{pct} ; FlowPatch {pct}%")
            verify_patterns.append(f"M221 S{pct}")
        between_gc = "\n".join(branches) + "\n{endif}"
        cfg_overrides.update({
            "complete_objects": "1",
            "perimeters": "2",
            "fill_density": "30%",
            "fill_pattern": "gyroid",
            "top_solid_layers": "5",
            "bottom_solid_layers": "3",
            "top_fill_pattern": "monotonic",
            "start_gcode": _append_gcode(base_cfg_tmp["start_gcode"], f"M221 S{pcts[0]} ; FlowPatch {pcts[0]}% (obj 0)"),
            "between_objects_gcode": between_gc.replace("\n", "\\n"),
        })

        cur_em = tuned["extrusion_multiplier"]
        card_lines.append(f"Current preset `extrusion_multiplier` = **{cur_em}** (Pass: `{flow_pass}`).")
        card_lines.append("")
        card_lines.append("| Patch Label | Delta | Effective EM | Bed XY (mm) |")
        card_lines.append("|---:|---:|---:|---|")
        for pct, d, xy in zip(pcts, deltas, coords):
            eff_em = cur_em * (pct / 100.0)
            card_lines.append(f"| **{pct}** | {d:+d}% | `{eff_em:.4f}` | ({xy[0]:.0f}, {xy[1]:.0f}) |")
        card_lines += [
            "",
            "**How to choose (Ellis method):** Hold each chip at a shallow angle to light and rub your fingernail across the monotonic top surface:",
            "- **Gaps / visible grooves between lines** → under-extruded (pick higher %).",
            "- **Ridges / rough plow marks / bulging edges** → over-extruded (pick lower %).",
            "- **Smoothest flat satin center without edge ridge** → winner!",
            f"**Apply result:** `.venv/bin/python tools/filament_cal.py apply {fid} --printer {printer} --em <EFFECTIVE_EM>`",
        ]

    elif test_kind == "flow-cube":
        mesh = build_flow_cube_mesh(25.0, 20.0)
        ew = 0.45 if nozzle >= 0.4 else 0.28
        objects = [CalObject("FlowCube_1Wall", mesh, (bed_cx, bed_cy), extruder=slot)]
        cfg_overrides.update({
            "perimeters": "1",
            "fill_density": "0%",
            "top_solid_layers": "0",
            "bottom_solid_layers": "3",
            "external_perimeter_extrusion_width": f"{ew:.2f}",
            "perimeter_extrusion_width": f"{ew:.2f}",
            "seam_position": "aligned",
        })
        card_lines += [
            f"- Expected single-wall thickness: **{ew:.2f} mm** (current EM = `{tuned['extrusion_multiplier']}`)",
            "- Measure the top 5 mm of all 4 walls (avoid the Z-seam corner) with calipers.",
            f"- Compute & apply: `.venv/bin/python tools/filament_cal.py calc-flow --current-em {tuned['extrusion_multiplier']} --expected {ew:.2f} --measured W1 W2 W3 W4`",
        ]

    elif test_kind == "pa":
        if nozzle <= 0.25:
            pa_min = float(params.get("pa_min", 0.04))
            pa_max = float(params.get("pa_max", 0.18))
            pa_step = float(params.get("pa_step", 0.02))
        else:
            pa_min = float(params.get("pa_min", 0.005))
            pa_max = float(params.get("pa_max", 0.055))
            pa_step = float(params.get("pa_step", 0.005))
        n_steps = int(round((pa_max - pa_min) / pa_step)) + 1
        pa_vals = [round(pa_min + i * pa_step, 4) for i in range(n_steps)]
        if params.get("pa_descending"):
            pa_vals = pa_vals[::-1]  # highest PA at the bottom
        band_h, base_h = 5.0, 1.0
        mesh = build_pa_tower_mesh(len(pa_vals), band_h=band_h, base_h=base_h)
        objects = [CalObject("PA_Tower_M572", mesh, (bed_cx, bed_cy), extruder=slot)]
        base_layers = max(3, int(math.ceil(base_h / lh)))
        cfg_overrides.update({
            "perimeters": "2",
            "fill_density": "0%",
            "top_solid_layers": "0",
            "bottom_solid_layers": str(base_layers),
            "bottom_shell_thickness": f"{base_h:.2f}",
            "seam_position": "rear",
            "external_perimeter_speed": "100" if nozzle >= 0.4 else "60",
            "perimeter_speed": "140" if nozzle >= 0.4 else "80",
        })
        custom_z = []
        card_lines.append("| Band | Z range (mm) | M572 PA | Look for on front 90° & 60° corners |")
        card_lines.append("|---:|---:|---:|---|")
        for i, pa in enumerate(pa_vals):
            z0 = base_h + i * band_h
            z1 = z0 + band_h
            custom_z.append((z0 + lh, f"M572 S{pa:.4f} ; PA band {i + 1}"))
            verify_patterns.append(f"M572 S{pa:.4f}")
            card_lines.append(f"| {i + 1} | {z0:.1f}–{z1:.1f} | **`{pa:.4f}`** | Sharpest corner with neither bulge (too low) nor gap/rounding (too high) |")
        card_lines += [
            "",
            "**How to read:** Measure the Z height of the crispest 90° & 60° front corners with a ruler (or count the small tick marks on the front face).",
            f"**Apply result:** `.venv/bin/python tools/filament_cal.py apply {fid} --printer {printer} --pa <BEST_PA>`",
        ]

    elif test_kind == "retract":
        r_min = float(params.get("retract_min", 0.0))
        r_max = float(params.get("retract_max", 1.2))
        r_step = float(params.get("retract_step", 0.2))
        r_speed = int(params.get("retract_speed", 40))
        n_steps = int(round((r_max - r_min) / r_step)) + 1
        r_vals = [round(r_min + i * r_step, 2) for i in range(n_steps)]
        band_h, base_h = 5.0, 1.2
        base_retract = 0.8
        mesh = build_retract_tower_mesh(len(r_vals), band_h=band_h, base_h=base_h)
        objects = [CalObject("RetractTower_G1E", mesh, (bed_cx, bed_cy), extruder=slot)]

        # Prusa Buddy firmware (XL / CORE One) does not enable Marlin FWRETRACT (G10/M207),
        # so keep real slicer retraction (`G1 E`) + wipe + ramping lift at a known 0.8 mm baseline
        # and embed a marker comment that `retract_postprocess.py` uses to scale each Z band.
        # Keep real print speeds (no 10 s layer-time throttle down to 11 mm/s!), 0% infill
        # (solid base via bottom_solid_layers), and seam_position=nearest so every jump launches
        # straight off a pressurized outer perimeter across the 41.6 mm open-air gap.
        base_cfg_tmp = build_calibration_config(printer, preset_name, slot=slot, color_hex=color_hex)
        vals_csv = ",".join(f"{rv:.2f}" for rv in r_vals)
        spec_comment = (
            f"; FILAMENT_CAL_RETRACT_SPEC base_h={base_h:.2f} band_h={band_h:.2f} "
            f"base_retract={base_retract:.2f} retract_speed={r_speed} values={vals_csv}"
        )
        base_layers = max(3, int(math.ceil(base_h / lh)))
        cfg_overrides.update({
            "use_firmware_retraction": "0",
            "retract_length": ",".join([f"{base_retract:.2f}"] * target["n_tools"]),
            "filament_retract_length": ",".join(["nil"] * target["n_tools"]),
            "retract_speed": ",".join([str(r_speed)] * target["n_tools"]),
            "start_gcode": _append_gcode(base_cfg_tmp["start_gcode"], spec_comment),
            "perimeters": "2",
            "fill_density": "0%",
            "top_solid_layers": "0",
            "bottom_solid_layers": str(base_layers),
            "bottom_shell_thickness": f"{base_h:.2f}",
            "seam_position": "nearest",
            "external_perimeter_speed": "110" if nozzle >= 0.4 else "70",
            "perimeter_speed": "140" if nozzle >= 0.4 else "85",
            "small_perimeter_speed": "110" if nozzle >= 0.4 else "70",
            "slowdown_below_layer_time": ",".join(["1"] * target["n_tools"]),
            "fan_always_on": ",".join(["1"] * target["n_tools"]),
        })
        card_lines.append(
            f"Native slicer retraction (`G1 E` + wipe + ramping lift) scaled per band via `retract_postprocess.py`, "
            f"speed = **{r_speed} mm/s**, **41.6 mm** open-air gap at realistic perimeter speeds (`{'110' if nozzle >= 0.4 else '70'} mm/s`)."
        )
        card_lines.append("")
        card_lines.append("| Band | Z range (mm) | Retract Length (mm) |")
        card_lines.append("|---:|---:|---:|")
        for i, rv in enumerate(r_vals):
            z0 = base_h + i * band_h
            z1 = z0 + band_h
            verify_patterns.append(f"; RETRACT_BAND {i + 1}: {rv:.2f}mm")
            note = " *(control baseline)*" if rv <= 1e-6 else ""
            card_lines.append(f"| {i + 1} | {z0:.1f}–{z1:.1f} | **`{rv:.2f} mm`**{note} |")
        if r_vals[0] <= 1e-6:
            verify_patterns.append("; [retract 0.00mm suppressed]")
            if len(r_vals) > 1 and r_vals[1] > 1e-6:
                verify_patterns.append(f"G1 E{r_vals[1]:.5f}")
        else:
            verify_patterns.append(f"G1 E{r_vals[0]:.5f}")
        if r_vals[-1] > 1e-6:
            verify_patterns.append(f"G1 E{r_vals[-1]:.5f}")
        card_lines += [
            "",
            "**How to choose:** Band 1 (`0.00 mm`) should visibly string/ooze to confirm sensitivity. Pick the **lowest** retraction length where stringing between the two posts disappears cleanly (over-retracting on Nextruder/INDX causes pitting/clogs).",
            f"**Apply result:** `.venv/bin/python tools/filament_cal.py apply {fid} --printer {printer} --retract-length <BEST> --retract-speed {r_speed}`",
        ]

    elif test_kind == "mvs":
        if printer == "indx":
            q_min, q_max, q_step = float(params.get("mvs_min", 8.0)), float(params.get("mvs_max", 26.0)), float(params.get("mvs_step", 2.0))
            ew = 0.45
        elif printer == "xl-04":
            q_min, q_max, q_step = float(params.get("mvs_min", 6.0)), float(params.get("mvs_max", 19.5)), float(params.get("mvs_step", 1.5))
            ew = 0.45
        else:
            q_min, q_max, q_step = float(params.get("mvs_min", 2.0)), float(params.get("mvs_max", 7.4)), float(params.get("mvs_step", 0.6))
            ew = 0.28
        n_steps = int(round((q_max - q_min) / q_step)) + 1
        q_vals = [round(q_min + i * q_step, 2) for i in range(n_steps)]
        band_h, base_h = 4.0, 1.2
        mesh = build_mvs_tower_mesh(len(q_vals), band_h=band_h, base_h=base_h)
        # PrusaSlicer pill cross-section: A = h * (w - h) + pi * (h/2)^2
        cross_area = lh * (ew - lh) + math.pi * (lh * 0.5) ** 2

        layer_overrides: list[tuple[float, float, dict[str, str]]] = []
        card_lines.append(f"Layer height = `{lh:.2f} mm`, extrusion width = `{ew:.2f} mm` (cross-section = `{cross_area:.4f} mm²`).")
        card_lines.append("")
        card_lines.append("| Band | Z range (mm) | Target Flow (mm³/s) | Speed (mm/s) | Safe 85% Setting |")
        card_lines.append("|---:|---:|---:|---:|---:|")
        for i, q in enumerate(q_vals):
            z0 = base_h + i * band_h
            z1 = z0 + band_h
            spd = round(q / cross_area, 1)
            layer_overrides.append((z0, z1, {
                "extruder": "0",
                "layer_height": f"{lh:.2f}",
                "perimeter_speed": f"{spd}",
                "external_perimeter_speed": f"{spd}",
                "small_perimeter_speed": f"{spd}",
            }))
            card_lines.append(f"| {i + 1} | {z0:.1f}–{z1:.1f} | **`{q:.1f}`** | {spd:.0f} | `{q * 0.85:.1f}` |")

        objects = [CalObject("MVS_Tower", mesh, (bed_cx, bed_cy), extruder=slot, layer_overrides=layer_overrides)]
        base_layers = max(3, int(math.ceil(base_h / lh)))
        cfg_overrides.update({
            "perimeters": "2",
            "fill_density": "0%",
            "top_solid_layers": "0",
            "bottom_solid_layers": str(base_layers),
            "bottom_shell_thickness": f"{base_h:.2f}",
            "seam_position": "rear",
            "external_perimeter_extrusion_width": f"{ew:.2f}",
            "perimeter_extrusion_width": f"{ew:.2f}",
            "max_print_speed": "350",
            "filament_max_volumetric_speed": ",".join(["0"] * target["n_tools"]),
            "cooling": ",".join(["0"] * target["n_tools"]),
            "slowdown_below_layer_time": ",".join(["0"] * target["n_tools"]),
            "fan_always_on": ",".join(["1"] * target["n_tools"]),
        })
        card_lines += [
            "",
            "**How to choose:** Find the band where the glossy finish turns dull/matte or surface tearing/under-extrusion begins. Take the last clean band and multiply by **0.80–0.85** for a reliable everyday `filament_max_volumetric_speed`.",
            f"**Apply result:** `.venv/bin/python tools/filament_cal.py apply {fid} --printer {printer} --mvs <SAFE_MVS>`",
        ]

    elif test_kind == "swatch":
        steps = (0.2, 0.4, 0.6, 0.8, 1.2, 1.6)
        mesh = build_swatch_mesh(steps)
        sw_lh = 0.20 if nozzle >= 0.4 else 0.10
        objects = [CalObject(f"Swatch_{fid}", mesh, (bed_cx, bed_cy), extruder=slot)]
        cfg_overrides.update({
            "layer_height": f"{sw_lh:.2f}",
            "first_layer_height": f"{sw_lh:.2f}",
            "fill_density": "100%",
            "fill_pattern": "rectilinear",
            "top_fill_pattern": "monotonic",
            "perimeters": "2",
        })
        card_lines += [
            "- **Left half (22×24×2.0 mm):** Solid full-opacity color face for photo-picking real printed hex color in daylight.",
            "- **Right half (6 steps):** `0.2, 0.4, 0.6, 0.8, 1.2, 1.6 mm` (plus `2.0 mm` main body) to gauge opacity / Transmission Distance (TD).",
            "- **How to read TD:** Hold the swatch over a bright white backlight or black-and-white text; note the thinnest step that turns fully opaque (approx TD in mm).",
            f"- **Apply result:** `.venv/bin/python tools/filament_cal.py apply {fid} --printer {printer} --color-hex \"#RRGGBB\" --td <MM>`",
        ]
    else:
        raise ValueError(f"Unknown test_kind {test_kind!r}; expected temp|flow|flow-cube|pa|retract|mvs|swatch")

    cfg = build_calibration_config(printer, preset_name, slot=slot, color_hex=color_hex, overrides=cfg_overrides)
    out_3mf = out_dir / f"{test_kind}-{fid}-{printer}.3mf"
    write_calibration_3mf(
        out_3mf,
        objects,
        cfg,
        title=f"{test_kind.upper()} calibration - {entry['brand']} {entry['material']} ({entry['color_name']})",
        custom_gcode_per_z=custom_z,
    )

    card_path = out_dir / f"{test_kind}_CARD.md"
    result: dict[str, Any] = {
        "test": test_kind,
        "threemf": str(out_3mf),
        "card": str(card_path),
        "printer": printer,
        "slot": slot,
        "preset": preset_name,
    }

    if slice_verify:
        v = verify_slice_3mf(out_3mf, expected_patterns=verify_patterns)
        v["wall_clock"] = estimate_wall_clock(v.get("time"), printer)
        result["slice_verify"] = v
        card_lines += [
            "",
            "## PrusaSlicer 2.9 Verification",
            f"- Status: **{'OK' if v['ok'] else 'FAILED'}**",
            f"- Estimated slice time: `{v.get('time', '?')}` (est. wall-clock incl. Cryo startup: **`{v['wall_clock']}`**)",
            f"- Filament used: `{v.get('grams', '?')} g`",
            f"- Verified G-code markers: `{v.get('matched_count', 0)}/{len(verify_patterns)}`",
        ]
        if v.get("missing"):
            card_lines.append(f"- Missing markers: `{v['missing']}`")

    card_path.write_text("\n".join(card_lines) + "\n", encoding="utf-8")
    return result


def generate_multi_test(
    test_kind: str,
    *,
    targets_list: list[tuple[str, int]],
    printer: str = "xl-025",
    out_dir: Path | None = None,
    slice_verify: bool = False,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a single sequential multi-spool calibration `.3mf` plate (height <= 20 mm < 21 mm
    XL gantry clearance, 1 tool swap per spool) so multiple colors calibrate in one print!

    Supported `test_kind`: `flow`, `pa`, `retract`, `mvs`, `swatch`.
    `targets_list`: list of `(fid, slot)` pairs (e.g. `[("sunlu-pla-cyan", 1), ("sunlu-pla-yellow", 3)]`).
    """
    params = params or {}
    if len(targets_list) < 2:
        raise ValueError("generate_multi_test requires at least 2 (fid, slot) entries")
    target = FC.get_printer_target(printer)
    if target["family"] != "XL":
        raise ValueError("Multi-spool sequential calibration plates are designed for the 360x360 Prusa XL bed")
    if test_kind not in ("flow", "pa", "retract", "mvs", "swatch"):
        raise ValueError(f"test_kind {test_kind!r} not supported for multi-spool sequential plates (use flow|pa|retract|mvs|swatch)")

    lib = FC.load_library()
    spools = []
    slot_presets: dict[int, tuple[str, str]] = {}
    for fid, slot in targets_list:
        if fid not in lib["filaments"]:
            raise KeyError(f"Filament {fid!r} not in library ({FC.LIBRARY_PATH})")
        if not (1 <= slot <= target["n_tools"]):
            raise ValueError(f"slot {slot} out of range 1..{target['n_tools']}")
        if slot in slot_presets:
            raise ValueError(f"Duplicate slot {slot} in multi-spool list")
        entry = lib["filaments"][fid]
        cal = entry["calibrations"][printer]
        color_hex = entry.get("color_hex") or "#808080"
        slot_presets[slot] = (cal["preset_name"], color_hex)
        spools.append((fid, slot, entry, cal))

    slug = "+".join(f"s{sl}-{fid.split('-')[-1]}" for fid, sl, _, _ in spools)
    if out_dir is None:
        out_dir = FC.ROOT / "jobs" / f"cal-multi-{slug}-{printer}"
    out_dir.mkdir(parents=True, exist_ok=True)

    nozzle = target["nozzle_mm"]
    lh = 0.20 if nozzle >= 0.4 else 0.15
    flh = lh
    n_spools = len(spools)
    base_cfg_tmp = build_multi_calibration_config(printer, slot_presets)

    spool_summary = ", ".join(f"Slot {sl}: {e['brand']} {e['color_name']} (`{c['preset_name']}`)" for _, sl, e, c in spools)
    card_lines = [
        f"# Multi-Spool Calibration Card ({test_kind.upper()})",
        f"- **Printer:** {target['label']} (`{printer}`, sequential `complete_objects=1`, max Z ≤ 20 mm < 21 mm clearance)",
        f"- **Spools:** {spool_summary}",
        "",
    ]

    objects: list[CalObject] = []
    verify_patterns: list[str] = []
    cfg_overrides: dict[str, str] = {
        "complete_objects": "1",
        "layer_height": f"{lh:.2f}",
        "first_layer_height": f"{flh:.2f}",
    }

    # Spacious collision-free bed positions on 360x360 XL bed (clearance_radius = 67 mm)
    if test_kind == "flow":
        flow_pass = params.get("flow_pass", "coarse")
        if flow_pass == "fine":
            deltas = [-4, -2, 0, 2, 4]
        else:
            deltas = [-6, -3, 0, 3, 6]
        pcts = [100 + d for d in deltas]
        if n_spools > 2:
            raise ValueError("Multi-spool flow plate supports up to 2 spools (10 chips) within XL clearance")

        # 2 spools x 5 chips (22x22 mm) = 10 chips, min center spacing >= 95 mm (edge gap >= 73 mm > 67 mm)
        rows_xy = [
            [(40.0, 42.0), (135.0, 42.0), (230.0, 42.0), (325.0, 42.0), (88.0, 142.0)],
            [(272.0, 142.0), (40.0, 242.0), (135.0, 242.0), (230.0, 242.0), (325.0, 242.0)],
        ]
        # Track expected pct by object_idx (PrusaSlicer prints in order 0..9 by tool/row)
        obj_pcts: list[int] = []
        for s_idx, (fid, slot, entry, cal) in enumerate(spools):
            cur_em = cal["tuned"]["extrusion_multiplier"]
            card_lines.append(f"### Slot {slot} — {entry['brand']} {entry['color_name']} (current EM = `{cur_em}`)")
            card_lines.append("| Patch | Delta | Effective EM | Bed XY (mm) |")
            card_lines.append("|---:|---:|---:|---|")
            for pct, d, xy in zip(pcts, deltas, rows_xy[s_idx]):
                mesh = build_flow_patch_mesh(pct, size_mm=22.0, height_mm=2.8)
                objects.append(CalObject(f"S{slot}_{entry['color_name']}_{pct}pct", mesh, xy, extruder=slot))
                obj_pcts.append(pct)
                card_lines.append(f"| **{pct}** | {d:+d}% | `{cur_em * pct / 100.0:.4f}` | ({xy[0]:.0f}, {xy[1]:.0f}) |")
            card_lines.append("")

        branches = []
        for idx, pct in enumerate(obj_pcts):
            kw = "if" if idx == 0 else "elsif"
            branches.append(f"{{{kw} current_object_idx == {idx}}}M221 S{pct} ; MultiFlow idx={idx} ({pct}%)")
            verify_patterns.append(f"M221 S{pct} ; MultiFlow idx={idx}")
        between_gc = "\n".join(branches) + "\n{endif}"
        cfg_overrides.update({
            "perimeters": "2",
            "fill_density": "30%",
            "fill_pattern": "gyroid",
            "top_solid_layers": "5",
            "bottom_solid_layers": "3",
            "top_fill_pattern": "monotonic",
            "start_gcode": _append_gcode(base_cfg_tmp["start_gcode"], f"M221 S{obj_pcts[0]} ; MultiFlow idx=0 ({obj_pcts[0]}%)"),
            "between_objects_gcode": between_gc.replace("\n", "\\n"),
        })

    elif test_kind == "pa":
        # Compact 19.0 mm PA towers (6 bands x 3.0 mm + 1.0 mm base = 19.0 mm < 21 mm clearance)
        if nozzle <= 0.25:
            pa_min = float(params.get("pa_min", 0.06))
            pa_max = float(params.get("pa_max", 0.16))
            pa_step = float(params.get("pa_step", 0.02))
        else:
            pa_min = float(params.get("pa_min", 0.015))
            pa_max = float(params.get("pa_max", 0.045))
            pa_step = float(params.get("pa_step", 0.006))
        n_steps = int(round((pa_max - pa_min) / pa_step)) + 1
        pa_vals = [round(pa_min + i * pa_step, 4) for i in range(n_steps)]
        if params.get("pa_descending"):
            pa_vals = pa_vals[::-1]  # highest PA at the bottom
        base_h = 1.0
        band_h = round(min(3.0, 19.0 / max(1, len(pa_vals))), 2)

        coords = [(95.0, 180.0), (265.0, 180.0), (95.0, 65.0), (265.0, 65.0), (180.0, 295.0)][:n_spools]
        for (fid, slot, entry, _), xy in zip(spools, coords):
            mesh = build_pa_tower_mesh(len(pa_vals), band_h=band_h, base_h=base_h)
            objects.append(CalObject(f"PA_S{slot}_{entry['color_name']}", mesh, xy, extruder=slot))

        # PrusaSlicer ignores custom_gcode_per_print_z in sequential mode, so drive M572 via before_layer_gcode!
        pa_clauses = []
        card_lines.append("| Band (front ticks) | Z range (mm) | `M572` PA |")
        card_lines.append("|---:|---:|---:|")
        for i, pa in enumerate(pa_vals):
            z0 = base_h + i * band_h
            z1 = z0 + band_h
            kw = "if" if i == 0 else "elsif"
            cond = f"layer_z >= {z0:.2f} and layer_z < {z1:.2f}" if i < len(pa_vals) - 1 else f"layer_z >= {z0:.2f}"
            pa_clauses.append(f"{{{kw} {cond}}}M572 S{pa:.4f} ; PA band {i + 1}")
            verify_patterns.append(f"M572 S{pa:.4f}")
            card_lines.append(f"| {i + 1} | {z0:.1f}–{z1:.1f} | **`{pa:.4f}`** |")
        pa_gcode = "\n".join(pa_clauses) + "\n{endif}"
        base_layers = max(3, int(math.ceil(base_h / lh)))
        cfg_overrides.update({
            "perimeters": "2",
            "fill_density": "0%",
            "top_solid_layers": "0",
            "bottom_solid_layers": str(base_layers),
            "bottom_shell_thickness": f"{base_h:.2f}",
            "seam_position": "rear",
            "external_perimeter_speed": "100" if nozzle >= 0.4 else "60",
            "perimeter_speed": "140" if nozzle >= 0.4 else "80",
            "before_layer_gcode": _append_gcode(base_cfg_tmp["before_layer_gcode"], pa_gcode),
        })

    elif test_kind == "retract":
        # Compact 19.0 mm dual-post retraction towers (6 bands x 3.0 mm + 1.0 mm base = 19.0 mm < 21 mm)
        r_min = float(params.get("retract_min", 0.0))
        r_max = float(params.get("retract_max", 1.0))
        r_step = float(params.get("retract_step", 0.2))
        r_speed = int(params.get("retract_speed", 40))
        n_steps = int(round((r_max - r_min) / r_step)) + 1
        r_vals = [round(r_min + i * r_step, 2) for i in range(n_steps)]
        base_h = 1.0
        band_h = round(min(3.0, 19.0 / max(1, len(r_vals))), 2)
        base_retract = 0.8

        coords = [(95.0, 180.0), (265.0, 180.0), (95.0, 75.0), (265.0, 75.0), (180.0, 285.0)][:n_spools]
        for (fid, slot, entry, _), xy in zip(spools, coords):
            mesh = build_retract_tower_mesh(len(r_vals), band_h=band_h, base_h=base_h)
            objects.append(CalObject(f"Retract_S{slot}_{entry['color_name']}", mesh, xy, extruder=slot))

        vals_csv = ",".join(f"{rv:.2f}" for rv in r_vals)
        spec_comment = (
            f"; FILAMENT_CAL_RETRACT_SPEC base_h={base_h:.2f} band_h={band_h:.2f} "
            f"base_retract={base_retract:.2f} retract_speed={r_speed} values={vals_csv}"
        )
        base_layers = max(3, int(math.ceil(base_h / lh)))
        cfg_overrides.update({
            "use_firmware_retraction": "0",
            "retract_length": ",".join([f"{base_retract:.2f}"] * target["n_tools"]),
            "filament_retract_length": ",".join(["nil"] * target["n_tools"]),
            "retract_speed": ",".join([str(r_speed)] * target["n_tools"]),
            "start_gcode": _append_gcode(base_cfg_tmp["start_gcode"], spec_comment),
            "perimeters": "2",
            "fill_density": "0%",
            "top_solid_layers": "0",
            "bottom_solid_layers": str(base_layers),
            "bottom_shell_thickness": f"{base_h:.2f}",
            "seam_position": "nearest",
            "external_perimeter_speed": "110" if nozzle >= 0.4 else "70",
            "perimeter_speed": "140" if nozzle >= 0.4 else "85",
            "small_perimeter_speed": "110" if nozzle >= 0.4 else "70",
            "slowdown_below_layer_time": ",".join(["1"] * target["n_tools"]),
            "fan_always_on": ",".join(["1"] * target["n_tools"]),
        })
        card_lines.append(
            f"Native `G1 E` + wipe retraction scaled per 3 mm band (speed = **{r_speed} mm/s**, 41.6 mm gap at realistic perimeter speeds)."
        )
        card_lines.append("")
        card_lines.append("| Band (bottom → top) | Z range (mm) | Retract Length (mm) |")
        card_lines.append("|---:|---:|---:|")
        for i, rv in enumerate(r_vals):
            z0 = base_h + i * band_h
            z1 = z0 + band_h
            verify_patterns.append(f"; RETRACT_BAND {i + 1}: {rv:.2f}mm")
            note = " *(control)*" if rv <= 1e-6 else ""
            card_lines.append(f"| {i + 1} | {z0:.1f}–{z1:.1f} | **`{rv:.2f} mm`**{note} |")
        if r_vals[0] <= 1e-6:
            verify_patterns.append("; [retract 0.00mm suppressed]")
            if len(r_vals) > 1 and r_vals[1] > 1e-6:
                verify_patterns.append(f"G1 E{r_vals[1]:.5f}")
        else:
            verify_patterns.append(f"G1 E{r_vals[0]:.5f}")
        if r_vals[-1] > 1e-6:
            verify_patterns.append(f"G1 E{r_vals[-1]:.5f}")

    elif test_kind == "mvs":
        # Compact 20.0 mm MVS towers (8 bands x 2.4 mm + 0.8 mm base = 20.0 mm < 21 mm clearance)
        if nozzle <= 0.25:
            q_min, q_max, q_step, ew = float(params.get("mvs_min", 2.4)), float(params.get("mvs_max", 7.3)), float(params.get("mvs_step", 0.7)), 0.28
        else:
            q_min, q_max, q_step, ew = float(params.get("mvs_min", 6.0)), float(params.get("mvs_max", 20.0)), float(params.get("mvs_step", 2.0)), 0.45
        n_steps = int(round((q_max - q_min) / q_step)) + 1
        q_vals = [round(q_min + i * q_step, 2) for i in range(n_steps)]
        base_h = 0.8
        band_h = round(min(2.4, 19.2 / max(1, len(q_vals))), 2)
        cross_area = lh * (ew - lh) + math.pi * (lh * 0.5) ** 2

        layer_overrides: list[tuple[float, float, dict[str, str]]] = []
        card_lines.append("| Band (front ticks) | Z range (mm) | Flow (mm³/s) | Speed (mm/s) | Safe 85% |")
        card_lines.append("|---:|---:|---:|---:|---:|")
        for i, q in enumerate(q_vals):
            z0 = base_h + i * band_h
            z1 = z0 + band_h
            spd = round(q / cross_area, 1)
            layer_overrides.append((z0, z1, {
                "extruder": "0",
                "layer_height": f"{lh:.2f}",
                "perimeter_speed": f"{spd}",
                "external_perimeter_speed": f"{spd}",
                "small_perimeter_speed": f"{spd}",
            }))
            card_lines.append(f"| {i + 1} | {z0:.1f}–{z1:.1f} | **`{q:.1f}`** | {spd:.0f} | `{q * 0.85:.1f}` |")

        # Stadium is 76x24 mm -> stack in Y (160 mm apart -> 136 mm edge gap >> 67 mm!)
        coords = [(180.0, 95.0), (180.0, 265.0), (85.0, 95.0), (275.0, 265.0)][:n_spools]
        for (fid, slot, entry, _), xy in zip(spools, coords):
            mesh = build_mvs_tower_mesh(len(q_vals), band_h=band_h, base_h=base_h)
            objects.append(CalObject(f"MVS_S{slot}_{entry['color_name']}", mesh, xy, extruder=slot, layer_overrides=layer_overrides))

        base_layers = max(3, int(math.ceil(base_h / lh)))
        cfg_overrides.update({
            "perimeters": "2",
            "fill_density": "0%",
            "top_solid_layers": "0",
            "bottom_solid_layers": str(base_layers),
            "bottom_shell_thickness": f"{base_h:.2f}",
            "seam_position": "rear",
            "external_perimeter_extrusion_width": f"{ew:.2f}",
            "perimeter_extrusion_width": f"{ew:.2f}",
            "max_print_speed": "350",
            "filament_max_volumetric_speed": ",".join(["0"] * target["n_tools"]),
            "cooling": ",".join(["0"] * target["n_tools"]),
            "slowdown_below_layer_time": ",".join(["0"] * target["n_tools"]),
            "fan_always_on": ",".join(["1"] * target["n_tools"]),
        })

    elif test_kind == "swatch":
        sw_lh = 0.20 if nozzle >= 0.4 else 0.10
        coords = [(100.0, 180.0), (260.0, 180.0), (100.0, 75.0), (260.0, 75.0), (180.0, 285.0)][:n_spools]
        for (fid, slot, entry, _), xy in zip(spools, coords):
            mesh = build_swatch_mesh()
            objects.append(CalObject(f"Swatch_S{slot}_{entry['color_name']}", mesh, xy, extruder=slot))
        cfg_overrides.update({
            "layer_height": f"{sw_lh:.2f}",
            "first_layer_height": f"{sw_lh:.2f}",
            "fill_density": "100%",
            "fill_pattern": "rectilinear",
            "top_fill_pattern": "monotonic",
            "perimeters": "2",
        })
        card_lines.append("Steps on each swatch: **`0.2, 0.4, 0.6, 0.8, 1.2, 1.6 mm`** + `2.0 mm` solid face.")

    cfg = build_multi_calibration_config(printer, slot_presets, overrides=cfg_overrides)
    out_3mf = out_dir / f"{test_kind}-multi-{slug}-{printer}.3mf"
    write_calibration_3mf(
        out_3mf,
        objects,
        cfg,
        title=f"MULTI {test_kind.upper()} calibration - {slug}",
    )

    card_path = out_dir / f"{test_kind}_CARD.md"
    result: dict[str, Any] = {
        "test": test_kind,
        "threemf": str(out_3mf),
        "card": str(card_path),
        "printer": printer,
        "spools": [(fid, sl) for fid, sl, _, _ in spools],
    }

    if slice_verify:
        v = verify_slice_3mf(out_3mf, expected_patterns=verify_patterns)
        v["wall_clock"] = estimate_wall_clock(v.get("time"), printer)
        result["slice_verify"] = v
        card_lines += [
            "",
            "## PrusaSlicer 2.9 Verification",
            f"- Status: **{'OK' if v['ok'] else 'FAILED'}**",
            f"- Estimated slice time: `{v.get('time', '?')}` (est. wall-clock incl. Cryo startup: **`{v['wall_clock']}`**)",
            f"- Filament used: `{v.get('grams', '?')} g`",
            f"- Verified G-code markers: `{v.get('matched_count', 0)}/{len(verify_patterns)}`",
        ]
        if v.get("missing"):
            card_lines.append(f"- Missing markers: `{v['missing']}`")

    card_path.write_text("\n".join(card_lines) + "\n", encoding="utf-8")
    return result


def apply_retract_postprocess_if_needed(gcode_path: Path) -> bool:
    """If `gcode_path` carries `; FILAMENT_CAL_RETRACT_SPEC ...`, scale per-band G1 E retractions in place."""
    text = gcode_path.read_text(encoding="utf-8", errors="ignore")
    live = text.split("; prusaslicer_config = begin")[0]
    m = re.search(
        r";\s*FILAMENT_CAL_RETRACT_SPEC\s+base_h=([0-9.]+)\s+band_h=([0-9.]+)\s+"
        r"base_retract=([0-9.]+)\s+retract_speed=([0-9]+)\s+values=([0-9.,]+)",
        live,
    )
    if not m:
        return False
    from tools import retract_postprocess as RP
    vals = [float(x) for x in m.group(5).split(",") if x.strip()]
    RP.process_gcode(
        gcode_path,
        base_h=float(m.group(1)),
        band_h=float(m.group(2)),
        base_retract=float(m.group(3)),
        values=vals,
        retract_speed=int(m.group(4)),
    )
    return True


def verify_slice_3mf(threemf_path: Path, expected_patterns: list[str] | None = None) -> dict[str, Any]:
    """Slice a generated `.3mf` with PrusaSlicer 2.9 CLI into a temp G-code file and verify markers."""
    expected_patterns = expected_patterns or []
    if not PRUSASLICER.exists():
        return {"ok": False, "error": f"PrusaSlicer binary not found at {PRUSASLICER}"}

    with tempfile.TemporaryDirectory(prefix="filcal_") as td:
        out_gcode = Path(td) / "verify.gcode"
        cmd = [str(PRUSASLICER), "--export-gcode", "--output", str(out_gcode), str(threemf_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not out_gcode.exists():
            return {
                "ok": False,
                "returncode": proc.returncode,
                "stderr": (proc.stderr or "")[-1200:],
                "stdout": (proc.stdout or "")[-1200:],
            }
        apply_retract_postprocess_if_needed(out_gcode)
        text = out_gcode.read_text(encoding="utf-8", errors="ignore")
        # Strip trailing PrusaSlicer config comment block so marker verification only checks live G-code!
        live_gcode = text.split("; prusaslicer_config = begin")[0]
        time_m = re.search(r"; estimated printing time \(normal mode\) = (.+)", text)
        grams_m = re.search(r"; total filament used \[g\] = ([0-9.]+)", text)
        if not grams_m:
            grams_m = re.search(r"; filament used \[g\] = ([0-9., ]+)", text)
        grams = None
        if grams_m:
            vals = [float(x) for x in grams_m.group(1).split(",") if x.strip()]
            grams = round(sum(vals), 2)

        missing = [p for p in expected_patterns if p not in live_gcode]
        return {
            "ok": len(missing) == 0,
            "time": time_m.group(1).strip() if time_m else "unknown",
            "grams": grams,
            "matched_count": len(expected_patterns) - len(missing),
            "missing": missing,
            "gcode_lines": text.count("\n"),
        }
