"""Depth-based engraved lettering and G-code front-wall / per-layer tool-change auditing.

Promoted from the Bosnia 2026 lessons (`jobs/_bosnia/v5/step_i_text.py`, `gcode_face.py`, `layer_tools.py`):
- Engraved text painted per triangle from a UV texture slices ragged; painting the full engraving walls
  slices bold and closes letter counters (B, a, 0, 6). Fitting a robust cubic surface to the face,
  thresholding at half the engraving depth on a 25 um grid, and encoding at sub-triangle depth 2 (16
  leaves/face) yields crisp sliced lettering.
- Judge lettering on the sliced G-code (`render_gcode_face`), not only the mesh paint render.
- Count tool visits per layer and 10 mm Z band (`layer_tool_report`) before pruning colors.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import griddata

from . import subpaint as SP
from .threemf import mmu_code

DEFAULT_SLOT_RGB: dict[int, tuple[int, int, int]] = {
    1: (45, 48, 52),
    2: (242, 236, 224),
    3: (246, 191, 139),
    4: (92, 128, 76),
    5: (197, 51, 36),
    6: (87, 54, 28),
    7: (47, 86, 162),
    8: (207, 166, 81),
}


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.strip().strip('"').lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (160, 160, 160)


def _cubic_design(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.c_[
        np.ones_like(u), u, v,
        u * u, u * v, v * v,
        u ** 3, u * u * v, u * v * v, v ** 3,
    ]


def paint_engraved_text(
    mesh: trimesh.Trimesh,
    region_mask: np.ndarray,
    bg_slot: int,
    text_slot: int,
    depth_axis: int = 1,
    inward_sign: float = 1.0,
    edge_mm: float = -0.5,
    core_mm: float = -0.7,
    hole_mm2: float = 0.1,
    px_mm: float = 0.025,
    top_cutoff: float | None = None,
    sub_depth: int = 2,
    extent: tuple[float, float, float, float] | None = None,
    base_slot: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Paint engraved text inside `region_mask` from sculpted depth behind a robust cubic surface fit.

    Coordinates: `depth_axis` is the axis normal to the engraved plaque (default 1 = Y on a front-facing
    `-Y` base). `inward_sign` is +1 when deeper engraving increases that coordinate (front `-Y` plaque
    going into `+Y`) and -1 when deeper engraving decreases it (e.g. top `+Z` plaque going into `-Z`).
    Depth values are negative inside the engraving (`edge_mm` = half engraving depth, `core_mm` = floor).

    `extent` = (u0, u1, v0, v1) sets the depth grid (padded 0.5 mm); default: the region's vertex bounds.
    The grid's origin decides where the 25 um pixels fall, so a caller that selects the region with a box
    passes that box to reproduce a result exactly (Bosnia v9's text used the box).

    Returns `(faces, slots, codes, info)` where `codes` carries depth-`sub_depth` PrusaSlicer
    `mmu_segmentation` hex strings (empty string where a face is pure `base_slot`, the object's default
    extruder; default `bg_slot`).
    """
    reg = np.asarray(region_mask, dtype=bool)
    fi = np.flatnonzero(reg)
    if len(fi) == 0:
        return np.array([], np.int32), np.array([], np.int16), np.array([], dtype=str), {
            "faces": 0, "split_faces": 0, "letter_pieces": 0, "letter_area_mm2": 0.0,
        }
    axes = [a for a in (0, 1, 2) if a != depth_axis]
    u_ax, v_ax = axes[0], axes[1]
    V, F = mesh.vertices, mesh.faces
    vi = np.unique(F[fi])
    u, v, w = V[vi, u_ax], V[vi, v_ax], V[vi, depth_axis] * inward_sign

    M = _cubic_design(u, v)
    wt = np.ones(len(u), dtype=np.float64)
    for _ in range(10):
        co = np.linalg.lstsq(M * wt[:, None], w * wt, rcond=None)[0]
        r = w - M @ co
        s = np.median(np.abs(r)) * 1.5 + 1e-3
        wt = 1.0 / np.maximum(1.0, np.abs(r) / s)

    # r > 0 means deeper into the surface; negate so engraving is negative (matching edge_mm / core_mm).
    u0, u1, v0, v1 = extent if extent is not None else (u.min(), u.max(), v.min(), v.max())
    gu = np.arange(float(u0) - 0.5, float(u1) + 0.5, px_mm)
    gv = np.arange(float(v0) - 0.5, float(v1) + 0.5, px_mm)
    GU, GV = np.meshgrid(gu, gv)
    depth = griddata(np.c_[u, v], -r, (GU, GV), method="linear", fill_value=0.0)
    depth = ndi.gaussian_filter(depth, max(0.5, 0.05 / px_mm))

    lab_img, n_comp = ndi.label(depth < edge_mm)
    keep = np.unique(lab_img[(depth < core_mm) & (lab_img > 0)])
    if top_cutoff is not None:
        top = np.unique(lab_img[GV > top_cutoff])
        keep = np.setdiff1d(keep, top)
    mask = np.isin(lab_img, keep)
    if hole_mm2 > 0:
        holes, _ = ndi.label(~mask)
        hsize = np.bincount(holes.ravel()) * px_mm * px_mm
        mask |= (hsize[holes] < hole_mm2) & (holes > 0)

    corners, fold = SP.grid(sub_depth)
    bary = corners.mean(1)
    P = np.einsum("lk,fkd->fld", bary, V[F[fi]])
    iu = np.clip(np.round((P[..., u_ax] - gu[0]) / px_mm).astype(int), 0, len(gu) - 1)
    iv = np.clip(np.round((P[..., v_ax] - gv[0]) / px_mm).astype(int), 0, len(gv) - 1)
    sub = np.where(mask[iv, iu], int(text_slot), int(bg_slot))

    codes, slots = [], []
    split_faces = 0
    for row in sub:
        tree = fold(row)
        if isinstance(tree, int):
            codes.append("" if tree == (bg_slot if base_slot is None else base_slot) else mmu_code(tree))
            slots.append(tree)
        else:
            codes.append(SP.encode(tree))
            split_faces += 1
            slots.append(int(text_slot) if (row == text_slot).sum() * 2 >= len(row) else int(bg_slot))

    slots_arr = np.array(slots, dtype=np.int16)
    info = {
        "faces": int(len(fi)),
        "split_faces": int(split_faces),
        "letter_pieces": int(len(keep)),
        "total_depth_pieces": int(n_comp),
        "letter_area_mm2": round(float(mask.sum() * px_mm * px_mm), 2),
        "text_area_mm2": round(float(mesh.area_faces[fi][slots_arr == text_slot].sum()), 2),
    }
    return fi.astype(np.int32), slots_arr, np.array(codes), info


def layer_tool_report(gcode_path: Path, min_mm: float = 20.0) -> dict:
    """Analyze ASCII G-code for per-layer tool visits, cheap visits (< min_mm extruded), and 10 mm Z bands."""
    z, tool = 0.0, None
    relative_e = True
    prev_e = 0.0
    per: dict[float, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    swaps: dict[float, int] = defaultdict(int)

    with Path(gcode_path).open(errors="ignore") as fh:
        for line in fh:
            if line.startswith(";Z:"):
                try:
                    z = round(float(line[3:].strip()), 2)
                except ValueError:
                    pass
                continue
            s = line.strip()
            if not s or s.startswith(";"):
                continue
            if s.startswith("M83"):
                relative_e = True
                continue
            if s.startswith("M82"):
                relative_e = False
                continue
            if s.startswith("G92"):
                m = re.search(r"E(-?[\d.]+)", s)
                if m:
                    prev_e = float(m.group(1))
                continue
            # INDX macro ("T0 S1 L0 D0") or standard tool pick ("T0")
            m_tool = re.match(r"^T(\d+)(?:\s|$)", s)
            if m_tool:
                t = int(m_tool.group(1))
                if tool is not None and t != tool:
                    swaps[z] += 1
                tool = t
                continue
            if s.startswith("G1 ") and "E" in s and tool is not None:
                m_e = re.search(r"\bE(-?[\d.]+)", s)
                if m_e:
                    e_val = float(m_e.group(1))
                    de = e_val if relative_e else (e_val - prev_e)
                    if not relative_e:
                        prev_e = e_val
                    if de > 0:
                        per[z][tool + 1] += de

    cheap_by_tool: dict[int, list[float]] = defaultdict(list)
    for zz, tools in per.items():
        for t, mm in tools.items():
            if mm < min_mm:
                cheap_by_tool[t].append(zz)

    bands: dict[int, list[float]] = defaultdict(lambda: [0, 0.0])
    for zz, tools in per.items():
        b = int(zz // 10) * 10
        bands[b][0] += 1
        bands[b][1] += len(tools)

    return {
        "layers": len(per),
        "swaps": int(sum(swaps.values())),
        "min_mm": float(min_mm),
        "cheap_visits": int(sum(len(v) for v in cheap_by_tool.values())),
        "cheap_by_tool": {
            t: {"count": len(zs), "z_min": round(min(zs), 1), "z_max": round(max(zs), 1)}
            for t, zs in sorted(cheap_by_tool.items())
        },
        "mean_tools_by_10mm_band": {b: round(v[1] / v[0], 1) for b, v in sorted(bands.items())},
    }


def render_gcode_face(
    gcode_paths: list[Path],
    out_path: Path,
    x_range: tuple[float, float],
    z_range: tuple[float, float],
    y_max: float,
    bed_origin: tuple[float, float] = (0.0, 0.0),
    slot_colors: dict[int, str | tuple[int, int, int]] | None = None,
    scale_px_mm: int = 40,
    layer_height: float = 0.2,
) -> Path:
    """Render the frontmost `External perimeter` extrusions from ASCII G-code as seen from the front (-Y).

    Stack multiple G-code files vertically for direct before/after comparison of engraved text or small
    front-facing details as PrusaSlicer actually slices them.
    """
    palette = dict(DEFAULT_SLOT_RGB)
    for k, v in (slot_colors or {}).items():
        palette[int(k)] = _hex_to_rgb(v) if isinstance(v, str) else tuple(int(c) for c in v)

    x0_box, x1_box = float(x_range[0]), float(x_range[1])
    z0_box, z1_box = float(z_range[0]), float(z_range[1])
    cx, cy = float(bed_origin[0]), float(bed_origin[1])
    W = max(1, int(round((x1_box - x0_box) * scale_px_mm)))
    H = max(1, int(round((z1_box - z0_box) * scale_px_mm)))
    lh_px = max(1, int(round(layer_height * scale_px_mm)) - 1)

    rows: list[Image.Image] = []
    for path in gcode_paths:
        segs = []
        tool, z, x, y, typ = 1, 0.0, 0.0, 0.0, ""
        relative_e, prev_e = True, 0.0
        with Path(path).open(errors="ignore") as fh:
            for line in fh:
                if line.startswith(";TYPE:"):
                    typ = line[6:].strip()
                    continue
                s = line.strip()
                if s.startswith("M83"):
                    relative_e = True
                    continue
                if s.startswith("M82"):
                    relative_e = False
                    continue
                if s.startswith("G92"):
                    m = re.search(r"E(-?[\d.]+)", s)
                    if m:
                        prev_e = float(m.group(1))
                    continue
                m = re.match(r"^T(\d+)\b", s)
                if m:
                    tool = int(m.group(1)) + 1
                    continue
                if not s.startswith(("G1 ", "G0 ")):
                    continue
                nx, ny, nz, de = x, y, z, 0.0
                for k, val in re.findall(r"([XYZE])(-?[\d.]+)", s):
                    fv = float(val)
                    if k == "X":
                        nx = fv
                    elif k == "Y":
                        ny = fv
                    elif k == "Z":
                        nz = fv
                    else:
                        de = fv if relative_e else (fv - prev_e)
                        if not relative_e:
                            prev_e = fv
                if de > 0 and typ == "External perimeter":
                    segs.append((x - cx, y - cy, nx - cx, ny - cy, nz, tool))
                x, y, z = nx, ny, nz

        zbuf = np.full((H, W), np.inf)
        img = np.full((H, W, 3), 240, np.uint8)
        if segs:
            a = np.asarray(segs, dtype=np.float64)
            sel = (np.minimum(a[:, 1], a[:, 3]) < y_max) & (a[:, 4] > z0_box) & (a[:, 4] < z1_box)
            for sx0, sy0, sx1, sy1, zz, t in a[sel]:
                n = max(2, int(abs(sx1 - sx0) * scale_px_mm) + 1)
                xs = np.linspace(sx0, sx1, n)
                ys = np.linspace(sy0, sy1, n)
                px = np.round((xs - x0_box) * scale_px_mm).astype(int)
                ok = (px >= 0) & (px < W) & (ys < y_max)
                r0 = max(0, int(H - (zz - z0_box) * scale_px_mm))
                rslice = slice(r0, min(H, r0 + lh_px))
                col = palette.get(int(t), (255, 0, 255))
                for xp, yy in zip(px[ok], ys[ok]):
                    front = yy < zbuf[rslice, xp]
                    zbuf[rslice, xp] = np.where(front, yy, zbuf[rslice, xp])
                    img[rslice, xp][front] = col

        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((4, 4), Path(path).name, fill=(0, 0, 0))
        rows.append(im)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv = Image.new("RGB", (W, sum(r.size[1] + 4 for r in rows) - 4), (0, 0, 0))
    y_cur = 0
    for r in rows:
        cv.paste(r, (0, y_cur))
        y_cur += r.size[1] + 4
    cv.save(out_path)
    return out_path
