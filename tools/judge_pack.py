#!/usr/bin/env python3
"""Build an objective, multi-elevation + macro-speck + seam-roughness Judge Evidence Pack.

Why this exists:
  Standard horizon previews hide miscolorings on undersides/top bevels, tiny high-contrast stray
  specks (e.g., 0.1-1.5 mm² dots on glasses rims, nose bridges, or cuffs), and sawtooth seam
  roughness on long garment edges (like the back jacket).
  This script renders exact sub-triangle paint across:
    1. `judge/exterior_12views.png`: +35 deg / 0 deg / -35 deg x Front/Right/Back/Left
    2. `judge/zones_8views.png`: zoomed oblique upper & lower body views (+30 deg / -35 deg)
    3. `judge/specks_sheet.png`: top 16 smallest isolated islands (0.05..20 mm²) at tight 12 mm zoom
    4. `judge/seams_closeup.png`: tight 28 mm macro crops of long garment/back/side/face seams
  plus exact per-cluster PREV -> NEW regression diffs into `judge/JUDGE_BRIEF.md`.

Usage:
  .venv/bin/python tools/judge_pack.py jobs/NEW_JOB [--prev jobs/PREV_JOB] [--ref CONCEPT.png]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from indx import audit as A
from indx import colorize as C
from indx import threemf as T3


def _find_3mf(job_or_file: Path) -> tuple[Path, Path | None]:
    if job_or_file.is_file():
        return job_or_file, job_or_file.parent
    cands = sorted(job_or_file.glob("*.3mf"))
    if not cands:
        raise FileNotFoundError(f"No .3mf found in {job_or_file}")
    return cands[0], job_or_file


def _cam_vec(az_deg: float, el_deg: float) -> np.ndarray:
    """Unit vector pointing FROM target TO camera. az=0 is front (-Y), az=+90 is right (+X)."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    ce = math.cos(el)
    return np.array([ce * math.sin(az), -ce * math.cos(az), math.sin(el)], dtype=np.float64)


def _slot_lut_and_names(pr: dict, max_slot: int) -> tuple[np.ndarray, dict[int, str]]:
    conf = pr.get("config") or {}
    hexes = A._slot_hexes_from_config(conf, max_slot)
    lut = np.zeros((max_slot + 1, 3), dtype=np.float32)
    lut[0] = (0.7, 0.7, 0.7)
    for i in range(1, max_slot + 1):
        h = hexes[i - 1] if i - 1 < len(hexes) else "#888888"
        lut[i] = np.array(C.hex_to_srgb(h), dtype=np.float32)
    raw_ids = conf.get("filament_settings_id", "")
    names = [p.strip().strip('"') for p in raw_ids.split(";")] if raw_ids else []
    slot_map = {}
    for i in range(1, max_slot + 1):
        h = hexes[i - 1] if i - 1 < len(hexes) else ""
        nm = names[i - 1] if i - 1 < len(names) else f"Slot {i}"
        slot_map[i] = f"T{i} ({h} {nm})".strip()
    return lut, slot_map


def _diff_clusters(
    mesh: trimesh.Trimesh,
    dom_prev: np.ndarray,
    dom_new: np.ndarray,
    min_mm2: float = 0.5,
) -> tuple[float, int, list[dict]]:
    changed = dom_prev != dom_new
    if not changed.any():
        return 0.0, 0, []
    areas = mesh.area_faces
    centers = mesh.triangles_center
    total_mm2 = float(areas[changed].sum())
    n_changed = int(changed.sum())
    fa = mesh.face_adjacency
    same_pair = (
        changed[fa[:, 0]]
        & changed[fa[:, 1]]
        & (dom_prev[fa[:, 0]] == dom_prev[fa[:, 1]])
        & (dom_new[fa[:, 0]] == dom_new[fa[:, 1]])
    )
    e = fa[same_pair]
    n = len(dom_new)
    g = sparse.csr_matrix((np.ones(len(e), dtype=np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    _, comp = connected_components(g + g.T, directed=False)
    clusters = []
    for cid in np.unique(comp[changed]):
        m = (comp == cid) & changed
        a = float(areas[m].sum())
        if a < min_mm2:
            continue
        f0 = int(np.flatnonzero(m)[0])
        c = centers[m]
        ctr = (c * areas[m, None]).sum(axis=0) / max(a, 1e-9)
        clusters.append({
            "area_mm2": round(a, 2),
            "faces": int(m.sum()),
            "from": int(dom_prev[f0]),
            "to": int(dom_new[f0]),
            "center": [round(float(x), 1) for x in ctr],
            "z_range": [round(float(c[:, 2].min()), 1), round(float(c[:, 2].max()), 1)],
        })
    clusters.sort(key=lambda d: -d["area_mm2"])
    return total_mm2, n_changed, clusters


def _find_small_islands(
    mesh: trimesh.Trimesh,
    dom: np.ndarray,
    min_mm2: float = 0.06,
    max_mm2: float = 15.0,
    top_k: int = 16,
) -> list[dict]:
    """Find small isolated color islands (0.06..15 mm²) enclosed by 1-2 neighbor slots.

    Catches single-triangle glasses dots, wrist-cuff dots, nose-bridge specks, and mouth-corner
    lobes that area-weighted hotspot rankers bury below large split panels.
    """
    areas = mesh.area_faces
    centers = mesh.triangles_center
    normals = mesh.face_normals
    fa = mesh.face_adjacency
    n = len(dom)
    same = dom[fa[:, 0]] == dom[fa[:, 1]]
    e = fa[same]
    g = sparse.csr_matrix((np.ones(len(e), dtype=np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    nc, comp = connected_components(g + g.T, directed=False)
    comp_area = np.bincount(comp, weights=areas, minlength=nc)
    cand_cids = np.flatnonzero((comp_area >= min_mm2) & (comp_area <= max_mm2))

    # Build border adjacency list only for candidate components
    diff_e = fa[~same]
    c0, c1 = comp[diff_e[:, 0]], comp[diff_e[:, 1]]
    d0, d1 = dom[diff_e[:, 0]], dom[diff_e[:, 1]]
    cand_set = set(int(x) for x in cand_cids)
    nbs_by_cid: dict[int, set[int]] = {}
    for a_c, b_c, a_d, b_d in zip(c0, c1, d0, d1):
        ac, bc = int(a_c), int(b_c)
        if ac in cand_set:
            nbs_by_cid.setdefault(ac, set()).add(int(b_d))
        if bc in cand_set:
            nbs_by_cid.setdefault(bc, set()).add(int(a_d))

    islands = []
    for cid in cand_cids:
        cid_i = int(cid)
        nbs = sorted(nbs_by_cid.get(cid_i, set()))
        if not nbs or len(nbs) > 3:
            continue
        mf = comp == cid_i
        a = float(comp_area[cid_i])
        sl = int(dom[np.flatnonzero(mf)[0]])
        w = areas[mf]
        ctr = (centers[mf] * w[:, None]).sum(axis=0) / max(a, 1e-9)
        nrm = (normals[mf] * w[:, None]).sum(axis=0)
        nlen = float(np.linalg.norm(nrm))
        nrm = nrm / nlen if nlen > 1e-6 else np.array([0.0, -1.0, 0.0])
        # Prioritize strictly enclosed single-neighbor specks (len(nbs)==1) and compact pockets
        priority = (0 if len(nbs) == 1 else 1, -a if len(nbs) > 1 else a)
        islands.append({
            "priority": priority,
            "area_mm2": round(a, 2),
            "faces": int(mf.sum()),
            "slot": sl,
            "nbs": nbs,
            "center": ctr,
            "normal": nrm,
        })
    islands.sort(key=lambda d: d["priority"])
    return islands[:top_k]


def _load_report(job_dir: Path | None) -> dict:
    if job_dir is None:
        return {}
    p = job_dir / "report.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def build_judge_pack(
    new_path: Path,
    prev_path: Path | None = None,
    ref_path: Path | None = None,
    res: int = 440,
) -> Path:
    new_3mf, new_dir = _find_3mf(new_path)
    out_dir = (new_dir or new_3mf.parent) / "judge"
    out_dir.mkdir(parents=True, exist_ok=True)

    pr = T3.read_project(new_3mf)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    codes = pr["codes"]
    base = pr["base"]
    dom = A._dominant_slots(codes, base)
    max_slot = max(int(dom.max()), base, 1)
    lut, slot_map = _slot_lut_and_names(pr, max_slot)

    bmin, bmax = mesh.bounds
    ext = bmax - bmin
    mid = 0.5 * (bmin + bmax)
    full_size = float(max(ext) * 1.12)
    z0, z1 = float(bmin[2]), float(bmax[2])
    h = z1 - z0

    # 1. 12-angle multi-elevation exterior sheet: el = +35, 0, -35 x Front/Right/Back/Left
    ext_imgs = []
    elevs = [(+35, "TOP +35"), (0, "LEVEL 0"), (-35, "UNDER -35")]
    azs = [(0, "Front"), (90, "Right"), (180, "Back"), (-90, "Left")]
    for el, el_lbl in elevs:
        for az, az_lbl in azs:
            im = A._render_sub_ortho(
                mesh, lut, dom, codes, base,
                center=mid, size=full_size, cam_dir=_cam_vec(az, el),
                res=res, title=f"{el_lbl} | {az_lbl}",
            )
            ext_imgs.append(im)
    ext_path = out_dir / "exterior_12views.png"
    A._grid_sheet(ext_imgs, cols=4).save(ext_path)

    # 2. 8-angle zoomed upper & lower oblique sheet
    upper_ctr = np.array([mid[0], mid[1], z0 + 0.72 * h])
    upper_size = float(max(ext[0], ext[1], 0.45 * h) * 1.05)
    lower_ctr = np.array([mid[0], mid[1], z0 + 0.27 * h])
    lower_size = float(max(ext[0], ext[1], 0.54 * h) * 1.08)

    zone_imgs = []
    zone_specs = [
        ("HEAD +30 L", upper_ctr, upper_size, -45, +30),
        ("HEAD +30 R", upper_ctr, upper_size, +45, +30),
        ("HEAD -35 L", upper_ctr, upper_size, -45, -35),
        ("HEAD -35 R", upper_ctr, upper_size, +45, -35),
        ("BODY +30 L", lower_ctr, lower_size, -45, +30),
        ("BODY +30 R", lower_ctr, lower_size, +45, +30),
        ("BODY -35 L", lower_ctr, lower_size, -45, -35),
        ("BODY -35 R", lower_ctr, lower_size, +45, -35),
    ]
    for title, ctr, sz, az, el in zone_specs:
        im = A._render_sub_ortho(
            mesh, lut, dom, codes, base,
            center=ctr, size=sz, cam_dir=_cam_vec(az, el),
            res=res, title=title,
        )
        zone_imgs.append(im)
    zones_path = out_dir / "zones_8views.png"
    A._grid_sheet(zone_imgs, cols=4).save(zones_path)

    # 3. Tight macro sheet of smallest isolated stray specks / islands (0.06..15 mm²)
    islands = _find_small_islands(mesh, dom, min_mm2=0.06, max_mm2=15.0, top_k=16)
    speck_imgs = []
    for idx, isl in enumerate(islands, 1):
        ctr = isl["center"]
        cam, _ = A._pick_clear_cam(mesh, ctr, isl["normal"])
        sz = max(10.0, min(22.0, math.sqrt(isl["area_mm2"]) * 6.0 + 7.0))
        title = f"S{idx} T{isl['slot']} ({isl['area_mm2']:.2f}mm²) nb={isl['nbs']} [{ctr[0]:.1f},{ctr[1]:.1f},{ctr[2]:.1f}]"
        im = A._render_sub_ortho(
            mesh, lut, dom, codes, base,
            center=ctr, size=sz, cam_dir=cam,
            res=360, title=title,
            highlight_center=ctr, highlight_radius_mm=max(1.2, math.sqrt(isl["area_mm2"]) * 0.9),
        )
        speck_imgs.append(im)
    specks_path = out_dir / "specks_sheet.png"
    if speck_imgs:
        A._grid_sheet(speck_imgs, cols=4).save(specks_path)

    # 4. Tight 28 mm macro seam-smoothness sheet (back seam, side seams, chest, mouth, nose/glasses, wrists)
    seam_specs = [
        ("BACK SEAM (roughness)", np.array([mid[0], bmax[1] * 0.4, z0 + 0.36 * h]), 34.0, 180, 0),
        ("LEFT SIDE SEAM",        np.array([bmin[0] * 0.5, mid[1], z0 + 0.36 * h]), 34.0, -90, 0),
        ("RIGHT SIDE SEAM",       np.array([bmax[0] * 0.5, mid[1], z0 + 0.36 * h]), 34.0, +90, 0),
        ("FRONT CHEST SEAM",      np.array([mid[0], bmin[1] * 0.6, z0 + 0.37 * h]), 34.0, 0, +15),
        ("FACE / NOSE / BRIDGE",  np.array([mid[0] - 0.05 * ext[0], bmin[1] * 0.7, z0 + 0.62 * h]), 28.0, 0, 0),
        ("MOUTH / CORNERS",       np.array([mid[0] - 0.06 * ext[0], bmin[1] * 0.7, z0 + 0.53 * h]), 24.0, 0, -10),
        ("LEFT WRIST / HEM -45",  np.array([bmin[0] * 0.7, mid[1], z0 + 0.22 * h]), 26.0, -35, -45),
        ("RIGHT WRIST / HEM -45", np.array([bmax[0] * 0.7, bmin[1] * 0.4, z0 + 0.22 * h]), 26.0, +35, -45),
    ]
    seam_imgs = []
    for title, ctr, sz, az, el in seam_specs:
        im = A._render_sub_ortho(
            mesh, lut, dom, codes, base,
            center=ctr, size=sz, cam_dir=_cam_vec(az, el),
            res=420, title=title,
        )
        seam_imgs.append(im)
    seams_path = out_dir / "seams_closeup.png"
    A._grid_sheet(seam_imgs, cols=4).save(seams_path)

    # 5. Quantitative report & optional version diff
    rep_new = _load_report(new_dir)
    sub_faces = int(sum(len(str(c)) > 2 for c in codes))
    lines = [
        f"# Paint Judge Brief — `{new_3mf.parent.name}`",
        "",
        f"- **3MF:** `{new_3mf}`",
        f"- **Geometry:** `{len(mesh.faces):,}` faces · `{ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f} mm` · `{sub_faces:,}` sub-triangle smoothed faces",
    ]
    if ref_path is not None:
        lines.append(f"- **Concept Reference:** `{ref_path.resolve()}`")
    lines.extend([
        "",
        "## Evidence Images to Inspect (read ALL of them)",
        f"- Multi-elevation 12-view exterior (`+35° / 0° / -35°`): `{ext_path.resolve()}`",
        f"- Zoomed Head & Body oblique 8-view (`+30° / -35°`): `{zones_path.resolve()}`",
        f"- Tight macro stray-speck & isolated-island sheet (0.06..15 mm²): `{specks_path.resolve()}`",
        f"- Tight 28 mm seam-smoothness close-ups (back/side/chest/mouth/bridge/wrists): `{seams_path.resolve()}`",
    ])
    for rel, label in [
        ("audit/audit_macro.png", "Macro seam/bleed audit hotspots"),
        ("qa/qa_macro_sheet.png", "Occluder-culled & contact-zone Paint-QA macro sheet"),
        ("inspect/check_violations.png", "Check sliver violations"),
    ]:
        p = (new_dir or new_3mf.parent) / rel
        if p.exists():
            lines.append(f"- {label}: `{p.resolve()}`")

    lines.append("\n## Active Palette")
    areas = mesh.area_faces
    tot_area = float(areas.sum())
    for i in range(1, max_slot + 1):
        a = float(areas[dom == i].sum())
        if a > 0.01:
            lines.append(f"- {slot_map[i]}: `{a:.1f} mm²` ({100 * a / tot_area:.1f}%)")

    if islands:
        lines.append(f"\n## Smallest Isolated Islands (`0.06..15 mm²`, top {len(islands)} shown in `specks_sheet.png`)")
        lines.append("| Tile | Slot | Area (mm²) | Neighbors | Center (mm) |")
        lines.append("|---|---|---:|---|---|")
        for idx, isl in enumerate(islands, 1):
            c = isl["center"]
            lines.append(f"| S{idx} | T{isl['slot']} | {isl['area_mm2']:.2f} | `{isl['nbs']}` | `[{c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}]` |")

    sl_new = rep_new.get("slice") or {}
    if sl_new:
        lines.append("\n## Slice Metrics")
        lines.append(
            f"- **New (`{new_3mf.parent.name}`):** time `{sl_new.get('print_time')}` · "
            f"`{sl_new.get('total_grams')} g` · `{sl_new.get('toolchanges')}` tool changes"
        )

    if prev_path is not None:
        prev_3mf, prev_dir = _find_3mf(prev_path)
        rep_prev = _load_report(prev_dir)
        sl_prev = rep_prev.get("slice") or {}
        if sl_prev:
            lines.append(
                f"- **Prev (`{prev_3mf.parent.name}`):** time `{sl_prev.get('print_time')}` · "
                f"`{sl_prev.get('total_grams')} g` · `{sl_prev.get('toolchanges')}` tool changes"
            )
        pr_prev = T3.read_project(prev_3mf)
        dom_prev = A._dominant_slots(pr_prev["codes"], pr_prev["base"])
        lines.append(f"\n## Version Regression Diff (`{prev_3mf.parent.name}` -> `{new_3mf.parent.name}`)")
        if len(dom_prev) == len(dom):
            tot_mm2, n_chg, clusters = _diff_clusters(mesh, dom_prev, dom, min_mm2=0.5)
            lines.append(f"- Total dominant-slot changed area: **`{tot_mm2:.2f} mm²`** (`{n_chg:,}` faces, `{len(clusters)}` clusters >= 0.5 mm²)")
            if clusters:
                lines.append("\n| Area (mm²) | Change | Center (mm) | Z Range (mm) |")
                lines.append("|---:|---|---|---|")
                for cl in clusters[:30]:
                    lines.append(
                        f"| {cl['area_mm2']:.2f} | T{cl['from']} -> T{cl['to']} | "
                        f"`{cl['center']}` | `{cl['z_range'][0]}..{cl['z_range'][1]}` |"
                    )
        else:
            lines.append(f"- Face counts differ (`{len(dom_prev):,}` vs `{len(dom):,}`); visual comparison only.")

    for tag, d in [("New", new_dir), ("Prev", prev_path if prev_path and prev_path.is_dir() else None)]:
        if d is None:
            continue
        ap = d / "audit" / "audit_report.json"
        if ap.exists():
            ar = json.loads(ap.read_text(encoding="utf-8"))
            s = ar.get("summary") or ar
            lines.append(f"\n### Audit Summary ({tag}: `{d.name}`)")
            lines.append(
                f"- Flagged: `{s.get('flagged_mm2', '?')} mm²` "
                f"(off-valley `{s.get('off_valley_mm2', '?')}`, split-panel `{s.get('split_panel_mm2', '?')}`, "
                f"frayed `{s.get('frayed_mm2', '?')}`, micro-islands `{s.get('micro_island_mm2', '?')}`)"
            )

    brief_path = out_dir / "JUDGE_BRIEF.md"
    brief_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote judge pack: {brief_path}")
    print(f"  12-view exterior : {ext_path}")
    print(f"  8-view zones     : {zones_path}")
    print(f"  specks sheet     : {specks_path} ({len(islands)} islands)")
    print(f"  seams close-up   : {seams_path}")
    return brief_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a multi-elevation + macro-speck Paint Judge Pack.")
    ap.add_argument("job", type=Path, help="New job folder or .3mf")
    ap.add_argument("--prev", type=Path, default=None, help="Previous job folder or .3mf for regression diff")
    ap.add_argument("--ref", type=Path, default=None, help="Optional concept art / reference image")
    ap.add_argument("--res", type=int, default=440, help="Per-panel resolution in pixels")
    args = ap.parse_args()
    build_judge_pack(args.job, args.prev, args.ref, res=args.res)


if __name__ == "__main__":
    main()
