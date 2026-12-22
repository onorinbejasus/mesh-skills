"""Enlarged macro paint audit and paint-zoom helpers for multi-tool 3MF projects.

Why this exists:
  Full-body previews (front/side/back) hide 1-5 mm² color bleeds, off-valley seam
  overshoots, ragged fringes, and underside/top strap errors that jump out immediately
  when a model is enlarged 150-250% for inspection or painting.

Provides:
  1. `audit_3mf(...)`: Scans 100% of triangles across all angles (including undersides,
     tops, and tucked crevices) for off-valley seam bleeds, jagged fringes, and stray
     micro-islands, then renders a zoomed-in Macro Audit Contact Sheet (`audit_macro.png`)
     aimed straight along each hotspot's surface normal + a 6-direction overview
     (`audit_6views.png` including Top and Bottom).
  2. `make_paint_zoom_3mf(...)`: Creates an enlarged temporary painting 3MF (default 2.5x)
     with optional high-contrast audit colors so tiny seams are effortless to spot and
     hand-paint in PrusaSlicer without touching the printable project's scale, pins,
     or baked M601 pauses.
  3. `transfer_paint_3mf(...)`: Copies exact `mmu_segmentation` paint codes (including all
     sub-triangle brush detail) from an enlarged `paint-zoom` save right back onto the
     printable target 3MF without disturbing scale, orientation, pins, or pauses.
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import colorize as C
from . import details as D
from . import sculpt as SC
from . import threemf as T3
from . import userpaint as UP


# High-contrast vivid palette for `--contrast` mode in `paint-zoom`
CONTRAST_HEXES = [
    "#FF1E56",  # T1 Vivid Magenta-Red
    "#00E5FF",  # T2 Electric Cyan
    "#FFE600",  # T3 Bright Yellow
    "#2979FF",  # T4 Vivid Royal Blue
    "#00E676",  # T5 Neon Green
    "#FF6D00",  # T6 Bright Orange
    "#D500F9",  # T7 Vivid Purple
    "#FFFFFF",  # T8 Pure White
]


@dataclass
class Hotspot:
    rank: int
    kind: str
    score: float
    area_mm2: float
    n_faces: int
    center: np.ndarray
    normal: np.ndarray
    slot_pair: tuple[int, int]
    view_label: str
    frac_off_valley: float
    frac_frayed: float
    faces: np.ndarray

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "kind": self.kind,
            "score": round(float(self.score), 3),
            "area_mm2": round(float(self.area_mm2), 2),
            "n_faces": int(self.n_faces),
            "center_mm": [round(float(x), 2) for x in self.center],
            "normal": [round(float(x), 2) for x in self.normal],
            "slot_pair": [int(self.slot_pair[0]), int(self.slot_pair[1])],
            "view_label": self.view_label,
            "frac_off_valley": round(float(self.frac_off_valley), 2),
            "frac_frayed": round(float(self.frac_frayed), 2),
        }


def _slot_hexes_from_config(conf: dict[str, str], max_slot: int) -> list[str]:
    raw = conf.get("extruder_colour") or conf.get("filament_colour") or ""
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    out = []
    for i in range(max_slot):
        if i < len(parts) and re.match(r"^#[0-9A-Fa-f]{6}$", parts[i]):
            out.append(parts[i])
        else:
            out.append(CONTRAST_HEXES[i % len(CONTRAST_HEXES)])
    return out


def _dominant_slots(codes: np.ndarray, base: int) -> np.ndarray:
    dom = np.full(len(codes), base, dtype=np.int32)
    for i, cd in enumerate(codes):
        s = str(cd)
        if s:
            sh = UP.decode(s, base)
            dom[i] = max(sh, key=sh.get)
    return dom


def _view_label(normal: np.ndarray) -> str:
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    if nz < -0.55:
        return "Underside"
    if nz > 0.60:
        return "Top"
    if abs(ny) >= abs(nx):
        return "Front" if ny < 0 else "Back"
    return "Right" if nx > 0 else "Left"


def _local_seam_share(mesh: trimesh.Trimesh, dom: np.ndarray, region: np.ndarray, iters: int = 4) -> np.ndarray:
    """Fast area-weighted local same-color share computed ONLY on `region` faces."""
    idx = np.flatnonzero(region)
    if len(idx) == 0:
        return np.ones(len(dom), dtype=np.float32)
    # 2-ring halo around region so boundary values don't clip
    adj = mesh.face_adjacency
    ext = region.copy()
    for _ in range(2):
        hit = ext[adj[:, 0]] | ext[adj[:, 1]]
        ext[adj[hit, 0]] = True
        ext[adj[hit, 1]] = True
    sub_idx = np.flatnonzero(ext)
    loc = np.full(len(dom), -1, dtype=np.int32)
    loc[sub_idx] = np.arange(len(sub_idx), dtype=np.int32)
    e = adj[ext[adj[:, 0]] & ext[adj[:, 1]]]
    u, v = loc[e[:, 0]], loc[e[:, 1]]
    n = len(sub_idx)
    A = sparse.coo_matrix((np.ones(len(u) * 2, dtype=np.float32), (np.r_[u, v], np.r_[v, u])),
                          shape=(n, n)).tocsr() + sparse.identity(n, format="csr", dtype=np.float32)
    a_sub = mesh.area_faces[sub_idx].astype(np.float32)
    deg = np.asarray(A @ a_sub).ravel()
    lab_sub = dom[sub_idx]
    uniq, inv = np.unique(lab_sub, return_inverse=True)
    P = sparse.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), inv)), shape=(n, len(uniq))).toarray()
    for _ in range(iters):
        P = np.asarray(A @ (P * a_sub[:, None])) / np.maximum(deg, 1e-12)[:, None]
    out = np.ones(len(dom), dtype=np.float32)
    out[sub_idx] = P[np.arange(n), inv]
    return out


def find_paint_hotspots(
    mesh: trimesh.Trimesh,
    codes: np.ndarray,
    base: int,
    *,
    top_k: int = 12,
    valley_min_deg: float = 26.0,
    search_radius_mm: float | None = None,
    min_island_mm2: float | None = None,
    min_sep_mm: float | None = None,
    groove_rad_per_mm: float | None = None,
) -> tuple[list[Hotspot], dict]:
    """Scan every face on the mesh for off-valley seam bleeds, split sculpted panels,
    jagged fringes, and micro-islands (resolution-independent across 100k–3M+ meshes)."""
    dom = _dominant_slots(codes, base)
    n_faces = len(dom)
    areas = mesh.area_faces
    centers = mesh.triangles_center
    normals = mesh.face_normals

    # Scale-adaptive mm thresholds (relative to an ~80 mm reference figurine height)
    height_mm = float(mesh.bounds[1, 2] - mesh.bounds[0, 2])
    scale = max(0.5, height_mm / 80.0)
    if search_radius_mm is None:
        search_radius_mm = 1.60 * scale
    if min_island_mm2 is None:
        min_island_mm2 = 1.0 * (scale ** 2)
    if min_sep_mm is None:
        min_sep_mm = 7.5 * scale
    if groove_rad_per_mm is None:
        groove_rad_per_mm = 0.82 / scale

    adj = mesh.face_adjacency
    ev = mesh.face_adjacency_edges
    p0 = mesh.vertices[ev[:, 0]]
    p1 = mesh.vertices[ev[:, 1]]
    vec = p1 - p0
    elen = np.linalg.norm(vec, axis=1)
    edir = vec / np.maximum(elen, 1e-12)[:, None]
    emid = 0.5 * (p0 + p1)
    ang = np.degrees(mesh.face_adjacency_angles)
    convex = mesh.face_adjacency_convex

    seam_e = dom[adj[:, 0]] != dom[adj[:, 1]]
    if not seam_e.any():
        return [], {"n_faces": n_faces, "seam_edges": 0, "scale": round(scale, 2)}

    # Physical-scale curvature grooves and sculpted panels
    regions, H_curv = SC.curvature_regions(
        mesh, groove_rad_per_mm=groove_rad_per_mm, radius_mm=0.22 * scale, dilate_mm=0.46 * scale
    )

    # 1. Off-valley seam bleed: seam edge sits on flat/convex geometry while a parallel
    #    concave crease (sharp raw edge OR physical-scale curvature groove) sits nearby.
    in_curv_groove = (H_curv[adj[:, 0]] <= -groove_rad_per_mm) & (H_curv[adj[:, 1]] <= -groove_rad_per_mm)
    valley_e = ((~convex) & (ang >= valley_min_deg)) | ((~convex) & in_curv_groove)
    off_valley_face = np.zeros(n_faces, dtype=bool)
    seam_idx = np.flatnonzero(seam_e)
    seam_not_in_valley = seam_idx[(convex[seam_idx] | (ang[seam_idx] < 10.0)) & (~in_curv_groove[seam_idx])]

    if valley_e.any() and len(seam_not_in_valley):
        v_idx = np.flatnonzero(valley_e)
        v_tree = cKDTree(emid[v_idx])
        dists, nbrs = v_tree.query(emid[seam_not_in_valley], k=4, distance_upper_bound=search_radius_mm)
        s_dirs = edir[seam_not_in_valley]
        min_off = 0.20 * scale
        off_hit = np.zeros(len(seam_not_in_valley), dtype=bool)
        for k_col in range(dists.shape[1]):
            ok = (dists[:, k_col] >= min_off) & (dists[:, k_col] < search_radius_mm) & (nbrs[:, k_col] < len(v_idx))
            if not ok.any():
                continue
            vd = edir[v_idx[nbrs[ok, k_col]]]
            cos_al = np.abs((s_dirs[ok] * vd).sum(1))
            off_hit[ok] |= (cos_al >= 0.55)
        bad_seams = seam_not_in_valley[off_hit]
        if len(bad_seams):
            off_valley_face[adj[bad_seams, 0]] = True
            off_valley_face[adj[bad_seams, 1]] = True

    # 2. Split sculpted panels: a compact groove-bounded sculpted part (eyelash, eyebrow,
    #    collar, fur tuft, earring, strap) that is split across 2+ colors instead of filled.
    split_panel_face = np.zeros(n_faces, dtype=bool)
    ok_reg = regions >= 0
    if ok_reg.any():
        ok_idx = np.flatnonzero(ok_reg)
        nr = int(regions[ok_idx].max()) + 1
        max_s = int(dom.max()) + 1
        H_area = np.zeros((nr, max_s), dtype=np.float64)
        np.add.at(H_area, (regions[ok_idx], dom[ok_idx]), areas[ok_idx])
        p_ar = H_area.sum(axis=1)
        p_main = H_area.argmax(axis=1)
        p_top = H_area[np.arange(nr), p_main]
        p_share = p_top / np.maximum(p_ar, 1e-12)
        p_minor = p_ar - p_top
        is_split = (
            (p_ar >= 0.6 * (scale ** 2))
            & (p_ar <= 180.0 * (scale ** 2))
            & (p_share >= 0.62)
            & (p_share <= 0.965)
            & (p_minor >= 0.25 * (scale ** 2))
            & (p_minor <= 25.0 * (scale ** 2))
        )
        if is_split.any():
            # Flag the minor-color faces inside each split sculpted panel
            f_reg = regions[ok_idx]
            sp_hit = is_split[f_reg] & (dom[ok_idx] != p_main[f_reg])
            split_panel_face[ok_idx[sp_hit]] = True

    # 3. Jagged fringes / thin tongues along ANY seam (low local_share in 3-ring seam band)
    seam_band = np.zeros(n_faces, dtype=bool)
    seam_band[adj[seam_idx, 0]] = True
    seam_band[adj[seam_idx, 1]] = True
    for _ in range(2):
        hit = seam_band[adj[:, 0]] | seam_band[adj[:, 1]]
        seam_band[adj[hit, 0]] = True
        seam_band[adj[hit, 1]] = True

    lshare = _local_seam_share(mesh, dom, seam_band, iters=4)
    frayed_face = seam_band & (lshare < 0.36)

    # 4. Stray micro-islands (< min_island_mm2) + per-color connected component inventory
    same_e = adj[~seam_e]
    G_same = sparse.coo_matrix((np.ones(len(same_e)), (same_e[:, 0], same_e[:, 1])), shape=(n_faces, n_faces))
    n_ic, ic = connected_components(G_same, directed=False)
    ic_area = np.bincount(ic, weights=areas, minlength=n_ic)
    ic_slot = np.zeros(n_ic, dtype=np.int32)
    ic_slot[ic] = dom
    micro_face = (ic_area[ic] < min_island_mm2) & (ic_area[ic] >= 0.015 * (scale ** 2))

    # Build per-color connected component summary (Bucket-Fill audit)
    comp_nbs: list[set[int]] = [set() for _ in range(n_ic)]
    for a, b in adj[seam_idx]:
        comp_nbs[ic[a]].add(int(dom[b]))
        comp_nbs[ic[b]].add(int(dom[a]))
    components_by_slot: dict[str, dict] = {}
    small_thr = 25.0 * (scale ** 2)
    for s in sorted(int(x) for x in np.unique(dom)):
        cids = sorted([cid for cid in range(n_ic) if ic_slot[cid] == s], key=lambda x: -ic_area[x])
        small_list = []
        for cid in cids:
            if ic_area[cid] < small_thr:
                f_c = np.flatnonzero(ic == cid)
                ctr_c = (centers[f_c] * areas[f_c, None]).sum(0) / max(float(ic_area[cid]), 1e-12)
                small_list.append({
                    "area_mm2": round(float(ic_area[cid]), 2),
                    "center_mm": [round(float(x), 1) for x in ctr_c],
                    "neighbors": sorted(comp_nbs[cid]),
                })
        components_by_slot[f"T{s}"] = {
            "count": len(cids),
            "largest_mm2": round(float(ic_area[cids[0]]), 1) if cids else 0.0,
            "small_components": small_list[:12],
        }

    # 5. Floating sub-triangle dust: sub-triangle-painted faces whose minor slot(s) do NOT appear
    #    as the dominant slot of any 1-ring vertex-adjacent triangle (e.g., AO/lighting confetti
    #    baked inside solid hair grooves or flat surfaces by Meshy color-transfer).
    sub_dust_face = np.zeros(n_faces, dtype=bool)
    sub_dust_minor = np.zeros(n_faces, dtype=np.int32)
    sub_idx = np.flatnonzero(np.array([len(str(c)) > 2 for c in codes]))
    if len(sub_idx):
        # Bitmask of dominant slots incident to each vertex (supports up to 30 slots)
        v_slot_bits = np.zeros(len(mesh.vertices), dtype=np.int32)
        f_bits = np.left_shift(np.int32(1), np.clip(dom, 0, 30))
        np.bitwise_or.at(v_slot_bits, mesh.faces[:, 0], f_bits)
        np.bitwise_or.at(v_slot_bits, mesh.faces[:, 1], f_bits)
        np.bitwise_or.at(v_slot_bits, mesh.faces[:, 2], f_bits)
        f_ring_bits = (
            v_slot_bits[mesh.faces[sub_idx, 0]]
            | v_slot_bits[mesh.faces[sub_idx, 1]]
            | v_slot_bits[mesh.faces[sub_idx, 2]]
        )
        for fi, rbits in zip(sub_idx.tolist(), f_ring_bits.tolist()):
            sh = UP.decode(str(codes[fi]), base)
            d_s = int(dom[fi])
            for ms, frac in sh.items():
                if ms != d_s and frac >= 0.015 and not (rbits & (1 << int(ms))):
                    sub_dust_face[fi] = True
                    sub_dust_minor[fi] = int(ms)
                    break

    # Combine candidate defect faces
    flag = off_valley_face | split_panel_face | frayed_face | micro_face | sub_dust_face
    if not flag.any():
        return [], {
            "n_faces": n_faces, "height_mm": round(height_mm, 2), "scale_vs_80mm": round(scale, 2),
            "seam_edges": int(seam_e.sum()), "flagged_faces": 0, "flagged_mm2": 0.0,
            "off_valley_mm2": 0.0, "split_panel_mm2": 0.0, "frayed_mm2": 0.0,
            "micro_island_mm2": 0.0, "sub_dust_faces": 0, "sub_dust_mm2": 0.0,
            "total_clusters": 0, "reported_hotspots": 0, "total_components": int(n_ic),
            "components_by_slot": components_by_slot,
        }

    flag_idx = np.flatnonzero(flag)
    # Cluster flagged faces into connected components (vertex-shared so diagonal seam chains merge)
    F_sub = mesh.faces[flag_idx]
    v_ids, inv = np.unique(F_sub, return_inverse=True)
    inv = inv.reshape(-1, 3)
    M = sparse.csr_matrix((np.ones(len(flag_idx) * 3, dtype=np.int8),
                           (np.repeat(np.arange(len(flag_idx)), 3), inv.ravel())),
                          shape=(len(flag_idx), len(v_ids)))
    nc, clab = connected_components(M @ M.T, directed=False)

    # Map each face's nearest neighbor slot across a seam for labeling T_a <-> T_b
    nbr_slot = np.zeros(n_faces, dtype=np.int32)
    nbr_slot[adj[seam_idx, 0]] = dom[adj[seam_idx, 1]]
    nbr_slot[adj[seam_idx, 1]] = dom[adj[seam_idx, 0]]

    min_cluster_area = 0.12 * (scale ** 2)
    raw_spots: list[Hotspot] = []
    for cl in range(nc):
        m = clab == cl
        fids = flag_idx[m]
        a_f = areas[fids]
        tot_a = float(a_f.sum())
        if tot_a < min_cluster_area:
            continue
        ctr = (centers[fids] * a_f[:, None]).sum(0) / tot_a
        nrm = (normals[fids] * a_f[:, None]).sum(0)
        nlen = float(np.linalg.norm(nrm))
        nrm = nrm / nlen if nlen > 1e-8 else np.array([0.0, -1.0, 0.0])

        f_ov = float(a_f[off_valley_face[fids]].sum() / tot_a)
        f_sp = float(a_f[split_panel_face[fids]].sum() / tot_a)
        f_fr = float(a_f[frayed_face[fids]].sum() / tot_a)
        f_mi = float(a_f[micro_face[fids]].sum() / tot_a)
        f_sd = float(a_f[sub_dust_face[fids]].sum() / tot_a)
        vlab = _view_label(nrm)
        hidden_boost = 0.45 if vlab in ("Underside", "Top") else 0.0
        eff_a = min(tot_a, 12.0 * (scale ** 2))
        # Only a mild discount for clean off-valley bleeds: they are still real defects
        smooth_ov_penalty = 0.85 if (f_ov > 0.6 and f_sp < 0.1 and f_fr < 0.08 and f_mi < 0.05 and f_sd < 0.05) else 1.0
        score = eff_a * smooth_ov_penalty * (0.3 + 1.3 * f_ov + 2.6 * f_sp + 2.0 * f_fr + 1.8 * f_mi + 2.2 * f_sd + hidden_boost)

        if f_sd >= 0.40:
            kind = "sub-tri dust"
        elif f_sp >= 0.35:
            kind = "split panel"
        elif f_ov >= 0.40 and f_fr >= 0.20:
            kind = "off-valley + frayed"
        elif f_mi >= 0.40:
            kind = "micro-island"
        elif f_fr >= 0.35:
            kind = "frayed border"
        else:
            kind = "off-valley bleed"

        # Primary slot pair touching this hotspot
        s_a = int(np.bincount(dom[fids]).argmax())
        nb = nbr_slot[fids]
        nb = nb[(nb > 0) & (nb != s_a)]
        if len(nb):
            s_b = int(np.bincount(nb).argmax())
        else:
            sd_nb = sub_dust_minor[fids]
            sd_nb = sd_nb[(sd_nb > 0) & (sd_nb != s_a)]
            s_b = int(np.bincount(sd_nb).argmax()) if len(sd_nb) else s_a

        raw_spots.append(Hotspot(
            rank=0, kind=kind, score=score, area_mm2=tot_a, n_faces=len(fids),
            center=ctr, normal=nrm, slot_pair=(s_a, s_b), view_label=vlab,
            frac_off_valley=f_ov, frac_frayed=f_fr, faces=fids,
        ))

    raw_spots.sort(key=lambda h: -h.score)
    kept: list[Hotspot] = []
    pair_view_counts: dict[tuple[tuple[int, int], str], int] = {}
    for h in raw_spots:
        if any(np.linalg.norm(h.center - k.center) < min_sep_mm for k in kept):
            continue
        pv = (tuple(sorted(h.slot_pair)), h.view_label)
        if pair_view_counts.get(pv, 0) >= 3:
            continue
        pair_view_counts[pv] = pair_view_counts.get(pv, 0) + 1
        h.rank = len(kept) + 1
        kept.append(h)
        if len(kept) >= top_k:
            break

    summary = {
        "n_faces": n_faces,
        "height_mm": round(height_mm, 2),
        "scale_vs_80mm": round(scale, 2),
        "seam_edges": int(seam_e.sum()),
        "flagged_faces": int(flag.sum()),
        "flagged_mm2": round(float(areas[flag].sum()), 2),
        "off_valley_mm2": round(float(areas[off_valley_face].sum()), 2),
        "split_panel_mm2": round(float(areas[split_panel_face].sum()), 2),
        "frayed_mm2": round(float(areas[frayed_face].sum()), 2),
        "micro_island_mm2": round(float(areas[micro_face].sum()), 2),
        "sub_dust_faces": int(sub_dust_face.sum()),
        "sub_dust_mm2": round(float(areas[sub_dust_face].sum()), 2),
        "total_clusters": len(raw_spots),
        "reported_hotspots": len(kept),
        "total_components": int(n_ic),
        "components_by_slot": components_by_slot,
    }
    return kept, summary


def _pick_clear_cam(mesh: trimesh.Trimesh, center: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, float]:
    """Choose an unoccluded viewing direction near `normal` plus safe camera distance so
    recessed crevices (under hat brims, behind straps, inside mouths) never get blocked."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / (np.linalg.norm(n) + 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(ref, n); t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1); t2 /= np.linalg.norm(t2)

    dirs = [n]
    for deg in (22.0, 42.0):
        th = np.radians(deg)
        ct, st = np.cos(th), np.sin(th)
        for k in range(6):
            ph = k * np.pi / 3.0
            d = ct * n + st * (np.cos(ph) * t1 + np.sin(ph) * t2)
            dirs.append(d / np.linalg.norm(d))
    dirs_arr = np.asarray(dirs, dtype=np.float64)
    origs = np.broadcast_to(center + 0.35 * n, dirs_arr.shape).copy()

    # Measure clear distance along each candidate direction
    locs, idx_r, _ = mesh.ray.intersects_location(origs, dirs_arr, multiple_hits=False)
    clear = np.full(len(dirs), 1e6, dtype=np.float64)
    if len(idx_r):
        dists = np.linalg.norm(locs - origs[idx_r], axis=1)
        for ri, dist in zip(idx_r, dists):
            clear[ri] = min(clear[ri], float(dist))

    max_dist = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]) * 1.8 + 40.0)
    # Prefer the first candidate with >= 40 mm unobstructed line of sight (closest to `normal`)
    for i, cdist in enumerate(clear):
        if cdist >= 40.0:
            return dirs_arr[i], min(cdist * 0.85, max_dist)
    # Otherwise pick the direction with the deepest unobstructed pocket and clip camera inside it
    best = int(np.argmax(clear))
    return dirs_arr[best], max(2.0, min(float(clear[best]) * 0.80, max_dist))


def trace_multi_hit_ortho(
    mesh: trimesh.Trimesh,
    center: np.ndarray,
    size: float,
    cam_dir: np.ndarray,
    *,
    res: int = 200,
    max_front_layers: int = 3,
    max_steps: int = 6,
    step_eps_mm: float = 0.08,
) -> dict[str, np.ndarray]:
    """Multi-hit orthographic Embreex depth peeling collecting up to `max_front_layers`
    distinct front-facing surface hits (`normal · cam_dir > 0.12`) per pixel.

    Stepping past back-facing exit triangles lets rays pierce foreground props/limbs
    (e.g., a held staff) and expose occluded front-facing surfaces behind them (e.g., a forearm).
    Returns dict with:
      - `faces`:  (max_front_layers, res, res) int32 face IDs (-1 = no hit)
      - `depths`: (max_front_layers, res, res) float32 ray distance from camera plane (inf = no hit)
      - `points`: (max_front_layers, res, res, 3) float32 3D hit coordinates
      - `cam_dir`, `right`, `up`: (3,) float64 camera basis
    """
    cd = np.asarray(cam_dir, dtype=np.float64)
    cd = cd / (np.linalg.norm(cd) + 1e-12)
    world_up = np.array([0.0, 0.0, 1.0]) if abs(cd[2]) < 0.92 else np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, cd)
    right /= np.linalg.norm(right)
    up = np.cross(cd, right)
    up /= np.linalg.norm(up)

    u = np.linspace(-size / 2, size / 2, res)
    v = np.linspace(size / 2, -size / 2, res)
    uu, vv = np.meshgrid(u, v)
    c = np.asarray(center, dtype=np.float64)
    cam_dist = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]) * 1.5 + 30.0)
    orig_base = (c[None, None, :] + cd[None, None, :] * cam_dist + uu[:, :, None] * right + vv[:, :, None] * up).reshape(-1, 3)

    n_pix = res * res
    layer_faces = np.full((max_front_layers, n_pix), -1, dtype=np.int32)
    layer_depths = np.full((max_front_layers, n_pix), np.inf, dtype=np.float32)
    layer_points = np.zeros((max_front_layers, n_pix, 3), dtype=np.float32)
    layer_count = np.zeros(n_pix, dtype=np.int32)

    active = np.arange(n_pix, dtype=np.int32)
    t_offset = np.zeros(n_pix, dtype=np.float64)
    ray_dir = -cd
    face_normals = mesh.face_normals
    verts = mesh.vertices
    faces = mesh.faces

    for _ in range(max_steps):
        if len(active) == 0:
            break
        origs = orig_base[active] + t_offset[active, None] * ray_dir[None, :]
        dirs = np.broadcast_to(ray_dir, origs.shape).copy()
        hit_tri = mesh.ray.intersects_first(origs, dirs)
        hit_m = hit_tri >= 0
        if not hit_m.any():
            break

        pix_hit = active[hit_m]
        fi = hit_tri[hit_m]
        # Exact ray-plane distance to hit triangle (fast vectorized Moller-Trumbore plane intersect)
        v0 = verts[faces[fi, 0]]
        fn = face_normals[fi]
        denom = (fn * ray_dir[None, :]).sum(1)
        safe = np.abs(denom) > 1e-8
        t_local = np.where(safe, ((v0 - origs[hit_m]) * fn).sum(1) / np.where(safe, denom, 1.0), 0.0)
        t_local = np.maximum(t_local, 0.0)
        t_total = t_offset[pix_hit] + t_local

        # Record only front-facing hits (skip interior exit backfaces)
        is_front = (fn @ cd) > 0.12
        if is_front.any():
            pf = pix_hit[is_front]
            ff = fi[is_front]
            tf = t_total[is_front]
            lc = layer_count[pf]
            can_store = lc < max_front_layers
            if can_store.any():
                pf_s = pf[can_store]
                lc_s = lc[can_store]
                ff_s = ff[can_store]
                tf_s = tf[can_store]
                layer_faces[lc_s, pf_s] = ff_s
                layer_depths[lc_s, pf_s] = tf_s.astype(np.float32)
                layer_points[lc_s, pf_s] = (orig_base[pf_s] + tf_s[:, None] * ray_dir[None, :]).astype(np.float32)
                layer_count[pf_s] = lc_s + 1

        # Advance surviving rays past the hit point
        t_offset[pix_hit] = t_total + step_eps_mm
        active = pix_hit[layer_count[pix_hit] < max_front_layers]

    return {
        "faces": layer_faces.reshape(max_front_layers, res, res),
        "depths": layer_depths.reshape(max_front_layers, res, res),
        "points": layer_points.reshape(max_front_layers, res, res, 3),
        "cam_dir": cd,
        "right": right,
        "up": up,
    }


def _render_sub_ortho(
    mesh: trimesh.Trimesh,
    lut: np.ndarray,
    dom: np.ndarray,
    codes: np.ndarray,
    base: int,
    center: np.ndarray,
    size: float,
    cam_dir: np.ndarray,
    res: int = 440,
    bg=(0.94, 0.94, 0.94),
    title: str = "",
    highlight_center: np.ndarray | None = None,
    highlight_radius_mm: float = 0.0,
    pins: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
    cam_dist: float | None = None,
    clip_mask: np.ndarray | None = None,
    front_only: bool = False,
    bucket_outline: bool = False,
    clay: bool = False,
) -> Image.Image:
    """Fast orthographic ray-cast renderer with exact sub-triangle paint evaluation.

    When `clip_mask` (or `front_only=True`) is supplied, ray-casts only the kept (front-facing)
    triangles so occluded regions behind limbs/props/hair are exposed cleanly without dark interiors.
    When `bucket_outline=True`, draws 1-px white borders wherever neighboring pixels change slot.
    """
    cd = np.asarray(cam_dir, dtype=np.float64)
    cd = cd / (np.linalg.norm(cd) + 1e-12)
    world_up = np.array([0.0, 0.0, 1.0]) if abs(cd[2]) < 0.92 else np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, cd)
    right /= np.linalg.norm(right)
    up = np.cross(cd, right)
    up /= np.linalg.norm(up)

    u = np.linspace(-size / 2, size / 2, res)
    v = np.linspace(size / 2, -size / 2, res)
    uu, vv = np.meshgrid(u, v)
    c = np.asarray(center, dtype=np.float64)
    if cam_dist is None:
        cam_dist = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]) * 2.0 + 50.0)
    origins = c[None, None, :] + cd[None, None, :] * cam_dist + uu[:, :, None] * right + vv[:, :, None] * up
    orig_flat = origins.reshape(-1, 3)
    dirs_flat = np.broadcast_to(-cd, orig_flat.shape).copy()

    # Optional clipped front-face-only submesh for unobstructed cutaway views
    if clip_mask is not None or front_only:
        keep = np.ones(len(mesh.faces), dtype=bool) if clip_mask is None else np.asarray(clip_mask, dtype=bool).copy()
        if front_only:
            keep &= (mesh.face_normals @ cd) > 0.02
        sub_idx = np.flatnonzero(keep)
        if len(sub_idx):
            sub_mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[sub_idx], process=False)
            raw_hit = sub_mesh.ray.intersects_first(orig_flat, dirs_flat)
            hit_tri = np.where(raw_hit >= 0, sub_idx[np.maximum(raw_hit, 0)], -1)
        else:
            hit_tri = np.full(len(orig_flat), -1, dtype=np.int64)
    else:
        hit_tri = mesh.ray.intersects_first(orig_flat, dirs_flat)

    img = np.full((res * res, 3), bg, dtype=np.float32)
    slot_img = np.zeros(res * res, dtype=np.int32)
    ok = hit_tri >= 0
    if ok.any():
        ok_idx = np.flatnonzero(ok)
        fi = hit_tri[ok_idx]
        n = mesh.face_normals[fi]
        l1 = cd * 0.78 + up * 0.42 + right * 0.35
        l1 /= np.linalg.norm(l1)
        l2 = cd * 0.58 - right * 0.58 + up * 0.22
        l2 /= np.linalg.norm(l2)
        shade = 0.46 + 0.42 * np.clip((n * l1).sum(1), 0.0, 1.0) + 0.16 * np.clip((n * l2).sum(1), 0.0, 1.0)

        if clay:
            # Neutral clay albedo with crisp relief shading to disambiguate shadows from dark paint
            clay_shade = 0.28 + 0.56 * np.clip((n * l1).sum(1), 0.0, 1.0) + 0.20 * np.clip((n * l2).sum(1), 0.0, 1.0)
            clay_rgb = np.array([0.80, 0.79, 0.77], dtype=np.float32)
            img[ok_idx] = np.clip(clay_rgb[None, :] * clay_shade[:, None], 0.0, 1.0)
        else:
            pix_slot = dom[fi].copy()
            sub_mask = np.array([len(str(codes[f])) > 2 for f in fi], dtype=bool)
            if sub_mask.any():
                sm_pos = np.flatnonzero(sub_mask)
                sm_f = fi[sm_pos]
                sm_o = orig_flat[ok_idx[sm_pos]]
                v0 = mesh.vertices[mesh.faces[sm_f, 0]]
                v1 = mesh.vertices[mesh.faces[sm_f, 1]]
                v2 = mesh.vertices[mesh.faces[sm_f, 2]]
                e1 = v1 - v0
                e2 = v2 - v0
                h = np.cross(-cd[None, :], e2)
                det = (e1 * h).sum(1)
                safe = np.abs(det) > 1e-12
                inv_det = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)
                s_vec = sm_o - v0
                bu = np.clip((s_vec * h).sum(1) * inv_det, 0.0, 1.0)
                q = np.cross(s_vec, e1)
                bv = np.clip(((-cd[None, :]) * q).sum(1) * inv_det, 0.0, 1.0)
                bw = np.clip(1.0 - bu - bv, 0.0, 1.0)
                for j_loc, (pos_j, f_j) in enumerate(zip(sm_pos, sm_f)):
                    pix_slot[pos_j] = _eval_sub_code(str(codes[f_j]), base, float(bw[j_loc]), float(bu[j_loc]), float(bv[j_loc]))

            slot_img[ok_idx] = pix_slot
            rgb = lut[np.clip(pix_slot, 0, len(lut) - 1)]
            img[ok_idx] = np.clip(rgb * shade[:, None], 0.0, 1.0)

    img2d = img.reshape(res, res, 3)
    if bucket_outline:
        s2d = slot_img.reshape(res, res)
        fg = s2d > 0
        edge = np.zeros((res, res), dtype=bool)
        edge[:, :-1] |= fg[:, :-1] & fg[:, 1:] & (s2d[:, :-1] != s2d[:, 1:])
        edge[:-1, :] |= fg[:-1, :] & fg[1:, :] & (s2d[:-1, :] != s2d[1:, :])
        img2d[edge] = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    im = Image.fromarray((img2d * 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    font = D._font(13)

    if highlight_center is not None and highlight_radius_mm > 0:
        rel = highlight_center - c
        px = int((float(rel @ right) / size + 0.5) * res)
        py = int((0.5 - float(rel @ up) / size) * res)
        r_px = max(14, int(highlight_radius_mm / size * res))
        draw.ellipse([(px - r_px, py - r_px), (px + r_px, py + r_px)], outline=(255, 0, 180), width=2)

    if pins:
        for rank, p_ctr, p_nrm in pins:
            if float(p_nrm @ cd) < 0.15:
                continue
            rel = p_ctr - c
            px = int((float(rel @ right) / size + 0.5) * res)
            py = int((0.5 - float(rel @ up) / size) * res)
            if 10 <= px < res - 10 and 26 <= py < res - 10:
                draw.ellipse([(px - 9, py - 9), (px + 9, py + 9)], fill=(255, 0, 160), outline=(255, 255, 255), width=2)
                draw.text((px - (6 if rank >= 10 else 3), py - 7), str(rank), fill=(255, 255, 255), font=D._font(11))

    # Scale bar bottom-left (2 mm or 5 mm)
    bar_mm = 2.0 if size <= 20 else (5.0 if size <= 45 else 10.0)
    bar_px = int(bar_mm / size * res)
    draw.rectangle([(10, res - 20), (10 + bar_px, res - 16)], fill=(30, 30, 30))
    draw.text((14 + bar_px, res - 25), f"{bar_mm:.0f}mm", fill=(30, 30, 30), font=D._font(11))

    if title:
        draw.rectangle([(0, 0), (res, 24)], fill=(245, 245, 245))
        draw.text((8, 4), title, fill=(20, 20, 20), font=font)
    return im


def _eval_sub_code(code: str, base: int, b0: float, b1: float, b2: float) -> int:
    """Evaluate PrusaSlicer TriangleSelector hex code at barycentric (b0, b1, b2) of (v0, v1, v2)."""
    tree = UP._parse(UP._bits(code))
    p = np.array([b0, b1, b2], dtype=np.float64)
    # Initial triangle vertices in barycentric space
    t0 = np.array([1.0, 0.0, 0.0])
    t1 = np.array([0.0, 1.0, 0.0])
    t2 = np.array([0.0, 0.0, 1.0])

    def _in_tri(pt, a, b, c):
        # 2D sign test on first two barycentric coords
        d1 = (pt[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (pt[1] - b[1])
        d2 = (pt[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (pt[1] - c[1])
        d3 = (pt[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (pt[1] - a[1])
        has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
        has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
        return not (has_neg and has_pos)

    def _walk(node, a, b, c):
        if node[0] == "leaf":
            return node[1] or base
        _, split, special, kids = node
        # Rotate vertices so `special` side is edge (a, b) per PrusaSlicer TriangleSelector
        vs = [a, b, c]
        va, vb, vc = vs[special % 3], vs[(special + 1) % 3], vs[(special + 2) % 3]
        mab = 0.5 * (va + vb)
        mbc = 0.5 * (vb + vc)
        mca = 0.5 * (vc + va)
        # Creation order in TriangleSelector::split_triangle, reversed for serialized child order:
        if split == 1:
            tris = [(vc, va, mab), (vc, mab, vb)][::-1]
        elif split == 2:
            tris = [(va, mab, mca), (mab, vb, vc), (mca, mab, vc)][::-1]
        else:
            tris = [(va, mab, mca), (mab, vb, mbc), (mca, mbc, vc), (mab, mbc, mca)][::-1]
        for child, (ta, tb, tc) in zip(kids, tris):
            if _in_tri(p, ta, tb, tc):
                return _walk(child, ta, tb, tc)
        # Fallback: nearest centroid
        ctrs = [((ta + tb + tc) / 3.0) for ta, tb, tc in tris]
        best = int(np.argmin([np.linalg.norm(p - ct) for ct in ctrs]))
        return _walk(kids[best], *tris[best])

    return int(_walk(tree, t0, t1, t2))


def _grid_sheet(imgs: list[Image.Image], cols: int) -> Image.Image:
    rows = (len(imgs) + cols - 1) // cols
    w, h = imgs[0].width, imgs[0].height
    out = Image.new("RGB", (w * cols, h * rows), (235, 235, 235))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        out.paste(im, (c * w, r * h))
    return out


def audit_3mf(
    src_3mf: Path,
    out_dir: Path,
    *,
    top_k: int = 12,
    contrast: bool = False,
    res: int = 420,
    valley_min_deg: float = 26.0,
) -> dict:
    """Run full macro seam & hidden-bleed audit on any single-object painted 3MF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pr = T3.read_project(src_3mf)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    codes = pr["codes"]
    base = pr["base"]
    dom = _dominant_slots(codes, base)
    max_slot = max(int(dom.max()), base, 1)

    hexes = CONTRAST_HEXES[:max_slot] if contrast else _slot_hexes_from_config(pr["config"], max_slot)
    lut = np.zeros((max_slot + 1, 3), dtype=np.float32)
    for i, h in enumerate(hexes, 1):
        lut[i] = C.hex_to_srgb(h)

    hotspots, summary = find_paint_hotspots(mesh, codes, base, top_k=top_k, valley_min_deg=valley_min_deg)
    scale = summary.get("scale_vs_80mm", 1.0)

    # 1. Macro zoom sheet of top hotspots aimed along an unoccluded ray near each surface normal
    macro_path = out_dir / "audit_macro.png"
    if hotspots:
        macro_imgs = []
        for h in hotspots:
            span = max(12.0 * scale, min(26.0 * scale, float(np.sqrt(h.area_mm2) * 5.2)))
            rad = max(1.6 * scale, float(np.sqrt(h.area_mm2) * 0.95))
            pair_str = f"T{h.slot_pair[0]}<->T{h.slot_pair[1]}" if h.slot_pair[0] != h.slot_pair[1] else f"T{h.slot_pair[0]}"
            title = f"#{h.rank} {h.view_label} | {pair_str} | {h.area_mm2:.1f}mm2 {h.kind}"
            cam_d, cdist = _pick_clear_cam(mesh, h.center, h.normal)
            macro_imgs.append(_render_sub_ortho(
                mesh, lut, dom, codes, base, h.center, span, cam_d,
                res=res, title=title, highlight_center=h.center, highlight_radius_mm=rad,
                cam_dist=cdist,
            ))
        _grid_sheet(macro_imgs, cols=min(4, len(macro_imgs))).save(macro_path)

    # 2. Enlarged 6-direction overview (Front, Back, Left, Right, Top, Bottom) with hotspot pins
    ctr_all = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
    span_all = float(np.max(mesh.bounds[1] - mesh.bounds[0]) * 1.15)
    pins = [(h.rank, h.center, h.normal) for h in hotspots]
    six_dirs = [
        ("Front", np.array([0.0, -1.0, 0.08])),
        ("Back", np.array([0.0, 1.0, 0.08])),
        ("Right", np.array([1.0, 0.0, 0.08])),
        ("Left", np.array([-1.0, 0.0, 0.08])),
        ("Top", np.array([0.0, -0.15, 1.0])),
        ("Bottom (Underside)", np.array([0.0, -0.15, -1.0])),
    ]
    six_imgs = [
        _render_sub_ortho(mesh, lut, dom, codes, base, ctr_all, span_all, d, res=res, title=lbl, pins=pins)
        for lbl, d in six_dirs
    ]
    six_path = out_dir / "audit_6views.png"
    _grid_sheet(six_imgs, cols=3).save(six_path)

    # 3. Front-face-only clipped cutaways (exposes occluded crevices, behind held props, under hair/collars, and undersides)
    lo, hi = mesh.bounds
    ext = hi - lo
    fc = mesh.triangles_center
    torso_ctr = np.array([ctr_all[0], ctr_all[1], lo[2] + 0.50 * ext[2]])
    torso_span = float(max(ext[0], ext[1]) * 0.90)
    cut_specs = [
        ("Front clip (Y > mid-15%)",       ctr_all,   span_all * 0.95, np.array([0.0, -1.0, 0.04]),  fc[:, 1] > (ctr_all[1] - 0.15 * ext[1])),
        ("Front deep (Y > mid)",           ctr_all,   span_all * 0.95, np.array([0.0, -1.0, 0.04]),  fc[:, 1] > ctr_all[1]),
        ("Back clip (Y < mid+15%)",        ctr_all,   span_all * 0.95, np.array([0.0, 1.0, 0.04]),   fc[:, 1] < (ctr_all[1] + 0.15 * ext[1])),
        ("Torso/collar behind front prop", torso_ctr, torso_span,      np.array([0.0, -1.0, 0.08]),  fc[:, 1] > (ctr_all[1] - 0.12 * ext[1])),
        ("Back torso under hair/bag",      torso_ctr, torso_span,      np.array([0.0, 1.0, 0.06]),   (fc[:, 1] < (ctr_all[1] + 0.18 * ext[1])) & (fc[:, 2] < lo[2] + 0.65 * ext[2])),
        ("Top-down mid section (Z < 55%)", torso_ctr, torso_span,      np.array([0.0, 0.18, 0.98]),  fc[:, 2] < (lo[2] + 0.55 * ext[2])),
        ("Underside (Z > 22% H)",          ctr_all,   span_all * 0.95, np.array([0.0, -0.10, -1.0]), fc[:, 2] > (lo[2] + 0.22 * ext[2])),
        ("Left clip (X > mid)",            ctr_all,   span_all * 0.95, np.array([-1.0, 0.0, 0.04]),  fc[:, 0] > ctr_all[0]),
        ("Right clip (X < mid)",           ctr_all,   span_all * 0.95, np.array([1.0, 0.0, 0.04]),   fc[:, 0] < ctr_all[0]),
    ]
    cut_imgs = [
        _render_sub_ortho(
            mesh, lut, dom, codes, base, c_pt, c_sp, d, res=res, bg=(0.45, 0.45, 0.45),
            title=lbl, clip_mask=cm, front_only=True,
        )
        for lbl, c_pt, c_sp, d, cm in cut_specs
    ]
    cut_path = out_dir / "audit_cutaways.png"
    _grid_sheet(cut_imgs, cols=3).save(cut_path)

    report = {
        "source": str(src_3mf),
        "summary": summary,
        "hotspots": [h.to_dict() for h in hotspots],
        "audit_macro": str(macro_path) if hotspots else None,
        "audit_6views": str(six_path),
        "audit_cutaways": str(cut_path),
    }
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2))
    return report


def make_paint_zoom_3mf(
    src_3mf: Path,
    out_3mf: Path,
    *,
    scale: float = 2.5,
    contrast: bool = False,
) -> dict:
    """Create an enlarged temporary painting 3MF (exact same mesh topology & face order)
    by scaling `<item transform>` in `3D/3dmodel.model` so PrusaSlicer shows the model
    `scale`x larger for effortless crease inspection and finer brush control."""
    if out_3mf.resolve() == src_3mf.resolve():
        raise ValueError("out_3mf must be a new path (never overwrite the source 3MF)")
    out_3mf.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src_3mf, "r") as zin, zipfile.ZipFile(out_3mf, "w", zipfile.ZIP_DEFLATED) as zout:
        # Infer bed center from Slic3r_PE.config bed_shape so the enlarged model sits centered on the bed
        bed_cx, bed_cy = None, None
        if "Metadata/Slic3r_PE.config" in zin.namelist():
            m_bs = re.search(r"^; bed_shape = (.+)$", zin.read("Metadata/Slic3r_PE.config").decode("utf-8", "ignore"), re.M)
            if m_bs:
                pts = [tuple(float(v) for v in p.split("x")) for p in m_bs.group(1).split(",") if "x" in p]
                if pts:
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    bed_cx, bed_cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))

        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "3D/3dmodel.model":
                text = data.decode("utf-8")

                def _scale_tf(m: re.Match) -> str:
                    vals = [float(x) for x in m.group(1).split()]
                    if len(vals) != 12:
                        return m.group(0)
                    for i in range(9):
                        vals[i] *= scale
                    if bed_cx is not None and bed_cy is not None:
                        vals[9], vals[10] = bed_cx, bed_cy
                    return f'transform="{" ".join(f"{v:.7g}" for v in vals)}"'

                new_text, n_rep = re.subn(r'transform="([^"]+)"', _scale_tf, text, count=1)
                if n_rep == 0:
                    # Insert transform on <item ...> if absent
                    new_text = re.sub(
                        r'(<item\s+objectid="[^"]+")',
                        rf'\1 transform="{scale:g} 0 0 0 {scale:g} 0 0 0 {scale:g} 125 105 0"',
                        text, count=1,
                    )
                data = new_text.encode("utf-8")
            elif contrast and item.filename == "Metadata/Slic3r_PE.config":
                cfg_txt = data.decode("utf-8")
                # Determine number of extruders from existing extruder_colour
                m_ec = re.search(r"^; extruder_colour = (.+)$", cfg_txt, re.M)
                n_ext = len(m_ec.group(1).split(";")) if m_ec else 8
                pal = ";".join(CONTRAST_HEXES[i % len(CONTRAST_HEXES)] for i in range(n_ext))
                cfg_txt = re.sub(r"^; extruder_colour = .*$", f"; extruder_colour = {pal}", cfg_txt, flags=re.M)
                cfg_txt = re.sub(r"^; filament_colour = .*$", f"; filament_colour = {pal}", cfg_txt, flags=re.M)
                data = cfg_txt.encode("utf-8")
            zout.writestr(item, data)

    return {"source": str(src_3mf), "out": str(out_3mf), "scale": scale, "contrast": contrast}


def transfer_paint_3mf(painted_src: Path, target_3mf: Path, out_3mf: Path) -> dict:
    """Copy exact `mmu_segmentation` paint codes (including all sub-triangle brush detail)
    from `painted_src` (e.g. a saved 2.5x `paint-zoom` 3MF) onto `target_3mf`, writing `out_3mf`.
    Preserves `target_3mf`'s scale, placement, negative volumes, print settings, and M601 pauses."""
    if out_3mf.resolve() in (painted_src.resolve(), target_3mf.resolve()):
        raise ValueError("out_3mf must be a new path (never overwrite source or target)")

    p_src = T3.read_project(painted_src)
    p_tgt = T3.read_project(target_3mf)
    if len(p_src["faces"]) != len(p_tgt["faces"]):
        raise ValueError(
            f"Face count mismatch: painted source has {len(p_src['faces']):,} faces, "
            f"target has {len(p_tgt['faces']):,}"
        )

    # Verify normalized scale- and rotation-invariant centroid alignment
    cs = p_src["vertices"][p_src["faces"]].mean(1)
    ct = p_tgt["vertices"][p_tgt["faces"]].mean(1)
    cs = cs - cs.mean(0)
    ct = ct - ct.mean(0)
    ns = float(np.linalg.norm(cs))
    nt = float(np.linalg.norm(ct))
    if ns > 1e-6 and nt > 1e-6:
        cs_n = cs * (nt / ns)
        # Allow arbitrary 3D proper rotation (Kabsch) in case user rotated the paint-zoom copy
        H = ct.T @ cs_n
        U, _, Wt = np.linalg.svd(H)
        d = 1.0 if np.linalg.det(Wt.T @ U.T) >= 0 else -1.0
        R = Wt.T @ np.diag([1.0, 1.0, d]) @ U.T
        err = float(np.abs(cs_n - ct @ R.T).max())
        if err > 0.15:
            raise ValueError(f"Mesh topology mismatch between painted source and target (max centroid err={err:.2f} mm)")

    src_base = p_src["base"]
    tgt_base = p_tgt["base"]
    src_codes = p_src["codes"]
    tgt_codes = p_tgt["codes"]

    # Re-encode only if the base extruder changed between source and target
    if src_base != tgt_base:
        new_codes = np.empty(len(src_codes), dtype=object)
        for i, cd in enumerate(src_codes):
            s = str(cd)
            if not s:
                new_codes[i] = T3.mmu_code(src_base)
            else:
                new_codes[i] = UP.explicit_code(s, src_base)
    else:
        new_codes = src_codes

    n_patched = SC.patch_3mf_paint(target_3mf, out_3mf, new_codes, orig_codes=tgt_codes)
    n_sub = int(sum(len(str(c)) > 2 for c in new_codes))
    return {
        "painted_src": str(painted_src),
        "target": str(target_3mf),
        "out": str(out_3mf),
        "updated_faces": n_patched,
        "sub_triangle_faces": n_sub,
    }
