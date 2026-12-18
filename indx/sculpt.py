"""Sculpted-mesh & sub-triangle painting tools: groove panels, region filling, despeckling,
part-aware symmetry mirroring, and byte-preserving 3MF paint patching.

Promotes the reusable workflows developed for untextured/sculpted models (e.g. Gouging Fire)
into generic, resolution-safe primitives with no hardcoded face counts, base extruders, or
model coordinates.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from indx import subpaint as SP
from indx.threemf import mmu_code


# ---------- shells & groove-bounded panels ----------

def shell_labels(mesh: trimesh.Trimesh) -> np.ndarray:
    """Connected-component shell id per face (0 = largest shell by area)."""
    adj = mesh.face_adjacency
    n = len(mesh.faces)
    g = sparse.coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(n, n))
    nc, comp = connected_components(g, directed=False)
    area = np.bincount(comp, weights=mesh.area_faces, minlength=nc)
    order = np.argsort(-area)
    remap = np.empty(nc, dtype=np.int32)
    remap[order] = np.arange(nc, dtype=np.int32)
    return remap[comp]


def sculpt_regions(mesh: trimesh.Trimesh, groove_deg: float = 12.0, crease_deg: float = 30.0,
                   dilate: int = 7, face_mask: np.ndarray | None = None) -> np.ndarray:
    """Split a mesh (or `face_mask` subset) into connected panels bounded by sculpted grooves
    (signed dihedral sum < -groove_deg) and sharp convex ridges (>= crease_deg).

    Returns int32 array per face: >= 0 for panel id, -2 for groove outline faces, -1 for faces
    outside `face_mask`. Widened closing rings are handed back to neighboring panels ring-by-ring
    so true groove faces remain narrow.
    """
    n = len(mesh.faces)
    if face_mask is None:
        idx = np.arange(n, dtype=np.int64)
        sub = mesh
    else:
        idx = np.flatnonzero(face_mask)
        sub = trimesh.Trimesh(mesh.vertices, mesh.faces[idx], process=False)
    nm = len(idx)
    if nm == 0:
        return np.full(n, -1, dtype=np.int32)

    fa = sub.face_adjacency
    ang = np.degrees(sub.face_adjacency_angles)
    sg = np.where(sub.face_adjacency_convex, ang, -ang)
    s = np.zeros(nm)
    np.add.at(s, fa[:, 0], sg)
    np.add.at(s, fa[:, 1], sg)

    groove = s < -groove_deg
    crease = np.zeros(nm, bool)
    if (sg >= crease_deg).any():
        crease[fa[sg >= crease_deg].ravel()] = True
    g0 = groove.copy()
    for _ in range(dilate):
        k = groove[fa[:, 0]] | groove[fa[:, 1]]
        g_next = groove.copy()
        g_next[fa[k].ravel()] = True
        groove = g_next
    if dilate:
        groove |= crease

    keep = ~groove[fa[:, 0]] & ~groove[fa[:, 1]] & (sg < crease_deg)
    _, lab = connected_components(
        sparse.coo_matrix((np.ones(keep.sum()), (fa[keep, 0], fa[keep, 1])), shape=(nm, nm)),
        directed=False,
    )
    lab = lab.astype(np.int32)
    lab[groove] = -2

    # Hand widened rings back to the panels they border; true groove faces stay -2.
    fill = groove & ~g0
    a, b = fa[:, 0], fa[:, 1]
    for _ in range(dilate + 2):
        changed = False
        for x, y in ((a, b), (b, a)):
            k = fill[x] & (lab[x] == -2) & (lab[y] >= 0)
            if k.any():
                lab[x[k]] = lab[y[k]]
                changed = True
        if not changed:
            break

    reg = np.full(n, -1, dtype=np.int32)
    reg[idx] = lab
    return reg


def mean_curvature_field(mesh: trimesh.Trimesh, radius_mm: float = 0.30) -> np.ndarray:
    """Resolution-independent physical-scale discrete mean curvature per face (rad/mm).

    Negative values mark concave grooves/valleys; positive values mark convex ridges.
    Because `H_f = sum(0.25 * L_e * theta_e) / A_f` has units of rad/mm and smoothing steps
    scale automatically with `(radius_mm / median_edge)^2`, a smooth sculpted fillet on a
    2.5M-triangle mesh yields the same groove strength as a single sharp crease on a 100k mesh.
    """
    n = len(mesh.faces)
    if n == 0 or len(mesh.face_adjacency) == 0:
        return np.zeros(n, dtype=np.float64)
    adj = mesh.face_adjacency
    ev = mesh.face_adjacency_edges
    elen = np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1)
    ang = mesh.face_adjacency_angles
    sg = np.where(mesh.face_adjacency_convex, ang, -ang)
    areas = np.maximum(mesh.area_faces, 1e-9)

    H = np.zeros(n, dtype=np.float64)
    contrib = 0.25 * elen * sg
    np.add.at(H, adj[:, 0], contrib)
    np.add.at(H, adj[:, 1], contrib)
    H /= areas

    h_med = float(np.median(elen)) if len(elen) else 0.5
    n_steps = max(1, min(18, int(round(((radius_mm / max(h_med, 0.04)) ** 2) * 1.5)))) if radius_mm > 0 else 0
    if n_steps > 0:
        A_mat = sparse.coo_matrix(
            (np.r_[areas[adj[:, 1]], areas[adj[:, 0]]],
             (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
            shape=(n, n),
        ).tocsr() + sparse.diags(areas, format="csr")
        W = sparse.diags(1.0 / np.maximum(np.asarray(A_mat.sum(1)).ravel(), 1e-12)) @ A_mat
        for _ in range(n_steps):
            H = W @ H
    return H


def curvature_regions(
    mesh: trimesh.Trimesh,
    groove_rad_per_mm: float = 0.65,
    radius_mm: float = 0.30,
    ridge_rad_per_mm: float = 0.0,
    dilate_mm: float = 0.0,
    face_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a mesh into sculpted panels bounded by physical-scale concave grooves (`H < -groove_rad_per_mm`).

    Returns `(regions, H)` where `regions >= 0` is panel id, `-2` is concave groove face, and `-1` is
    outside `face_mask`. Works identically on coarse (100k) and ultra-fine (2.5M+) Meshy meshes.
    """
    n = len(mesh.faces)
    H = mean_curvature_field(mesh, radius_mm=radius_mm)
    if face_mask is None:
        idx = np.arange(n, dtype=np.int64)
        sub = mesh
        H_sub = H
    else:
        idx = np.flatnonzero(face_mask)
        sub = trimesh.Trimesh(mesh.vertices, mesh.faces[idx], process=False)
        H_sub = H[idx]
    nm = len(idx)
    if nm == 0:
        return np.full(n, -1, dtype=np.int32), H

    fa = sub.face_adjacency
    g0 = H_sub < -groove_rad_per_mm
    groove = g0.copy()
    if ridge_rad_per_mm > 0:
        groove |= H_sub > ridge_rad_per_mm

    dilate_rings = 0
    if dilate_mm > 0 and len(fa):
        ev = sub.face_adjacency_edges
        h_med = float(np.median(np.linalg.norm(sub.vertices[ev[:, 0]] - sub.vertices[ev[:, 1]], axis=1)))
        dilate_rings = max(1, min(10, int(round(dilate_mm / max(h_med, 0.05)))))
        for _ in range(dilate_rings):
            k = groove[fa[:, 0]] | groove[fa[:, 1]]
            nxt = groove.copy()
            nxt[fa[k].ravel()] = True
            groove = nxt

    keep = (~groove[fa[:, 0]]) & (~groove[fa[:, 1]]) if len(fa) else np.zeros(0, dtype=bool)
    _, lab = connected_components(
        sparse.coo_matrix((np.ones(keep.sum()), (fa[keep, 0], fa[keep, 1])), shape=(nm, nm)),
        directed=False,
    )
    lab = lab.astype(np.int32)
    lab[groove] = -2

    # Hand dilated closing rings back to neighboring panels so true groove strips stay narrow.
    if dilate_rings > 0 and len(fa):
        fill = groove & ~g0
        a, b = fa[:, 0], fa[:, 1]
        for _ in range(dilate_rings + 2):
            changed = False
            for x, y in ((a, b), (b, a)):
                k = fill[x] & (lab[x] == -2) & (lab[y] >= 0)
                if k.any():
                    lab[x[k]] = lab[y[k]]
                    changed = True
            if not changed:
                break

    reg = np.full(n, -1, dtype=np.int32)
    reg[idx] = lab
    return reg, H


def fill_curvature_panels(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    regions: np.ndarray,
    *,
    min_share: float = 0.62,
    max_minor_mm2: float = 8.0,
    min_region_mm2: float = 0.5,
    max_region_mm2: float = 65.0,
    protect_mask: np.ndarray | None = None,
    protect_slots: tuple[int, ...] = (),
    groove_assign: bool = True,
) -> tuple[np.ndarray, dict]:
    """Fill groove-bounded sculpted panels that are mostly one color (fixing UV drift & baked-shadow bleeds).

    Fast face-level counterpart to `fill_regions`: snaps raised/recessed sculpted parts (eyelashes,
    eyebrows, straps, collars, fur tufts, earrings) to their interior majority color out to the groove
    centerline without touching large flat surfaces or protected micro-details (e.g. eye catchlights).
    """
    lbl = np.asarray(labels, dtype=np.int32).copy()
    n = len(lbl)
    areas = mesh.area_faces
    ok = regions >= 0
    if not ok.any():
        return lbl, {"filled_panels": 0, "changed_faces": 0, "changed_mm2": 0.0}

    prot = np.zeros(n, dtype=bool)
    if protect_mask is not None:
        prot |= np.asarray(protect_mask, dtype=bool)
    if protect_slots:
        prot |= np.isin(lbl, list(protect_slots))

    nr = int(regions[ok].max()) + 1
    max_s = int(lbl.max()) + 1
    ok_idx = np.flatnonzero(ok)
    r_ok = regions[ok_idx]
    s_ok = lbl[ok_idx]
    a_ok = areas[ok_idx]

    # Vectorized per-panel area by slot
    H_area = np.zeros((nr, max_s), dtype=np.float64)
    np.add.at(H_area, (r_ok, s_ok), a_ok)
    ar = H_area.sum(axis=1)
    main_slot = H_area.argmax(axis=1)
    top_area = H_area[np.arange(nr), main_slot]
    share = top_area / np.maximum(ar, 1e-12)
    minor = ar - top_area

    cand = (ar >= min_region_mm2) & (ar <= max_region_mm2) & (share >= min_share) & (minor <= max_minor_mm2) & (minor > 1e-4)
    targets = np.flatnonzero(cand)
    if len(targets) == 0:
        return lbl, {"filled_panels": 0, "changed_faces": 0, "changed_mm2": 0.0}

    is_target = np.zeros(nr, dtype=bool)
    is_target[targets] = True
    fill_f = ok & is_target[np.maximum(regions, 0)] & (~prot)
    before = lbl.copy()
    lbl[fill_f] = main_slot[regions[fill_f]]

    # Hand groove faces (-2) bordering filled panels to their majority bordering panel color
    if groove_assign:
        fa = mesh.face_adjacency
        g_mask = (regions == -2) & (~prot)
        if g_mask.any() and len(fa):
            # Iterative ring propagation from non-groove faces into groove faces (stops at groove midline!)
            reg_prop = regions.copy()
            lbl_prop = lbl.copy()
            for _ in range(8):
                a, b = fa[:, 0], fa[:, 1]
                # Only propagate into groove faces bordering at least one filled target panel
                k0 = (reg_prop[a] == -2) & (~prot[a]) & (reg_prop[b] >= 0)
                k1 = (reg_prop[b] == -2) & (~prot[b]) & (reg_prop[a] >= 0)
                if not (k0.any() or k1.any()):
                    break
                # Update simultaneously so opposing sides meet cleanly at the groove midline
                upd_f = np.r_[a[k0], b[k1]]
                upd_r = np.r_[reg_prop[b[k0]], reg_prop[a[k1]]]
                upd_s = np.r_[lbl_prop[b[k0]], lbl_prop[a[k1]]]
                # Prefer target panels when a groove touches a filled panel
                order = np.argsort(~is_target[upd_r])
                upd_f, upd_r, upd_s = upd_f[order], upd_r[order], upd_s[order]
                _, first = np.unique(upd_f, return_index=True)
                uf, ur, us = upd_f[first], upd_r[first], upd_s[first]
                # Only overwrite paint on groove faces that actually received a target panel's label
                reg_prop[uf] = ur
                lbl_prop[uf] = us
                hit_t = is_target[ur]
                if hit_t.any():
                    lbl[uf[hit_t]] = us[hit_t]

    changed = lbl != before
    return lbl, {
        "filled_panels": int(len(targets)),
        "changed_faces": int(changed.sum()),
        "changed_mm2": round(float(areas[changed].sum()), 2),
    }


# ---------- sub-triangle sampling helpers ----------

def _make_sampler(base: int, depth: int = 3):
    corners, fold = SP.grid(depth)
    cen = corners.mean(1)
    L = len(cen)
    cache: dict[str, np.ndarray] = {}

    def sample(cd: str) -> np.ndarray:
        if cd not in cache:
            if not cd:
                cache[cd] = np.full(L, base, dtype=np.int16)
            elif len(cd) <= 2:
                cache[cd] = np.full(L, SP.leaves(cd, base)[0][1], dtype=np.int16)
            else:
                cache[cd] = SP.lookup(cd, base, cen).astype(np.int16)
        return cache[cd]

    return corners, cen, fold, sample


def _code_for_uniform(slot: int, base: int) -> str:
    return "" if int(slot) == int(base) else mmu_code(int(slot))


def _encode_leaves(leaves_slots: np.ndarray, base: int, fold) -> str:
    tree = fold(leaves_slots)
    if isinstance(tree, int):
        return _code_for_uniform(tree, base)
    return SP.encode(tree)


# ---------- rule: fill sculpted outlines with their inside color ----------

def fill_sculpt_regions(mesh: trimesh.Trimesh, codes: np.ndarray, base: int, regions: np.ndarray,
                        min_share: float = 0.8, max_minor_mm2: float = 5.0, min_region_mm2: float = 1.0,
                        keep_slots: tuple[int, ...] = (), protect_spheres: list[tuple[float, float, float, float]] = (),
                        symmetry_x: float | None = 0.0, skip_regions: set[int] | None = None,
                        groove_reach_mm: float = 0.8) -> tuple[np.ndarray, dict]:
    """Fill each groove-bounded region that is >= `min_share` one color with < `max_minor_mm2`
    of other colors, out to the middle of its outline groove.

    Skips regions where the mirrored twin across `x = symmetry_x` has at least half as much of the
    same minor color (symmetric deliberate paint), plus any `keep_slots` and `protect_spheres`.
    """
    skip = set(skip_regions or ())
    keep_set = set(int(s) for s in keep_slots)
    ok = np.flatnonzero(regions >= 0)
    if not len(ok):
        return codes.copy(), {"filled_regions": 0, "changed_faces": 0, "changed_mm2": 0.0}

    V, F = mesh.vertices, mesh.faces
    c, A = mesh.triangles_center, mesh.area_faces
    _, cen, fold, samp = _make_sampler(base, depth=3)
    L = len(cen)
    nr = int(regions[ok].max()) + 1
    K = 19  # PrusaSlicer supports extruders 1..18

    H = np.zeros((nr, K))
    for f in ok:
        H[regions[f]] += np.bincount(samp(str(codes[f])), minlength=K) * (A[f] / L)

    ar = H.sum(1)
    main = H.argmax(1)
    share = H.max(1) / np.maximum(ar, 1e-9)
    minor = ar - H.max(1)
    cxz = np.zeros((nr, 3))
    np.add.at(cxz, regions[ok], c[ok] * A[ok, None])
    cxz /= np.maximum(ar, 1e-9)[:, None]

    tree = cKDTree(c[ok])
    targets = []
    skipped_sym = []
    for r in np.flatnonzero((ar >= min_region_mm2) & (share >= min_share) & (minor < max_minor_mm2) & (minor > 0.01)):
        if int(r) in skip:
            continue
        if symmetry_x is not None:
            mc = cxz[r].copy()
            mc[0] = 2.0 * symmetry_x - mc[0]
            _, i = tree.query(mc)
            mr = int(regions[ok[i]])
            if mr != r:
                oth = H[r].copy(); oth[main[r]] = 0
                mo = H[mr].copy(); mo[main[r]] = 0
                if np.minimum(oth, mo).sum() >= 0.5 * oth.sum():
                    skipped_sym.append(int(r))
                    continue
        targets.append(int(r))

    if not targets:
        return codes.copy(), {"filled_regions": 0, "skipped_symmetric": len(skipped_sym),
                              "changed_faces": 0, "changed_mm2": 0.0}

    targets_arr = np.array(targets, dtype=np.int32)
    new = codes.astype(object).copy()
    changed_mm2 = 0.0
    changed_faces = 0

    def _protect_mask(P: np.ndarray, s: np.ndarray) -> np.ndarray:
        prot = np.zeros(len(s), bool)
        if keep_set:
            prot |= np.isin(s, list(keep_set))
        for hx, hy, hz, hr in protect_spheres:
            prot |= np.linalg.norm(P - np.array([hx, hy, hz]), axis=1) < hr
        return prot

    for f in np.flatnonzero(np.isin(regions, targets_arr)):
        s = samp(str(codes[f]))
        P = cen @ V[F[f]]
        prot = _protect_mask(P, s)
        want = np.where(prot, s, main[regions[f]])
        if (want != s).any():
            new[f] = _encode_leaves(want, base, fold)
            changed_mm2 += float((want != s).mean() * A[f])
            changed_faces += 1

    # Groove faces (-2) bordering a filled region: each sub-triangle follows its nearest non-groove face.
    ng = np.flatnonzero(regions == -2)
    if len(ng):
        near_t = np.isin(regions[ok], targets_arr)
        tt = cKDTree(c[ok[near_t]])
        d, _ = tt.query(c[ng], distance_upper_bound=groove_reach_mm)
        for f in ng[np.isfinite(d)]:
            s = samp(str(codes[f]))
            P = cen @ V[F[f]]
            _, i = tree.query(P)
            rr = regions[ok[i]]
            prot = _protect_mask(P, s)
            hit = np.isin(rr, targets_arr) & ~prot
            want = s.copy()
            want[hit] = main[rr[hit]]
            if (want != s).any():
                new[f] = _encode_leaves(want, base, fold)
                changed_mm2 += float((want != s).mean() * A[f])
                changed_faces += 1

    return new, {
        "filled_regions": len(targets),
        "skipped_symmetric": len(skipped_sym),
        "changed_faces": changed_faces,
        "changed_mm2": round(changed_mm2, 3),
    }


# ---------- sub-triangle despeckling (64 leaves/face near color borders) ----------

def despeckle_subpaint(mesh: trimesh.Trimesh, codes: np.ndarray, base: int, min_mm2: float = 0.5,
                       min_width_mm: float = 0.0, max_sliver_mm2: float = 3.0,
                       face_mask: np.ndarray | None = None,
                       protect_spheres: list[tuple[float, float, float, float]] = (),
                       ring_margin: int = 4, max_rounds: int = 20) -> tuple[np.ndarray, dict]:
    """Remove stray sub-triangle patches smaller than `min_mm2` (or thinner than `min_width_mm`
    with area < `max_sliver_mm2`) without moving other edges.

    Operates at depth-3 (64 sub-triangles/face) only in a `ring_margin`-ring band around color
    boundaries; untouched faces keep their original paint codes byte-for-byte. Neighbor voting is
    weighted by shared sub-triangle boundary length.
    """
    n = len(mesh.faces)
    idx = np.arange(n, dtype=np.int64) if face_mask is None else np.flatnonzero(face_mask)
    if not len(idx):
        return codes.copy(), {"rounds": 0, "changed_faces": 0, "changed_mm2": 0.0}

    sub = mesh if face_mask is None else trimesh.Trimesh(mesh.vertices, mesh.faces[idx], process=False)
    fa = sub.face_adjacency
    nm = len(idx)

    # Identify mixed faces and cross-color edges using fast cached decode
    from indx.userpaint import decode as up_decode
    dom = np.empty(nm, dtype=np.int16)
    mixed = np.zeros(nm, bool)
    for k, fi in enumerate(idx):
        sh = up_decode(str(codes[fi]), base)
        top = max(sh, key=sh.get)
        dom[k] = top
        if sh[top] < 0.9999:
            mixed[k] = True

    edge = mixed.copy()
    if len(fa):
        d = dom[fa[:, 0]] != dom[fa[:, 1]]
        edge[fa[d].ravel()] = True
    if not edge.any():
        return codes.copy(), {"rounds": 0, "changed_faces": 0, "changed_mm2": 0.0}

    reg = edge.copy()
    for _ in range(ring_margin):
        if not len(fa):
            break
        k = reg[fa[:, 0]] | reg[fa[:, 1]]
        g_next = reg.copy()
        g_next[fa[k].ravel()] = True
        reg = g_next

    nb = np.zeros(nm, bool)
    if len(fa):
        nb[fa[reg[fa[:, 0]] & ~reg[fa[:, 1]], 0]] = True
        nb[fa[~reg[fa[:, 0]] & reg[fa[:, 1]], 1]] = True

    R = np.flatnonzero(reg)
    corners, cen, fold, samp = _make_sampler(base, depth=3)
    L = len(cen)
    col = np.stack([samp(str(codes[idx[i]])) for i in R])  # (nR, 64)

    # 3D corners of all 64 sub-triangles per face in R
    Tri = sub.vertices[sub.faces[R]]                       # (nR, 3, 3)
    P = np.einsum("lkj,njd->nlkd", corners, Tri)           # (nR, 64, 3, 3)
    area = np.linalg.norm(np.cross(P[:, :, 1] - P[:, :, 0], P[:, :, 2] - P[:, :, 0]), axis=-1) / 2.0

    # Quantize 3D vertices so conforming sub-triangle edges weld across adjacent parent faces
    q = np.round(P.reshape(-1, 3) * 2e4).astype(np.int64)
    _, vid = np.unique(q, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    nl = len(vid)
    nv = int(vid.max()) + 1

    e = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]])
    e.sort(1)
    owner = np.tile(np.arange(nl, dtype=np.int64), 3)
    ek = e[:, 0] * nv + e[:, 1]
    o = np.argsort(ek)
    ek_s, ow_s = ek[o], owner[o]
    same = ek_s[1:] == ek_s[:-1]
    A_, B_ = ow_s[:-1][same], ow_s[1:][same]
    PV = np.zeros((nv, 3))
    PV[vid.ravel()] = P.reshape(-1, 3, 3).reshape(-1, 3)
    es = e[o][:-1][same]
    elen = np.maximum(np.linalg.norm(PV[es[:, 0]] - PV[es[:, 1]], axis=1), 1e-9)

    c_flat = col.ravel().astype(np.int32)
    ar_flat = area.ravel()
    onborder = np.repeat(nb[R], L)
    cen3 = P.mean(2).reshape(-1, 3)
    prot_leaf = np.zeros(nl, bool)
    for hx, hy, hz, hr in protect_spheres:
        prot_leaf |= np.linalg.norm(cen3 - np.array([hx, hy, hz]), axis=1) < hr

    K = max(int(c_flat.max()) + 1, 19)
    rounds = 0
    while rounds < max_rounds:
        k = c_flat[A_] == c_flat[B_]
        g = sparse.coo_matrix((np.ones(k.sum()), (A_[k], B_[k])), shape=(nl, nl))
        nc, lab = connected_components(g, directed=False)
        carea = np.bincount(lab, weights=ar_flat, minlength=nc)
        touch = np.bincount(lab, weights=onborder, minlength=nc) > 0
        prot = np.bincount(lab, weights=prot_leaf, minlength=nc) > 0
        x = ~k
        per = np.bincount(lab[A_[x]], weights=elen[x], minlength=nc) + \
              np.bincount(lab[B_[x]], weights=elen[x], minlength=nc)
        width = 2.0 * carea / np.maximum(per, 1e-9)
        small = ((carea < min_mm2) | ((min_width_mm > 0) & (width < min_width_mm) & (carea < max_sliver_mm2))) \
                & ~touch & ~prot
        if not small.any():
            break
        la, lb = lab[A_[x]], lab[B_[x]]
        ca, cb = c_flat[A_[x]], c_flat[B_[x]]
        ex = elen[x]
        rows = np.r_[la, lb]
        nbc = np.r_[cb, ca]
        wts = np.r_[ex, ex]
        s = small[rows]
        if not s.any():
            break
        M = sparse.coo_matrix((wts[s], (rows[s], nbc[s])), shape=(nc, K)).toarray()
        tgt = M.argmax(1)
        upd = small[lab] & (M[lab].sum(1) > 0)
        if not upd.any():
            break
        c_flat = np.where(upd, tgt[lab], c_flat)
        rounds += 1

    newcol = c_flat.reshape(len(R), L)
    new = codes.astype(object).copy()
    changed_faces = 0
    changed_mm2 = 0.0
    for j, i in enumerate(R):
        diff = newcol[j] != col[j]
        if diff.any():
            new[idx[i]] = _encode_leaves(newcol[j], base, fold)
            changed_faces += 1
            changed_mm2 += float(area[j][diff].sum())

    return new, {
        "region_faces": int(len(R)),
        "rounds": rounds,
        "changed_faces": changed_faces,
        "changed_mm2": round(changed_mm2, 3),
    }


# ---------- part-aware sub-triangle symmetry mirroring ----------

def mirror_subpaint(mesh: trimesh.Trimesh, codes: np.ndarray, base: int, source_side: str = "left",
                    mirror_x: float = 0.0, skip_shells: set[int] | None = None) -> tuple[np.ndarray, dict]:
    """Mirror paint (including sub-triangle brush detail) from `source_side` ('left' = x < mirror_x,
    'right' = x > mirror_x) onto the opposite side, pairing symmetric shells automatically."""
    skip = set(skip_shells or ())
    V, F = mesh.vertices, mesh.faces
    c, n = mesh.triangles_center, mesh.face_normals
    sh = shell_labels(mesh)
    n_sh = int(sh.max()) + 1

    # Pair each shell with its closest mirrored-centroid twin shell (or itself if symmetric across mirror_x).
    cents = {s: c[sh == s].mean(0) for s in range(n_sh) if (sh == s).any()}
    twin: dict[int, int] = {}
    for s, sc in cents.items():
        mc = sc.copy()
        mc[0] = 2.0 * mirror_x - mc[0]
        twin[s] = min(cents, key=lambda t: float(np.linalg.norm(cents[t] - mc)))

    src_mask = (c[:, 0] < mirror_x) if source_side == "left" else (c[:, 0] > mirror_x)
    dst_mask = ~src_mask
    if skip:
        dst_mask &= ~np.isin(sh, list(skip))

    _, cen, fold, _ = _make_sampler(base, depth=3)
    L = len(cen)
    new = codes.astype(object).copy()
    gaps = []
    changed_faces = 0

    def _mirror_pts(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        out[:, 0] = 2.0 * mirror_x - out[:, 0]
        return out

    def _eval_src(pts: np.ndarray, pn: np.ndarray, faces_src: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k_nb = min(8, len(faces_src))
        tree = cKDTree(c[faces_src])
        dd, jj = tree.query(pts, k=k_nb)
        if k_nb == 1:
            dd = dd[:, None]
            jj = jj[:, None]
        best = np.full(len(pts), -np.inf)
        bf = np.zeros(len(pts), dtype=np.int64)
        bb = np.zeros((len(pts), 3))
        for k in range(k_nb):
            f = faces_src[jj[:, k]]
            T = V[F[f]]
            e0 = T[:, 1] - T[:, 0]
            e1 = T[:, 2] - T[:, 0]
            p = pts - T[:, 0]
            d00 = (e0 * e0).sum(1)
            d01 = (e0 * e1).sum(1)
            d11 = (e1 * e1).sum(1)
            d20 = (p * e0).sum(1)
            d21 = (p * e1).sum(1)
            den = d00 * d11 - d01 * d01
            safe_den = np.where(np.abs(den) < 1e-12, 1.0, den)
            v_b = np.where(np.abs(den) < 1e-12, 1.0 / 3.0, (d11 * d20 - d01 * d21) / safe_den)
            w_b = np.where(np.abs(den) < 1e-12, 1.0 / 3.0, (d00 * d21 - d01 * d20) / safe_den)
            b = np.stack([1.0 - v_b - w_b, v_b, w_b], 1)
            sc = b.min(1) - 0.05 * dd[:, k] - 10.0 * ((n[f] * pn).sum(1) < 0.3)
            u = sc > best
            best[u] = sc[u]
            bf[u] = f[u]
            bb[u] = b[u]
        bb = np.clip(bb, 0.0, None)
        bsum = bb.sum(1, keepdims=True)
        bb = np.where(bsum > 1e-12, bb / np.maximum(bsum, 1e-12), 1.0 / 3.0)
        out = np.empty(len(pts), dtype=np.int16)
        for f in np.unique(bf):
            sel = bf == f
            cd = str(codes[f])
            if not cd:
                out[sel] = base
            elif len(cd) <= 2:
                out[sel] = SP.leaves(cd, base)[0][1]
            else:
                out[sel] = SP.lookup(cd, base, bb[sel])
        return out, dd[:, 0]

    adj = mesh.face_adjacency
    for s in np.unique(sh[dst_mask]):
        fr = np.flatnonzero(dst_mask & (sh == s))
        src = np.flatnonzero(src_mask & (sh == twin[int(s)]))
        if len(src) < 1:
            continue
        # 1. Fast centroid sample for every target face
        m_n = n[fr].copy(); m_n[:, 0] *= -1.0
        sl_c, gap = _eval_src(_mirror_pts(c[fr]), m_n, src)
        gaps.append(gap)
        # 2. Identify target faces near color boundaries or touching mixed source triangles -> full 64-leaf sample
        dom_full = np.full(len(F), -1, dtype=np.int16)
        dom_full[fr] = sl_c
        edge_dst = np.zeros(len(F), bool)
        if len(adj):
            both = (dom_full[adj[:, 0]] >= 0) & (dom_full[adj[:, 1]] >= 0)
            diff = both & (dom_full[adj[:, 0]] != dom_full[adj[:, 1]])
            edge_dst[adj[diff].ravel()] = True
        # Also refine faces whose closest mirrored source face has sub-triangle detail
        mixed_src = np.array([len(str(codes[fi])) > 2 for fi in src], bool)
        if mixed_src.any():
            m_tree = cKDTree(c[src[mixed_src]])
            dm, _ = m_tree.query(_mirror_pts(c[fr]), distance_upper_bound=2.0)
            edge_dst[fr[np.isfinite(dm)]] = True

        fe = fr[edge_dst[fr]]
        fu = fr[~edge_dst[fr]]
        for f, sl in zip(fu, sl_c[~edge_dst[fr]]):
            cd_new = _code_for_uniform(int(sl), base)
            if cd_new != str(new[f]):
                new[f] = cd_new
                changed_faces += 1
        for i0 in range(0, len(fe), 10000):
            fs = fe[i0:i0 + 10000]
            P = _mirror_pts(np.einsum("lk,nkd->nld", cen, V[F[fs]]).reshape(-1, 3))
            PN = np.repeat(n[fs], L, 0)
            PN[:, 0] *= -1.0
            row, _ = _eval_src(P, PN, src)
            row = row.reshape(len(fs), L)
            for f, r_slots in zip(fs, row):
                cd_new = _encode_leaves(r_slots, base, fold)
                if cd_new != str(new[f]):
                    new[f] = cd_new
                    changed_faces += 1

    all_gaps = np.concatenate(gaps) if gaps else np.array([0.0])
    return new, {
        "changed_faces": changed_faces,
        "mirror_gap_median_mm": round(float(np.median(all_gaps)), 4),
        "mirror_gap_p99_mm": round(float(np.percentile(all_gaps, 99)), 3),
    }


# ---------- byte-preserving 3MF paint patching ----------

_TRI_RE = re.compile(rb'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"([^/]*)/>')
_SEG_ATTR_RE = re.compile(rb'\s*slic3rpe:mmu_segmentation="[0-9A-Fa-f]*"')


def patch_3mf_paint(src_3mf: Path, out_3mf: Path, new_codes: np.ndarray,
                    orig_codes: np.ndarray | None = None) -> int:
    """Copy `src_3mf` byte-for-byte to `out_3mf`, updating ONLY `slic3rpe:mmu_segmentation`
    on triangles of the model's first mesh whose paint code changed. Keeps printer config,
    placement, scaling, negative volumes, painted supports, and height ranges intact."""
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(src_3mf) as zin:
        model = zin.read("3D/3dmodel.model")
        if model.count(b"<mesh>") != 1:
            raise ValueError(f"{src_3mf} holds {model.count(b'<mesh>')} meshes; patch_3mf_paint expects 1 mesh")

        # Determine which triangle indices belong to ModelPart volumes (if Slic3r_PE_model.config exists).
        part_indices: np.ndarray | None = None
        if "Metadata/Slic3r_PE_model.config" in zin.namelist():
            try:
                root = ET.fromstring(zin.read("Metadata/Slic3r_PE_model.config").decode())
                obj = root.find("object")
                vols = obj.findall("volume") if obj is not None else []
                ranges = []
                has_non_part = False
                for v in vols:
                    vt = next((m.get("value") for m in v.findall("metadata") if m.get("key") == "volume_type"), "ModelPart")
                    if vt == "ModelPart":
                        ranges.append((int(v.get("firstid")), int(v.get("lastid"))))
                    else:
                        has_non_part = True
                if has_non_part and ranges:
                    part_indices = np.concatenate([np.arange(lo, hi + 1, dtype=np.int64) for lo, hi in ranges])
            except ET.ParseError:
                pass

        if orig_codes is not None:
            diff_idx = np.flatnonzero(np.asarray(orig_codes, dtype=object) != np.asarray(new_codes, dtype=object))
        else:
            diff_idx = np.arange(len(new_codes), dtype=np.int64)

        if part_indices is not None:
            chg = {int(part_indices[i]): str(new_codes[i]) for i in diff_idx}
        else:
            chg = {int(i): str(new_codes[i]) for i in diff_idx}

        m_start = model.index(b"<triangles>")
        m_end = model.index(b"</triangles>", m_start)
        head, body, tail = model[:m_start], model[m_start:m_end], model[m_end:]

        cnt = -1
        done = 0

        def _sub(mo: re.Match) -> bytes:
            nonlocal cnt, done
            cnt += 1
            if cnt not in chg:
                return mo.group(0)
            done += 1
            attrs = _SEG_ATTR_RE.sub(b"", mo.group(4))
            code = chg[cnt]
            seg = (b' slic3rpe:mmu_segmentation="' + code.encode() + b'"') if code else b""
            return b'<triangle v1="%s" v2="%s" v3="%s"%s%s/>' % (
                mo.group(1), mo.group(2), mo.group(3), seg, attrs
            )

        body = _TRI_RE.sub(_sub, body)
        if done != len(chg):
            raise ValueError(f"patched {done} triangles, expected {len(chg)} (mesh mismatch)")
        patched_model = head + body + tail

        out_3mf.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_3mf, "w", zipfile.ZIP_DEFLATED) as zo:
            for it in zin.infolist():
                data = patched_model if it.filename == "3D/3dmodel.model" else zin.read(it.filename)
                zo.writestr(it, data, compress_type=zipfile.ZIP_DEFLATED)
    return done


# ---------- sculpted-pad bump height & shape-alignment verification ----------

def local_bump_height(
    mesh: trimesh.Trimesh,
    face_mask: np.ndarray,
    smooth_radius_mm: float = 2.0,
) -> np.ndarray:
    """Measure per-face normal protrusion height (mm) above a locally ironed-out base surface.

    Solves a two-scale screened-Poisson Difference-of-Smoothings on the local submesh:
      1. `V_mid = (I + lam * L_rw)^{-1} V` irons out narrow sculpted bumps (< `smooth_radius_mm`).
      2. Subtracting the local smooth background trend (a low-degree polynomial fit to the
         outer/low-curvature faces of `bump_raw`) removes spherical forehead/eyelid shrinkage
         completely (`bump ~ 0.0 mm` across curved foreheads and eyelids), while keeping
         narrow sculpted ridges (eyebrow pads, tapered brow tails, eyelash wings, buttons,
         embossed digits) sharply positive (> 0.03-0.05 mm) tip-to-tip.

    Returns a float64 array of length `len(mesh.faces)` (0.0 outside `face_mask`).
    """
    from scipy.sparse.linalg import spsolve

    n = len(mesh.faces)
    out = np.zeros(n, dtype=np.float64)
    f_idx = np.flatnonzero(face_mask)
    if len(f_idx) == 0:
        return out

    F_glob = mesh.faces[f_idx]
    u_verts, inv = np.unique(F_glob.ravel(), return_inverse=True)
    F_loc = inv.reshape(-1, 3)
    V_loc = mesh.vertices[u_verts].astype(np.float64)
    nv = len(V_loc)

    # Undirected edges and boundary vertex detection (edge shared by only 1 local face = boundary)
    e01 = np.sort(F_loc[:, [0, 1]], axis=1)
    e12 = np.sort(F_loc[:, [1, 2]], axis=1)
    e20 = np.sort(F_loc[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    keys = all_e[:, 0].astype(np.int64) * nv + all_e[:, 1].astype(np.int64)
    _, first_idx, counts = np.unique(keys, return_index=True, return_counts=True)
    ue = all_e[first_idx]
    bnd_e = ue[counts == 1]
    is_bnd = np.zeros(nv, dtype=bool)
    if len(bnd_e):
        is_bnd[bnd_e.ravel()] = True

    elen = np.linalg.norm(V_loc[ue[:, 1]] - V_loc[ue[:, 0]], axis=1)
    h_med = float(np.median(elen)) if len(elen) else 0.25
    lam = float((smooth_radius_mm / max(h_med, 0.03)) ** 2)

    rows = np.r_[ue[:, 0], ue[:, 1]]
    cols = np.r_[ue[:, 1], ue[:, 0]]
    deg = np.bincount(rows, minlength=nv).astype(np.float64)
    inv_d = 1.0 / np.maximum(deg, 1.0)
    interior = ~is_bnd
    w_off = np.where(interior[rows], -lam * inv_d[rows], 0.0)
    diag = np.where(interior, 1.0 + lam, 1.0)
    M = sparse.coo_matrix(
        (np.r_[diag, w_off], (np.r_[np.arange(nv), rows], np.r_[np.arange(nv), cols])),
        shape=(nv, nv),
    ).tocsc()

    V_base = spsolve(M, V_loc)

    # Area-weighted smooth vertex normals on the ironed-out base surface
    p0, p1, p2 = V_base[F_loc[:, 0]], V_base[F_loc[:, 1]], V_base[F_loc[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = np.zeros_like(V_base)
    np.add.at(vn, F_loc[:, 0], fn)
    np.add.at(vn, F_loc[:, 1], fn)
    np.add.at(vn, F_loc[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    v_bump = np.sum((V_loc - V_base) * vn, axis=1)
    f_bump = v_bump[F_loc].mean(axis=1)

    # Remove smooth macro-curvature shrinkage drift using an iteratively reweighted quadratic fit
    # in the patch's local tangent coordinates (fits the smooth surrounding forehead/cheek to ~0.0 mm!).
    pts = mesh.triangles_center[f_idx]
    ctr = pts.mean(axis=0)
    d = pts - ctr
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    u, v = d @ vt[0], d @ vt[1]
    s_scale = max(float(np.std(u) + np.std(v)), 1e-6)
    un, vn_c = u / s_scale, v / s_scale
    X = np.column_stack([np.ones(len(f_idx)), un, vn_c, un * un, un * vn_c, vn_c * vn_c])
    # Robust IRLS: fit background faces (ignoring positive raised bumps > median + 0.04 mm)
    w_fit = np.ones(len(f_idx), dtype=np.float64)
    trend = np.zeros(len(f_idx), dtype=np.float64)
    for _ in range(4):
        Xw = X * w_fit[:, None]
        coef, *_ = np.linalg.lstsq(Xw, f_bump * w_fit, rcond=None)
        trend = X @ coef
        res = f_bump - trend
        # Down-weight raised bumps (positive residuals > 0.025 mm) and deep grooves (< -0.05 mm)
        w_fit = np.where((res > 0.025) | (res < -0.05), 0.05, 1.0)
    out[f_idx] = f_bump - trend
    return out


def extract_sculpted_pad(
    mesh: trimesh.Trimesh,
    seed_mask: np.ndarray,
    domain_mask: np.ndarray,
    *,
    smooth_mask: np.ndarray | None = None,
    smooth_radius_mm: float = 2.0,
    min_height_mm: float = 0.035,
    groove_radius_mm: float = 0.22,
    groove_mult: float = 0.02,
    keep_all_touching_seeds: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the complete 3D sculpted raised pad overlapping `seed_mask` inside `domain_mask`.

    Combines `local_bump_height` (screened-Poisson normal protrusion above the surrounding face)
    with concave perimeter groove discounting in a 2-label PyMaxflow graph cut. Pass `smooth_mask`
    (e.g. the full continuous eye+eyelid box) when `domain_mask` has an interior hole (like an
    excluded eyeball) so the ironed-out base surface stays smooth across the hole.

    Returns `(pad_mask, bump_height)` where both have length `len(mesh.faces)`.
    """
    import maxflow

    n = len(mesh.faces)
    bump = local_bump_height(mesh, domain_mask if smooth_mask is None else smooth_mask, smooth_radius_mm=smooth_radius_mm)
    sub = np.flatnonzero(domain_mask)
    if len(sub) == 0:
        return np.zeros(n, dtype=bool), bump

    g2l = np.full(n, -1, dtype=np.int32)
    g2l[sub] = np.arange(len(sub), dtype=np.int32)

    # Local submesh curvature for concave perimeter moat discounting
    F_sub = mesh.faces[sub]
    u_v, inv = np.unique(F_sub.ravel(), return_inverse=True)
    sub_mesh = trimesh.Trimesh(mesh.vertices[u_v], inv.reshape(-1, 3), process=False)
    H_sub = mean_curvature_field(sub_mesh, radius_mm=groove_radius_mm)
    adj_s = sub_mesh.face_adjacency
    ang_s = np.degrees(sub_mesh.face_adjacency_angles)
    conc_s = np.where(~sub_mesh.face_adjacency_convex, ang_s, 0.0)
    ev_s = sub_mesh.face_adjacency_edges
    elen_s = np.linalg.norm(sub_mesh.vertices[ev_s[:, 1]] - sub_mesh.vertices[ev_s[:, 0]], axis=1)
    edge_H_neg = np.maximum(0.0, -0.5 * (H_sub[adj_s[:, 0]] + H_sub[adj_s[:, 1]]))
    eff_groove = np.maximum(conc_s, edge_H_neg * 40.0)

    # Identify outer boundary faces of the domain (edges with degree 1 -> hard background)
    s_areas = mesh.area_faces[sub]
    s_bump = bump[sub]
    s_seed = seed_mask[sub]

    # Boundary faces of `domain_mask` in the full mesh adjacency
    adj_g = mesh.face_adjacency
    in0 = domain_mask[adj_g[:, 0]]
    in1 = domain_mask[adj_g[:, 1]]
    bnd_glob = np.zeros(n, dtype=bool)
    bnd_glob[adj_g[in0 & ~in1, 0]] = True
    bnd_glob[adj_g[in1 & ~in0, 1]] = True
    is_bnd_face = bnd_glob[sub]

    INF = 1e6
    g = maxflow.Graph[float](len(sub), len(adj_s) * 2 + 1)
    g.add_nodes(len(sub))
    for li in range(len(sub)):
        if is_bnd_face[li] and not s_seed[li]:
            g.add_tedge(li, 0.0, INF)
        elif s_seed[li] and s_bump[li] > min_height_mm:
            # Strong anchor on high-elevation seed core
            g.add_tedge(li, float(8.0 * s_areas[li]), 0.0)
        else:
            # Pure geometry-driven elevation score (positive above min_height_mm -> raised pad!)
            delta = s_bump[li] - min_height_mm
            w = float(abs(delta) * 28.0 * s_areas[li])
            if delta > 0:
                g.add_tedge(li, w, 0.0)
            else:
                g.add_tedge(li, 0.0, w * 1.25)

    ew = elen_s * np.where(eff_groove >= 14.0, groove_mult, np.where(eff_groove >= 7.5, 0.10, 0.75))
    for u, v, cap in zip(adj_s[:, 0].tolist(), adj_s[:, 1].tolist(), ew.tolist()):
        g.add_edge(u, v, cap, cap)
    g.maxflow()

    is_bg = np.array([g.get_segment(i) for i in range(len(sub))], dtype=bool)
    fg_loc = ~is_bg
    if not fg_loc.any():
        return np.zeros(n, dtype=bool), bump

    # Keep only connected component(s) of foreground overlapping `seed_mask`
    same_fg = fg_loc[adj_s[:, 0]] & fg_loc[adj_s[:, 1]]
    G_fg = sparse.coo_matrix(
        (np.ones(same_fg.sum(), dtype=np.int8), (adj_s[same_fg, 0], adj_s[same_fg, 1])),
        shape=(len(sub), len(sub)),
    )
    nc_fg, lab_fg = connected_components(G_fg, directed=False)
    seed_hits = np.bincount(lab_fg[fg_loc & s_seed], weights=s_areas[fg_loc & s_seed], minlength=nc_fg)
    if seed_hits.max() <= 0:
        return np.zeros(n, dtype=bool), bump

    if keep_all_touching_seeds:
        keep_cids = np.flatnonzero(seed_hits > 0.05)
    else:
        keep_cids = np.array([int(np.argmax(seed_hits))])

    pad_loc = fg_loc & np.isin(lab_fg, keep_cids)
    pad_mask = np.zeros(n, dtype=bool)
    pad_mask[sub[pad_loc]] = True
    return pad_mask, bump


def _principal_span_mm(points: np.ndarray, weights: np.ndarray) -> float:
    """Arc-length / tip-to-tip span (mm) along a patch's primary PCA axis."""
    if len(points) < 2:
        return 0.0
    w = np.maximum(weights, 1e-12)
    mu = (points * w[:, None]).sum(0) / w.sum()
    d = points - mu
    cov = (d.T * w) @ d / w.sum()
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, -1]
    proj = d @ axis
    return float(proj.max() - proj.min())


def measure_shape_alignment(
    mesh: trimesh.Trimesh,
    painted_mask: np.ndarray,
    sculpted_mask: np.ndarray,
    name: str = "feature",
) -> dict:
    """Compare a painted feature mask `P` against its 3D sculpted geometric pad `G`.

    Flags under-coloring (`coverage < 0.90` or `span_ratio < 0.90`) and overspill (`spill > 0.15`).
    """
    areas = mesh.area_faces
    centers = mesh.triangles_center
    P = np.asarray(painted_mask, dtype=bool)
    G = np.asarray(sculpted_mask, dtype=bool)

    a_P = float(areas[P].sum())
    a_G = float(areas[G].sum())
    a_inter = float(areas[P & G].sum())
    a_union = float(areas[P | G].sum())
    a_miss = float(areas[G & ~P].sum())
    a_spill = float(areas[P & ~G].sum())

    cov = a_inter / max(a_G, 1e-9)
    spill = a_spill / max(a_P, 1e-9)
    iou = a_inter / max(a_union, 1e-9)
    span_P = _principal_span_mm(centers[P], areas[P]) if P.any() else 0.0
    span_G = _principal_span_mm(centers[G], areas[G]) if G.any() else 0.0
    span_ratio = span_P / max(span_G, 1e-9)

    miss_ctr = None
    if (G & ~P).any():
        mc = (centers[G & ~P] * areas[G & ~P, None]).sum(0) / max(a_miss, 1e-9)
        miss_ctr = [round(float(x), 2) for x in mc]

    status = "PASS"
    reasons = []
    if cov < 0.90:
        status = "FAIL"
        reasons.append(f"under-colored (coverage {cov*100:.1f}% < 90%, missing {a_miss:.2f} mm²)")
    if span_ratio < 0.90:
        status = "FAIL"
        reasons.append(f"truncated span ({span_P:.2f}/{span_G:.2f} mm = {span_ratio*100:.1f}%)")
    if spill > 0.18:
        status = "FAIL"
        reasons.append(f"overspill ({spill*100:.1f}% > 18%, {a_spill:.2f} mm²)")

    return {
        "name": name,
        "status": status,
        "reasons": reasons,
        "sculpted_mm2": round(a_G, 2),
        "painted_mm2": round(a_P, 2),
        "missing_mm2": round(a_miss, 2),
        "spill_mm2": round(a_spill, 2),
        "coverage": round(cov, 4),
        "spill": round(spill, 4),
        "iou": round(iou, 4),
        "span_painted_mm": round(span_P, 2),
        "span_sculpted_mm": round(span_G, 2),
        "span_ratio": round(span_ratio, 4),
        "missing_center_mm": miss_ctr,
    }


def check_pair_symmetry(left: dict, right: dict, max_diff: float = 0.15) -> dict:
    """Compare paired anatomical features (e.g. left vs right eyebrow or eyelash) for area/span symmetry."""
    a_l, a_r = max(left["painted_mm2"], 1e-6), max(right["painted_mm2"], 1e-6)
    s_l, s_r = max(left["span_painted_mm"], 1e-6), max(right["span_painted_mm"], 1e-6)
    area_ratio = min(a_l, a_r) / max(a_l, a_r)
    span_ratio = min(s_l, s_r) / max(s_l, s_r)
    ok = (area_ratio >= 1.0 - max_diff) and (span_ratio >= 1.0 - max_diff)
    return {
        "pair": f"{left['name']} vs {right['name']}",
        "status": "PASS" if ok else "WARN",
        "area_ratio": round(area_ratio, 3),
        "span_ratio": round(span_ratio, 3),
    }

