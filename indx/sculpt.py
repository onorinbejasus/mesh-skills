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
