"""Split a painted model into parts that print better, with seams where they show least.

A *cut* is a plane through one limb-like cross-section (a closed loop of the surface around a point),
not an infinite plane: only the triangles of that loop are split, so a cut through the shoulder leaves
the neck alone. A part comes off when the cuts around it separate it from the rest. Roar's arms are
handles (fists fused to the hips), so each arm needs two cuts.

Search (on a decimated copy, ~80k faces):
  1. Candidate planes: medial points (inward rays from the surface, halfway to the far side), with the
     local limb axis (PCA of nearby medial points) and tilts of it as normals.
  2. Each plane's loop is scored for **seam cost**: loop length weighted by display visibility (how
     much a viewer walking around the figure sees it, front weighted), discounted where the seam runs
     along a paint boundary (a color change hides it), plus a penalty per color the seam crosses.
  3. Single loops that separate a part, and pairs of loops that do (handles), are moves. A greedy
     search adds the move that lowers  printability + seam_weight * seam + part_cost  the most.
     Printability of a part = support scars (overhang area, weighted by visibility) + support
     volume, in its best orientation (64 directions plus cut-face-down). The main part stays upright.
  4. The chosen cuts are re-made on the full mesh. Split triangles keep their parent's filament; caps
     take the seam's majority filament. Alignment-pin holes are negative volumes in the 3MF, so they
     can be moved or deleted in PrusaSlicer.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from indx.visibility import fibonacci_directions

FRONT = np.array([0.0, -1.0, 0.0])        # the preview's front camera looks from -y
LOOSE_MM2 = 50.0                          # uncut shells smaller than this are debris: they ride with the main part
TARGET_SHARE = 0.75                       # a target counts as detached when this share of it is in one piece


# ---------------------------------------------------------------- geometry helpers

def plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def signed_dist(V: np.ndarray, c: np.ndarray, n: np.ndarray) -> np.ndarray:
    d = (V - c) @ n
    d[np.abs(d) < 1e-6] = 1e-6            # nothing exactly on the plane
    return d


@dataclass
class Section:
    """The loop(s) a plane cuts around one point: outer ring plus any holes inside it."""
    center: np.ndarray
    normal: np.ndarray
    radius: float                          # search radius used (faces farther from center are ignored)
    band: np.ndarray                       # face ids crossing the plane in these rings
    band_pts: np.ndarray                   # (len(band), 2, 3) segment end points per band face
    rings: list                            # list of (keys, pts3d) in order; rings[0] is the outer one
    keys: dict = field(default_factory=dict)  # edge key -> (va, vb, t)
    area: float = 0.0
    length: float = 0.0
    inradius: float = 0.0
    pole: np.ndarray | None = None         # 3D point deepest inside the cap (pin spot)

    def to_json(self) -> dict:
        return {"center": [round(float(x), 3) for x in self.center],
                "normal": [round(float(x), 5) for x in self.normal], "radius": round(self.radius, 2)}


def find_section(V: np.ndarray, F: np.ndarray, cent: np.ndarray, fnorm: np.ndarray, c: np.ndarray,
                 n: np.ndarray, R: float, d: np.ndarray | None = None,
                 cent_tree: cKDTree | None = None, compute_pole: bool = True) -> Section | None:
    """Loop of the plane (c, n) that encloses c, using only faces within R of c. None if that loop
    leaves the R ball, is not closed, or c is not inside any loop."""
    n = n / np.linalg.norm(n)
    if cent_tree is not None and R < 1e5:
        sub = np.asarray(cent_tree.query_ball_point(c, R), dtype=np.int64)
    else:
        sub = np.where(np.einsum("ij,ij->i", cent - c, cent - c) < R * R)[0]
    if len(sub) == 0:
        return None
    if d is None:
        # Compute signed distance only for vertices touched by faces inside the R ball.
        u_v, inv_v = np.unique(F[sub], return_inverse=True)
        d_u = signed_dist(V[u_v], c, n)
        fd = d_u[inv_v].reshape(-1, 3)
        cross_ = (fd > 0).any(1) & (fd < 0).any(1)
        X = sub[cross_]
        if len(X) < 3:
            return None
        tri = F[X]
        s = fd[cross_] > 0
    else:
        fd = d[F[sub]]
        cross_ = (fd > 0).any(1) & (fd < 0).any(1)
        X = sub[cross_]
        if len(X) < 3:
            return None
        tri = F[X]
        s = d[tri] > 0
    # the two crossing edges of each face, in face order (0-1, 1-2, 2-0)
    ea = np.stack([tri[:, 0], tri[:, 1], tri[:, 2]], 1)
    eb = np.stack([tri[:, 1], tri[:, 2], tri[:, 0]], 1)
    sa = np.stack([s[:, 0], s[:, 1], s[:, 2]], 1)
    sb = np.stack([s[:, 1], s[:, 2], s[:, 0]], 1)
    crossing = sa != sb                                     # exactly 2 per row
    rows, cols = np.nonzero(crossing)
    a_ = ea[rows, cols]
    b_ = eb[rows, cols]
    lo, hi = np.minimum(a_, b_), np.maximum(a_, b_)
    key = lo.astype(np.int64) * (len(V) + 1) + hi
    if d is None:
        d_lo = signed_dist(V[lo], c, n)
        d_hi = signed_dist(V[hi], c, n)
        t = d_lo / (d_lo - d_hi)
    else:
        t = d[lo] / (d[lo] - d[hi])
    pts = V[lo] + (V[hi] - V[lo]) * t[:, None]
    key = key.reshape(-1, 2)
    pts = pts.reshape(-1, 2, 3)
    # orient each segment so cross(n, b - a) points along the face normal (outward)
    seg = pts[:, 1] - pts[:, 0]
    flip = np.einsum("ij,ij->i", np.cross(n, seg), fnorm[X]) < 0
    key[flip] = key[flip][:, ::-1]
    pts[flip] = pts[flip][:, ::-1]
    lo2 = lo.reshape(-1, 2)
    hi2 = hi.reshape(-1, 2)
    t2 = t.reshape(-1, 2)
    lo2[flip] = lo2[flip][:, ::-1]
    hi2[flip] = hi2[flip][:, ::-1]
    t2[flip] = t2[flip][:, ::-1]
    # components: faces linked through shared keys
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    inv = inv.reshape(-1, 2)
    cnt = np.bincount(inv.ravel(), minlength=len(uk))
    m = len(X)
    g = sparse.coo_matrix((np.ones(m), (inv[:, 0], inv[:, 1])), shape=(len(uk), len(uk)))
    ncomp, klab = connected_components(g, directed=False)
    flab = klab[inv[:, 0]]
    open_comp = np.zeros(ncomp, bool)
    open_comp[klab[cnt != 2]] = True
    # a loop is only usable if it can be walked: every point starts one segment and ends one. Open
    # (non-watertight) meshes, flipped faces and non-manifold edges break that; such loops are skipped.
    starts = np.bincount(inv[:, 0], minlength=len(uk))
    open_comp[klab[starts != 1]] = True
    # 2D: parity of a +u ray from c, signed area per component
    u, v = plane_basis(n)
    p2 = np.stack([(pts - c) @ u, (pts - c) @ v], -1)       # (m, 2, 2)
    ax, ay, bx, by = p2[:, 0, 0], p2[:, 0, 1], p2[:, 1, 0], p2[:, 1, 1]
    straddle = (ay > 0) != (by > 0)
    xint = ax + (0 - ay) * (bx - ax) / np.where(by - ay == 0, 1e-12, by - ay)
    hits = straddle & (xint > 0)
    parity = np.bincount(flab, weights=hits.astype(float), minlength=ncomp) % 2 == 1
    sarea = np.bincount(flab, weights=0.5 * (ax * by - bx * ay), minlength=ncomp)
    # outward normals to the right of travel in (u, v) where n = u x v: outer rings run clockwise
    outer = [k for k in range(ncomp) if parity[k] and not open_comp[k] and sarea[k] < 0]
    if not outer:
        return None
    ko = min(outer, key=lambda k: -sarea[k])                 # innermost loop that contains c
    keep = [ko]
    # holes: closed loops with the opposite orientation lying inside the outer one
    if ncomp > 1:
        ring_o = _order(key[flab == ko], pts[flab == ko])[1]
        poly = (ring_o - c) @ np.stack([u, v], 1)
        for k in range(ncomp):
            if k == ko or open_comp[k] or sarea[k] <= 0:
                continue
            q = p2[flab == k][0, 0]
            if _inside(poly, q):
                keep.append(k)
    sel = np.isin(flab, keep)
    rings = []
    for k in keep:
        rings.append(_order(key[flab == k], pts[flab == k]))
    keys = {}
    for kk, l_, h_, tt in zip(key[sel].ravel(), lo2[sel].ravel(), hi2[sel].ravel(), t2[sel].ravel()):
        keys[int(kk)] = (int(l_), int(h_), float(tt))
    sec = Section(center=c.astype(float), normal=n, radius=float(R), band=X[sel], band_pts=pts[sel],
                  rings=rings, keys=keys)
    sec.area = float(abs(sarea[ko]) - sum(sarea[k] for k in keep[1:]))
    sec.length = float(np.linalg.norm(pts[sel][:, 1] - pts[sel][:, 0], axis=1).sum())
    if compute_pole:
        _pole(sec, u, v)
    return sec


def _order(key: np.ndarray, pts: np.ndarray):
    nxt = {int(a): (int(b), i) for i, (a, b) in enumerate(key)}
    start = int(key[0, 0])
    order_k, order_p = [], []
    k = start
    for _ in range(len(key)):
        b, i = nxt[k]
        order_k.append(k)
        order_p.append(pts[i, 0])
        k = b
        if k == start:
            break
    return np.array(order_k), np.array(order_p)


def _inside(poly: np.ndarray, q: np.ndarray) -> bool:
    a, b = poly, np.roll(poly, -1, 0)
    straddle = (a[:, 1] > q[1]) != (b[:, 1] > q[1])
    x = a[:, 0] + (q[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] - a[:, 1] == 0, 1e-12, b[:, 1] - a[:, 1])
    return bool((straddle & (x > q[0])).sum() % 2)


def _pole(sec: Section, u, v) -> None:
    from shapely.geometry import Polygon
    from shapely.ops import polylabel
    c = sec.center
    rings2 = [np.stack([(p - c) @ u, (p - c) @ v], 1) for _, p in sec.rings]
    try:
        poly = Polygon(rings2[0], rings2[1:]).buffer(0)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        pl = polylabel(poly, tolerance=0.05)
        sec.inradius = float(poly.exterior.distance(pl) if not poly.interiors else
                             min(poly.exterior.distance(pl), *[r.distance(pl) for r in poly.interiors]))
        sec.pole = c + pl.x * u + pl.y * v
    except Exception:
        sec.inradius, sec.pole = 0.0, c.copy()


# ---------------------------------------------------------------- applying cuts

def contact_links(mesh: trimesh.Trimesh, tol: float | None = None) -> np.ndarray:
    """Face pairs that join separate shells which touch or overlap (Meshy often exports a figure as
    head + body + cap meshes that interpenetrate). PrusaSlicer prints such shells as one solid, so the
    cut treats them as connected: they stay one part unless a cut separates them.

    Uses per-shell AABB pre-filtering and cross-shell `query_ball_tree` so intra-shell neighbor pairs
    are never generated or allocated."""
    adj = mesh.face_adjacency
    n = len(mesh.faces)
    g = sparse.coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(n, n))
    ncomp, shell = connected_components(g, directed=False)
    if ncomp < 2:
        return np.zeros((0, 2), int)
    area = np.bincount(shell, weights=mesh.area_faces, minlength=ncomp)
    big_ids = np.flatnonzero(area >= 1.0)                 # specks under 1 mm² are dropped by PrusaSlicer
    if len(big_ids) < 2:
        return np.zeros((0, 2), int)
    if tol is None:
        tol = max(0.3, 1.5 * float(np.median(mesh.edges_unique_length)))
    cent = mesh.triangles_center
    # Group big shell faces in one O(F) sort
    sel = np.flatnonzero(area[shell] >= 1.0)
    order = np.argsort(shell[sel], kind="mergesort")
    sel_s = sel[order]
    sh_s = shell[sel_s]
    u_sh, starts = np.unique(sh_s, return_index=True)
    groups = np.split(sel_s, starts[1:])
    # Compute AABB and KDTree lazily only for shells that overlap at least one other shell
    bmin = np.array([cent[f].min(0) for f in groups])
    bmax = np.array([cent[f].max(0) for f in groups])
    trees: dict[int, cKDTree] = {}
    out_pairs = []
    m = len(groups)
    for i in range(m):
        for j in range(i + 1, m):
            if np.any(bmin[i] > bmax[j] + tol) or np.any(bmin[j] > bmax[i] + tol):
                continue
            if i not in trees:
                trees[i] = cKDTree(cent[groups[i]])
            if j not in trees:
                trees[j] = cKDTree(cent[groups[j]])
            # Query smaller shell against larger shell
            a, b = (i, j) if len(groups[i]) <= len(groups[j]) else (j, i)
            hits = trees[a].query_ball_tree(trees[b], tol)
            fa, fb = groups[a], groups[b]
            for idx_a, js in enumerate(hits):
                if js:
                    out_pairs.append(np.column_stack([np.full(len(js), fa[idx_a], int), fb[js]]))
    if not out_pairs:
        return np.zeros((0, 2), int)
    return np.vstack(out_pairs)


def apply_cuts(V: np.ndarray, F: np.ndarray, sections: list[Section], face_attr: dict[str, np.ndarray],
               cap_attr=None, links: np.ndarray | None = None):
    """Split the band faces of every section and cap both sides. Returns (parts, info) where each part
    is {V, F, attr: {name: per-face array}, src: original face id or -1 (cap) or -2 (split piece),
    caps: [(section index, side)]}. Sections must have disjoint bands."""
    nV = len(V)
    band_all = np.concatenate([s.band for s in sections]) if sections else np.array([], int)
    if len(np.unique(band_all)) != len(band_all):
        raise ValueError("cuts overlap")
    new_v, key_vid = [], {}
    for si, s in enumerate(sections):
        for k, (l_, h_, t) in s.keys.items():
            key_vid[(si, k)] = nV + len(new_v)
            new_v.append(V[l_] + (V[h_] - V[l_]) * t)
    V2 = np.vstack([V, np.array(new_v).reshape(-1, 3)])
    is_band = np.zeros(len(F), bool)
    is_band[band_all] = True
    keep = np.where(~is_band)[0]
    pieces, piece_src, piece_side = [], [], []          # side: (section index, +1/-1)
    for si, s in enumerate(sections):
        d = signed_dist(V, s.center, s.normal)
        for f in s.band:
            tri = F[f]
            poly = {+1: [], -1: []}
            for j in range(3):
                a, b = tri[j], tri[(j + 1) % 3]
                sa = 1 if d[a] > 0 else -1
                poly[sa].append(a)
                if (d[b] > 0) != (d[a] > 0):
                    lo, hi = min(a, b), max(a, b)
                    vid = key_vid[(si, int(lo) * (nV + 1) + int(hi))]
                    poly[+1].append(vid)
                    poly[-1].append(vid)
            for side in (+1, -1):
                p = poly[side]
                for j in range(1, len(p) - 1):
                    pieces.append((p[0], p[j], p[j + 1]))
                    piece_src.append(f)
                    piece_side.append((si, side))
    F2 = np.vstack([F[keep], np.array(pieces, dtype=F.dtype).reshape(-1, 3)])
    src = np.concatenate([keep, np.array(piece_src, int)])
    # connectivity, without crossing the cut edges (both ends are new vertices)
    m = trimesh.Trimesh(V2, F2, process=False)
    adj = m.face_adjacency
    ev = m.face_adjacency_edges
    ok = ~((ev[:, 0] >= nV) & (ev[:, 1] >= nV))
    adj = adj[ok]
    if links is not None and len(links):
        # touching shells stay joined, except through faces a cut removed or links crossing a cut plane
        newidx = -np.ones(len(F), int)
        newidx[keep] = np.arange(len(keep))
        ln = newidx[links]
        valid = (ln >= 0).all(1)
        if valid.any() and sections:
            fa, fb = links[valid, 0], links[valid, 1]
            ca, cb = V[F[fa]].mean(1), V[F[fb]].mean(1)
            keep_link = np.ones(len(fa), bool)
            for s in sections:
                da = (ca - s.center) @ s.normal
                db = (cb - s.center) @ s.normal
                crosses = (da * db) <= 0
                near = np.minimum(np.linalg.norm(ca - s.center, axis=1),
                                  np.linalg.norm(cb - s.center, axis=1)) <= s.radius
                keep_link &= ~(crosses & near)
            ln = ln[valid][keep_link]
        else:
            ln = ln[valid]
        if len(ln):
            adj = np.vstack([adj, ln])
    g = sparse.coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(len(F2), len(F2)))
    ncomp, lab = connected_components(g, directed=False)
    # which component lies on each side of each cut
    side_comp = {}
    off = len(keep)
    for i, (si, side) in enumerate(piece_side):
        side_comp.setdefault((si, side), []).append(lab[off + i])
    side_of = {k: int(np.bincount(v).argmax()) for k, v in side_comp.items()}
    # caps (skip if a cut did not disconnect its two sides to avoid coplanar back-to-back non-manifold caps)
    cap_faces, cap_comp, cap_sec = [], [], []
    for si, s in enumerate(sections):
        if side_of.get((si, +1)) == side_of.get((si, -1)):
            continue
        tris = cap_triangles(s, {k: key_vid[(si, k)] for k in s.keys}, V2)
        for side in (+1, -1):
            want = -s.normal if side > 0 else s.normal       # cap faces out of the part
            tt = tris.copy()
            if len(tt):
                nrm = np.cross(V2[tt[:, 1]] - V2[tt[:, 0]], V2[tt[:, 2]] - V2[tt[:, 0]])
                flip = nrm @ want < 0
                tt[flip] = tt[flip][:, ::-1]
            cap_faces.append(tt)
            cap_comp += [side_of[(si, side)]] * len(tt)
            cap_sec += [(si, side)] * len(tt)
    capF = np.vstack(cap_faces) if cap_faces else np.zeros((0, 3), int)
    F3 = np.vstack([F2, capF])
    lab3 = np.concatenate([lab, np.array(cap_comp, int)])
    src3 = np.concatenate([np.where(np.arange(len(F2)) < off, src, -2), -np.ones(len(capF), int)])
    src_face = np.concatenate([src, -np.ones(len(capF), int)])     # parent face for attributes
    cap_of = np.concatenate([-np.ones(len(F2), int), np.array([cs[0] for cs in cap_sec], int)])
    parts = []
    areas = np.bincount(lab, weights=m.area_faces, minlength=ncomp)
    for comp in np.argsort(-areas):
        fm = lab3 == comp
        if not fm.any():
            continue
        Fi = F3[fm]
        used, Fc = np.unique(Fi, return_inverse=True)
        attr = {}
        for name, arr in face_attr.items():
            vals = np.empty(fm.sum(), dtype=arr.dtype)
            sf = src_face[fm]
            vals[sf >= 0] = arr[sf[sf >= 0]]
            if (sf < 0).any():
                vals[sf < 0] = cap_attr(name, arr) if cap_attr else arr[0]
            attr[name] = vals
        caps = sorted({cs for cs, f_ in zip(cap_sec, cap_comp) if f_ == comp})
        parts.append({"V": V2[used], "F": Fc.reshape(-1, 3), "attr": attr, "src": src3[fm], "caps": caps,
                      "parent": src_face[fm], "cap_of": cap_of[fm],
                      "area": float(areas[comp])})
    return parts, {"components": int(ncomp), "side_of": side_of}


def cap_triangles(s: Section, vid: dict, V2: np.ndarray) -> np.ndarray:
    import mapbox_earcut as earcut
    u, v = plane_basis(s.normal)
    pts, ids, ends = [], [], []
    for keys, _ in s.rings:
        ring_ids = [vid[int(k)] for k in keys]
        p = V2[ring_ids]
        pts.append(np.stack([(p - s.center) @ u, (p - s.center) @ v], 1))
        ids += ring_ids
        ends.append(sum(len(r) for r in pts))
    tri = earcut.triangulate_float64(np.vstack(pts), np.array(ends, np.uint32))
    return np.array(ids)[np.asarray(tri, int)].reshape(-1, 3)


# ---------------------------------------------------------------- scoring

def display_visibility(mesh: trimesh.Trimesh, n_az: int = 16, elevations=(-15, 10, 35, 60)) -> np.ndarray:
    """0..1 per face: how much people looking at the standing figure see it. Viewers walk around it
    at a few heights; the front counts most (weight 1.0 front, 0.4 back)."""
    c, nrm = mesh.triangles_center, mesh.face_normals
    acc = np.zeros(len(c))
    wsum = 0.0
    for el in elevations:
        for k in range(n_az):
            az = 2 * math.pi * k / n_az
            d = np.array([math.sin(az) * math.cos(math.radians(el)), -math.cos(az) * math.cos(math.radians(el)),
                          math.sin(math.radians(el))])
            w = 0.4 + 0.6 * max(0.0, float(d[:2] @ FRONT[:2]) / max(1e-9, np.linalg.norm(d[:2])))
            wsum += w
            facing = nrm @ d
            ok = facing > 0.05
            if ok.any():
                hit = mesh.ray.intersects_any(c[ok] + nrm[ok] * 0.02, np.broadcast_to(d, (ok.sum(), 3)).copy())
                acc[np.where(ok)[0][~hit]] += w * facing[ok][~hit]
    vis = acc / wsum
    return np.clip(vis / max(1e-9, np.percentile(vis, 98)), 0, 1)


@dataclass
class Weights:
    overhang_deg: float = 45.0            # surfaces flatter than this (from horizontal), facing down, need support
    scar_vis: float = 4.0                 # a visible support scar counts (1 + scar_vis * visibility) per mm²
    volume: float = 0.02                  # per mm³ of support
    seam: float = 5.0                     # per mm of fully visible seam
    part: float = 150.0                   # per extra part (assembly, glue, alignment)
    no_pin: float = 200.0                 # cut too thin for an alignment pin
    min_area: float = 12.0                # mm²: smaller cross-sections are too weak to glue
    trapped: float = 2.0                  # extra weight for supports boxed in by the model (hard to remove)
    trap_mm: float = 6.0                  # ... when model surfaces surround the column this close


def support_cost(mesh: trimesh.Trimesh, up: np.ndarray, vis: np.ndarray, w: Weights, bed_tol: float = 0.4) -> dict:
    n, a, c = mesh.face_normals, mesh.area_faces, mesh.triangles_center
    h = c @ up
    zmin = float((mesh.vertices @ up).min())
    need = (n @ up < -math.cos(math.radians(w.overhang_deg))) & (h > zmin + bed_tol)
    idx = np.where(need)[0]
    vol = scar = 0.0
    on_model = trapped_mm2 = 0.0
    if len(idx):
        orig = c[idx] - up * 0.02
        dirs = np.broadcast_to(-up, orig.shape).copy()
        loc, ray_i, tri_i = mesh.ray.intersects_location(orig, dirs, multiple_hits=False)
        dist = h[idx] - zmin
        landed = np.zeros(len(idx), bool)
        if len(ray_i):
            dist[ray_i] = np.linalg.norm(loc - orig[ray_i], axis=1)
            landed[ray_i] = True
        proj = a[idx] * np.abs(n[idx] @ up)
        # supports squeezed between two parts of the model (forearm and torso) are hard to remove and
        # tear the surface on both sides: look sideways from the middle of each column standing on the model
        trapped = np.zeros(len(idx), bool)
        if len(ray_i):
            mid = orig[ray_i] - up * (dist[ray_i] / 2)[:, None]
            u_, v_ = plane_basis(up)
            # Batch all 6 horizontal directions into one Embree raycast call.
            m_n = len(ray_i)
            dvecs = np.array([math.cos(math.pi * k / 3) * u_ + math.sin(math.pi * k / 3) * v_ for k in range(6)])
            batch_o = np.tile(mid, (6, 1))
            batch_d = np.repeat(dvecs, m_n, axis=0)
            l2, r2, _ = mesh.ray.intersects_location(batch_o, batch_d, multiple_hits=False)
            near = np.zeros(m_n, int)
            if len(r2):
                close = np.linalg.norm(l2 - batch_o[r2], axis=1) < w.trap_mm
                np.add.at(near, r2[close] % m_n, 1)
            trapped[ray_i[near >= 3]] = True
        tf = np.where(trapped, 1 + w.trapped, 1.0)
        vol = float((proj * dist * tf).sum())
        scar = float((a[idx] * (1 + w.scar_vis * vis[idx]) * tf).sum())
        if len(ray_i):        # supports that stand on the model scar the surface they stand on too
            scar += float((proj[ray_i] * (1 + w.scar_vis * vis[tri_i]) * tf[ray_i]).sum())
            on_model = float(proj[ray_i].sum())
        trapped_mm2 = float(proj[trapped].sum())
    contact = float(a[(h < zmin + bed_tol) & (n @ up < -0.95)].sum())
    stab = max(0.0, 40.0 - contact) * 2.0
    return {"cost": scar + w.volume * vol + stab, "support_mm3": vol, "scar": scar,
            "overhang_mm2": float(a[idx].sum()) if len(idx) else 0.0, "on_model_mm2": on_model,
            "trapped_mm2": trapped_mm2, "bed_contact_mm2": contact}


def best_orientation(mesh: trimesh.Trimesh, vis: np.ndarray, w: Weights, extra_ups=(), n_dirs: int = 64,
                     fixed_up: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    if fixed_up is not None:
        return fixed_up, support_cost(mesh, fixed_up, vis, w)
    best = None
    for up in list(fibonacci_directions(n_dirs)) + [np.asarray(e, float) for e in extra_ups]:
        sc = support_cost(mesh, up / np.linalg.norm(up), vis, w)
        if best is None or sc["cost"] < best[1]["cost"]:
            best = (up / np.linalg.norm(up), sc)
    return best


def concavity(mesh: trimesh.Trimesh, scale_mm: float = 3.0) -> np.ndarray:
    """-1..1 per face: +1 in valleys and creases (a seam there hides in the fold), -1 on ridges and round
    bulges (a seam there catches light). How far Laplacian smoothing at about `scale_mm` moves each vertex
    along its normal, scaled by the 95th percentile."""
    V = mesh.vertices
    e = mesh.edges_unique
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                          shape=(len(V),) * 2).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    edge = float(mesh.edges_unique_length.mean())
    P = V.copy()
    for _ in range(max(2, int(round((scale_mm / max(edge, 1e-6)) ** 2 / 2)))):
        P = 0.5 * P + 0.5 * (A @ P) / deg[:, None]
    c = np.einsum("ij,ij->i", P - V, mesh.vertex_normals)
    c = c / max(1e-9, np.percentile(np.abs(c), 95))
    return np.clip(c[mesh.faces].mean(1), -1, 1)


def seam_cost(sec: Section, vis: np.ndarray, near_edge: np.ndarray, slot: np.ndarray,
              crease: np.ndarray | None = None) -> dict:
    seg = np.linalg.norm(sec.band_pts[:, 1] - sec.band_pts[:, 0], axis=1)
    v = vis[sec.band]
    on_edge = near_edge[sec.band]
    cr = np.zeros(len(seg)) if crease is None else crease[sec.band]
    # a seam in a fold (deltoid/pec line, waistband) hides; a ring around a round bulge (bicep) shows
    shape = (1 - 0.6 * np.clip(cr, 0, 1)) * (1 + 0.5 * np.clip(-cr, 0, 1))
    vis_mm = float((seg * (0.15 + v) * np.where(on_edge, 0.4, 1.0) * shape).sum())
    # colors the loop runs through (cutting across painted details shows)
    sl = slot[sec.band]
    changes = int(len(np.unique(sl)) - 1)
    return {"visible_mm": vis_mm, "length_mm": float(seg.sum()), "color_edge_share": float((seg * on_edge).sum() / max(seg.sum(), 1e-9)),
            "in_crease_share": float((seg * (cr > 0.25)).sum() / max(seg.sum(), 1e-9)),
            "colors_crossed": changes, "cost": vis_mm + 3.0 * changes}


# ---------------------------------------------------------------- candidates

def medial_points(mesh: trimesh.Trimesh, n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = mesh.area_faces / mesh.area_faces.sum()
    f = rng.choice(len(mesh.faces), n, p=p)
    o = mesh.triangles_center[f] - mesh.face_normals[f] * 0.02
    d = -mesh.face_normals[f]
    loc, ri, _ = mesh.ray.intersects_location(o, d, multiple_hits=False)
    t = np.linalg.norm(loc - o[ri], axis=1)
    ok = t > 0.5
    return o[ri][ok] + d[ri][ok] * t[ok, None] / 2, t[ok]


def candidate_planes(mesh: trimesh.Trimesh, voxel: float = 3.5, tilts=(20, 40, 60, 80), n_az: int = 8,
                     max_thick: float | None = None) -> list[tuple[np.ndarray, np.ndarray, float]]:
    mp, th = medial_points(mesh)
    ext = float(np.max(mesh.extents))
    max_thick = max_thick or 0.3 * ext
    keep = th < max_thick
    mp, th = mp[keep], th[keep]
    key = np.floor(mp / voxel).astype(int)
    _, first = np.unique(key, axis=0, return_index=True)
    tree = cKDTree(mp)
    out = []
    for i in first:
        c, t = mp[i], th[i]
        r = max(1.5 * t, 6.0)
        nb = mp[tree.query_ball_point(c, r)]
        if len(nb) < 4:
            continue
        ev, evec = np.linalg.eigh(np.cov((nb - nb.mean(0)).T))
        axis = evec[:, 2]
        R = 2.0 * t + 6.0
        normals = [axis]
        u, v = plane_basis(axis)
        for tilt in tilts:
            for k in range(n_az):
                a = 2 * math.pi * k / n_az
                normals.append(math.cos(math.radians(tilt)) * axis + math.sin(math.radians(tilt)) *
                               (math.cos(a) * u + math.sin(a) * v))
        for nrm in normals:
            out.append((c, nrm / np.linalg.norm(nrm), R))
    return out


# ---------------------------------------------------------------- search

class Planner:
    def __init__(self, mesh: trimesh.Trimesh, slot: np.ndarray, w: Weights, pin_d: float = 2.0,
                 main_up: np.ndarray | None = np.array([0, 0, 1.0]), avoid: np.ndarray | None = None,
                 log=print):
        self.m, self.slot, self.w, self.log = mesh, slot, w, log
        self.V, self.F = mesh.vertices, mesh.faces
        self.cent, self.fn = mesh.triangles_center, mesh.face_normals
        self._cent_tree = cKDTree(self.cent)
        self.pin_d = pin_d
        self.main_up = main_up
        self.avoid = avoid if avoid is not None else np.zeros(len(self.F), bool)
        t = time.time()
        self.vis = display_visibility(mesh)
        adj = mesh.face_adjacency
        diff = slot[adj[:, 0]] != slot[adj[:, 1]]
        edge = np.zeros(len(self.F), bool)
        edge[adj[diff].ravel()] = True
        g = sparse.coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(len(self.F),) * 2).tocsr()
        g = g + g.T
        self.g = g
        self.near_edge = edge | (g @ edge.astype(float) > 0)
        self.adj = adj
        self.links = contact_links(mesh)
        self.conn = np.vstack([adj, self.links]) if len(self.links) else adj
        self.log(f"      visibility and paint edges in {time.time() - t:.1f}s"
                 + (f"; {len(self.links):,} contacts join separate meshes" if len(self.links) else ""))
        self._part_cache = {}
        self.crease = concavity(mesh)
        self.mirror_x = mirror_plane_x(mesh)
        if self.mirror_x is not None:
            self.log(f"      model is mirror-symmetric about x = {self.mirror_x:.1f}: cuts come in matching pairs")

    # --- candidates
    def sections(self) -> list[tuple[Section, dict]]:
        t = time.time()
        planes = candidate_planes(self.m)
        out = []
        for c, n, R in planes:
            s = find_section(self.V, self.F, self.cent, self.fn, c, n, R,
                             cent_tree=self._cent_tree, compute_pole=False)
            if s is None or s.area < self.w.min_area:
                continue
            sc = seam_cost(s, self.vis, self.near_edge, self.slot, self.crease)
            if self.avoid[s.band].any():
                sc["cost"] += 1000.0
            out.append((s, sc))
        self.log(f"      {len(planes):,} candidate planes -> {len(out):,} closed loops in {time.time() - t:.0f}s")
        return out

    def components(self, bands: list[np.ndarray]) -> tuple[int, np.ndarray]:
        blocked = np.zeros(len(self.F), bool)
        for b in bands:
            blocked[b] = True
        ok = ~blocked[self.conn[:, 0]] & ~blocked[self.conn[:, 1]]
        a = self.conn[ok]
        g = sparse.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(len(self.F),) * 2)
        n, lab = connected_components(g, directed=False)
        lab[blocked] = -1
        return n, lab

    def big_components(self, bands: list[np.ndarray], min_share: float = 0.003):
        _, lab = self.components(bands)
        area = np.bincount(lab[lab >= 0], weights=self.m.area_faces[lab >= 0])
        return lab, area, set(np.where(area > min_share * area.sum())[0].tolist())

    def separates(self, used: list[np.ndarray], new: list[np.ndarray]) -> np.ndarray | None:
        """Faces of the new piece if adding these bands cuts one more piece off (else None)."""
        lab0, a0, big0 = self._base_comps(used)
        lab1, a1, big1 = self.big_components(used + new)
        if len(big1) <= len(big0):
            return None
        best = None
        for k in big1:
            f = lab1 == k
            old = np.bincount(lab0[f & (lab0 >= 0)]).argmax()
            if a1[k] < a0[old] * 0.97 and (best is None or a1[k] < a1[best]):
                best = k
        return None if best is None else lab1 == best

    def _base_comps(self, used):
        key = tuple(sorted(int(b[0]) for b in used))
        if getattr(self, "_bc_key", None) != key:
            self._bc_key, self._bc = key, self.big_components(used)
        return self._bc

    # --- evaluation
    def evaluate(self, sections: list[Section]) -> dict:
        # Internal glue caps have visibility 0.0 (hidden once glued), never self.vis[0].
        parts, _ = apply_cuts(self.V, self.F, sections, {"vis": self.vis},
                              cap_attr=lambda _name, _arr: 0.0, links=self.links)
        total = 0.0
        out = []
        # loose debris shells (Meshy exports often have dozens) are not parts: they print with the main body
        parts = [p for p in parts if p["caps"] or p["area"] >= LOOSE_MM2]
        for i, p in enumerate(parts):
            pm = trimesh.Trimesh(p["V"], p["F"], process=False)
            is_main_fixed = (i == 0 and self.main_up is not None)
            extra = [] if is_main_fixed else [sections[si].normal * side for si, side in p["caps"]]
            extra_key = tuple(tuple(np.round(u, 3)) for u in extra)
            # Include X/Y/Z vertex sums, fixed-up flag and cap normals so mirrored limbs never collide.
            key = (len(p["F"]), round(float(pm.area), 1),
                   tuple(np.round(p["V"].sum(0), 0)), is_main_fixed, extra_key)
            if key not in self._part_cache:
                if is_main_fixed:
                    self._part_cache[key] = best_orientation(pm, p["attr"]["vis"], self.w, fixed_up=self.main_up)
                else:
                    self._part_cache[key] = best_orientation(pm, p["attr"]["vis"], self.w, extra_ups=extra)
            up, sc = self._part_cache[key]
            total += sc["cost"]
            out.append({"up": up, **sc, "area_mm2": float(pm.area), "faces": len(p["F"]), "caps": p["caps"]})
        return {"cost": total, "parts": out}

    def _mirror_moves(self, moves: list, kept: list, blocked: np.ndarray) -> list:
        """Pair each move with its mirror image (same plane reflected across the symmetry plane), so both
        arms get the same seam. A move whose mirror is itself (a centered head cut) stays single."""
        if not hasattr(self, "_mirror_of"):
            self._mirror_of = {}
        out = []
        for mv in moves:
            mirrored = []
            for i in mv:
                if i not in self._mirror_of:
                    s = kept[i][0]
                    c = s.center.copy()
                    c[0] = 2 * self.mirror_x - c[0]
                    n = s.normal * np.array([-1.0, 1, 1])
                    ms = find_section(self.V, self.F, self.cent, self.fn, c, n, s.radius,
                                      cent_tree=self._cent_tree)
                    j = None
                    if ms is not None and ms.area >= self.w.min_area:
                        # Reuse an existing kept section if it already covers the mirrored band.
                        ms_set = set(ms.band.tolist())
                        for k_idx, (_, _, kb) in enumerate(kept):
                            if len(ms_set.intersection(kb.tolist())) > 0.5 * len(ms.band):
                                j = k_idx
                                break
                        if j is None:
                            sc = seam_cost(ms, self.vis, self.near_edge, self.slot, self.crease)
                            if self.avoid[ms.band].any():
                                sc["cost"] += 1000.0
                            kept.append((ms, sc, ms.band))
                            j = len(kept) - 1
                    self._mirror_of[i] = j
                    if j is not None and j not in self._mirror_of:
                        self._mirror_of[j] = i
                mirrored.append(self._mirror_of[i])
            if any(j is None for j in mirrored):
                out.append(mv)
                continue
            bands = np.concatenate([kept[i][2] for i in list(mv) + mirrored])
            if len(np.unique(bands)) < len(bands) or blocked[bands].any():
                out.append(mv)                # its own mirror (centered) or overlapping: keep it single
                continue
            out.append(tuple(mv) + tuple(mirrored))
        return list(dict.fromkeys(out))

    def objective(self, secs: list[Section], seams: list[dict]) -> tuple[float, dict]:
        ev = self.evaluate(secs)
        j = ev["cost"] + self.w.seam * sum(sc["cost"] for sc in seams) + self.w.part * (len(ev["parts"]) - 1) + \
            sum(self.w.no_pin for s in secs if s.inradius < self.pin_d / 2 + 1.0)
        return j, ev

    def distinct(self, cands: list) -> list:
        """Cheapest seam first; drop loops sharing over half their faces with a kept one."""
        cands = sorted(cands, key=lambda x: x[1]["cost"])
        owner = -np.ones(len(self.F), int)
        kept = []
        for s, sc in cands:
            o = owner[s.band]
            if (o >= 0).sum() > 0.5 * len(o):
                continue
            owner[s.band[o < 0]] = len(kept)
            if s.pole is None:
                _pole(s, *plane_basis(s.normal))
            kept.append((s, sc, s.band))
        return kept

    def plan(self, max_parts: int = 5, per_piece: int = 5, pair_pool: int = 150, max_pairs_eval: int = 40,
             only_cuts: list | None = None, targets: list[np.ndarray] | None = None) -> dict:
        """targets: face masks the user wants detached (one part each, or together). With targets, only
        moves that take a target off are considered, and each target is taken off even if the cost model
        thinks it isn't worth it (the user's call). Without targets, cuts are added while they pay off."""
        cands = self.sections() if only_cuts is None else only_cuts
        kept = self.distinct(cands)
        jb, base = self.objective([], [])
        self.log(f"      uncut, upright: support scars {base['parts'][0]['scar']:.0f} (weighted mm²), "
                 f"support {base['parts'][0]['support_mm3'] / 1000:.1f} cm³; objective {jb:.0f}")
        if not kept:
            self.log("      0 distinct closed loops found")
            return {"sections": [], "seams": [], "baseline": base, "baseline_objective": jb,
                    "result": base, "objective": jb, "suggestions": [],
                    "targets_left": list(range(len(targets))) if targets else [], "moves": []}
        self.log(f"      {len(kept)} distinct loops; cheapest seam {kept[0][1]['cost']:.1f} visible mm")
        chosen: list[int] = []
        moves_done: list[tuple] = []
        j_cur, current = jb, base
        todo = list(range(len(targets))) if targets else []
        suggestions = []
        while len(current["parts"]) < max_parts and (not targets or todo):
            t = time.time()
            used_bands = [kept[i][0].band for i in chosen]
            blocked = np.zeros(len(self.F), bool)
            for b in used_bands:
                blocked[b] = True
            free = [i for i in range(len(kept)) if i not in chosen and not blocked[kept[i][2]].any()]
            groups: list[list] = []                  # [piece faces, [(move, seam)]]

            def add(move, piece):
                if targets and not any(piece[targets[k]].mean() > TARGET_SHARE for k in todo):
                    return
                fa = np.where(piece)[0]
                g = next((g for g in groups if _jaccard(g[0], fa) > 0.7), None)
                if g is None:
                    groups.append([fa, []])
                    g = groups[-1]
                if len(g[1]) < per_piece:
                    g[1].append(move)
            others = []
            for i in free:                           # cheapest seams first, so groups keep the best
                piece = self.separates(used_bands, [kept[i][2]])
                if piece is not None:
                    add((i,), piece)
                elif len(others) < pair_pool:
                    others.append(i)
            n_pairs = 0
            pairs = sorted(((i, j) for x, i in enumerate(others) for j in others[x + 1:]
                            if not np.intersect1d(kept[i][2], kept[j][2]).size),
                           key=lambda p: kept[p[0]][1]["cost"] + kept[p[1]][1]["cost"])
            for i, j in pairs[:4000]:
                piece = self.separates(used_bands, [kept[i][2], kept[j][2]])
                if piece is not None:
                    add((i, j), piece)
                    n_pairs += 1
                    if n_pairs >= max_pairs_eval:
                        break
            if targets and groups:
                # take off the smallest piece that holds the target: "arm" means the arm, not the upper
                # body that also contains it (a waist cut is cheap and holds the arm too)
                ga = [float(self.m.area_faces[g[0]].sum()) for g in groups]
                keep_g = set()
                for k in todo:
                    holds = [x for x, g in enumerate(groups) if np.isin(targets[k], g[0]).mean() > TARGET_SHARE]
                    if holds:
                        smallest = min(ga[x] for x in holds)
                        keep_g |= {x for x in holds if ga[x] <= 1.5 * smallest}
                groups = [g for x, g in enumerate(groups) if x in keep_g]
            moves = [m for g in groups for m in g[1]]
            if self.mirror_x is not None and moves:
                moves = self._mirror_moves(moves, kept, blocked)
            self.log(f"      step {len(moves_done) + 1}: {len(groups)} pieces can come off ({len(moves)} cut options, "
                     f"{n_pairs} need two cuts) [{time.time() - t:.0f}s]")
            if not moves:
                break
            tried = []
            for move in moves:
                idx = chosen + list(move)
                try:
                    j, ev = self.objective([kept[i][0] for i in idx], [kept[i][1] for i in idx])
                except Exception:            # degenerate cap: skip this option
                    continue
                tried.append((j_cur - j, move, ev))
            tried.sort(key=lambda x: -x[0])
            if not suggestions:
                seen = []
                for g_, m_, ev_ in tried:
                    fa = np.where(self.separates(used_bands, [kept[i][2] for i in m_]))[0]
                    if any(_jaccard(fa, x) > 0.7 for x in seen):
                        continue
                    seen.append(fa)
                    suggestions.append({"gain": round(g_, 1), "cuts": [kept[i][0].to_json() for i in m_],
                                        "piece_mm2": round(float(self.m.area_faces[fa].sum())),
                                        "piece_center": [round(float(v), 1) for v in self.cent[fa].mean(0)],
                                        "seam_visible_mm": round(sum(kept[i][1]["visible_mm"] for i in m_), 1)})
                    if len(suggestions) >= 10:
                        break
            for g_, m_, ev_ in tried[:6]:
                self.log(f"        gain {g_:6.0f}  cut at {[tuple(int(v) for v in kept[i][0].center) for i in m_]}  "
                         f"seam {sum(kept[i][1]['visible_mm'] for i in m_):.0f} visible mm  part costs "
                         f"{[round(p['cost']) for p in ev_['parts']]}")
            if not tried:
                self.log("      no cut takes the requested piece off" if targets else "      nothing can come off")
                break
            if not targets and tried[0][0] <= 0:
                self.log("      no further cut pays for its seam and the extra part; stopping")
                break
            gain, move, ev = tried[0]
            if targets:
                lab, area, _ = self.big_components(used_bands + [kept[i][2] for i in move])
                main_c = int(np.argmax(area))

                def off(k):
                    lk = lab[targets[k]]
                    lk = lk[(lk >= 0) & (lk != main_c)]
                    return len(lk) and np.bincount(lk).max() > TARGET_SHARE * len(targets[k])
                todo = [k for k in todo if not off(k)]
            chosen += list(move)
            moves_done.append(move)
            j_cur, current = j_cur - gain, ev
        # prune: a later cut can make an earlier one pointless (e.g. fist first, then the whole arm)
        # With targets, a cut may only go if every target still comes off without it (fist cut first,
        # then the forearm: the forearm cut alone takes both off in one piece).
        def all_off(idx):
            if not targets:
                return True
            lab, area, _ = self.big_components([kept[i][2] for i in idx])
            main_c = int(np.argmax(area))
            for k in range(len(targets)):
                if k in todo:
                    continue
                lk = lab[targets[k]]
                lk = lk[(lk >= 0) & (lk != main_c)]
                if not (len(lk) and np.bincount(lk).max() > TARGET_SHARE * len(targets[k])):
                    return False
            return True
        changed = True
        while changed and len(moves_done) > (1 if targets else 0):
            changed = False
            for mv in list(moves_done):
                idx = [i for i in chosen if i not in mv]
                if not all_off(idx):
                    continue
                j, ev = self.objective([kept[i][0] for i in idx], [kept[i][1] for i in idx])
                if j < j_cur or (targets and j < j_cur + self.w.part):
                    self.log(f"      dropping cut(s) at {[tuple(int(v) for v in kept[i][0].center) for i in mv]}: "
                             f"no longer worth it ({j_cur - j:.0f})")
                    chosen, j_cur, current = idx, j, ev
                    moves_done.remove(mv)
                    changed = True
                    break
        if targets and todo:
            self.log(f"      {len(todo)} of {len(targets)} target(s) could not be taken off")
        self.kept = kept
        return {"sections": [kept[i][0] for i in chosen], "seams": [kept[i][1] for i in chosen],
                "moves": [[chosen.index(i) for i in mv] for mv in moves_done],
                "baseline": base, "baseline_objective": jb, "result": current, "objective": j_cur,
                "suggestions": suggestions, "targets_left": todo}


def mirror_plane_x(mesh: trimesh.Trimesh, tol: float = 0.015) -> float | None:
    """x of the left/right mirror plane if the model is symmetric within tol x its size (figurines are
    modeled facing -y), else None."""
    V = mesh.vertices
    cx = float((V[:, 0].min() + V[:, 0].max()) / 2)
    R = V.copy()
    R[:, 0] = 2 * cx - R[:, 0]
    rng = np.random.default_rng(1)
    sample = R[rng.choice(len(R), min(len(R), 20000), replace=False)]
    d, _ = cKDTree(V).query(sample)
    return cx if np.median(d) < tol * float(np.max(mesh.extents)) else None


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    i = len(np.intersect1d(a, b, assume_unique=True))
    return i / max(1, len(a) + len(b) - i)


# ---------------------------------------------------------------- the whole job

def _face_slots(codes: np.ndarray, base: int) -> np.ndarray:
    from indx.threemf import mmu_code
    from indx.userpaint import decode
    simple = {mmu_code(e): e for e in range(1, 17)}
    out = np.full(len(codes), base, int)
    for i, c in enumerate(codes):
        if c:
            e = simple.get(c)
            if e is None:
                sh = decode(c, base)
                e = max(sh, key=sh.get)
            out[i] = e
    return out


def rotation_to_z(up: np.ndarray) -> np.ndarray:
    up = up / np.linalg.norm(up)
    z = np.array([0, 0, 1.0])
    if up @ z > 0.999999:
        return np.eye(3)
    if up @ z < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    return trimesh.geometry.align_vectors(up, z)[:3, :3]


def pin_cylinder(mesh: trimesh.Trimesh, sec: Section, diameter: float, depth: float, wall: float = 1.2):
    """Per-side negative-volume cylinders through the cap's deepest point along the cut normal.

    Tests centerline plus 4 perimeter rays at radius=diameter/2 so curved/tapered walls aren't
    punctured, and returns {+1: cyl_pos, -1: cyl_neg} so each part only gets the half-cylinder
    entering its own solid (avoiding drilling into adjacent concave geometry). None when it doesn't fit."""
    if sec.pole is None or sec.inradius < diameter / 2 + 1.0:
        return None, "cross-section too thin for a pin"
    p, n = sec.pole, sec.normal
    u, v = plane_basis(n)
    r = diameter / 2.0
    offsets = [np.zeros(3), u * r, -u * r, v * r, -v * r]
    lens = []
    for sgn in (+1, -1):
        origins = np.array([p + off + sgn * n * 0.05 for off in offsets])
        dirs = np.broadcast_to(sgn * n, origins.shape).copy()
        loc, ri, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
        if len(ri) < len(offsets):
            t = 0.0
        else:
            # Map each ray index to its hit distance from the cut plane.
            dists = np.linalg.norm(loc - (p + np.array([offsets[k] for k in ri])), axis=1)
            t = float(dists.min())
        lens.append(min(depth, t - wall))
    if min(lens) < 2.0:
        return None, f"too shallow ({min(lens):.1f} mm)"
    # Each side gets its own half-cylinder (with 0.2 mm past the cap to cleanly break the surface).
    cyls = {
        +1: trimesh.creation.cylinder(radius=r, segment=[p - n * 0.2, p + n * lens[0]], sections=24),
        -1: trimesh.creation.cylinder(radius=r, segment=[p - n * lens[1], p + n * 0.2], sections=24),
    }
    return cyls, f"Ø{diameter:g} mm, {lens[1]:.1f} + {lens[0]:.1f} mm deep"


def layout(parts_xy: list[np.ndarray], bed: tuple[float, float], keepout: list[tuple] = (), gap: float = 20.0):
    """Place footprints (each an (N,2) array of xy points centered at 0) on the bed: biggest in the
    middle, the rest first-fit on a 2 mm grid. Returns offsets (or None for a part that doesn't fit)."""
    rects = [list(k) for k in keepout]          # (x0, y0, x1, y1)
    offs = []
    order = np.argsort([-(np.ptp(p[:, 0]) * np.ptp(p[:, 1])) for p in parts_xy])
    res = [None] * len(parts_xy)
    cx, cy = bed[0] / 2, bed[1] / 2
    for k, i in enumerate(order):
        p = parts_xy[i]
        lo, hi = p.min(0), p.max(0)
        best = None
        cands = [(cx, cy)] + [(x, y) for y in np.arange(5, bed[1], 2.0) for x in np.arange(5, bed[0], 2.0)]
        for x, y in cands:
            r = (x + lo[0], y + lo[1], x + hi[0], y + hi[1])
            if r[0] < 3 or r[1] < 3 or r[2] > bed[0] - 3 or r[3] > bed[1] - 3:
                continue
            if any(r[0] < q[2] + gap and q[0] < r[2] + gap and r[1] < q[3] + gap and q[1] < r[3] + gap for q in rects):
                continue
            d = (x - cx) ** 2 + (y - cy) ** 2
            if best is None or d < best[0]:
                best = (d, x, y, r)
            if k == 0:
                break
        if best is not None:
            rects.append(best[3])
            res[i] = (best[1], best[2])
    return res


def cut_job(job: Path, out: Path, project: Path | None = None, detach: list | None = None,
            find: list[str] | None = None, avoid: list[str] | None = None, max_parts: int = 5,
            w: Weights | None = None, pin_d: float = 2.0, pin_depth: float = 6.0, pins: bool = True,
            free_main: bool = False, use: Path | None = None, coarse_faces: int = 80000,
            config: dict[str, str] | None = None, remap: dict[int, int] | None = None, log=print) -> dict:
    import fast_simplification
    from indx import details as D
    from indx.threemf import read_project, write_parts_3mf
    w = w or Weights()
    t0 = time.time()
    project = project or next(job.glob("*.3mf"))
    log(f"[1/6] Reading {project}")
    pr = read_project(project)
    V, F, codes, base = pr["vertices"], pr["faces"], pr["codes"], pr["base"]
    slot = _face_slots(codes, base)
    # brush-detail codes use state 0 for "object default"; make it explicit so each part can have its own base
    from indx.userpaint import explicit_code
    codes = np.array([explicit_code(c, base) if len(c) > 2 else c for c in codes], dtype=object)
    if remap:
        # spools moved between slots since the job was painted: move the paint with them
        from indx.userpaint import remap_code
        codes = np.array([remap_code(c, base, remap) for c in codes], dtype=object)
        base = remap.get(base, base)
        slot = _face_slots(codes, base)
        log(f"      paint moved to new slots: {', '.join(f'T{a}->T{b}' for a, b in sorted(remap.items()) if a != b)}")
    fine = trimesh.Trimesh(V, F, process=False)
    log(f"      {len(F):,} faces, {sum(1 for c in codes if len(c) > 2):,} with brush detail, base extruder T{base}")
    Vc, Fc = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=coarse_faces)
    cm = trimesh.Trimesh(Vc.astype(float), Fc.astype(np.int64), process=False)
    tree = cKDTree(fine.triangles_center)
    _, nn = tree.query(cm.triangles_center, workers=-1)
    cslot = slot[nn]

    def fine_mask_to_coarse(mask: np.ndarray) -> np.ndarray:
        return mask[nn]

    targets, avoid_mask, ai = [], None, {}
    for pt in detach or []:
        d = np.linalg.norm(cm.triangles_center - np.asarray(pt, float), axis=1)
        targets.append(np.where(d < max(3.0, d.min() + 1.0))[0])
    if find or avoid:
        from indx import propose as PP
        state = D.load_state(job)
        if len(state["mesh"].faces) != len(F):
            raise SystemExit("--find/--avoid need the job's own mesh (the project was re-meshed)")
        z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
        h = z1 - z0
        prompts = {p: str(state["slots"][0].slot) for p in (find or []) + (avoid or [])}
        log(f"      asking gojo for: {', '.join(prompts)}")
        PP.propose(job, prompts, center=[0.0, 0.0, (z0 + z1) / 2], size=h * 1.1, views=PP.default_views(False),
                   out=out / "ai_regions.npz", max_cover=0.6, min_views=3, max_box=0.2)
        for p in prompts:
            hits = np.load(job / "inspect" / "propose" / f"hits_{p.replace(' ', '_')}.npy")
            m = np.zeros(len(F), bool)
            m[hits] = True
            ai[p] = {"faces": int(m.sum()), "mm2": round(float(fine.area_faces[m].sum()), 1)}
            mc = fine_mask_to_coarse(m)
            if p in (find or []):
                if not m.any():
                    raise SystemExit(f"the AI found nothing for '{p}' (see {job}/inspect/propose/masks_*.png); "
                                     "try another word, or give points with --detach")
                # the found faces come in fragments (the inside of an arm is seen by few views): group fragments
                # within 4 mm of each other into one target, so "arm" means the whole arm, not its pieces
                adj = cm.face_adjacency
                grown = mc.copy()
                gA = sparse.coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(len(Fc),) * 2).tocsr()
                gA = gA + gA.T
                for _ in range(max(1, int(round(4.0 / float(np.sqrt(cm.area_faces.mean() * 2)))))):
                    grown = grown | (gA @ grown.astype(float) > 0)
                ok = grown[adj[:, 0]] & grown[adj[:, 1]]
                g = sparse.coo_matrix((np.ones(ok.sum()), (adj[ok, 0], adj[ok, 1])), shape=(len(Fc),) * 2)
                _, lab = connected_components(g, directed=False)
                ar = np.bincount(lab[mc], weights=cm.area_faces[mc], minlength=lab.max() + 1)
                keep_k = np.where(ar > 0.15 * ar.max())[0]
                for k in keep_k:
                    targets.append(np.where((lab == k) & mc)[0])
                log(f"      '{p}': {m.sum():,} faces -> {len(keep_k)} target piece(s) "
                    f"({', '.join(str(round(float(ar[k]))) + ' mm²' for k in keep_k)})")
            else:
                avoid_mask = mc if avoid_mask is None else (avoid_mask | mc)
                log(f"      '{p}': seams may not cross {ai[p]['mm2']} mm²")
    log(f"[2/6] Planning cuts on a {len(Fc):,}-face copy")
    planner = Planner(cm, cslot, w, pin_d=pin_d, main_up=None if free_main else np.array([0, 0, 1.0]),
                      avoid=avoid_mask, log=log)
    if use:
        spec = json.loads(Path(use).read_text())
        secs = []
        for c in spec["cuts"]:
            s = find_section(cm.vertices, cm.faces, cm.triangles_center, cm.face_normals,
                             np.array(c["center"]), np.array(c["normal"]), c.get("radius", 40.0))
            if s is None:
                raise SystemExit(f"cut at {c['center']} finds no closed loop on this mesh")
            secs.append(s)
        seams = [seam_cost(s, planner.vis, planner.near_edge, cslot, planner.crease) for s in secs]
        jb, base_ev = planner.objective([], [])
        j, ev = planner.objective(secs, seams)
        plan = {"sections": secs, "seams": seams, "baseline": base_ev, "baseline_objective": jb,
                "result": ev, "objective": j, "suggestions": [], "targets_left": [], "moves": []}
    else:
        plan = planner.plan(max_parts=max_parts, targets=targets or None)
    secs = plan["sections"]
    if not secs:
        log("      no cuts chosen")
    log(f"[3/6] Cutting the full mesh ({len(secs)} cut(s))")
    fsecs = []
    for s in secs:
        fs = find_section(V, F, fine.triangles_center, fine.face_normals, s.center, s.normal, s.radius)
        if fs is None:
            raise SystemExit(f"cut at {s.center.round(1)} has no closed loop on the full mesh")
        fsecs.append(fs)
    parts, info = apply_cuts(V, F, fsecs, {"slot": slot}, links=contact_links(fine))
    maj = []
    for fs in fsecs:
        seg = np.linalg.norm(fs.band_pts[:, 1] - fs.band_pts[:, 0], axis=1)
        maj.append(int(np.bincount(slot[fs.band], weights=seg).argmax()))
    # loose fragments of the original mesh (no cut faces) ride along with the main part
    real = [p for p in parts if p["caps"] or p["area"] >= LOOSE_MM2]
    loose = [p for p in parts if not p["caps"] and p["area"] < LOOSE_MM2]
    main = max(real, key=lambda p: p["area"])
    coarse_parts = {tuple(p["caps"]): p for p in plan["result"]["parts"]}
    objects, part_rows = [], []
    order = [main] + [p for p in real if p is not main]
    for k, p in enumerate(order):
        pc = np.array([codes[i] if i >= 0 else "" for i in p["parent"]], dtype=object)
        pc[p["src"] < 0] = ""                     # split pieces and caps: whole-triangle paint
        ps = p["attr"]["slot"].copy()
        for si in range(len(fsecs)):
            ps[p["cap_of"] == si] = maj[si]
        Vp, Fp = p["V"], p["F"]
        if k == 0 and loose:
            for q in loose:
                Fp = np.vstack([Fp, q["F"] + len(Vp)])
                Vp = np.vstack([Vp, q["V"]])
                ps = np.concatenate([ps, q["attr"]["slot"]])
                pc = np.concatenate([pc, np.array([codes[i] if i >= 0 else "" for i in q["parent"]], dtype=object)])
        cp = coarse_parts.get(tuple(p["caps"]))
        up = np.array([0, 0, 1.0]) if (k == 0 and not free_main) or cp is None else np.asarray(cp["up"])
        objects.append({"V": Vp, "F": Fp, "slot": ps, "codes": pc, "up": up, "caps": p["caps"], "coarse": cp})
    log(f"      {len(objects)} parts" + (f" (+{len(loose)} loose fragments kept with the main part)" if loose else ""))
    # pins
    pin_rows, negs = [], {k: [] for k in range(len(objects))}
    for si, fs in enumerate(fsecs):
        cyls, why = pin_cylinder(fine, fs, pin_d, pin_depth) if pins else (None, "off")
        pin_rows.append(why)
        if cyls is None:
            continue
        for k, ob in enumerate(objects):
            for c_si, c_side in ob["caps"]:
                if c_si == si:
                    cyl = cyls[c_side]
                    negs[k].append((f"pin hole {si + 1}", cyl.vertices.copy(), cyl.faces.copy()))
    # orient, ground, center
    cfg = config or pr["config"]          # --printer: current presets and slots
    bed_pts = [tuple(map(float, q.split("x"))) for q in cfg.get("bed_shape", "0x0,250x0,250x210,0x210").split(",")]
    bed = (max(q[0] for q in bed_pts), max(q[1] for q in bed_pts))
    footprints = []
    for k, ob in enumerate(objects):
        # the main part keeps the job's infill filament; a detached part prints its insides in its main
        # color, so it adds no tool changes of its own (roar's skin arms in black: 489 -> 948 changes)
        ar = trimesh.Trimesh(ob["V"], ob["F"], process=False).area_faces
        ob["base"] = base if k == 0 else int(np.bincount(ob["slot"], weights=ar).argmax())
        Rm = rotation_to_z(ob["up"])
        Vr = ob["V"] @ Rm.T
        ctr = np.array([(Vr[:, 0].min() + Vr[:, 0].max()) / 2, (Vr[:, 1].min() + Vr[:, 1].max()) / 2, Vr[:, 2].min()])
        ob["Vr"] = Vr - ctr
        ob["negs"] = [(nm, nv @ Rm.T - ctr, nf) for nm, nv, nf in negs[k]]
        ob["R"], ob["shift"] = Rm, ctr
        footprints.append(ob["Vr"][:, :2])
    keep = []
    if cfg.get("wipe_tower") == "1":
        wx, wy = float(cfg.get("wipe_tower_x", 20)), float(cfg.get("wipe_tower_y", 20))
        keep.append((wx - 5, wy - 5, wx + float(cfg.get("wipe_tower_width", 60)) + 10, wy + 70))
    offs = layout(footprints, bed, keep)
    warnings = []
    if plan.get("targets_left"):
        warnings.append(f"{len(plan['targets_left'])} target(s) could not be taken off with one or two planar cuts; "
                        "give points with --detach, or the piece may be fused to the body in more places")
    if not fsecs:
        warnings.append("no cuts made: the model is written as one part")
    for k, o in enumerate(offs):
        if o is None:
            warnings.append(f"part {k + 1} doesn't fit on the bed next to the others; arrange in PrusaSlicer (A)")
            offs[k] = (bed[0] / 2, bed[1] / 2)
    out.mkdir(parents=True, exist_ok=True)
    name = project.stem
    log("[4/6] Writing the project")
    names = ["main"] + [f"part {k}" for k in range(1, len(objects))]
    obs = [{"name": f"{name} {nm}", "vertices": ob["Vr"], "faces": ob["F"], "face_slot": ob["slot"],
            "face_codes": ob["codes"], "offset": offs[k], "negatives": ob["negs"], "base": ob["base"]}
           for k, (ob, nm) in enumerate(zip(objects, names))]
    path = write_parts_3mf(out / f"{name}-cut.3mf", obs, base_extruder=base, config=cfg, title=name)
    plates = {}
    if len(obs) > 1:
        # Two plates: parts printed next to the main body add tool changes on every shared layer (skin arms
        # beside black pants). Printed on their own, mostly one-color parts need almost none.
        plates["main"] = write_parts_3mf(out / f"{name}-cut-plate1-main.3mf",
                                         [{**obs[0], "offset": (bed[0] / 2, bed[1] / 2)}],
                                         base_extruder=base, config=cfg, title=f"{name} main")
        offs2 = layout(footprints[1:], bed, keep)
        offs2 = [o if o is not None else (bed[0] / 2, bed[1] / 2) for o in offs2]
        plates["parts"] = write_parts_3mf(out / f"{name}-cut-plate2-parts.3mf",
                                          [{**ob, "offset": o} for ob, o in zip(obs[1:], offs2)],
                                          base_extruder=base, config=cfg, title=f"{name} parts")
    # describe
    cuts_json = []
    for si, (s, fs, sc) in enumerate(zip(secs, fsecs, plan["seams"])):
        cuts_json.append({**s.to_json(), "cross_section_mm2": round(fs.area, 1), "seam_mm": round(sc["length_mm"], 1),
                          "seam_visible_mm": round(sc["visible_mm"], 1), "colors_crossed": sc["colors_crossed"],
                          "along_color_edge": round(sc["color_edge_share"], 2), "pin": pin_rows[si],
                          "cap_filament": maj[si]})
    rows = []
    for k, ob in enumerate(objects):
        cp = ob["coarse"] or {}
        rows.append({"name": names[k], "faces": len(ob["F"]), "size_mm": [round(float(x), 1) for x in np.ptp(ob["Vr"], 0)],
                     "print_up": [round(float(x), 3) for x in ob["up"]], "cuts": sorted({c[0] + 1 for c in ob["caps"]}),
                     "support_scars": round(cp.get("scar", 0)), "support_cm3": round(cp.get("support_mm3", 0) / 1000, 2),
                     "trapped_mm2": round(cp.get("trapped_mm2", 0)), "base_filament": ob["base"], "offset": [round(float(x), 1) for x in offs[k]]})
    b0 = plan["baseline"]["parts"][0]
    report = {
        "job": str(job.resolve()), "project": str(project.resolve()), "out_3mf": str(path),
        "plates": {k: str(v) for k, v in plates.items()},
        "weights": w.__dict__, "pin_diameter_mm": pin_d, "free_main": free_main,
        "remap": {str(k): v for k, v in (remap or {}).items()}, "print_settings": cfg.get("print_settings_id", ""),
        "physical_printer": cfg.get("physical_printer_settings_id", ""),
        "detach": [list(map(float, p)) for p in (detach or [])], "find": find or [], "avoid": avoid or [], "ai": ai,
        "cuts": cuts_json, "parts": rows, "targets_missed": len(plan.get("targets_left") or []),
        "before": {"support_scars": round(b0["scar"]), "support_cm3": round(b0["support_mm3"] / 1000, 2),
                   "trapped_mm2": round(b0.get("trapped_mm2", 0)), "objective": round(plan["baseline_objective"])},
        "after": {"support_scars": round(sum(p["scar"] for p in plan["result"]["parts"])),
                  "support_cm3": round(sum(p["support_mm3"] for p in plan["result"]["parts"]) / 1000, 2),
                  "trapped_mm2": round(sum(p.get("trapped_mm2", 0) for p in plan["result"]["parts"])),
                  "objective": round(plan["objective"])},
        "suggestions": plan.get("suggestions", []), "warnings": warnings,
        "project_sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
        "plate_sha256": {k: __import__("hashlib").sha256(v.read_bytes()).hexdigest() for k, v in plates.items()},
    }
    report["_render"] = {"fine": fine, "slot": slot, "fsecs": fsecs, "objects": objects, "offs": offs,
                         "planner": planner, "cm": cm, "w": w, "config": cfg}
    report["elapsed_s"] = round(time.time() - t0, 1)
    return report
