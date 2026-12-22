"""Smooth ragged color edges on smooth surfaces, at sub-triangle detail, without moving features.

Meshy's texture is noisy, and each triangle takes one filament, so a color edge on smooth skin
comes out with 0.2-0.6 mm teeth and fuzz (bellsprout's sideburn tips, 2026-12-21). `seams.subpaint_seams`
smooths only the ring of triangles touching the edge, so it removes the finest fuzz but not the teeth,
and more passes break the edge into chunks: the smoothed edge wants to move further than that ring.

Here the smoothing distance is in mm and every triangle within a band of the edge may change:
1. Per color, a vertex value: the area share of that color around the vertex (0..1).
2. Smooth it with a screened Poisson solve, (L + M/s^2) u = (M/s^2) u0, over the band's free vertices.
   L is the cotangent Laplacian, M the vertex areas, s the smoothing length in mm. Vertices touching
   anything outside the band (or held faces) keep their value, so the band joins its surroundings.
3. Each triangle's 64 sub-triangles (PrusaSlicer's quadtree at depth 3) take the color whose
   interpolated value is highest, shifted per color so each color keeps its area.

Held fixed (copied byte for byte): `protect`, faces that already carry sub-triangle detail (hand paint;
`hold_detail`), every face within `zone_mm` of those (the other side of the user's edge belongs to
it), pieces under `min_piece_mm2` (catchlights, specks), the spine of pieces that lie wholly near an edge, and long narrow parts of any color (strokes and the gaps between them, `_thin_parts`). Vertices on
"sharp" edges are not pinned: about 1% of a Meshy mesh's edges bend over 35 degrees from noise, and pinning
them left specks along the edge. Color edges along sharp edges only are not smoothed (no band starts there).
"""
from __future__ import annotations

import time

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import cg

from indx import subpaint as SP
from indx import userpaint as UP
from indx.threemf import mmu_code


def _dominant(codes: np.ndarray, base: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-face majority slot, and whether the face carries sub-triangle detail."""
    n = len(codes)
    dom = np.full(n, base, np.int32)
    detail = np.zeros(n, bool)
    for i, cd in enumerate(codes):
        s = str(cd)
        if not s:
            continue
        if len(s) <= 2:
            dom[i] = next(iter(UP.decode(s, base)))
            continue
        share = UP.decode(s, base)
        slot, w = max(share.items(), key=lambda kv: kv[1])
        dom[i] = slot
        detail[i] = w < 0.999
    return dom, detail


def _cotan_laplacian(V: np.ndarray, F: np.ndarray, n_v: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Cotangent Laplacian (negative weights clamped to 0) and lumped vertex areas, over faces F."""
    rows, cols, vals = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        a = V[F[:, j]] - V[F[:, i]]
        b = V[F[:, k]] - V[F[:, i]]
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        cot = np.einsum("ij,ij->i", a, b) / np.maximum(cross, 1e-12)
        w = 0.5 * np.maximum(cot, 0.0)
        rows += [F[:, j], F[:, k]]
        cols += [F[:, k], F[:, j]]
        vals += [w, w]
    W = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_v, n_v)).tocsr()
    L = sparse.diags(np.asarray(W.sum(1)).ravel()) - W
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    mass = np.bincount(F.ravel(), weights=np.repeat(area / 3.0, 3), minlength=n_v)
    return L.tocsr(), mass


def _face_graph(mesh: trimesh.Trimesh, smooth_edges: np.ndarray) -> sparse.csr_matrix:
    """Face adjacency across the given adjacency edges, weighted by centroid distance."""
    adj = mesh.face_adjacency[smooth_edges]
    c = mesh.triangles_center
    d = np.linalg.norm(c[adj[:, 0]] - c[adj[:, 1]], axis=1)
    n = len(mesh.faces)
    return sparse.coo_matrix((np.r_[d, d], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                             shape=(n, n)).tocsr()


def _thin_parts(mesh: trimesh.Trimesh, lbl: np.ndarray, dist: np.ndarray, same_smooth: np.ndarray,
                thin_mm: float, long_mm: float) -> np.ndarray:
    """Long, narrow parts of any color: strokes, strands, and narrow gaps between strokes.

    A morphological opening on the surface: each color shrinks by `thin_mm` (faces at least that far
    from an edge) and grows back by the same distance without crossing into another color. What does
    not come back is under ~2 x thin_mm wide. Pieces of it at least `long_mm` long are drawn detail
    (blush hatching, lashes) and are held; shorter ones are teeth on a ragged edge and stay free.
    """
    n = len(lbl)
    core = np.flatnonzero(np.isfinite(dist) & (dist >= thin_mm) | ~np.isfinite(dist))
    adj = mesh.face_adjacency[same_smooth]
    c = mesh.triangles_center
    w = np.linalg.norm(c[adj[:, 0]] - c[adj[:, 1]], axis=1)
    g = sparse.coo_matrix((np.r_[w, w], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                          shape=(n, n)).tocsr()
    near = np.isfinite(dist)
    # Only faces near an edge can be left out; start the regrowth from the core faces next to them.
    seeds = core[near[core]]
    regrow = dijkstra(g, indices=seeds, min_only=True, limit=thin_mm + 0.05) if len(seeds) else np.full(n, np.inf)
    lost = near & ~np.isfinite(regrow) & ~np.isin(np.arange(n), core)
    keep = lost[adj[:, 0]] & lost[adj[:, 1]]
    gl = sparse.coo_matrix((np.ones(keep.sum()), (adj[keep, 0], adj[keep, 1])), shape=(n, n))
    _, comp = connected_components(gl, directed=False)
    idx = np.flatnonzero(lost)
    lo = np.full((comp.max() + 1, 3), np.inf)
    hi = np.full((comp.max() + 1, 3), -np.inf)
    np.minimum.at(lo, comp[idx], c[idx])
    np.maximum.at(hi, comp[idx], c[idx])
    span = np.linalg.norm(hi - lo, axis=1)
    return lost & (span[comp] >= long_mm)


def smooth_edges(mesh: trimesh.Trimesh, codes: np.ndarray, base: int, *, smooth_mm: float = 0.35,
                 band_mm: float = 1.0, crease_deg: float = 35.0, min_piece_mm2: float = 4.0,
                 spine_frac: float = 0.5, depth: int = 3, protect: np.ndarray | None = None,
                 keep_area: bool = True, hold_detail: bool = True,
                 thin_mm: float = 0.4, long_mm: float = 1.5,
                 zone_mm: float = 1.0) -> tuple[np.ndarray, dict]:
    """Return new paint codes with smoothed color edges, and a summary."""
    t0 = time.time()
    codes = np.asarray(codes, dtype=object)
    n = len(codes)
    V, F = mesh.vertices, mesh.faces
    n_v = len(V)
    area = mesh.area_faces
    lbl, detail = _dominant(codes, base)

    adj = mesh.face_adjacency
    smooth_e = np.degrees(mesh.face_adjacency_angles) < crease_deg
    differ = lbl[adj[:, 0]] != lbl[adj[:, 1]]

    # Same-color pieces, their areas, and each face's distance (mm, along the surface) from an edge.
    same = ~differ
    g_same = sparse.coo_matrix((np.ones(same.sum()), (adj[same, 0], adj[same, 1])), shape=(n, n))
    _, piece = connected_components(g_same, directed=False)
    piece_area = np.bincount(piece, weights=area)
    edge_faces = np.unique(adj[differ & smooth_e].ravel())
    graph = _face_graph(mesh, smooth_e)
    dist = np.full(n, np.inf)
    if len(edge_faces):
        dist = dijkstra(graph, indices=edge_faces, min_only=True, limit=band_mm + 1e-6)

    held = detail.copy() if hold_detail else np.zeros(n, bool)
    if protect is not None:
        held |= np.asarray(protect, bool)
    if zone_mm > 0 and held.any():
        # The user's edge is the line they painted: the faces beside it, on either side, are part of it.
        # Smoothing them moved the edge of their cleaned eyes and shoes (bellsprout v9, 2026-12-21).
        near = dijkstra(_face_graph(mesh, np.ones(len(adj), bool)), indices=np.flatnonzero(held),
                        min_only=True, limit=zone_mm + 1e-6)
        held |= np.isfinite(near)
    held |= piece_area[piece] < min_piece_mm2
    # Thin pieces (every face within the band) keep their spine, so smoothing cannot erase them.
    finite = np.isfinite(dist)
    depth_of_piece = np.zeros(piece.max() + 1)
    np.maximum.at(depth_of_piece, piece[finite], dist[finite])
    whole_in_band = np.ones(piece.max() + 1, bool)
    whole_in_band[piece[~finite]] = False
    thin = whole_in_band[piece]
    held |= thin & (dist >= spine_frac * depth_of_piece[piece]) & finite
    held |= _thin_parts(mesh, lbl, dist, same & smooth_e, thin_mm, long_mm)

    band = finite & ~held
    if not band.any():
        return codes.copy(), {"band_faces": 0, "changed_faces": 0, "seconds": round(time.time() - t0, 1)}

    # Vertex values per color: area share of that color among each vertex's faces.
    band_f = np.flatnonzero(band)
    slots = np.unique(lbl[np.unique(adj[np.isin(adj, band_f).any(1)].ravel())])
    fv = F.ravel()
    v_area = np.bincount(fv, weights=np.repeat(area, 3), minlength=n_v)
    u0 = np.zeros((n_v, len(slots)))
    for k, s in enumerate(slots):
        u0[:, k] = np.bincount(fv, weights=np.repeat(area * (lbl == s), 3), minlength=n_v)
    u0 /= np.maximum(v_area, 1e-12)[:, None]

    # Free vertices touch only band faces; every other vertex keeps its value.
    touches_other = np.zeros(n_v, bool)
    touches_other[F[~band].ravel()] = True
    free = np.zeros(n_v, bool)
    free[F[band_f].ravel()] = True
    free &= ~touches_other

    L, mass = _cotan_laplacian(V, F[band_f], n_v)
    fi = np.flatnonzero(free)
    ci = np.flatnonzero(~free)
    sig = 1.0 / smooth_mm ** 2
    A = (L[fi][:, fi] + sparse.diags(sig * mass[fi])).tocsr()
    Lfc = L[fi][:, ci]
    pre = sparse.diags(1.0 / A.diagonal())
    u = u0.copy()
    for k in range(len(slots)):
        rhs = sig * mass[fi] * u0[fi, k] - Lfc @ u0[ci, k]
        sol, _ = cg(A, rhs, x0=u0[fi, k], M=pre, rtol=1e-6, maxiter=500)
        u[fi, k] = sol

    # Sub-triangle colors where the smoothed values cross; per-color offsets keep each color's area.
    corners, fold = SP.grid(depth)
    bary = corners.mean(1)                                   # (64, 3) sub-triangle centers

    def scores(faces):
        return np.einsum("lc,fck->flk", bary, u[F[faces]])  # (faces, 64, colors)

    offset = np.zeros(len(slots))
    if keep_area and len(slots) > 1:
        # Offsets from a sample of band faces (the full band can be ~10^6 faces x 64 x colors).
        rng = np.random.default_rng(0)
        sample = band_f if len(band_f) <= 40000 else rng.choice(band_f, 40000, replace=False)
        sc = scores(sample)
        w = area[sample][:, None] / len(bary)
        want = np.array([area[sample][lbl[sample] == s].sum() for s in slots])
        for _ in range(6):
            for k in range(len(slots)):
                lo, hi = -0.25, 0.25
                for _ in range(16):
                    offset[k] = 0.5 * (lo + hi)
                    have = ((np.argmax(sc + offset, axis=2) == k) * w).sum()
                    lo, hi = (offset[k], hi) if have < want[k] else (lo, offset[k])
    leaf_slot = np.empty((len(band_f), len(bary)), np.int32)
    for i0 in range(0, len(band_f), 50000):
        leaf_slot[i0:i0 + 50000] = slots[np.argmax(scores(band_f[i0:i0 + 50000]) + offset, axis=2)]

    out = codes.copy()
    split = 0
    for f, row in zip(band_f, leaf_slot):
        tree = fold(row)
        if isinstance(tree, int):
            out[f] = "" if tree == int(base) else mmu_code(tree)
        else:
            out[f] = SP.encode(tree)
            split += 1
    changed = np.flatnonzero(out != codes)
    return out, {
        "band_faces": int(len(band_f)), "held_faces": int((held & finite).sum()),
        "split_faces": split, "changed_faces": int(len(changed)),
        "colors": [int(s) for s in slots], "area_offsets": [round(float(x), 3) for x in offset],
        "seconds": round(time.time() - t0, 1),
    }
