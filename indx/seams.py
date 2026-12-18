"""Valley-floor min-cut seam snapping and sub-triangle seam polishing for multi-tool 3MF paint.

Solves two recurring failure modes at part seams on sculpted and Meshy-generated meshes:
  1. Seam drift onto raised-part bevels (from symmetric groove dilation or AO-darkened texture
     thresholds): `snap_seams_to_valleys` runs a fast local PyMaxflow alpha-expansion min-cut
     inside a narrow band around every existing color boundary, subject to three geometric safety
     invariants:
       - Aligned concave valleys only: pairwise edge costs drop sharply ONLY on concave dihedral
         edges roughly parallel to the nearby seam (never convex bevels and never perpendicular
         decorative panel lines!).
       - Medial-axis core anchoring: every existing color island keeps its deepest interior spine
         hard-anchored, so thin sculpted/painted details (eyebrows, catchlights, drawstrings,
         eyelashes, lettering serifs) can never vanish or collapse.
       - Strict local seam-pair restriction: each free face may ONLY choose among the slots
         already meeting at its nearest color boundary (so non-adjacent colors like eye irises
         can never bleed onto eyebrows or tongues).
     When `true_lab` is supplied, a shading-tolerant per-edge texture contrast term preserves
     flat texture-only edges (hat stripes, lettering, eye irises) without ever assuming a global
     slot-to-texture color mapping (safe even when users remap colors across parts).
  2. Triangle-edge staircasing along curved seams: `subpaint_seams` splits ONLY boundary-straddling
     triangles using PrusaSlicer's native `TriangleSelector` quadtree (`indx/subpaint.py`, up to
     64 sub-triangles per face), producing smooth curved paint borders without modifying mesh
     geometry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from . import sculpt as SC
from . import subpaint as SP
from . import userpaint as UP
from .threemf import mmu_code


@dataclass
class SeamSnapSpec:
    band_mm: float = 0.75           # half-width of free band around existing color borders (mm)
    valley_deg: float = 8.0         # concave dihedral scale (deg); steeper concave edges get cheaper cut cost
    valley_min_deg: float = 12.0    # minimum concave angle to count as a sculpted part valley
    valley_power: float = 2.0       # steepness of concave discount curve
    curvature_radius_mm: float = 0.30  # physical smoothing radius (mm) for resolution-independent groove detection (0 = raw edges only)
    curvature_scale: float = 32.0   # converts concave mean curvature (-H rad/mm) to effective groove degrees
    min_edge_mult: float = 0.03     # minimum pairwise multiplier inside sharp concave valleys (~33x cheaper)
    convex_penalty: float = 1.25    # mild penalty for cutting along convex bevels (keeps color off raised bevels)
    align_min_cos: float = 0.55     # min |cos(angle)| between valley edge & nearest seam edge
    core_quantile: float = 0.75     # top (1-q) deepest interior faces of thin islands stay hard-anchored
    min_core_mm2: float = 0.35      # only thin islands >= this area get core anchors (never lock tiny noise specks!)
    ridge_min_frac: float = 0.0     # optional convex medial-ridge tip anchor (0 = off [default]; >0 protects narrow tips but can lock border patches)
    slot_reach_mult: float = 1.2    # a free face may only adopt slots already present within band_mm * slot_reach_mult
    w_smooth: float = 1.0           # pairwise edge strength (per mm of shared edge)
    w_keep_valley: float = 0.45     # unary keep-current weight (per mm²) near an aligned concave valley
    tex_edge_de: float = 18.0       # shading-tolerant Lab edge jump where texture-defined borders become cheap to keep
    tex_l_scale: float = 0.50       # weight on L* vs a*/b* for per-edge texture jump
    tex_min_mult: float = 0.15      # minimum pairwise multiplier on sharp texture edges (keeps flat printed art crisp)
    iterations: int = 3             # alpha-expansion sweeps
    min_island_mm2: float = 0.0     # optional post-snap tiny speck cleanup (0 = off)


def _mesh_edge_stats(mesh: trimesh.Trimesh):
    adj = mesh.face_adjacency
    ev = mesh.face_adjacency_edges
    p0 = mesh.vertices[ev[:, 0]]
    p1 = mesh.vertices[ev[:, 1]]
    vec = p1 - p0
    length = np.linalg.norm(vec, axis=1)
    edge_dir = vec / np.maximum(length, 1e-12)[:, None]
    edge_mid = 0.5 * (p0 + p1)
    angle_deg = np.degrees(mesh.face_adjacency_angles)
    convex = mesh.face_adjacency_convex
    centers = mesh.triangles_center
    step = np.linalg.norm(centers[adj[:, 0]] - centers[adj[:, 1]], axis=1)
    return adj, length, edge_dir, edge_mid, angle_deg, convex, step


def _alpha_expansion(n: int, unary: np.ndarray, e: np.ndarray, w: np.ndarray,
                     labels0: np.ndarray, iterations: int) -> np.ndarray:
    """Multi-label Potts energy minimization via PyMaxflow alpha-expansion."""
    import maxflow

    L = unary.shape[1]
    lab = labels0.copy()

    def energy(lb: np.ndarray) -> float:
        return float(unary[np.arange(n), lb].sum() + (w * (lb[e[:, 0]] != lb[e[:, 1]])).sum())

    best = energy(lab)
    p, q = e[:, 0], e[:, 1]
    for _ in range(iterations):
        improved = False
        for alpha in range(L):
            g = maxflow.Graph[float]()
            ids = g.add_nodes(n)
            u0 = unary[np.arange(n), lab]
            u1 = unary[:, alpha].copy()
            u1[lab == alpha] = u0[lab == alpha]
            lp, lq = lab[p], lab[q]
            A = w * (lp != lq)
            B = w * (lp != alpha)
            C = w * (alpha != lq)
            src = u1.copy()
            snk = u0.copy()
            cA = C - A
            np.add.at(src, p, np.maximum(cA, 0.0))
            np.add.at(snk, p, np.maximum(-cA, 0.0))
            cD = -C
            np.add.at(src, q, np.maximum(cD, 0.0))
            np.add.at(snk, q, np.maximum(-cD, 0.0))
            pair = np.maximum(B + C - A, 0.0)
            g.add_edges(ids[p], ids[q], pair, np.zeros(len(p)))
            m = np.minimum(src, snk)
            g.add_grid_tedges(ids, src - m, snk - m)
            g.maxflow()
            seg = g.get_grid_segments(ids)
            new = np.where(seg, alpha, lab)
            en = energy(new)
            if en < best - 1e-6:
                lab, best, improved = new, en, True
        if not improved:
            break
    return lab


def _medial_core_anchors(
    lbl: np.ndarray,
    e0: np.ndarray,
    e1: np.ndarray,
    areas: np.ndarray,
    dist_border: np.ndarray,
    band_mm: float,
    core_quantile: float,
    min_core_mm2: float = 0.35,
    ridge_min_frac: float = 0.0,
    concave_face_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a boolean mask of medial-axis core faces protecting real thin islands inside `band_mm`.

    Thin islands completely covered by `dist_border <= band_mm` whose total area is at least
    `min_core_mm2` (eyebrows, eye catchlights, drawstrings, eyelashes) get their deepest interior
    spine hard-anchored so min-cut never collapses them, while tiny `< min_core_mm2` specks/pinholes
    are left free so they never act as immovable nails blocking a seam from snapping cleanly.
    """
    n = len(lbl)
    core = np.zeros(n, dtype=bool)
    same = lbl[e0] == lbl[e1]
    se0, se1 = e0[same], e1[same]
    g = sparse.coo_matrix((np.ones(len(se0), dtype=np.int8), (se0, se1)), shape=(n, n))
    nc, comp = connected_components(g, directed=False)

    max_d = np.full(nc, -1.0, dtype=np.float64)
    np.maximum.at(max_d, comp, dist_border)
    isl_area = np.bincount(comp, weights=areas, minlength=nc)
    thin_island = (max_d >= 0.0) & (max_d <= band_mm) & (isl_area >= min_core_mm2)
    if thin_island.any():
        is_thin_face = thin_island[comp]
        thresh = max_d[comp] * core_quantile
        core[is_thin_face] = dist_border[is_thin_face] >= (thresh[is_thin_face] - 1e-9)

    if ridge_min_frac > 0:
        min_ridge_d = band_mm * ridge_min_frac
        in_band = (dist_border >= min_ridge_d) & (dist_border <= band_mm)
        if concave_face_mask is not None:
            in_band &= ~concave_face_mask
        if in_band.any():
            nbr_max = np.full(n, -1.0, dtype=np.float64)
            np.maximum.at(nbr_max, se0, dist_border[se1])
            np.maximum.at(nbr_max, se1, dist_border[se0])
            core |= in_band & (dist_border >= nbr_max - 1e-6)
    return core


def snap_seams_to_valleys(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    spec: SeamSnapSpec | None = None,
    true_lab: np.ndarray | None = None,
    protect_mask: np.ndarray | None = None,
    keep_slots: tuple[int, ...] = (),
    face_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Snap existing color boundaries onto the exact local concave valley floor via PyMaxflow min-cut.

    Only modifies faces within `spec.band_mm` of an existing color boundary near an aligned concave
    valley. Every island's interior core is hard-anchored, and each free face may only adopt one of
    the two slots meeting at its nearest color boundary.
    """
    sp = spec or SeamSnapSpec()
    lbl = np.asarray(labels, dtype=np.int32).copy()
    n = len(lbl)
    areas = mesh.area_faces
    adj, edge_len, edge_dir, edge_mid, angle_deg, convex, step = _mesh_edge_stats(mesh)

    if len(adj) == 0:
        return lbl, {"changed_faces": 0, "changed_mm2": 0.0, "band_faces": 0, "valley_band_faces": 0}

    e0, e1 = adj[:, 0], adj[:, 1]
    diff_e = lbl[e0] != lbl[e1]
    if not diff_e.any():
        return lbl, {"changed_faces": 0, "changed_mm2": 0.0, "band_faces": 0, "valley_band_faces": 0}

    G = sparse.coo_matrix(
        (np.r_[step, step], (np.r_[e0, e1], np.r_[e1, e0])),
        shape=(n, n),
    ).tocsr()

    diff_idx = np.flatnonzero(diff_e)
    border_faces = np.unique(adj[diff_idx].ravel())
    if face_mask is not None:
        border_faces = border_faces[face_mask[border_faces]]
    if len(border_faces) == 0:
        return lbl, {"changed_faces": 0, "changed_mm2": 0.0, "band_faces": 0, "valley_band_faces": 0}

    # Geodesic distance from existing color boundary
    dist_border = dijkstra(G, directed=False, indices=border_faces, min_only=True, limit=sp.band_mm * 1.45)
    free_mask = dist_border <= sp.band_mm
    if face_mask is not None:
        free_mask &= face_mask

    # Resolution-independent effective concavity: combine raw edge dihedral angle with physical-scale
    # mean curvature so smooth multi-ring sculpted grooves on 2M+ meshes match sharp creases on coarse meshes.
    conc_deg_all = np.where(~convex, angle_deg, 0.0)
    if sp.curvature_radius_mm > 0 and sp.curvature_scale > 0:
        H_curv = SC.mean_curvature_field(mesh, radius_mm=sp.curvature_radius_mm)
        curv_conc_deg = np.maximum(0.0, -np.minimum(H_curv[e0], H_curv[e1])) * sp.curvature_scale
        conc_deg_all = np.maximum(conc_deg_all, curv_conc_deg)
    conc_e_raw = conc_deg_all >= sp.valley_deg
    conc_face = np.zeros(n, dtype=bool)
    if conc_e_raw.any():
        conc_face[e0[conc_e_raw]] = True
        conc_face[e1[conc_e_raw]] = True
        # 1-ring dilation around concave edges so narrow trapped crease slivers don't trigger ridge anchors
        nxt = conc_face.copy()
        nxt[e1[conc_face[e0]]] = True
        nxt[e0[conc_face[e1]]] = True
        conc_face = nxt

    # Hard anchors: explicit protect_mask, keep_slots, and medial cores of real thin islands (>= min_core_mm2)!
    hard_protect = _medial_core_anchors(
        lbl, e0, e1, areas, dist_border, sp.band_mm, sp.core_quantile,
        min_core_mm2=sp.min_core_mm2, ridge_min_frac=sp.ridge_min_frac, concave_face_mask=conc_face,
    )
    if protect_mask is not None:
        hard_protect |= np.asarray(protect_mask, dtype=bool)
    if keep_slots:
        hard_protect |= np.isin(lbl, list(keep_slots))
    free_mask &= ~hard_protect

    if not free_mask.any():
        return lbl, {"changed_faces": 0, "changed_mm2": 0.0, "band_faces": 0, "valley_band_faces": 0}

    # Build KD-tree on existing seam edges (used for BOTH tangent alignment AND local 2-slot restriction!)
    seam_tree = cKDTree(edge_mid[diff_idx])
    seam_s0 = lbl[e0[diff_idx]]
    seam_s1 = lbl[e1[diff_idx]]

    # Concave valley detection with seam-tangent alignment (blocks perpendicular decorative grooves!)
    conc_deg = conc_deg_all
    cand_valley_e = np.flatnonzero((conc_deg >= sp.valley_deg * 0.75) & (free_mask[e0] | free_mask[e1]))
    aligned_conc = np.zeros(len(adj), dtype=np.float64)
    strong_aligned_e = np.zeros(len(adj), dtype=bool)

    if len(cand_valley_e):
        k_q = min(4, len(diff_idx))
        d_q, i_q = seam_tree.query(edge_mid[cand_valley_e], k=k_q, distance_upper_bound=sp.band_mm * 1.35)
        if k_q == 1:
            d_q = d_q[:, None]
            i_q = i_q[:, None]
        v_dirs = edge_dir[cand_valley_e]
        max_cos = np.zeros(len(cand_valley_e), dtype=np.float64)
        for j in range(k_q):
            ok = np.isfinite(d_q[:, j])
            if ok.any():
                s_dirs = edge_dir[diff_idx[i_q[ok, j]]]
                cos_j = np.abs((v_dirs[ok] * s_dirs).sum(axis=1))
                max_cos[ok] = np.maximum(max_cos[ok], cos_j)
        align_factor = np.clip((max_cos - sp.align_min_cos) / max(1.0 - sp.align_min_cos, 1e-3), 0.0, 1.0)
        aligned_conc[cand_valley_e] = conc_deg[cand_valley_e] * align_factor
        strong_aligned_e[cand_valley_e] = (conc_deg[cand_valley_e] >= sp.valley_min_deg) & (align_factor > 0.25)

    valley_faces = np.unique(adj[strong_aligned_e].ravel()) if strong_aligned_e.any() else np.array([], dtype=np.int64)
    if len(valley_faces):
        # Must exceed band_mm (1.6x) so faces on the far side of a seam near a valley never drop out
        # of `active_free` and become artificial hard-anchor nails inside the seam band!
        dist_valley = dijkstra(G, directed=False, indices=valley_faces, min_only=True, limit=sp.band_mm * 1.7)
        near_valley = dist_valley <= sp.band_mm * 1.6
    else:
        near_valley = np.zeros(n, dtype=bool)

    active_free = free_mask & near_valley
    if not active_free.any():
        return lbl, {"changed_faces": 0, "changed_mm2": 0.0, "band_faces": int(free_mask.sum()), "valley_band_faces": 0}

    # For every active_free face, unlock ONLY slots that actually appear on a face within
    # `band_mm * slot_reach_mult` (using per-slot KD-trees, resolution-independent!).
    # Normal 2-color seams only see their 2 slots (blocking non-adjacent bleed like eye iris -> brow),
    # while true 3-color triple junctions (lip/teeth/mouth corner, strap/backpack/hoodie) see all 3!
    af_nodes = np.flatnonzero(active_free)
    af_pts = mesh.triangles_center[af_nodes]
    reach = sp.band_mm * sp.slot_reach_mult
    present_slots = np.unique(lbl)
    max_s = int(present_slots.max()) + 1
    af_allow_mask = np.zeros((len(af_nodes), max_s), dtype=bool)
    centers_all = mesh.triangles_center
    for s in present_slots:
        s_idx = np.flatnonzero(lbl == s)
        if not len(s_idx):
            continue
        # Only need border/near-band faces of slot s (or all faces of slot s — fast in C++)
        stree = cKDTree(centers_all[s_idx])
        d_s, _ = stree.query(af_pts, distance_upper_bound=reach)
        af_allow_mask[:, int(s)] = np.isfinite(d_s)
    af_row_of = np.full(n, -1, dtype=np.int32)
    af_row_of[af_nodes] = np.arange(len(af_nodes), dtype=np.int32)

    # Include a 1-ring hard-anchored shell around `active_free`
    shell = active_free.copy()
    t0 = active_free[e0] & ~active_free[e1]
    t1 = active_free[e1] & ~active_free[e0]
    shell[e1[t0]] = True
    shell[e0[t1]] = True

    keep_sub = shell[e0] & shell[e1]
    sub_e = adj[keep_sub]

    # Pairwise weights: aligned concave valleys are super cheap; convex bevels penalized!
    conc_sub = aligned_conc[keep_sub]
    conv_sub = convex[keep_sub] & (angle_deg[keep_sub] >= sp.valley_deg)
    mult = 1.0 / (1.0 + (conc_sub / max(sp.valley_deg, 1e-3)) ** sp.valley_power)
    mult = np.maximum(mult, sp.min_edge_mult)
    mult = np.where(conv_sub, sp.convex_penalty, mult)

    # Optional shading-tolerant per-edge texture contrast cue:
    # Sharp flat texture boundaries (hat stripes, eye iris/sclera/catchlight) become cheap right on
    # the texture edge so min-cut prefers staying on the crisp printed edge instead of sliding to a
    # distant groove, while AO gradients inside creases stay smooth and let the valley floor win!
    if true_lab is not None and sp.tex_edge_de > 0:
        d_lab = true_lab[sub_e[:, 0]] - true_lab[sub_e[:, 1]]
        d_lab[:, 0] *= sp.tex_l_scale
        de_e = np.linalg.norm(d_lab, axis=1)
        tex_mult = 1.0 / (1.0 + (de_e / sp.tex_edge_de) ** 2)
        tex_mult = np.maximum(tex_mult, sp.tex_min_mult)
        mult = np.minimum(mult, tex_mult)

    w_sub = sp.w_smooth * edge_len[keep_sub] * mult

    # Connected components of `active_free`
    af_keep = active_free[e0] & active_free[e1]
    af_map = np.full(n, -1, dtype=np.int32)
    af_map[af_nodes] = np.arange(len(af_nodes), dtype=np.int32)
    g_af = sparse.coo_matrix(
        (np.ones(af_keep.sum(), dtype=np.int8), (af_map[e0[af_keep]], af_map[e1[af_keep]])),
        shape=(len(af_nodes), len(af_nodes)),
    )
    _, comp_af = connected_components(g_af, directed=False)

    face_comp = np.full(n, -1, dtype=np.int32)
    face_comp[af_nodes] = comp_af

    c_u = face_comp[sub_e[:, 0]]
    c_v = face_comp[sub_e[:, 1]]
    e_comp = np.where(c_u >= 0, c_u, c_v)
    valid_e = e_comp >= 0
    sub_e = sub_e[valid_e]
    w_sub = w_sub[valid_e]
    e_comp = e_comp[valid_e]

    order = np.argsort(e_comp)
    e_comp_s = e_comp[order]
    sub_e_s = sub_e[order]
    w_sub_s = w_sub[order]
    splits = np.flatnonzero(np.diff(e_comp_s)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(e_comp_s)]

    BIG = 1e6
    out_lbl = lbl.copy()
    n_solved = 0

    for st_i, en_i in zip(starts, ends):
        ce = sub_e_s[st_i:en_i]
        cw = w_sub_s[st_i:en_i]
        nodes = np.unique(ce.ravel())
        slots_here = np.unique(lbl[nodes])
        if len(slots_here) < 2:
            continue

        m_loc = len(nodes)
        slot_to_k = {int(s): k for k, s in enumerate(slots_here)}
        loc_idx = np.searchsorted(nodes, ce)
        loc_lbl0 = np.array([slot_to_k[int(s)] for s in lbl[nodes]], dtype=np.int32)

        is_free_loc = active_free[nodes]
        free_rows = np.flatnonzero(is_free_loc)
        anchor_rows = np.flatnonzero(~is_free_loc)

        # Strict local seam restriction: start all free choices at BIG, then unlock ONLY current slot
        # and the local slots meeting at that face's nearest seam / triple junction!
        unary = np.full((m_loc, len(slots_here)), BIG, dtype=np.float64)
        free_nodes = nodes[free_rows]
        keep_cost = sp.w_keep_valley * areas[free_nodes]
        loc_allow = af_allow_mask[af_row_of[free_nodes]]  # (F_free, 19)
        for k, s in enumerate(slots_here):
            ok_s = loc_allow[:, int(s)]
            if ok_s.any():
                unary[free_rows[ok_s], k] = keep_cost[ok_s]
        # Current label always has 0 unary cost
        unary[free_rows, loc_lbl0[free_rows]] = 0.0

        # Hard-anchored shell faces keep their exact incoming slot
        unary[anchor_rows, loc_lbl0[anchor_rows]] = 0.0

        sol = _alpha_expansion(m_loc, unary, loc_idx, cw, loc_lbl0, sp.iterations)
        out_lbl[free_nodes] = slots_here[sol[free_rows]]
        n_solved += 1

    if sp.min_island_mm2 > 0:
        same = out_lbl[e0] == out_lbl[e1]
        g_s = sparse.coo_matrix((np.ones(same.sum(), dtype=np.int8), (e0[same], e1[same])), shape=(n, n))
        _, icomp = connected_components(g_s, directed=False)
        ia = np.bincount(icomp, weights=areas)
        tiny = (ia[icomp] < sp.min_island_mm2) & (~hard_protect)
        if face_mask is not None:
            tiny &= face_mask
        for _ in range(10):
            if not tiny.any():
                break
            k0 = (~tiny[e0]) & tiny[e1]
            k1 = (~tiny[e1]) & tiny[e0]
            if not (k0.any() or k1.any()):
                break
            cf = np.r_[e1[k0], e0[k1]]
            cl = np.r_[out_lbl[e0[k0]], out_lbl[e1[k1]]]
            cw_t = np.r_[edge_len[k0], edge_len[k1]]
            best_w = np.zeros(n)
            best_s = np.zeros(n, dtype=np.int32)
            for s in np.unique(cl):
                ms = cl == s
                wt = np.bincount(cf[ms], weights=cw_t[ms], minlength=n)
                upd = tiny & (wt > best_w)
                best_w[upd] = wt[upd]
                best_s[upd] = int(s)
            done = tiny & (best_s > 0)
            out_lbl[done] = best_s[done]
            tiny[done] = False

    changed = out_lbl != lbl
    return out_lbl, {
        "changed_faces": int(changed.sum()),
        "changed_mm2": round(float(areas[changed].sum()), 3),
        "band_faces": int(free_mask.sum()),
        "valley_band_faces": int(active_free.sum()),
        "components_solved": n_solved,
    }


def subpaint_seams(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    base: int,
    depth: int = 3,
    smooth_iters: int = 5,
    crease_deg: float = 35.0,
    orig_codes: np.ndarray | None = None,
    protect_mask: np.ndarray | None = None,
    face_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Smooth color-boundary staircasing at sub-triangle resolution via PrusaSlicer quadtree splits.

    Only splits triangles directly straddling a color boundary whose edge dihedral is below
    `crease_deg` (default 35 deg, smoothing curved sculpted seams like teeth rims & straps while
    keeping sharp CAD corners crisp) using `indx/subpaint.py` (depth=2 -> 16 leaves/face,
    depth=3 -> 64 leaves/face).
    """
    lbl = np.asarray(labels, dtype=np.int32)
    n = len(lbl)
    V, F = mesh.vertices, mesh.faces
    n_v = len(V)
    adj, _, _, _, angle_deg, _, _ = _mesh_edge_stats(mesh)

    codes = np.array(["" if int(s) == int(base) else mmu_code(int(s)) for s in lbl], dtype=object)
    if orig_codes is not None and protect_mask is not None:
        pm = np.asarray(protect_mask, dtype=bool)
        codes[pm] = np.asarray(orig_codes, dtype=object)[pm]

    if len(adj) == 0 or depth <= 0:
        return codes, {"split_faces": 0, "candidate_faces": 0, "depth": depth}

    e0, e1 = adj[:, 0], adj[:, 1]
    diff_smooth = (lbl[e0] != lbl[e1]) & (angle_deg < crease_deg)
    if not diff_smooth.any():
        return codes, {"split_faces": 0, "candidate_faces": 0, "depth": depth}

    cand = np.zeros(n, dtype=bool)
    cand[e0[diff_smooth]] = True
    cand[e1[diff_smooth]] = True
    if face_mask is not None:
        cand &= face_mask
    if protect_mask is not None:
        cand &= ~np.asarray(protect_mask, dtype=bool)

    cand_idx = np.flatnonzero(cand)
    if len(cand_idx) == 0:
        return codes, {"split_faces": 0, "candidate_faces": 0, "depth": depth}

    smooth_e = angle_deg < crease_deg
    se0, se1 = e0[smooth_e], e1[smooth_e]
    region = cand.copy()
    for _ in range(max(1, smooth_iters)):
        nxt = region.copy()
        nxt[se1[region[se0]]] = True
        nxt[se0[region[se1]]] = True
        region = nxt

    reg_faces = np.flatnonzero(region)
    areas = mesh.area_faces
    reg_slots = np.unique(lbl[reg_faces])
    if len(reg_slots) < 2:
        return codes, {"split_faces": 0, "candidate_faces": 0, "depth": depth}

    loc_f = np.full(n, -1, dtype=np.int32)
    loc_f[reg_faces] = np.arange(len(reg_faces), dtype=np.int32)
    in_reg = region[se0] & region[se1]
    ru0 = loc_f[se0[in_reg]]
    ru1 = loc_f[se1[in_reg]]
    n_reg = len(reg_faces)
    deg = np.bincount(np.r_[ru0, ru1], minlength=n_reg).astype(np.float64)

    n_s = len(reg_slots)
    F_score = np.zeros((n_reg, n_s), dtype=np.float64)
    for k, s in enumerate(reg_slots):
        F_score[lbl[reg_faces] == s, k] = 1.0

    for _ in range(smooth_iters):
        acc = np.zeros_like(F_score)
        np.add.at(acc, ru0, F_score[ru1])
        np.add.at(acc, ru1, F_score[ru0])
        ok = deg > 0
        F_score[ok] = 0.5 * F_score[ok] + 0.5 * (acc[ok] / deg[ok, None])

    cand_verts = np.unique(F[cand_idx].ravel())
    v_map = np.full(n_v, -1, dtype=np.int32)
    v_map[cand_verts] = np.arange(len(cand_verts), dtype=np.int32)
    n_cv = len(cand_verts)

    V_score = np.zeros((n_cv, n_s), dtype=np.float64)
    V_wt = np.zeros(n_cv, dtype=np.float64)
    reg_fv = F[reg_faces]
    reg_a = areas[reg_faces]
    for corner in range(3):
        vi = v_map[reg_fv[:, corner]]
        m = vi >= 0
        if m.any():
            np.add.at(V_wt, vi[m], reg_a[m])
            np.add.at(V_score, vi[m], F_score[m] * reg_a[m, None])
    V_score /= np.maximum(V_wt, 1e-12)[:, None]

    corners, fold = SP.grid(depth)
    bary = corners.mean(1)
    cand_v_loc = v_map[F[cand_idx]]
    split_count = 0
    chunk = 10000
    for i0 in range(0, len(cand_idx), chunk):
        fs = cand_idx[i0:i0 + chunk]
        cv_scores = V_score[cand_v_loc[i0:i0 + chunk]]
        sub_scores = np.einsum("lk,bks->bls", bary, cv_scores)
        sub_cols = np.argmax(sub_scores, axis=2)
        sub_slots = reg_slots[sub_cols]
        for f_id, row in zip(fs, sub_slots):
            tree = fold(row)
            if isinstance(tree, int):
                codes[f_id] = "" if tree == int(base) else mmu_code(tree)
            else:
                codes[f_id] = SP.encode(tree)
                split_count += 1

    return codes, {
        "split_faces": split_count,
        "candidate_faces": int(len(cand_idx)),
        "depth": depth,
    }


def clean_seams_codes(
    mesh: trimesh.Trimesh,
    codes: np.ndarray,
    base: int,
    spec: SeamSnapSpec | None = None,
    true_lab: np.ndarray | None = None,
    subpaint_depth: int = 3,
    subpaint_smooth_iters: int = 5,
    subpaint_crease_deg: float = 35.0,
    protect_spheres: list[tuple[float, float, float, float]] = (),
    keep_slots: tuple[int, ...] = (),
    face_mask: np.ndarray | None = None,
    preserve_existing_subpaint: bool = True,
) -> tuple[np.ndarray, dict]:
    """End-to-end 3MF seam cleanup operating on per-triangle `mmu_segmentation` codes."""
    n = len(codes)
    dom = np.empty(n, dtype=np.int32)
    is_sub = np.zeros(n, dtype=bool)
    for i, cd in enumerate(codes):
        s = str(cd)
        if not s:
            dom[i] = base
        elif len(s) <= 2:
            dom[i] = next(iter(UP.decode(s, base).keys()))
        else:
            sh = UP.decode(s, base)
            e, w = max(sh.items(), key=lambda kv: kv[1])
            dom[i] = e
            if w < 0.999:
                is_sub[i] = True

    prot = np.zeros(n, dtype=bool)
    if preserve_existing_subpaint:
        prot |= is_sub
    if protect_spheres:
        c = mesh.triangles_center
        for hx, hy, hz, hr in protect_spheres:
            prot |= np.linalg.norm(c - np.array([hx, hy, hz]), axis=1) < hr

    snapped, snap_info = snap_seams_to_valleys(
        mesh, dom, spec=spec, true_lab=true_lab, protect_mask=prot, keep_slots=keep_slots, face_mask=face_mask
    )

    if subpaint_depth > 0:
        new_codes, sub_info = subpaint_seams(
            mesh, snapped, base=base, depth=subpaint_depth,
            smooth_iters=subpaint_smooth_iters, crease_deg=subpaint_crease_deg,
            orig_codes=codes, protect_mask=prot, face_mask=face_mask,
        )
    else:
        new_codes = np.asarray(codes, dtype=object).copy()
        chg = snapped != dom
        for i in np.flatnonzero(chg):
            s = int(snapped[i])
            new_codes[i] = "" if s == int(base) else mmu_code(s)
        sub_info = {"split_faces": 0, "candidate_faces": 0, "depth": 0}

    return new_codes, {"snap": snap_info, "subpaint": sub_info}
