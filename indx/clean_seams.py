"""General anti-aliasing bridge-color suppression and smooth sub-triangle seam painting.

Fixes the two recurring visual artifacts on Meshy Color Transfer and texture-quantized 3MFs:
  1. Anti-aliasing "bridge-color" fringes: raster anti-aliasing blends adjacent colors A and B
     (e.g. Black + White -> cool mid-gray; Green/Red/Orange + Peach -> mid-tan), which color
     quantization snaps to a 3rd filament C (Blue rings around eyes/penguin, Gold crusts on
     collars/mouths/brows, Orange/Blue streaks on dark limbs). `suppress_bridge_fringes` detects
     thin sandwiched ribbons whose lightness lies between their two flanking colors and reassigns
     them geodesically strictly to {A, B}, while mathematically protecting extreme-lightness
     real features (white teeth/sclera/catchlights, black eyeliner/pupils, vivid red lips).
  2. Jagged sawtooth sub-triangle seams: instead of nearest-neighbor sampling noisy discrete
     triangle labels, `project_clean_subtri` evaluates a smooth area-weighted Gaussian kernel
     field over cleaned high-res labels (and `smooth_boundaries_taubin` applies zero-shrinkage
     Taubin filtering on standalone meshes) before folding PrusaSlicer quadtrees at depth 3 or 4.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.color import rgb2lab

from . import subpaint as SP
from .threemf import mmu_code


@dataclass
class BridgeCleanSpec:
    max_bridge_width_mm: float = 0.48       # effective ribbon width (2*area/perim) for sandwiched bridges
    max_bridge_area_mm2: float = 18.0       # never erase large legitimate bands
    min_pair_share: float = 0.70            # top 2 neighbors must account for >= 70% of ribbon perimeter
    min_second_share: float = 0.12          # 2nd neighbor must hold >= 12% (truly sandwiched, not isolated)
    lightness_margin: float = 5.0           # L* monotonicity tolerance for anti-aliasing blends
    chroma_outlier_margin: float = 18.0     # protect vivid saturated real features (e.g. red lips)
    max_speck_mm2: float = 0.50             # tiny isolated noise specks surrounded by 1 color
    max_speck_width_mm: float = 0.34        # effective width ceiling for isolated specks
    protect_high_contrast_de: float = 65.0  # protect tiny extreme-contrast dots (e.g. white catchlights on black)
    passes: int = 3                         # multi-pass cleanup for layered fringes


def _slot_labs(slot_rgb: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    out = {}
    for s, rgb in slot_rgb.items():
        arr = np.asarray(rgb, dtype=np.float64).reshape(1, 1, 3)
        out[int(s)] = rgb2lab(arr)[0, 0]
    return out


def _is_plausible_bridge(c: int, a: int, b: int, labs: dict[int, np.ndarray], sp: BridgeCleanSpec) -> bool:
    """Return True if slot C can arise as a raster anti-aliasing / shadow blend between A and B.

    Strictly rejects extreme-lightness or extreme-chroma features:
      - White teeth / sclera (L*=96) between Peach (81) and Red (45) -> False (brighter than both!)
      - Black eyeliner (L*=12) between Peach (81) and White (96) -> False (darker than both!)
      - Vivid Red mouth (C*=78) between Peach (27) and White (4) -> False (much higher chroma than both!)
    Accepts real anti-aliasing bridges:
      - Blue (L*=38) between Black (12) and White (96) -> True!
      - Gold (L*=70) between Green (39) / Red (45) / Orange (72) and Peach (81) -> True!
      - Orange / Blue / Peach thin streaks between Black (12) and Gold (70) / White (96) -> True!
    """
    if c not in labs or a not in labs or b not in labs:
        return False
    lc, la, lb = labs[c], labs[a], labs[b]
    # 1. Lightness monotonicity: anti-aliasing cannot be brighter than both or darker than both
    l_lo = min(la[0], lb[0]) - sp.lightness_margin
    l_hi = max(la[0], lb[0]) + sp.lightness_margin
    if not (l_lo <= lc[0] <= l_hi):
        return False
    # 2. Chroma outlier protection: anti-aliasing cannot invent vivid saturation absent from both A and B
    #    (exception: Blue/Green cool grays between Black & White have moderate chroma ~45 when palette has no gray)
    ca = float(np.hypot(la[1], la[2]))
    cb = float(np.hypot(lb[1], lb[2]))
    cc = float(np.hypot(lc[1], lc[2]))
    # If A and B are extreme-contrast neutral (Black & White: dL > 65, low chroma), allow mid-lightness dark cool slots
    is_bw_pair = (abs(la[0] - lb[0]) > 65.0) and (max(ca, cb) < 15.0)
    if not is_bw_pair and cc > max(ca, cb) + sp.chroma_outlier_margin:
        return False
    return True


def _reassign_faces_geodesic(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    remove_mask: np.ndarray,
    allowed_map: dict[int, tuple[int, ...]],
    comp_ids: np.ndarray,
) -> np.ndarray:
    """Reassign every face in `remove_mask` to the geodesically nearest surviving neighbor in its allowed set."""
    out = labels.copy()
    if not remove_mask.any():
        return out

    n = len(labels)
    adj = mesh.face_adjacency
    e0, e1 = adj[:, 0], adj[:, 1]
    C = mesh.triangles_center
    step = np.linalg.norm(C[e1] - C[e0], axis=1) + 1e-6

    # Subgraph over `remove_mask` plus its 1-ring surviving border
    in_rem = remove_mask
    border_e = (in_rem[e0] & ~in_rem[e1]) | (in_rem[e1] & ~in_rem[e0])
    sub_nodes_mask = in_rem.copy()
    sub_nodes_mask[e0[border_e]] = True
    sub_nodes_mask[e1[border_e]] = True

    sub_nodes = np.flatnonzero(sub_nodes_mask)
    g2l = np.full(n, -1, dtype=np.int32)
    g2l[sub_nodes] = np.arange(len(sub_nodes), dtype=np.int32)

    keep_e = sub_nodes_mask[e0] & sub_nodes_mask[e1]
    u = g2l[e0[keep_e]]
    v = g2l[e1[keep_e]]
    w = step[keep_e]
    G = sparse.csr_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(len(sub_nodes), len(sub_nodes)))

    rem_local = np.flatnonzero(in_rem[sub_nodes])
    surv_local = np.flatnonzero(~in_rem[sub_nodes])
    surv_slots = labels[sub_nodes[surv_local]]

    # Single-target components are assigned directly; the rest are grouped by target tuple
    pair_groups: dict[tuple[int, ...], list[int]] = {}
    for cid, targets in allowed_map.items():
        if len(targets) == 1:
            out[comp_ids == cid] = targets[0]
        else:
            pair_groups.setdefault(tuple(sorted(targets)), []).append(cid)

    if not pair_groups:
        return out

    # Multi-target bridges: geodesic distance from each needed slot's surviving faces
    needed_slots = sorted({s for pair in pair_groups for s in pair})
    dist_by_slot: dict[int, np.ndarray] = {}
    for s in needed_slots:
        seeds = surv_local[surv_slots == s]
        if len(seeds):
            dist_by_slot[s] = dijkstra(G, directed=False, indices=seeds, min_only=True)
        else:
            dist_by_slot[s] = np.full(len(sub_nodes), np.inf)

    # Assign each face in each pair group to its geodesically nearest allowed target
    for pair, cids in pair_groups.items():
        cset = np.isin(comp_ids[sub_nodes], cids)
        loc_f = np.flatnonzero(cset)
        if not len(loc_f):
            continue
        dists = np.vstack([dist_by_slot[s][loc_f] for s in pair])
        best = np.argmin(dists, axis=0)
        chosen = np.array(pair, dtype=labels.dtype)[best]
        out[sub_nodes[loc_f]] = chosen

    return out


def suppress_bridge_fringes(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    slot_rgb: dict[int, np.ndarray],
    spec: BridgeCleanSpec | None = None,
    protect_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Automatically remove anti-aliasing bridge-color ribbons and sub-nozzle isolated noise specks."""
    sp = spec or BridgeCleanSpec()
    lbl = np.asarray(labels, dtype=np.int32).copy()
    labs = _slot_labs(slot_rgb)
    n = len(lbl)
    A = mesh.area_faces
    adj = mesh.face_adjacency
    e0, e1 = adj[:, 0], adj[:, 1]
    ev = mesh.face_adjacency_edges
    elen = np.linalg.norm(mesh.vertices[ev[:, 1]] - mesh.vertices[ev[:, 0]], axis=1)
    prot = np.zeros(n, dtype=bool) if protect_mask is None else np.asarray(protect_mask, dtype=bool)

    total_bridges = 0
    total_specks = 0

    for _pass in range(sp.passes):
        same = lbl[e0] == lbl[e1]
        g = sparse.coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (e0[same], e1[same])), shape=(n, n))
        nc, comp = connected_components(g, directed=False)
        comp_area = np.bincount(comp, weights=A, minlength=nc)
        comp_slot = np.zeros(nc, dtype=np.int32)
        comp_slot[comp] = lbl

        # Components touching any protected face are skipped
        comp_prot = np.zeros(nc, dtype=bool)
        if prot.any():
            comp_prot[comp[prot]] = True

        # Accumulate boundary perimeter per (component, neighbor_slot) in vectorized form
        diff = ~same
        de0, de1, dl = e0[diff], e1[diff], elen[diff]
        c_src = np.r_[comp[de0], comp[de1]]
        s_nbr = np.r_[lbl[de1], lbl[de0]]
        l_bnd = np.r_[dl, dl]

        comp_perim = np.bincount(c_src, weights=l_bnd, minlength=nc)
        # Candidate components: small enough & narrow enough to be a bridge or speck
        width = 2.0 * comp_area / np.maximum(comp_perim, 1e-6)
        cand_cids = np.flatnonzero(
            (~comp_prot)
            & (comp_perim > 1e-6)
            & (
                ((comp_area <= sp.max_bridge_area_mm2) & (width <= sp.max_bridge_width_mm))
                | ((comp_area <= sp.max_speck_mm2) & (width <= sp.max_speck_width_mm))
            )
        )
        if len(cand_cids) == 0:
            break

        # Neighbor perimeter breakdown for candidate components only
        cand_flag = np.zeros(nc, dtype=bool)
        cand_flag[cand_cids] = True
        m_c = cand_flag[c_src]
        cs_c = c_src[m_c]
        sn_c = s_nbr[m_c]
        lb_c = l_bnd[m_c]

        # Sort by component id for O(N) grouping
        order = np.argsort(cs_c, kind="mergesort")
        cs_c, sn_c, lb_c = cs_c[order], sn_c[order], lb_c[order]
        splits = np.flatnonzero(np.diff(cs_c)) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(cs_c)]

        allowed_map: dict[int, tuple[int, ...]] = {}
        pass_bridges = 0
        pass_specks = 0

        for st, en in zip(starts, ends):
            cid = int(cs_c[st])
            c_slot = int(comp_slot[cid])
            ar = float(comp_area[cid])
            w_eff = float(width[cid])
            per = float(comp_perim[cid])

            # Sum perimeter per neighbor slot
            ns_slice = sn_c[st:en]
            lb_slice = lb_c[st:en]
            u_ns = np.unique(ns_slice)
            nbr_lens = [(float(lb_slice[ns_slice == s].sum()) / per, int(s)) for s in u_ns]
            nbr_lens.sort(reverse=True)

            sh1, s1 = nbr_lens[0]
            sh2, s2 = nbr_lens[1] if len(nbr_lens) > 1 else (0.0, -1)

            # Case 1: Isolated sub-nozzle speck surrounded almost entirely by 1 color
            if ar <= sp.max_speck_mm2 and w_eff <= sp.max_speck_width_mm and sh1 >= 0.85:
                # Keep bright catchlights inside dark surroundings (e.g. white penguin eye highlights)
                if c_slot in labs and s1 in labs:
                    de_pair = float(np.linalg.norm(labs[c_slot] - labs[s1]))
                    is_bright_catchlight = (labs[c_slot][0] > 85.0) and (labs[s1][0] < 25.0) and (de_pair >= sp.protect_high_contrast_de)
                    if is_bright_catchlight:
                        continue
                allowed_map[cid] = (s1,)
                pass_specks += 1
                continue

            # Case 2: Anti-aliasing bridge ribbon sandwiched between 2 dominant neighbors (s1, s2)
            if (
                ar <= sp.max_bridge_area_mm2
                and w_eff <= sp.max_bridge_width_mm
                and s2 > 0
                and sh2 >= sp.min_second_share
                and (sh1 + sh2) >= sp.min_pair_share
                and _is_plausible_bridge(c_slot, s1, s2, labs, sp)
            ):
                allowed_map[cid] = (s1, s2)
                pass_bridges += 1
                continue

            # Case 3: Triple-junction bridge crust (e.g. gold crust at a mouth corner touching peach, red, white)
            # Thin sliver touching 3+ colors whose lightness lies inside its top-3 neighbors' lightness span
            if ar <= 6.0 and w_eff <= 0.62 and len(nbr_lens) >= 3:
                top3 = [s for sh, s in nbr_lens[:3] if sh >= 0.08]
                if len(top3) >= 2 and c_slot in labs and all(s in labs for s in top3):
                    nbr_ls = [labs[s][0] for s in top3]
                    nbr_cs = [float(np.hypot(labs[s][1], labs[s][2])) for s in top3]
                    lc = labs[c_slot]
                    cc = float(np.hypot(lc[1], lc[2]))
                    # Keeps white teeth/catchlights, black pupils and vivid red lips
                    in_l = (min(nbr_ls) - sp.lightness_margin) <= lc[0] <= (max(nbr_ls) + sp.lightness_margin)
                    not_chroma_out = cc <= (max(nbr_cs) + sp.chroma_outlier_margin)
                    if in_l and not_chroma_out:
                        allowed_map[cid] = tuple(top3)
                        pass_bridges += 1
                        continue

            # Case 4: Ultra-thin sub-0.22mm sliver touching 2+ colors
            if ar <= 0.45 and w_eff <= 0.22 and len(nbr_lens) >= 2:
                if c_slot in labs:
                    nbr_ls = [labs[s][0] for _, s in nbr_lens[:2] if s in labs]
                    if len(nbr_ls) == 2 and (min(nbr_ls) - 5.0 <= labs[c_slot][0] <= max(nbr_ls) + 5.0):
                        allowed_map[cid] = (s1, s2)
                        pass_bridges += 1

        if not allowed_map:
            break

        rem_cids = np.array(list(allowed_map.keys()), dtype=np.int32)
        rem_mask = np.isin(comp, rem_cids)
        lbl_new = _reassign_faces_geodesic(mesh, lbl, rem_mask, allowed_map, comp)
        chg = int((lbl_new != lbl).sum())
        lbl = lbl_new
        total_bridges += pass_bridges
        total_specks += pass_specks
        if chg == 0:
            break

    changed = lbl != labels
    return lbl, {
        "bridges_removed": total_bridges,
        "specks_removed": total_specks,
        "changed_faces": int(changed.sum()),
        "changed_mm2": round(float(A[changed].sum()), 2),
    }


def clean_flat_bottom(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    codes: np.ndarray,
    base: int,
    z_tol_mm: float = 0.35,
    min_nz: float = -0.90,
) -> int:
    """Assign dead-flat build-plate bottom faces to `base` (eliminates AI texture gibberish on undersides)."""
    C = mesh.triangles_center
    z0 = float(mesh.vertices[:, 2].min())
    is_bot = (C[:, 2] <= z0 + z_tol_mm) & (mesh.face_normals[:, 2] <= min_nz)
    changed = is_bot & ((labels != base) | (codes != ""))
    labels[is_bot] = base
    codes[is_bot] = ""
    return int(changed.sum())


def project_clean_subtri(
    target_mesh: trimesh.Trimesh,
    ref_centers: np.ndarray,
    ref_areas: np.ndarray,
    ref_labels: np.ndarray,
    base: int,
    depth: int = 4,
    sigma_mm: float = 0.30,
    k_neighbors: int = 40,
    cap_dist_mm: float = 0.35,
    cap_slot_fn=None,
    small_feature_sigma_mm: float = 0.09,
    small_feature_ref_mask: np.ndarray | None = None,
    ref_normals: np.ndarray | None = None,
    normal_min_cos: float = 0.3,
) -> tuple[np.ndarray, dict[int, str], dict]:
    """Project cleaned high-res labels onto a target mesh using C-infinity smooth Gaussian kernel
    voting at depth-3 (64 leaves) or depth-4 (256 leaves) sub-triangle resolution.

    Eliminates discrete pixel staircases while keeping every boundary strictly 2-color clean and
    preserving tiny high-detail features (like eye catchlights) via tighter adaptive bandwidth.
    With `ref_normals`, reference faces facing away from the target face (cos < normal_min_cos) do
    not vote: across a sculpted ridge or fold the far side is within sigma in 3D, and its color
    otherwise bleeds over the crest as thin whiskers.
    """
    V = np.asarray(target_mesh.vertices, dtype=np.float64)
    F = np.asarray(target_mesh.faces, dtype=np.int32)
    n = len(F)

    tree = cKDTree(ref_centers)
    V0, V1, V2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    C = (V0 + V1 + V2) / 3.0

    # 7-point probe per triangle to detect boundary-straddling triangles
    probes = [
        C,
        0.85 * V0 + 0.075 * V1 + 0.075 * V2,
        0.075 * V0 + 0.85 * V1 + 0.075 * V2,
        0.075 * V0 + 0.075 * V1 + 0.85 * V2,
        0.5 * (V0 + V1),
        0.5 * (V1 + V2),
        0.5 * (V2 + V0),
    ]
    d_c, i_c = tree.query(C, workers=-1)
    s_c = ref_labels[i_c]
    all_same = np.ones(n, dtype=bool)
    for p in probes[1:]:
        all_same &= (ref_labels[tree.query(p, workers=-1)[1]] == s_c)

    # Add a 1-ring around boundary faces so Gaussian shifts near edges aren't clipped
    is_cap = d_c > cap_dist_mm
    bnd = (~is_cap) & (~all_same)
    adj = target_mesh.face_adjacency
    bnd_dil = bnd.copy()
    bnd_dil[adj[:, 1][bnd[adj[:, 0]]]] = True
    bnd_dil[adj[:, 0][bnd[adj[:, 1]]]] = True
    bnd_dil &= ~is_cap
    bnd_idx = np.flatnonzero(bnd_dil)

    extruder = s_c.astype(np.int16)
    if is_cap.any() and cap_slot_fn is not None:
        extruder[is_cap] = cap_slot_fn(C[is_cap], extruder[is_cap])

    face_codes: dict[int, str] = {}
    if len(bnd_idx):
        corners, fold = SP.grid(depth)
        cen = corners.mean(1)  # (4**depth, 3)
        n_leaves = len(cen)
        max_slot = int(ref_labels.max()) + 1

        # Process in chunks to keep RAM modest even at depth=4 (256 leaves/face)
        chunk = 1500
        inv_2sig2_std = 1.0 / (2.0 * sigma_mm * sigma_mm)
        inv_2sig2_sm = 1.0 / (2.0 * small_feature_sigma_mm * small_feature_sigma_mm)

        for st in range(0, len(bnd_idx), chunk):
            sub_idx = bnd_idx[st:st + chunk]
            M = len(sub_idx)
            pts = (
                cen[None, :, 0:1] * V0[sub_idx][:, None, :]
                + cen[None, :, 1:2] * V1[sub_idx][:, None, :]
                + cen[None, :, 2:3] * V2[sub_idx][:, None, :]
            ).reshape(-1, 3)  # (M * n_leaves, 3)

            dists, qi = tree.query(pts, k=k_neighbors, workers=-1)  # (P, k)
            nlabs = ref_labels[qi]  # (P, k)
            nareas = ref_areas[qi]  # (P, k)

            # Tighter sigma where any neighbor belongs to a protected tiny feature (e.g. catchlight)
            if small_feature_ref_mask is not None:
                near_small = small_feature_ref_mask[qi].any(axis=1)
                inv_2sig2 = np.where(near_small, inv_2sig2_sm, inv_2sig2_std)[:, None]
            else:
                inv_2sig2 = inv_2sig2_std

            wts = nareas * np.exp(-(dists * dists) * inv_2sig2)  # (P, k)
            if ref_normals is not None:
                tn = np.repeat(target_mesh.face_normals[sub_idx], n_leaves, axis=0)  # (P, 3)
                cos = np.einsum("pkc,pc->pk", ref_normals[qi], tn)
                wts = np.where(cos >= normal_min_cos, wts, wts * 1e-6)  # tiny, so an all-facing-away leaf still has a vote
            # Weighted votes per slot
            P_tot = len(pts)
            votes = np.zeros((P_tot, max_slot), dtype=np.float64)
            row_idx = np.repeat(np.arange(P_tot), k_neighbors)
            np.add.at(votes, (row_idx, nlabs.ravel()), wts.ravel())
            win = np.argmax(votes, axis=1).reshape(M, n_leaves)

            for k_i in range(M):
                fi = int(sub_idx[k_i])
                lv = win[k_i]
                vals, cnts = np.unique(lv, return_counts=True)
                dom_s = int(vals[int(np.argmax(cnts))])
                extruder[fi] = dom_s
                if len(vals) > 1:
                    tree_obj = fold(lv)
                    face_codes[fi] = SP.encode(tree_obj)

    return extruder, face_codes, {
        "depth": depth,
        "cap_faces": int(is_cap.sum()),
        "boundary_checked": int(len(bnd_idx)),
        "sub_triangle_faces": int(len(face_codes)),
    }


def smooth_boundaries_taubin(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    base: int,
    depth: int = 4,
    iters: int = 4,
    lam: float = 0.50,
    mu: float = -0.52,
    crease_deg: float = 35.0,
    protect_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Zero-shrinkage Taubin-smoothed continuous-field sub-triangle painting for standalone meshes."""
    lbl = np.asarray(labels, dtype=np.int32)
    n = len(lbl)
    V, F = mesh.vertices, mesh.faces
    adj = mesh.face_adjacency
    angle_deg = np.degrees(mesh.face_adjacency_angles)
    e0, e1 = adj[:, 0], adj[:, 1]

    codes = np.array(["" if int(s) == int(base) else mmu_code(int(s)) for s in lbl], dtype=object)
    diff_smooth = (lbl[e0] != lbl[e1]) & (angle_deg < crease_deg)
    if not diff_smooth.any() or depth <= 0:
        return codes, {"split_faces": 0, "depth": depth}

    cand = np.zeros(n, dtype=bool)
    cand[e0[diff_smooth]] = True
    cand[e1[diff_smooth]] = True
    if protect_mask is not None:
        cand &= ~np.asarray(protect_mask, dtype=bool)
    cand_idx = np.flatnonzero(cand)
    if not len(cand_idx):
        return codes, {"split_faces": 0, "depth": depth}

    smooth_e = angle_deg < crease_deg
    se0, se1 = e0[smooth_e], e1[smooth_e]
    region = cand.copy()
    for _ in range(max(2, iters * 2)):
        nxt = region.copy()
        nxt[se1[region[se0]]] = True
        nxt[se0[region[se1]]] = True
        region = nxt

    reg_faces = np.flatnonzero(region)
    areas = mesh.area_faces
    reg_slots = np.unique(lbl[reg_faces])
    if len(reg_slots) < 2:
        return codes, {"split_faces": 0, "depth": depth}

    loc_f = np.full(n, -1, dtype=np.int32)
    loc_f[reg_faces] = np.arange(len(reg_faces), dtype=np.int32)
    in_reg = region[se0] & region[se1]
    ru0, ru1 = loc_f[se0[in_reg]], loc_f[se1[in_reg]]
    n_reg = len(reg_faces)
    deg = np.bincount(np.r_[ru0, ru1], minlength=n_reg).astype(np.float64)
    ok = deg > 0

    F_score = np.zeros((n_reg, len(reg_slots)), dtype=np.float64)
    for k, s in enumerate(reg_slots):
        F_score[lbl[reg_faces] == s, k] = 1.0

    # Alternating Taubin (lam, mu) passes remove boundary zigzags without shrinking small islands
    for _ in range(iters):
        for step_w in (lam, mu):
            acc = np.zeros_like(F_score)
            np.add.at(acc, ru0, F_score[ru1])
            np.add.at(acc, ru1, F_score[ru0])
            lap = np.zeros_like(F_score)
            lap[ok] = (acc[ok] / deg[ok, None]) - F_score[ok]
            F_score = F_score + step_w * lap

    cand_verts = np.unique(F[cand_idx].ravel())
    v_map = np.full(len(V), -1, dtype=np.int32)
    v_map[cand_verts] = np.arange(len(cand_verts), dtype=np.int32)
    V_score = np.zeros((len(cand_verts), len(reg_slots)), dtype=np.float64)
    V_wt = np.zeros(len(cand_verts), dtype=np.float64)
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
    chunk = 4000
    for i0 in range(0, len(cand_idx), chunk):
        fs = cand_idx[i0:i0 + chunk]
        cv_scores = V_score[cand_v_loc[i0:i0 + chunk]]
        sub_scores = np.einsum("lk,bks->bls", bary, cv_scores)
        sub_slots = reg_slots[np.argmax(sub_scores, axis=2)]
        for f_id, row in zip(fs, sub_slots):
            tree_obj = fold(row)
            if isinstance(tree_obj, int):
                codes[f_id] = "" if tree_obj == int(base) else mmu_code(tree_obj)
            else:
                codes[f_id] = SP.encode(tree_obj)
                split_count += 1

    return codes, {"split_faces": split_count, "candidate_faces": int(len(cand_idx)), "depth": depth}
