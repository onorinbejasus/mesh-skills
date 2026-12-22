"""Stage 2 Paint-QA Miner: Depth-peeled occlusion, contact-zone, and AO cavity detection.

Zero-cost local CPU checks (Embreex + NumPy/SciPy) that find the exact blind spots missed by
valley-only seam heuristics (`indx/audit.py`) and standard 6-view renders:
  1. `audit_occluded_pockets`: Multi-hit Embreex depth peeling across 10 viewing directions
     exposes hidden pockets behind foreground props/limbs (e.g., a forearm behind a held staff)
     and computes a clean foreground-slab clip plane to render each pocket unobstructed.
  2. `compute_contact_zones`: Outward-normal & cone short-range BVH ray-casting finds tight
     welded contact interfaces (fingers gripping a prop, limb against torso) where paint bleeds
     across touching parts with no sharp dihedral valley.
  3. `mine_ao_pockets`: Fast hemisphere AO ray-escape pass locates deep under-chin, under-hair,
     and between-limb cavities that have color transitions or missed `base`-slot pockets.
  4. `find_sculpt_detail_zones`: Extracts front-head/face and declared feature zones so sculpted
     details (eyes, brows, mouth, logos) are always audited in Paint + Clay pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import audit as AU


@dataclass
class QAHotspot:
    rank: int
    source: str  # occluded_pocket | contact_zone | ao_cavity | seam_hotspot | sculpt_feature
    score: float
    area_mm2: float
    center: np.ndarray
    normal: np.ndarray
    cam_dir: np.ndarray
    span_mm: float
    view_label: str
    slot_pair: tuple[int, int]
    detail: str
    clip_front_dot: float | None = None  # If set, cull foreground faces with (fc · cam_dir) > clip_front_dot in crop cylinder
    faces: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "source": self.source,
            "score": round(float(self.score), 3),
            "area_mm2": round(float(self.area_mm2), 2),
            "center_mm": [round(float(x), 2) for x in self.center],
            "normal": [round(float(x), 3) for x in self.normal],
            "cam_dir": [round(float(x), 3) for x in self.cam_dir],
            "span_mm": round(float(self.span_mm), 1),
            "view_label": self.view_label,
            "slot_pair": [int(self.slot_pair[0]), int(self.slot_pair[1])],
            "detail": self.detail,
            "occluder_culled": self.clip_front_dot is not None,
            "clip_front_dot": round(float(self.clip_front_dot), 4) if self.clip_front_dot is not None else None,
        }


def _cluster_face_indices(mesh: trimesh.Trimesh, face_idx: np.ndarray) -> list[np.ndarray]:
    """Group face indices into vertex-shared connected components (fast on sparse subsets)."""
    if len(face_idx) == 0:
        return []
    f_sub = mesh.faces[face_idx]
    v_ids, inv = np.unique(f_sub, return_inverse=True)
    inv = inv.reshape(-1, 3)
    m = sparse.csr_matrix(
        (np.ones(len(face_idx) * 3, dtype=np.int8), (np.repeat(np.arange(len(face_idx)), 3), inv.ravel())),
        shape=(len(face_idx), len(v_ids)),
    )
    nc, clab = connected_components(m @ m.T, directed=False)
    order = np.argsort(clab, kind="mergesort")
    sorted_f = face_idx[order]
    sorted_c = clab[order]
    _, starts = np.unique(sorted_c, return_index=True)
    return list(np.split(sorted_f, starts[1:]))


def _seam_face_info(mesh: trimesh.Trimesh, dom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (is_seam_face bool[F], neighbor_slot int32[F])."""
    adj = mesh.face_adjacency
    seam_e = dom[adj[:, 0]] != dom[adj[:, 1]]
    seam_face = np.zeros(len(dom), dtype=bool)
    nbr_slot = np.zeros(len(dom), dtype=np.int32)
    if seam_e.any():
        sa = adj[seam_e, 0]
        sb = adj[seam_e, 1]
        seam_face[sa] = True
        seam_face[sb] = True
        nbr_slot[sa] = dom[sb]
        nbr_slot[sb] = dom[sa]
    return seam_face, nbr_slot


def _dominant_pair(fids: np.ndarray, dom: np.ndarray, nbr_slot: np.ndarray) -> tuple[int, int]:
    counts = np.bincount(dom[fids])
    s_a = int(counts.argmax())
    if len(counts) > 1:
        # Prefer second color inside the cluster itself if multi-color
        c2 = counts.copy()
        c2[s_a] = 0
        if c2.max() > 0:
            return (s_a, int(c2.argmax()))
    nb = nbr_slot[fids]
    nb = nb[(nb > 0) & (nb != s_a)]
    s_b = int(np.bincount(nb).argmax()) if len(nb) else s_a
    return (s_a, s_b)


def build_occluder_clip_mask(
    mesh: trimesh.Trimesh,
    center: np.ndarray,
    cam_dir: np.ndarray,
    span_mm: float,
    clip_front_dot: float,
) -> np.ndarray:
    """Return boolean keep-mask hiding ONLY foreground occluders inside the crop cylinder
    that lie closer to the camera than `clip_front_dot` along `cam_dir`."""
    fc = mesh.triangles_center
    cd = np.asarray(cam_dir, dtype=np.float64)
    cd = cd / (np.linalg.norm(cd) + 1e-12)
    rel = fc - center[None, :]
    along = fc @ cd
    # Distance perpendicular to camera optical axis
    rel_along = rel @ cd
    perp_sq = (rel * rel).sum(1) - rel_along * rel_along
    in_cyl = perp_sq <= (span_mm * 0.72) ** 2
    is_occluder = in_cyl & (along > clip_front_dot)
    return ~is_occluder


def audit_occluded_pockets(
    mesh: trimesh.Trimesh,
    dom: np.ndarray,
    codes: np.ndarray,
    base: int,
    *,
    res: int = 200,
    top_k: int = 8,
    min_gap_mm: float | None = None,
) -> tuple[list[QAHotspot], dict[str, Any]]:
    """Resolution-independent multi-hit Embreex depth peeling across 10 viewing directions.

    Detects color transitions directly on the 2D depth-peeled layers (L >= 1) so sparse ray hits
    on 1.5M+ triangle meshes never fragment into isolated faces. Keeps each view's exact peeling
    `cam_dir` and foreground occluder depth plane so `_render_sub_ortho` can cleanly strip the
    blocking prop (e.g., green staff in front of tan forearm).
    """
    areas = mesh.area_faces
    centers = mesh.triangles_center
    normals = mesh.face_normals
    lo, hi = mesh.bounds
    height_mm = float(hi[2] - lo[2])
    scale = max(0.5, height_mm / 80.0)
    if min_gap_mm is None:
        min_gap_mm = 0.45 * scale

    ctr_all = 0.5 * (lo + hi)
    span_all = float(np.max(hi - lo) * 1.12)
    px_mm = span_all / float(res)

    # 8 azimuth directions + 2 elevation angles (under-chin/limb upward, collar downward)
    view_dirs = [
        np.array([0.0, -1.0, 0.06]),
        np.array([0.0, 1.0, 0.06]),
        np.array([1.0, 0.0, 0.06]),
        np.array([-1.0, 0.0, 0.06]),
        np.array([0.707, -0.707, 0.08]),
        np.array([-0.707, -0.707, 0.08]),
        np.array([0.707, 0.707, 0.08]),
        np.array([-0.707, 0.707, 0.08]),
        np.array([0.0, -0.88, -0.47]),  # upward under-chin / under-arm
        np.array([0.0, -0.80, 0.60]),   # downward shoulder / collar
    ]

    raw_spots: list[QAHotspot] = []
    total_occ_pixels = 0
    seen_occ_faces: set[int] = set()

    for vdir in view_dirs:
        peel = AU.trace_multi_hit_ortho(
            mesh, ctr_all, span_all, vdir, res=res, max_front_layers=3, max_steps=6
        )
        f_layers = peel["faces"]    # (L, res, res)
        d_layers = peel["depths"]   # (L, res, res)
        p_layers = peel["points"]   # (L, res, res, 3)
        cd = peel["cam_dir"]

        f0 = f_layers[0]
        d0 = d_layers[0]

        for L in range(1, f_layers.shape[0]):
            fL = f_layers[L]
            dL = d_layers[L]
            pL = p_layers[L]
            valid = (f0 >= 0) & (fL >= 0) & (fL != f0) & np.isfinite(d0) & np.isfinite(dL)
            gap = np.zeros_like(d0)
            if valid.any():
                gap[valid] = dL[valid] - d0[valid]
            occ = valid & (gap >= min_gap_mm)
            if int(occ.sum()) < 8:
                continue

            total_occ_pixels += int(occ.sum())
            seen_occ_faces.update(int(x) for x in np.unique(fL[occ]))

            # Per-pixel slot on this peeled layer (0 where not occluded)
            sL = np.where(occ, dom[np.maximum(fL, 0)], 0)

            # Find 2D pixel edges on the occluded surface where color changes smoothly across the same surface
            max_step_3d = max(2.8 * px_mm, 2.5 * scale)
            seam_pix = np.zeros((res, res), dtype=bool)
            # Horizontal neighbors
            h_ok = occ[:, :-1] & occ[:, 1:] & (sL[:, :-1] != sL[:, 1:])
            if h_ok.any():
                h_dist = np.linalg.norm(pL[:, :-1] - pL[:, 1:], axis=2)
                h_hit = h_ok & (h_dist <= max_step_3d)
                seam_pix[:, :-1] |= h_hit
                seam_pix[:, 1:] |= h_hit
            # Vertical neighbors
            v_ok = occ[:-1, :] & occ[1:, :] & (sL[:-1, :] != sL[1:, :])
            if v_ok.any():
                v_dist = np.linalg.norm(pL[:-1, :] - pL[1:, :], axis=2)
                v_hit = v_ok & (v_dist <= max_step_3d)
                seam_pix[:-1, :] |= v_hit
                seam_pix[1:, :] |= v_hit

            if int(seam_pix.sum()) < 4:
                continue

            # Cluster occluded seam pixels spatially in 3D (radius = 3.5 * px_mm)
            ys, xs = np.nonzero(seam_pix)
            pts = pL[ys, xs].astype(np.float64)
            fids_pix = fL[ys, xs]
            fg_pix = f0[ys, xs]
            gap_pix = gap[ys, xs]

            p_tree = cKDTree(pts)
            pairs = p_tree.query_pairs(r=max(3.5 * px_mm, 3.5 * scale), output_type="ndarray")
            if len(pairs):
                g = sparse.coo_matrix(
                    (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                    shape=(len(pts), len(pts)),
                )
                n_cl, clab = connected_components(g, directed=False)
            else:
                n_cl = len(pts)
                clab = np.arange(len(pts), dtype=np.int32)

            for cl in range(n_cl):
                m = clab == cl
                n_px = int(m.sum())
                if n_px < 4:
                    continue
                cl_pts = pts[m]
                cl_fids = np.unique(fids_pix[m])
                cl_slots = dom[fids_pix[m]]
                u_slots, u_cnts = np.unique(cl_slots, return_counts=True)
                if len(u_slots) < 2:
                    continue
                order = np.argsort(-u_cnts)
                s_a, s_b = int(u_slots[order[0]]), int(u_slots[order[1]])

                ctr = cl_pts.mean(0)
                nrm = normals[cl_fids].mean(0)
                nlen = float(np.linalg.norm(nrm))
                nrm = nrm / nlen if nlen > 1e-8 else cd

                med_gap = float(np.median(gap_pix[m]))
                # Prefer close-range prop occlusion (gap 1..22 mm, like staff-over-forearm) over through-body peeling
                if med_gap > 38.0 * scale:
                    continue
                close_prop_boost = 1.6 if (0.5 * scale <= med_gap <= 18.0 * scale) else 0.75

                # Foreground occluder slot sitting right in front of this pocket
                fg_slots = dom[fg_pix[m]]
                fg_dom = int(np.bincount(fg_slots).argmax()) if len(fg_slots) else 0
                fg_match_boost = 1.25 if (fg_dom > 0 and fg_dom in (s_a, s_b)) else 1.0

                # Approximate occluded seam area in mm² from pixel count & pixel size
                approx_mm2 = float(n_px * (px_mm ** 2))
                extent_mm = float(np.ptp(cl_pts, axis=0).max())
                # Clean foreground clip plane strictly in front of the peeled surface along THIS view's cd
                pocket_front = float(np.percentile(cl_pts @ cd, 96))
                clip_front_dot = pocket_front + max(0.8 * scale, min(2.2 * scale, med_gap * 0.32))

                score = float(np.sqrt(max(approx_mm2, 0.5)) * (1.0 + 0.08 * min(n_px, 40)) * close_prop_boost * fg_match_boost)
                span = max(18.0 * scale, min(36.0 * scale, extent_mm * 2.2 + 12.0 * scale))
                vlab = AU._view_label(cd)
                detail = (
                    f"Occluded pocket behind T{fg_dom} (gap ~{med_gap:.1f}mm, {n_px} seam px): "
                    f"T{s_a}<->T{s_b}"
                )
                raw_spots.append(
                    QAHotspot(
                        rank=0,
                        source="occluded_pocket",
                        score=score,
                        area_mm2=approx_mm2,
                        center=ctr,
                        normal=nrm,
                        cam_dir=cd.copy(),
                        span_mm=span,
                        view_label=vlab,
                        slot_pair=(s_a, s_b),
                        detail=detail,
                        clip_front_dot=clip_front_dot,
                        faces=cl_fids,
                    )
                )

    raw_spots.sort(key=lambda h: -h.score)
    kept: list[QAHotspot] = []
    min_sep = 9.0 * scale
    for h in raw_spots:
        if any(np.linalg.norm(h.center - k.center) < min_sep for k in kept):
            continue
        h.rank = len(kept) + 1
        kept.append(h)
        if len(kept) >= top_k:
            break

    occ_mm2 = float(areas[list(seen_occ_faces)].sum()) if seen_occ_faces else 0.0
    return kept, {
        "occluded_faces": len(seen_occ_faces),
        "occluded_pixels": total_occ_pixels,
        "occluded_mm2": round(occ_mm2, 1),
        "clusters": len(raw_spots),
        "reported": len(kept),
    }


def compute_contact_zones(
    mesh: trimesh.Trimesh,
    dom: np.ndarray,
    codes: np.ndarray,
    base: int,
    *,
    max_gap_mm: float | None = None,
    top_k: int = 8,
    max_sample_faces: int = 36000,
) -> tuple[list[QAHotspot], dict[str, Any]]:
    """Detect welded contact-zone interfaces (fingers on prop, arm against torso, under chin)
    by casting outward-normal + cone short-range Embreex rays from seam neighborhoods.

    Any outward normal ray that hits another face within `max_gap_mm` with facing normals
    (`n_a · n_b < 0.35`) marks a tight facing gap between distinct body/prop parts—even with
    zero sharp mesh valley.
    """
    n_faces = len(dom)
    areas = mesh.area_faces
    centers = mesh.triangles_center
    normals = mesh.face_normals
    lo, hi = mesh.bounds
    height_mm = float(hi[2] - lo[2])
    scale = max(0.5, height_mm / 80.0)
    if max_gap_mm is None:
        max_gap_mm = 2.0 * scale

    seam_face, nbr_slot = _seam_face_info(mesh, dom)
    # Include 2-ring band around seams so slightly offset bleeds (e.g. green on knuckles) are sampled
    adj = mesh.face_adjacency
    band = seam_face.copy()
    for _ in range(2):
        hit = band[adj[:, 0]] | band[adj[:, 1]]
        band[adj[hit, 0]] = True
        band[adj[hit, 1]] = True

    cand_idx = np.flatnonzero(band)
    if len(cand_idx) == 0:
        return [], {"sampled_faces": 0, "contact_faces": 0, "clusters": 0}
    if len(cand_idx) > max_sample_faces:
        # Deterministic stratified stride sample
        step = len(cand_idx) / max_sample_faces
        cand_idx = cand_idx[np.floor(np.arange(max_sample_faces) * step).astype(np.int64)]

    # Build 5 outward ray directions per sampled face: normal + 4 rays tilted 28 deg
    fn = normals[cand_idx]
    fc = centers[cand_idx]
    ref = np.where(np.abs(fn[:, 2:3]) < 0.85, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    t1 = np.cross(ref, fn)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(fn, t1)
    ct, st = float(np.cos(np.radians(28.0))), float(np.sin(np.radians(28.0)))
    ray_sets = [
        fn,
        ct * fn + st * t1,
        ct * fn - st * t1,
        ct * fn + st * t2,
        ct * fn - st * t2,
    ]

    eps = 0.05 * scale
    contact_hit = np.zeros(len(cand_idx), dtype=bool)
    contact_cross_color = np.zeros(len(cand_idx), dtype=bool)
    contact_min_dist = np.full(len(cand_idx), np.inf, dtype=np.float32)
    contact_other_slot = np.zeros(len(cand_idx), dtype=np.int32)

    for rdir in ray_sets:
        origs = fc + eps * fn
        hit_tri = mesh.ray.intersects_first(origs, rdir)
        ok = (hit_tri >= 0) & (hit_tri != cand_idx)
        if not ok.any():
            continue
        pos = np.flatnonzero(ok)
        fi_a = cand_idx[pos]
        fi_b = hit_tri[pos]
        # Exact distance to hit triangle centroid/plane
        v0 = mesh.vertices[mesh.faces[fi_b, 0]]
        nb = normals[fi_b]
        denom = (nb * rdir[pos]).sum(1)
        safe = np.abs(denom) > 1e-6
        t_dist = np.where(safe, ((v0 - origs[pos]) * nb).sum(1) / np.where(safe, denom, 1.0), np.inf)
        # Facing or angled contact surfaces (not coplanar neighbors)
        ndot = (fn[pos] * nb).sum(1)
        valid = (t_dist >= 0.04 * scale) & (t_dist <= max_gap_mm) & (ndot < 0.35)
        if not valid.any():
            continue
        vp = pos[valid]
        vb = fi_b[valid]
        vd = t_dist[valid].astype(np.float32)
        contact_hit[vp] = True
        closer = vd < contact_min_dist[vp]
        contact_min_dist[vp] = np.where(closer, vd, contact_min_dist[vp])
        contact_other_slot[vp] = np.where(closer, dom[vb], contact_other_slot[vp])
        # Direct cross-part bleed signal: either opposite face has a different slot, OR
        # seam neighbor slot on `fi_a` matches the facing part's slot `dom[fi_b]`!
        cross = (dom[cand_idx[vp]] != dom[vb]) | (nbr_slot[cand_idx[vp]] == dom[vb])
        contact_cross_color[vp] |= cross

    if not contact_hit.any():
        return [], {"sampled_faces": len(cand_idx), "contact_faces": 0, "clusters": 0}

    hit_faces = cand_idx[contact_hit]
    # Expand 1 face-ring around hit_faces to merge nearby sampled contact seams cleanly
    hit_mask = np.zeros(n_faces, dtype=bool)
    hit_mask[hit_faces] = True
    e_h = hit_mask[adj[:, 0]] | hit_mask[adj[:, 1]]
    hit_mask[adj[e_h, 0]] = True
    hit_mask[adj[e_h, 1]] = True
    # Keep only seam-band faces in the expanded cluster so we don't swallow whole limbs
    hit_mask &= band

    cross_lookup = np.zeros(n_faces, dtype=bool)
    cross_lookup[cand_idx[contact_cross_color]] = True
    gap_lookup = np.full(n_faces, np.nan, dtype=np.float32)
    gap_lookup[hit_faces] = contact_min_dist[contact_hit]
    mid_xy = 0.5 * (lo[:2] + hi[:2])

    clusters = _cluster_face_indices(mesh, np.flatnonzero(hit_mask))
    raw_spots: list[QAHotspot] = []
    min_area = 0.12 * (scale ** 2)

    for fids in clusters:
        a_f = areas[fids]
        tot_a = float(a_f.sum())
        if tot_a < min_area:
            continue
        ctr = (centers[fids] * a_f[:, None]).sum(0) / tot_a
        nrm = (normals[fids] * a_f[:, None]).sum(0)
        nlen = float(np.linalg.norm(nrm))
        # Prefer outward radial view blended with surface normal so opposing contact pairs
        # never invert the camera behind the torso
        rad_out = np.array([ctr[0] - mid_xy[0], ctr[1] - mid_xy[1], 0.08 * scale], dtype=np.float64)
        rlen = float(np.linalg.norm(rad_out))
        rad_out = rad_out / rlen if rlen > 1e-6 else np.array([0.0, -1.0, 0.0])
        if nlen > 1e-8:
            nrm = nrm / nlen
            if float(nrm @ rad_out) < -0.2:
                nrm = 0.5 * nrm + 0.5 * rad_out
                nrm /= np.linalg.norm(nrm) + 1e-12
        else:
            nrm = rad_out

        cam_dir, clear_d = AU._pick_clear_cam(mesh, ctr, nrm)
        clip_front_dot = None
        if clear_d < 35.0:
            # Contact sits behind a foreground prop/limb; cull foreground along cam_dir
            clip_front_dot = float(np.percentile(centers[fids] @ cam_dir, 95)) + 1.2 * scale

        s_a, s_b = _dominant_pair(fids, dom, nbr_slot)
        frac_cross = float(cross_lookup[fids].mean())
        g_vals = gap_lookup[fids]
        g_vals = g_vals[np.isfinite(g_vals)]
        med_gap = float(np.median(g_vals)) if len(g_vals) else float(max_gap_mm)
        # Tight gaps (< 1.2 mm) with cross-part color transitions get top score
        tight_boost = 1.6 if med_gap <= 1.2 * scale else 1.1
        eff_a = min(tot_a, 24.0 * (scale ** 2))
        score = float(np.sqrt(eff_a) * tight_boost * (0.7 + 1.8 * frac_cross))
        span = max(14.0 * scale, min(28.0 * scale, float(np.sqrt(tot_a) * 5.0)))
        vlab = AU._view_label(cam_dir)
        detail = (
            f"Contact-zone interface (gap ~{med_gap:.2f}mm): "
            f"T{s_a}<->T{s_b} across {tot_a:.2f} mm²"
        )
        raw_spots.append(
            QAHotspot(
                rank=0,
                source="contact_zone",
                score=score,
                area_mm2=tot_a,
                center=ctr,
                normal=nrm,
                cam_dir=cam_dir,
                span_mm=span,
                view_label=vlab,
                slot_pair=(s_a, s_b),
                detail=detail,
                clip_front_dot=clip_front_dot,
                faces=fids,
            )
        )

    raw_spots.sort(key=lambda h: -h.score)
    kept: list[QAHotspot] = []
    min_sep = 8.5 * scale
    for h in raw_spots:
        if any(np.linalg.norm(h.center - k.center) < min_sep for k in kept):
            continue
        h.rank = len(kept) + 1
        kept.append(h)
        if len(kept) >= top_k:
            break

    return kept, {
        "sampled_faces": int(len(cand_idx)),
        "contact_faces": int(len(hit_faces)),
        "clusters": len(raw_spots),
        "reported": len(kept),
    }


def mine_ao_pockets(
    mesh: trimesh.Trimesh,
    dom: np.ndarray,
    base: int,
    *,
    ao_thresh: float = 0.34,
    n_samples: int = 16000,
    n_dirs: int = 12,
    top_k: int = 6,
) -> tuple[list[QAHotspot], dict[str, Any]]:
    """Fast Fibonacci-hemisphere AO ray-escape pass to locate hidden cavities (under chin,
    under collar/hair, armpits, undersides) with color bleeds or missed `base`-slot pockets."""
    n_faces = len(dom)
    areas = mesh.area_faces
    centers = mesh.triangles_center
    normals = mesh.face_normals
    lo, hi = mesh.bounds
    height_mm = float(hi[2] - lo[2])
    scale = max(0.5, height_mm / 80.0)
    escape_mm = 16.0 * scale

    seam_face, nbr_slot = _seam_face_info(mesh, dom)
    # Exclude flat Z=0 bottom (already handled by clean_flat_bottom & 6-view bottom)
    above_base = centers[:, 2] > (lo[2] + 0.6 * scale)
    pool = np.flatnonzero(above_base)
    if len(pool) == 0:
        return [], {"sampled_faces": 0, "deep_ao_faces": 0, "reported": 0}

    # Stratified sample: half from seam/downward faces, half uniform across the body
    priority = np.flatnonzero(above_base & (seam_face | (normals[:, 2] < -0.18)))
    rng = np.random.default_rng(42)
    n_pri = min(len(priority), n_samples // 2)
    n_uni = min(len(pool), n_samples - n_pri)
    sel_parts = []
    if n_pri > 0:
        sel_parts.append(rng.choice(priority, size=n_pri, replace=False))
    if n_uni > 0:
        sel_parts.append(rng.choice(pool, size=n_uni, replace=False))
    sample_idx = np.unique(np.concatenate(sel_parts))

    fn = normals[sample_idx]
    fc = centers[sample_idx]
    ref = np.where(np.abs(fn[:, 2:3]) < 0.85, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    t1 = np.cross(ref, fn)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(fn, t1)

    # Precompute n_dirs Fibonacci hemisphere local directions (cos_th >= 0.15)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    k_arr = np.arange(n_dirs, dtype=np.float64)
    z_loc = 0.15 + 0.82 * (k_arr + 0.5) / n_dirs
    r_loc = np.sqrt(np.maximum(0.0, 1.0 - z_loc * z_loc))
    phi = golden * k_arr

    escaped = np.zeros(len(sample_idx), dtype=np.int32)
    eps = 0.08 * scale
    origs = fc + eps * fn

    for zl, rl, ph in zip(z_loc, r_loc, phi):
        rdir = zl * fn + (rl * np.cos(ph)) * t1 + (rl * np.sin(ph)) * t2
        hit_tri = mesh.ray.intersects_first(origs, rdir)
        no_hit = hit_tri < 0
        escaped += no_hit.astype(np.int32)
        hit_pos = np.flatnonzero(~no_hit)
        if len(hit_pos):
            fi_b = hit_tri[hit_pos]
            v0 = mesh.vertices[mesh.faces[fi_b, 0]]
            nb = normals[fi_b]
            denom = (nb * rdir[hit_pos]).sum(1)
            safe = np.abs(denom) > 1e-6
            td = np.where(safe, ((v0 - origs[hit_pos]) * nb).sum(1) / np.where(safe, denom, 1.0), escape_mm + 1.0)
            escaped[hit_pos] += (td > escape_mm).astype(np.int32)

    ao = escaped.astype(np.float32) / float(n_dirs)
    deep_m = ao < ao_thresh
    if not deep_m.any():
        return [], {"sampled_faces": int(len(sample_idx)), "deep_ao_faces": 0, "reported": 0}

    # Flag deep-AO faces that either have a seam OR are stuck on `base` while open neighbors are non-base
    open_m = ao > 0.55
    base_mismatch = np.zeros(len(sample_idx), dtype=bool)
    deep_pos = np.flatnonzero(deep_m)
    if open_m.any():
        open_pos = np.flatnonzero(open_m)
        tree = cKDTree(fc[open_pos])
        dists, nbrs = tree.query(fc[deep_pos], k=min(8, len(open_pos)), distance_upper_bound=8.0 * scale)
        if dists.ndim == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]
        open_slots = dom[sample_idx[open_pos]]
        for idx_i, dp in enumerate(deep_pos):
            if dom[sample_idx[dp]] != base:
                continue
            ok_k = (dists[idx_i] < 8.0 * scale) & (nbrs[idx_i] < len(open_pos))
            if ok_k.sum() >= 3:
                nb_s = open_slots[nbrs[idx_i, ok_k]]
                if float((nb_s != base).mean()) >= 0.70:
                    base_mismatch[dp] = True

    flagged_pos = np.flatnonzero(deep_m & (seam_face[sample_idx] | base_mismatch))
    if len(flagged_pos) == 0:
        return [], {
            "sampled_faces": int(len(sample_idx)),
            "deep_ao_faces": int(deep_m.sum()),
            "reported": 0,
        }

    # Cluster spatially (radius 4.5 * scale mm) since samples are sparse across the mesh
    pts = fc[flagged_pos]
    p_tree = cKDTree(pts)
    pairs = p_tree.query_pairs(r=4.5 * scale, output_type="ndarray")
    if len(pairs):
        g = sparse.coo_matrix(
            (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
            shape=(len(pts), len(pts)),
        )
        n_cl, clab = connected_components(g, directed=False)
    else:
        n_cl = len(pts)
        clab = np.arange(len(pts), dtype=np.int32)

    raw_spots: list[QAHotspot] = []
    for cl in range(n_cl):
        m = clab == cl
        if int(m.sum()) < 3:
            continue
        pos_cl = flagged_pos[m]
        fids = sample_idx[pos_cl]
        a_f = areas[fids]
        tot_a = float(a_f.sum())
        ctr = (centers[fids] * a_f[:, None]).sum(0) / max(tot_a, 1e-12)
        nrm = (normals[fids] * a_f[:, None]).sum(0)
        nlen = float(np.linalg.norm(nrm))
        nrm = nrm / nlen if nlen > 1e-8 else np.array([0.0, -1.0, 0.0])

        cam_dir, _ = AU._pick_clear_cam(mesh, ctr, nrm)
        s_a, s_b = _dominant_pair(fids, dom, nbr_slot)
        mean_ao = float(ao[pos_cl].mean())
        bm_frac = float(base_mismatch[pos_cl].mean())
        score = float(len(fids) * (1.0 - mean_ao) * (1.0 + 1.5 * bm_frac))
        span = max(18.0 * scale, min(32.0 * scale, float(np.ptp(centers[fids], axis=0).max() * 2.5 + 10.0 * scale)))
        vlab = AU._view_label(nrm)
        kind_s = f"possible unpainted T{base} cavity" if bm_frac >= 0.4 else f"deep-AO T{s_a}<->T{s_b} transition"
        detail = f"AO={mean_ao:.2f} cavity ({len(fids)} samples): {kind_s}"
        raw_spots.append(
            QAHotspot(
                rank=0,
                source="ao_cavity",
                score=score,
                area_mm2=tot_a,
                center=ctr,
                normal=nrm,
                cam_dir=cam_dir,
                span_mm=span,
                view_label=vlab,
                slot_pair=(s_a, s_b),
                detail=detail,
                clip_front_dot=None,
                faces=fids,
            )
        )

    raw_spots.sort(key=lambda h: -h.score)
    kept: list[QAHotspot] = []
    min_sep = 11.0 * scale
    for h in raw_spots:
        if any(np.linalg.norm(h.center - k.center) < min_sep for k in kept):
            continue
        h.rank = len(kept) + 1
        kept.append(h)
        if len(kept) >= top_k:
            break

    return kept, {
        "sampled_faces": int(len(sample_idx)),
        "deep_ao_faces": int(deep_m.sum()),
        "clusters": len(raw_spots),
        "reported": len(kept),
    }


def find_sculpt_detail_zones(
    mesh: trimesh.Trimesh,
    dom: np.ndarray,
    *,
    feature_faces: dict[str, np.ndarray] | None = None,
) -> list[QAHotspot]:
    """Return dedicated macro inspection zones for sculpted face/feature details so eyes,
    brows, mouths, and declared features are always inspected in Paint + Clay pairs."""
    lo, hi = mesh.bounds
    ext = hi - lo
    scale = max(0.5, float(ext[2]) / 80.0)
    centers = mesh.triangles_center
    normals = mesh.face_normals
    areas = mesh.area_faces
    out: list[QAHotspot] = []

    if feature_faces:
        for name, fids in list(feature_faces.items())[:4]:
            fids = np.asarray(fids, dtype=np.int64)
            if len(fids) == 0:
                continue
            a_f = areas[fids]
            tot_a = float(a_f.sum())
            ctr = (centers[fids] * a_f[:, None]).sum(0) / max(tot_a, 1e-12)
            nrm = (normals[fids] * a_f[:, None]).sum(0)
            nlen = float(np.linalg.norm(nrm))
            nrm = nrm / nlen if nlen > 1e-8 else np.array([0.0, -1.0, 0.0])
            cam_dir, _ = AU._pick_clear_cam(mesh, ctr, nrm)
            span = max(14.0 * scale, min(28.0 * scale, float(np.ptp(centers[fids], axis=0).max() * 2.2 + 6.0 * scale)))
            s_a = int(np.bincount(dom[fids]).argmax())
            out.append(
                QAHotspot(
                    rank=len(out) + 1,
                    source="sculpt_feature",
                    score=100.0,
                    area_mm2=tot_a,
                    center=ctr,
                    normal=nrm,
                    cam_dir=cam_dir,
                    span_mm=span,
                    view_label=AU._view_label(nrm),
                    slot_pair=(s_a, s_a),
                    detail=f"Declared sculpted feature: {name}",
                    clip_front_dot=None,
                    faces=fids,
                )
            )
        if out:
            return out

    # Auto face/head macro zone: upper front-facing region (Z in 62%..92%, ny < -0.35)
    head_m = (
        (centers[:, 2] >= lo[2] + 0.62 * ext[2])
        & (centers[:, 2] <= lo[2] + 0.92 * ext[2])
        & (normals[:, 1] < -0.35)
    )
    if head_m.any():
        h_idx = np.flatnonzero(head_m)
        a_f = areas[h_idx]
        ctr = (centers[h_idx] * a_f[:, None]).sum(0) / max(float(a_f.sum()), 1e-12)
        span = float(max(22.0 * scale, min(42.0 * scale, ext[0] * 0.62)))
        s_a = int(np.bincount(dom[h_idx]).argmax())
        out.append(
            QAHotspot(
                rank=1,
                source="sculpt_feature",
                score=100.0,
                area_mm2=float(a_f.sum()),
                center=ctr,
                normal=np.array([0.0, -1.0, 0.0]),
                cam_dir=np.array([0.0, -1.0, 0.04]),
                span_mm=span,
                view_label="Front",
                slot_pair=(s_a, s_a),
                detail="Auto upper-front head/face macro check",
                clip_front_dot=None,
                faces=None,
            )
        )
    return out


def mine_qa_candidates(
    mesh: trimesh.Trimesh,
    codes: np.ndarray,
    base: int,
    *,
    stage1_hotspots: list[AU.Hotspot] | None = None,
    feature_faces: dict[str, np.ndarray] | None = None,
    max_tiles: int = 16,
    peel_res: int = 180,
) -> tuple[list[QAHotspot], dict[str, Any]]:
    """Run all Stage 2 miners and merge with Stage 1 hotspots & sculpted features into a
    deduplicated, balanced list of up to `max_tiles` QA macro inspection targets."""
    dom = AU._dominant_slots(codes, base)
    lo, hi = mesh.bounds
    scale = max(0.5, float(hi[2] - lo[2]) / 80.0)

    occ_spots, occ_stats = audit_occluded_pockets(mesh, dom, codes, base, res=peel_res, top_k=8)
    ct_spots, ct_stats = compute_contact_zones(mesh, dom, codes, base, top_k=8)
    ao_spots, ao_stats = mine_ao_pockets(mesh, dom, base, top_k=6)
    feat_spots = find_sculpt_detail_zones(mesh, dom, feature_faces=feature_faces)

    # Convert top Stage 1 seam hotspots into QAHotspot format
    s1_spots: list[QAHotspot] = []
    for h in (stage1_hotspots or [])[:6]:
        cam_d, _ = AU._pick_clear_cam(mesh, h.center, h.normal)
        span = max(14.0 * scale, min(28.0 * scale, float(np.sqrt(h.area_mm2) * 5.0)))
        s1_spots.append(
            QAHotspot(
                rank=0,
                source="seam_hotspot",
                score=h.score,
                area_mm2=h.area_mm2,
                center=h.center,
                normal=h.normal,
                cam_dir=cam_d,
                span_mm=span,
                view_label=h.view_label,
                slot_pair=h.slot_pair,
                detail=f"Stage 1 {h.kind}: T{h.slot_pair[0]}<->T{h.slot_pair[1]} ({h.area_mm2:.2f} mm²)",
                clip_front_dot=None,
                faces=h.faces,
            )
        )

    # Balanced selection so every blind spot category gets guaranteed slots in the 4x4 sheet:
    # 1. Sculpted face/features (1-2 slots)
    # 2. Occluded pockets (up to 5 slots)
    # 3. Contact zones (up to 5 slots)
    # 4. AO cavities (up to 3 slots)
    # 5. Stage 1 hotspots (fill remaining up to max_tiles)
    selected: list[QAHotspot] = []
    min_sep = 8.0 * scale

    def _add_from(pool: list[QAHotspot], limit: int) -> None:
        added = 0
        for h in pool:
            if len(selected) >= max_tiles or added >= limit:
                break
            # Allow an occluder-culled view even if a non-culled spot is nearby (different visibility!)
            if any(
                np.linalg.norm(h.center - s.center) < min_sep
                and (h.clip_front_dot is None) == (s.clip_front_dot is None)
                for s in selected
            ):
                continue
            selected.append(h)
            added += 1

    _add_from(feat_spots, 2)
    _add_from(occ_spots, 5)
    _add_from(ct_spots, 5)
    _add_from(ao_spots, 3)
    _add_from(s1_spots, max_tiles)
    # Top up remaining slots from overflow pools if any category had fewer hits
    _add_from(occ_spots, max_tiles)
    _add_from(ct_spots, max_tiles)
    _add_from(ao_spots, max_tiles)

    for i, h in enumerate(selected, 1):
        h.rank = i

    stats = {
        "occluded_pockets": occ_stats,
        "contact_zones": ct_stats,
        "ao_cavities": ao_stats,
        "sculpt_features": len(feat_spots),
        "stage1_hotspots": len(s1_spots),
        "selected_tiles": len(selected),
    }
    return selected, stats
