"""Crease-aware paint cleanup: let the sculpt decide where color boundaries go.

Why: Meshy's texture is the only color evidence, and it is pixelated (ragged eye outlines), shaded
(highlights and shadows quantize to a neighboring filament: peach blotches on a tan blanket, a white
line on a green neckline) and offset from the sculpt (painted eyes smaller than their sockets). The
geometry is cleaner line art: eye sockets, lash ridges, mouths, necklines and cuffs are sculpted as
grooves and ridges.

Sculpted lines vary in strength by 10x (an eye socket reads |H| ~ 2 rad/mm, a neckline ~ 0.3), so a
line is measured against its surroundings: `sculpt_lines` gives each face a z-score of its mean
curvature against a `line_radius_mm` neighborhood (|H - local mean| / local spread).

Two steps (one energy cannot do both: a boundary-length penalty strong enough to erase 1.5 mm blobs
also erases every real stripe narrower than ~1.6 mm, the isoperimetric limit):
1. merge_shading_blotches: a piece is shading, not a feature, when it is small, sits inside one
   color, differs from it by less than a highlight/shadow would (|dL*| < 35), and its outline does
   not follow the sculpt. It takes the enclosing color.
2. clean_regions: relabel faces near boundaries by minimizing, with alpha-expansion graph cuts,
       sum_faces  w_data * area * confidence * [label changed]
     + sum_edges  w_boundary * length * g(line strength) * [labels differ]
   confidence grows with distance from the incoming boundary (full at `confidence_mm`) and is cut to
   `sculpt_trust` within `sculpt_reach_mm` of a sculpted line (the texture's edge there is a
   pixelated guess at the line); g is 1 on smooth surface and `crease_floor` on strong lines.
   * a boundary within ~sculpt_reach_mm of a sculpted line moves onto it;
   * ribbons narrower than ~confidence_mm + 2 w_boundary / w_data (~0.6 mm) are absorbed:
     highlight lines, blend fringes, sub-nozzle slivers; wider stripes stay;
   * staircase wobble shortens, since every extra mm of boundary costs.
3. remove_thin: what is still narrower than the nozzle (min_width_mm) cannot print at all, sculpted or
   not (a 0.3 mm highlight line lying in a neckline groove costs the graph cut almost nothing to keep).
   It is repainted from the wider regions around it.
Small high-contrast pieces enclosed by one color (catchlights, pupils, buttons) are protected: their
core is fixed so they cannot vanish, their outline may still smooth. Faces the caller fixes (the
user's hand paint) never change.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .labeling import _alpha_expansion
from .sculpt import mean_curvature_field


@dataclass
class RegionSpec:
    curvature_radius_mm: float = 0.4   # mean-curvature scale (smooths triangle noise)
    line_radius_mm: float = 1.5        # neighborhood a line is compared against
    line_z: float = 2.5                # z-score above which a face is on a sculpted line
    line_s0: float = 2.0               # z-score where a boundary costs 1/e of a flat one
    crease_floor: float = 0.05         # cheapest boundary, relative to flat
    w_boundary: float = 1.0            # cost per mm of boundary on smooth surface
    w_data: float = 6.0                # cost per mm^2 of relabeling at full confidence
    confidence_mm: float = 0.3         # distance from the incoming boundary where confidence is full
    sculpt_reach_mm: float = 0.6       # texture edges this close to a sculpted line are not trusted...
    sculpt_trust: float = 0.2          # ...their confidence is scaled by this
    band_mm: float = 1.6               # only faces this close to a boundary may change
    iterations: int = 2
    protect_delta_l: float = 45.0      # protected: L* contrast with the enclosing color at least this,
    protect_max_mm2: float = 12.0      # smaller than this,
    protect_border_share: float = 0.8  # and enclosed by one color
    protect_core_mm: float = 0.15      # protected faces at least this deep inside the piece are fixed
    min_width_mm: float = 0.4          # remove_thin: narrower than the nozzle cannot print
    blotch_max_mm2: float = 12.0       # shading blotch: smaller than this,
    blotch_border_share: float = 0.75  # inside one color,
    blotch_max_delta_l: float = 35.0   # within a highlight/shadow of it,
    blotch_max_crease: float = 0.35    # and its outline mostly off the sculpt


def components(mesh: trimesh.Trimesh, labels: np.ndarray) -> tuple[int, np.ndarray]:
    a, b = mesh.face_adjacency.T
    same = labels[a] == labels[b]
    n = len(labels)
    return connected_components(sparse.coo_matrix((np.ones(int(same.sum())), (a[same], b[same])), shape=(n, n)),
                                directed=False)


def _edge_lengths(mesh: trimesh.Trimesh) -> np.ndarray:
    ev = mesh.face_adjacency_edges
    return np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1)


def _diffuse(mesh: trimesh.Trimesh, x: np.ndarray, radius_mm: float) -> np.ndarray:
    """Area-weighted face-neighbor averaging, enough steps to reach ~radius_mm."""
    adj, areas = mesh.face_adjacency, np.maximum(mesh.area_faces, 1e-12)
    n = len(areas)
    M = sparse.coo_matrix((np.r_[areas[adj[:, 1]], areas[adj[:, 0]]], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                          shape=(n, n)).tocsr() + sparse.diags(areas, format="csr")
    W = sparse.diags(1.0 / np.asarray(M.sum(1)).ravel()) @ M
    h = float(np.median(_edge_lengths(mesh)))
    for _ in range(max(1, int(round(1.5 * (radius_mm / max(h, 0.02)) ** 2)))):
        x = W @ x
    return x


def sculpt_lines(mesh: trimesh.Trimesh, spec: RegionSpec | None = None) -> np.ndarray:
    """Per face: |H - local mean| / local spread over line_radius_mm (a z-score; > ~2.5 is a line)."""
    sp = spec or RegionSpec()
    H = mean_curvature_field(mesh, sp.curvature_radius_mm)
    m1 = _diffuse(mesh, np.column_stack([H, H * H]), sp.line_radius_mm)
    sd = np.sqrt(np.maximum(m1[:, 1] - m1[:, 0] ** 2, 0.0))
    floor = 0.25 * float(np.median(sd))       # flat, clean areas: don't divide by ~0
    return np.abs(H - m1[:, 0]) / np.maximum(sd, floor)


def _borders(mesh, labels, comp, k):
    """Per component: total outline length, the enclosing label, and its share of the outline."""
    a, b = mesh.face_adjacency.T
    length = _edge_lengths(mesh)
    cross = labels[a] != labels[b]
    border = sparse.coo_matrix((np.r_[length[cross], length[cross]],
                                (np.r_[comp[a[cross]], comp[b[cross]]], np.r_[labels[b[cross]], labels[a[cross]]])),
                               shape=(k, int(labels.max()) + 1)).toarray()
    tot = border.sum(1)
    return tot, border.argmax(1), border.max(1) / np.maximum(tot, 1e-12)


def _delta_l(labels, comp, k, enc, slot_l):
    own = np.zeros(k, int)
    own[comp] = labels
    return np.array([abs(slot_l.get(int(o), 50.0) - slot_l.get(int(e), 50.0)) for o, e in zip(own, enc)])


def crease_support(mesh: trimesh.Trimesh, labels: np.ndarray, comp: np.ndarray, k: int, on_line: np.ndarray,
                   reach_mm: float = 0.3) -> np.ndarray:
    """Per component: share of its outline within reach_mm of a sculpted-line face (`on_line`)."""
    a, b = mesh.face_adjacency.T
    ev = mesh.face_adjacency_edges
    cross = labels[a] != labels[b]
    mid = 0.5 * (mesh.vertices[ev[cross, 0]] + mesh.vertices[ev[cross, 1]])
    length = _edge_lengths(mesh)[cross]
    on = np.zeros(len(mid), bool)
    if on_line.any() and len(mid):
        d, _ = cKDTree(mesh.triangles_center[on_line]).query(mid, distance_upper_bound=reach_mm, workers=-1)
        on = np.isfinite(d)
    ca, cb = comp[a[cross]], comp[b[cross]]
    tot = np.bincount(ca, weights=length, minlength=k) + np.bincount(cb, weights=length, minlength=k)
    hit = np.bincount(ca, weights=length * on, minlength=k) + np.bincount(cb, weights=length * on, minlength=k)
    return hit / np.maximum(tot, 1e-12)


def protected_features(mesh: trimesh.Trimesh, labels: np.ndarray, slot_l: dict[int, float],
                       spec: RegionSpec | None = None) -> np.ndarray:
    """Faces of small pieces enclosed by one color of very different lightness: catchlights, pupils, buttons."""
    sp = spec or RegionSpec()
    k, comp = components(mesh, labels)
    area = np.bincount(comp, weights=mesh.area_faces, minlength=k)
    tot, enc, share = _borders(mesh, labels, comp, k)
    keep = ((area < sp.protect_max_mm2) & (share >= sp.protect_border_share)
            & (_delta_l(labels, comp, k, enc, slot_l) >= sp.protect_delta_l) & (tot > 0))
    return keep[comp]


def merge_shading_blotches(mesh: trimesh.Trimesh, labels: np.ndarray, slot_l: dict[int, float],
                           spec: RegionSpec | None = None, fixed: np.ndarray | None = None,
                           lines: np.ndarray | None = None, passes: int = 2) -> tuple[np.ndarray, dict]:
    """Repaint small low-contrast pieces whose outline ignores the sculpt with the color around them."""
    sp = spec or RegionSpec()
    if lines is None:
        lines = sculpt_lines(mesh, sp)
    on_line = lines > sp.line_z
    out = np.asarray(labels).astype(np.int64).copy()
    merged, merged_mm2 = 0, 0.0
    for _ in range(passes):
        k, comp = components(mesh, out)
        area = np.bincount(comp, weights=mesh.area_faces, minlength=k)
        tot, enc, share = _borders(mesh, out, comp, k)
        sel = ((area < sp.blotch_max_mm2) & (share >= sp.blotch_border_share) & (tot > 0)
               & (_delta_l(out, comp, k, enc, slot_l) < sp.blotch_max_delta_l)
               & (crease_support(mesh, out, comp, k, on_line) < sp.blotch_max_crease))
        if fixed is not None and fixed.any():
            sel[np.unique(comp[fixed])] = False
        f = sel[comp]
        if not f.any():
            break
        out[f] = enc[comp[f]]
        merged += int(sel.sum())
        merged_mm2 += float(area[sel].sum())
    return out, {"blotches_merged": merged, "blotch_mm2": round(merged_mm2, 2)}


def clean_regions(mesh: trimesh.Trimesh, labels: np.ndarray, slot_l: dict[int, float],
                  spec: RegionSpec | None = None, fixed: np.ndarray | None = None,
                  lines: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Crease-aware graph-cut relabeling of faces near boundaries. `slot_l`: slot -> L* lightness;
    `fixed`: faces that must keep their label (hand paint); `lines`: sculpt_lines() if precomputed."""
    sp = spec or RegionSpec()
    labels = np.asarray(labels).astype(np.int64)
    n = len(labels)
    C, A = mesh.triangles_center, mesh.area_faces
    if lines is None:
        lines = sculpt_lines(mesh, sp)
    e = mesh.face_adjacency
    s = 0.5 * (lines[e[:, 0]] + lines[e[:, 1]])
    w = sp.w_boundary * _edge_lengths(mesh) * (sp.crease_floor + (1 - sp.crease_floor) * np.exp(-(s / sp.line_s0) ** 2))
    prot = protected_features(mesh, labels, slot_l, sp)

    bd = labels[e[:, 0]] != labels[e[:, 1]]
    ev = mesh.face_adjacency_edges
    mid = 0.5 * (mesh.vertices[ev[bd, 0]] + mesh.vertices[ev[bd, 1]])
    if not len(mid):
        return labels.copy(), {"band_faces": 0, "protected_faces": int(prot.sum()), "changed_faces": 0, "changed_mm2": 0.0}
    dist, _ = cKDTree(mid).query(C, distance_upper_bound=sp.band_mm, workers=-1)
    # a protected piece keeps its core (so it cannot vanish) but its outline may still smooth
    k, comp = components(mesh, labels)
    dd = np.where(np.isfinite(dist), dist, sp.band_mm)
    deepest = np.zeros(k)
    np.maximum.at(deepest, comp[prot], dd[prot])
    core = prot & (dd >= np.minimum(sp.protect_core_mm, deepest[comp] - 1e-9))
    hold = core | (fixed if fixed is not None else np.zeros(n, bool))
    free = np.isfinite(dist) & ~hold
    idx = np.flatnonzero(free)
    loc = np.full(n, -1)
    loc[idx] = np.arange(len(idx))
    slots = np.unique(labels[idx])
    conf = np.minimum(dist[idx], sp.confidence_mm) / sp.confidence_mm
    on_line = lines > sp.line_z
    if on_line.any():
        ds, _ = cKDTree(C[on_line]).query(C[idx], distance_upper_bound=sp.sculpt_reach_mm, workers=-1)
        conf = np.where(np.isfinite(ds), conf * sp.sculpt_trust, conf)
    conf = np.where(prot[idx], 1.0, conf)       # protected outlines move only where it clearly pays: no shrinking
    lab0 = np.searchsorted(slots, labels[idx])
    unary = np.repeat((sp.w_data * A[idx] * conf)[:, None], len(slots), axis=1)
    unary[np.arange(len(idx)), lab0] = 0.0

    p, q = e[:, 0], e[:, 1]
    inner = free[p] & free[q]
    # an edge to a face that cannot change costs w for every label that differs from that face
    for x, y in ((p, q), (q, p)):
        k = free[x] & ~free[y]
        if k.any():
            other = labels[y[k]]
            for j, sl in enumerate(slots):
                np.add.at(unary[:, j], loc[x[k]], w[k] * (other != sl))
    new_loc = _alpha_expansion(len(idx), unary, np.column_stack([loc[p[inner]], loc[q[inner]]]), w[inner],
                               lab0, sp.iterations)
    out = labels.copy()
    out[idx] = slots[new_loc]
    ch = out != labels
    return out, {"band_faces": int(len(idx)), "protected_faces": int(prot.sum()), "changed_faces": int(ch.sum()),
                 "changed_mm2": round(float(A[ch].sum()), 2)}


def thin_faces(mesh: trimesh.Trimesh, labels: np.ndarray, min_width_mm: float) -> np.ndarray:
    """Faces in label regions narrower than min_width_mm: a morphological opening by min_width/2 per
    label (Euclidean distances between face centers), faces that do not survive erosion + dilation."""
    C, A = mesh.triangles_center, mesh.area_faces
    a, b = mesh.face_adjacency.T
    on_bd = np.zeros(len(labels), bool)
    bd = labels[a] != labels[b]
    on_bd[a[bd]] = True
    on_bd[b[bd]] = True
    r = 0.5 * min_width_mm
    h = float(np.sqrt(np.median(A) * 2))      # ~ face spacing
    thin = np.zeros(len(labels), bool)
    for s in np.unique(labels):
        mine = labels == s
        other_bd = on_bd & ~mine
        if not other_bd.any():
            continue
        d, _ = cKDTree(C[other_bd]).query(C[mine], workers=-1)
        core = np.flatnonzero(mine)[d > r + 0.5 * h]
        cand = np.flatnonzero(mine & on_bd)
        if len(core):
            dc, _ = cKDTree(C[core]).query(C[cand], workers=-1)
            thin[cand[dc > r + h]] = True
        else:
            thin[np.flatnonzero(mine)] = True
    return thin


def remove_thin(mesh: trimesh.Trimesh, labels: np.ndarray, slot_l: dict[int, float],
                spec: RegionSpec | None = None, fixed: np.ndarray | None = None, passes: int = 6) -> tuple[np.ndarray, dict]:
    """Repaint faces of sub-nozzle regions from their non-thin neighbors (protected pieces excepted)."""
    sp = spec or RegionSpec()
    out = np.asarray(labels).astype(np.int64).copy()
    keep = protected_features(mesh, out, slot_l, sp)
    if fixed is not None:
        keep |= fixed
    thin = thin_faces(mesh, out, sp.min_width_mm) & ~keep
    start = thin.copy()
    a, b = mesh.face_adjacency.T
    for _ in range(passes):          # grow inward from the wide regions, one ring per pass
        if not thin.any():
            break
        votes = {}
        for x, y in ((a, b), (b, a)):
            k = thin[x] & ~thin[y]
            for f, l in zip(x[k], out[y[k]]):
                votes.setdefault(int(f), []).append(int(l))
        if not votes:
            break
        for f, ls in votes.items():
            out[f] = max(set(ls), key=ls.count)
            thin[f] = False
    ch = start & (out != np.asarray(labels))
    return out, {"thin_faces": int(start.sum()), "repainted_mm2": round(float(mesh.area_faces[ch].sum()), 2)}


def merge_layer_savers(mesh: trimesh.Trimesh, labels: np.ndarray, slot_l: dict[int, float],
                       layer_height: float = 0.2, max_mm2: float = 30.0, min_solo_layers: int = 3,
                       min_delta_l: float = 40.0, fixed: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Merge small pieces (<= max_mm2) that alone introduce their color on >= min_solo_layers print layers.

    Tool changes scale with unique colors per layer rather than area: a stray 5 mm^2 vertical sliver costs two
    swaps on every layer it spans. High-contrast drawn features (|dL*| >= min_delta_l against the surrounding
    color, such as eyebrows) and any component touching `fixed` (eyes/mouths, text, hand paint) are exempt."""
    out = np.asarray(labels).astype(np.int64).copy()
    A = mesh.area_faces
    k, comp = components(mesh, out)
    area = np.bincount(comp, weights=A, minlength=k)
    own = np.zeros(k, int)
    own[comp] = out
    tot, enc, _ = _borders(mesh, out, comp, k)

    vz = mesh.vertices[mesh.faces][:, :, 2]
    z_min = float(mesh.vertices[:, 2].min())
    zlo = np.full(k, np.inf)
    zhi = np.full(k, -np.inf)
    np.minimum.at(zlo, comp, vz.min(1))
    np.maximum.at(zhi, comp, vz.max(1))
    lo = np.maximum(0, np.floor((zlo - z_min) / layer_height).astype(int))
    hi = np.maximum(lo, np.floor((zhi - z_min) / layer_height).astype(int))
    n_layers = int(hi.max()) + 1 if k else 1

    in_fixed = np.zeros(k, bool)
    if fixed is not None and np.any(fixed):
        in_fixed[np.unique(comp[fixed])] = True

    cen = np.zeros((k, 3))
    np.add.at(cen, comp, mesh.triangles_center * A[:, None])
    cen /= np.maximum(area, 1e-12)[:, None]

    sel = np.zeros(k, bool)
    solo_saved = 0
    details = []
    for s in np.unique(own):
        cov = np.zeros(n_layers, bool)
        for i in np.flatnonzero((own == s) & (area > max_mm2)):
            cov[lo[i]:hi[i] + 1] = True
        for i in np.flatnonzero((own == s) & (area <= max_mm2) & ~in_fixed & (tot > 0)):
            e = int(enc[i])
            if e == int(s):
                continue
            if abs(slot_l.get(int(s), 50.0) - slot_l.get(e, 50.0)) >= min_delta_l:
                continue
            solo = int((~cov[lo[i]:hi[i] + 1]).sum())
            if solo >= min_solo_layers:
                sel[i] = True
                solo_saved += solo
                details.append({"slot": int(s), "to": e, "area_mm2": round(float(area[i]), 2),
                                "solo_layers": solo, "center_mm": [round(float(v), 1) for v in cen[i]]})
    f = sel[comp]
    out[f] = enc[comp[f]]
    return out, {"merged": int(sel.sum()), "merged_mm2": round(float(area[sel].sum()), 2),
                 "solo_layers_saved": int(solo_saved), "pieces": details}


def fold_holds(mesh: trimesh.Trimesh, labels: np.ndarray, hold: np.ndarray | None = None,
               keep_edges_of: tuple[int, ...] = (), min_piece_mm2: float = 40.0,
               backdrop: np.ndarray | None = None, backdrop_share: float = 0.95,
               backdrop_reach_mm: float = 3.0) -> np.ndarray:
    """Faces clean_regions_tiled must not move, for a whole-model weak-texture pass:
    `hold` (features, lettering, base, logos: the caller's regions), faces touching a `keep_edges_of`
    slot (skin: faces, brows and mouths keep their outlines), pieces under min_piece_mm2, and the
    backdrop's own pattern: pieces at least backdrop_share inside the `backdrop` faces stay unless
    within backdrop_reach_mm of a figure piece (without this, a weak data term turns a painted
    backdrop's small tan and gray patches into its main color)."""
    lab = np.asarray(labels)
    n = len(lab)
    user = hold if hold is not None else np.zeros(n, bool)
    A, c = mesh.area_faces, mesh.triangles_center
    k, comp = components(mesh, lab)
    area = np.bincount(comp, weights=A, minlength=k)
    out = user | (area[comp] < min_piece_mm2)
    if keep_edges_of:
        a, b = mesh.face_adjacency.T
        keep = np.isin(lab, list(keep_edges_of))
        out[a[keep[b]]] = True
        out[b[keep[a]]] = True
    if backdrop is not None and backdrop.any():
        wall = (np.bincount(comp, weights=A * backdrop, minlength=k) >= backdrop_share * area)[comp]
        fig = np.flatnonzero(~wall & ~user)
        wp = np.flatnonzero(wall)
        near = np.zeros(n, bool)
        if len(fig) and len(wp):
            near[wp] = cKDTree(c[fig]).query(c[wp], distance_upper_bound=backdrop_reach_mm, workers=-1)[0] < backdrop_reach_mm
        out |= wall & ~near
    return out


def clean_regions_tiled(mesh: trimesh.Trimesh, labels: np.ndarray, slot_l: dict[int, float],
                        slots: list[int] | None = None, hold: np.ndarray | None = None,
                        spec: RegionSpec | None = None, tile_mm: float = 30.0, step_mm: float = 28.0,
                        origin: tuple[float, float] | None = None, log=None) -> tuple[np.ndarray, dict]:
    """clean_regions over a whole model in overlapping x-z tiles, two passes offset by half a step
    (a tile's cut edge is held fixed, so the second pass frees what the first held).

    With a weak data term (RegionSpec(band_mm=3, w_data=0.3)) garment edges move onto the sculpted folds:
    Meshy bakes its texture from outside, so undersides and crevices get a guessed color 1-2 mm off the
    fold. At the default w_data 6 an edge is only smoothed where the texture put it. Only faces of
    `slots` (default: all) take part; `hold` faces (see fold_holds) never change."""
    sp = spec or RegionSpec(band_mm=3.0, w_data=0.3)
    lab = np.asarray(labels).astype(np.int64).copy()
    before = lab.copy()
    c = mesh.triangles_center
    hold = hold if hold is not None else np.zeros(len(lab), bool)
    slots = list(np.unique(lab)) if slots is None else list(slots)
    x0, z0 = origin if origin is not None else (np.floor(c[:, 0].min()) - 6.0, np.floor(c[:, 2].min()) - 6.0)
    xs = np.arange(x0, c[:, 0].max(), step_mm)
    zs = np.arange(z0, c[:, 2].max(), step_mm)
    total, tiles = 0.0, 0
    for off in (0.0, step_mm / 2):
        for tx in xs + off:
            for tz in zs + off:
                box = (c[:, 0] > tx) & (c[:, 0] < tx + tile_mm) & (c[:, 2] > tz) & (c[:, 2] < tz + tile_mm)
                idx = np.flatnonzero(box & np.isin(lab, slots))
                if len(idx) < 100 or len(np.unique(lab[idx])) < 2:
                    continue
                sub = mesh.submesh([idx], append=True)
                e = sub.edges_sorted[trimesh.grouping.group_rows(sub.edges_sorted, require_count=1)]
                vrim = np.zeros(len(sub.vertices), bool)
                vrim[e.ravel()] = True
                new, info = clean_regions(sub, lab[idx], slot_l, spec=sp, fixed=vrim[sub.faces].any(1) | hold[idx])
                lab[idx] = new
                total += info["changed_mm2"]
                tiles += 1
        if log:
            log(f"pass offset {off:g}: {tiles} tiles, cumulative changed {total:.1f} mm²")
    ch = lab != before
    pairs: dict[tuple[int, int], float] = {}
    for o, n_ in set(zip(before[ch].tolist(), lab[ch].tolist())):
        pairs[(o, n_)] = round(float(mesh.area_faces[ch & (before == o) & (lab == n_)].sum()), 1)
    return lab, {"tiles": tiles, "changed_mm2": round(float(mesh.area_faces[ch].sum()), 1),
                 "by_pair": dict(sorted(pairs.items(), key=lambda t: -t[1]))}
