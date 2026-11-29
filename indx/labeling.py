"""Seeded whole-surface labeling: one graph cut instead of many hand-drawn region rules.

Why: Meshy's texture is a guess. It is noisy (pale hair over skin), wrong (lock undersides,
teeth painted on lips) and sometimes simply missing a feature (roar's sideburns are skin-colored;
its brows are shorter than intended). Per-region rules with boxes and thresholds patched one spot at
a time, clipped features at box edges, and did not carry over to other models.

How: every face in the region gets a label from a small set (e.g. skin / yellow) by minimizing
    sum_faces unary(face, label) + sum_edges w(edge) * [labels differ]
with alpha-expansion graph cuts (PyMaxflow). Cues, all general:
  * seeds: faces whose label is known. Sources: the user's strokes in PrusaSlicer (`keep-paint`
    overrides), seed points written in the parts file, and confident interiors found automatically
    (current label agrees strongly with the texture and is far from any boundary).
  * color: per-label color model learned from that label's seeds (several Lab centroids), not from
    filament colors, so pale-blond texture is "hair" when hair seeds are pale blond.
  * geodesic pull: crease- and texture-edge-aware surface distance to each label's nearest seed.
    It lets a seed claim the area around it up to natural edges even where color can't tell labels
    apart (sideburns), and it is what keeps graph cuts from shrinking to the seeds.
  * keep-current: a small bias toward the incoming label, switched off near seeds.
Pairwise weights are low across creases and texture edges, so boundaries settle there, and
smooth elsewhere. Faces with labels outside the set (eyes, teeth) are fixed and act as boundaries.

The result also reports **disagreements**: faces whose final label goes against a strong texture
signal without a seed nearby. These are the places to ask the user about.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse
from scipy.cluster.vq import kmeans2
from scipy.sparse.csgraph import dijkstra


@dataclass
class LabelingSpec:
    labels: list                    # slot references (names or numbers), e.g. [skin, yellow]
    region: dict                    # details.select region
    seeds: list | None = None       # [{label, at: [x,y,z], radius}] or {label, region}
    auto_seed_margin: float = 15.0  # dE margin for confident interiors
    auto_seed_rings: int = 12       # ...and this many face rings from any boundary
    free_radius: float = 0.6        # mm around explicit seeds where auto seeds and keep-current are off
                                    # (small: user strokes already trace the intended area; the solver tidies)
    w_color: float = 1.0
    w_geo: float = 1.5              # per mm of crease-weighted geodesic distance (capped)
    geo_cap_mm: float = 6.0
    w_keep: float = 1.0
    w_smooth: float = 4.0           # pairwise strength (per mm of shared edge)
    crease_deg: float = 25.0        # folds sharper than this make cheap boundaries / long paths
    texture_edge_de: float = 15.0   # texture differences above this make cheap boundaries / long paths
    iterations: int = 3
    near_strokes_mm: float = 1.5    # only revise faces this close to rough strokes (0 = whole region)
    speck_mm2: float = 0.06         # tidy: specks/pinholes smaller than this near strokes merge into their surroundings
    tidy: bool = True               # with user strokes: every face farther than free_radius from them keeps its
                                    # current label as a seed, so the solver only settles the stroke rims

    @classmethod
    def from_dict(cls, d: dict) -> "LabelingSpec":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _edge_geometry(mesh: trimesh.Trimesh, region: np.ndarray):
    adj = mesh.face_adjacency
    keep = region[adj[:, 0]] & region[adj[:, 1]]
    e = adj[keep]
    ev = mesh.face_adjacency_edges[keep]
    length = np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1)
    angle = np.degrees(mesh.face_adjacency_angles[keep])
    centers = mesh.triangles_center
    step = np.linalg.norm(centers[e[:, 0]] - centers[e[:, 1]], axis=1)
    return e, length, angle, step


def _color_cost(lab: np.ndarray, train: np.ndarray, k: int = 4,
                train_area: np.ndarray | None = None) -> np.ndarray:
    """Negative log-likelihood cost under isotropic Lab clusters fit to `train`.

    Includes the 3*log(sigma / sigma_ref) Gaussian normalizer so broad-variance classes (shaded hair)
    do not outcompete tight-variance classes (skin) at the same color distance. Under-seeded classes
    (< 8 faces) get a neutral penalty rather than 0.0 so they cannot hijack the region.
    """
    sigma_ref = 4.0
    if len(train) < 8:
        return np.full(len(lab), 4.0)
    k = min(k, max(1, len(train) // 50))
    rng = np.random.default_rng(0)
    m = min(len(train), 20000)
    if train_area is not None and float(train_area.sum()) > 0:
        p = train_area / train_area.sum()
        sel = rng.choice(len(train), m, replace=False, p=p)
    else:
        sel = rng.choice(len(train), m, replace=False)
    sample = train[sel]
    cent, lbl = kmeans2(sample, k, seed=0, minit="++")
    pop = np.bincount(lbl, minlength=k) > 0
    if not pop.all():
        cent = cent[pop]
        d_tr = np.min(np.linalg.norm(sample[:, None, :] - cent[None], axis=2), axis=1)
    else:
        d_tr = np.linalg.norm(sample - cent[lbl], axis=1)
    sigma = max(float(np.sqrt(np.mean(d_tr ** 2))), sigma_ref)
    d = np.min(np.linalg.norm(lab[:, None, :] - cent[None], axis=2), axis=1)
    nll = 0.5 * (d / sigma) ** 2 + 3.0 * np.log(sigma / sigma_ref)
    return np.minimum(nll, 12.0)


def _geodesic(n_nodes, e_local, w, sources_local) -> np.ndarray:
    if not len(sources_local):
        return np.full(n_nodes, np.inf)
    G = sparse.coo_matrix((np.r_[w, w], (np.r_[e_local[:, 0], e_local[:, 1]], np.r_[e_local[:, 1], e_local[:, 0]])),
                          shape=(n_nodes, n_nodes)).tocsr()
    return dijkstra(G, indices=sources_local, min_only=True)


def _alpha_expansion(n, unary, e, w, labels0, iterations):
    import maxflow
    L = unary.shape[1]
    lab = labels0.copy()
    big = 1e6

    def energy(lb):
        return unary[np.arange(n), lb].sum() + (w * (lb[e[:, 0]] != lb[e[:, 1]])).sum()

    best = energy(lab)
    for _ in range(iterations):
        improved = False
        for alpha in range(L):
            g = maxflow.Graph[float]()
            ids = g.add_nodes(n)
            u0 = unary[np.arange(n), lab]                 # keep
            u1 = unary[:, alpha].copy()                   # switch to alpha
            u1[lab == alpha] = u0[lab == alpha]
            p, q = e[:, 0], e[:, 1]
            lp, lq = lab[p], lab[q]
            A = w * (lp != lq)            # keep, keep
            B = w * (lp != alpha)         # keep p, p'=alpha? no: (xp=0, xq=1) -> V(lp, alpha)
            C = w * (alpha != lq)         # (xp=1, xq=0) -> V(alpha, lq)
            # D = V(alpha, alpha) = 0
            src = np.zeros(n)              # cost when x=1 (sink side)
            snk = np.zeros(n)              # cost when x=0
            src += u1
            snk += u0
            cA = C - A                     # coefficient of xp
            np.add.at(src, p, np.maximum(cA, 0))
            np.add.at(snk, p, np.maximum(-cA, 0))
            cD = -C                        # coefficient of xq  (D - C)
            np.add.at(src, q, np.maximum(cD, 0))
            np.add.at(snk, q, np.maximum(-cD, 0))
            pair = B + C - A               # >= 0 for Potts
            g.add_edges(ids[p], ids[q], np.maximum(pair, 0), np.zeros(len(p)))
            m = np.minimum(src, snk)
            g.add_grid_tedges(ids, src - m, snk - m)
            g.maxflow()
            seg = g.get_grid_segments(ids)               # True = sink side = switch
            new = np.where(seg, alpha, lab)
            en = energy(new)
            if en < best - 1e-6:
                lab, best, improved = new, en, True
        if not improved:
            break
    return lab


def _merge_specks(lab: np.ndarray, e: np.ndarray, area: np.ndarray, min_mm2: float, passes: int = 3,
                  protect: np.ndarray | None = None, edge_len: np.ndarray | None = None) -> np.ndarray:
    """Merge same-label pieces smaller than min_mm2 (brush pinholes, stray dots) into their neighbors.
    Components containing protected faces (hard seeds / user strokes) are never overwritten."""
    from scipy.sparse.csgraph import connected_components
    n = len(lab)
    if n == 0 or len(e) == 0:
        return lab
    for _ in range(passes):
        same = lab[e[:, 0]] == lab[e[:, 1]]
        g = sparse.coo_matrix((np.ones(same.sum()), (e[same, 0], e[same, 1])), shape=(n, n))
        k, comp = connected_components(g, directed=False)
        carea = np.bincount(comp, weights=area, minlength=k)
        small_comp = carea < min_mm2
        if protect is not None and protect.any():
            small_comp[np.unique(comp[protect])] = False
        small = small_comp[comp]
        if not small.any():
            break
        cross = ~same & (small[e[:, 0]] | small[e[:, 1]])
        if not cross.any():
            break
        a_, b_ = e[cross, 0], e[cross, 1]
        if edge_len is not None:
            w_cross = np.maximum(edge_len[cross], 1e-9)
            w_votes = np.r_[w_cross, w_cross]
        else:
            w_votes = np.r_[area[b_], area[a_]]
        votes = sparse.coo_matrix((w_votes, (np.r_[comp[a_], comp[b_]], np.r_[lab[b_], lab[a_]])),
                                  shape=(k, int(lab.max()) + 1)).toarray()
        newc = votes.argmax(1)
        has = votes.sum(1) > 0
        upd = small & has[comp]
        if not upd.any():
            break
        lab = lab.copy()
        lab[upd] = newc[comp[upd]]
    return lab


# Reference triangle area (mm², ~0.34 mm equilateral edge) used to make area-integrated unary costs
# resolution-invariant across subdivision levels while keeping existing YAML weights calibrated.
_REF_AREA_MM2 = 0.05


def run_labeling(mesh: trimesh.Trimesh, labels: np.ndarray, true_lab: np.ndarray, spec: LabelingSpec,
                 select, resolve, explicit_seed_faces: dict[int, np.ndarray] | None = None,
                 openness=None, focus_faces: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Returns (new labels, info with seeds/disagreements). explicit_seed_faces: {slot: face indices}
    from the user's strokes (overrides)."""
    slots = [resolve(r).slot for r in spec.labels]
    region = select(mesh, spec.region, openness) & np.isin(labels, slots)
    if focus_faces is not None and len(focus_faces) and spec.near_strokes_mm > 0:
        # revise only near the user's intent; elsewhere the rules' result stands
        adj = mesh.face_adjacency
        c_all = mesh.triangles_center
        step_med = float(np.median(np.linalg.norm(c_all[adj[:, 0]] - c_all[adj[:, 1]], axis=1)))
        rings = max(1, int(round(spec.near_strokes_mm / max(step_med, 1e-6))))
        G0 = sparse.coo_matrix((np.ones(len(adj) * 2), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                               shape=(len(labels), len(labels))).tocsr()
        near = np.zeros(len(labels), bool)
        near[focus_faces] = True
        for _ in range(rings):
            near = near | ((G0 @ near.astype(np.int8)) > 0)
        region &= near
    idx = np.where(region)[0]
    n = len(idx)
    if n == 0:
        return labels.copy(), {"faces": 0, "auto_seeds": 0, "explicit_seeds": 0,
                               "changed": 0, "against_texture_faces": np.array([], int)}
    loc = -np.ones(len(labels), int)
    loc[idx] = np.arange(n)
    e_g, length, angle, step = _edge_geometry(mesh, region)
    e = np.c_[loc[e_g[:, 0]], loc[e_g[:, 1]]]
    dE = np.linalg.norm(true_lab[e_g[:, 0]] - true_lab[e_g[:, 1]], axis=1)
    edge_ease = np.exp(-angle / spec.crease_deg) * np.exp(-(dE / spec.texture_edge_de) ** 2)  # 1 smooth .. 0 edge

    # ---- seeds ----
    seed = -np.ones(n, int)                       # label index per local face, -1 = none
    explicit = np.zeros(n, bool)
    for s, faces in (explicit_seed_faces or {}).items():
        if s in slots:
            f = loc[faces]
            f = f[f >= 0]
            seed[f] = slots.index(s)
            explicit[f] = True
    c = mesh.triangles_center
    for sd in spec.seeds or []:
        li = slots.index(resolve(sd["label"]).slot)
        if "at" in sd:
            pts = np.atleast_2d(np.asarray(sd["at"], float))
            r = float(sd.get("radius", 0.5))
            hit = np.zeros(len(labels), bool)
            for pt in pts:
                hit |= np.linalg.norm(c - pt, axis=1) <= r
        else:
            hit = select(mesh, sd["region"], openness)
        f = loc[hit]
        f = f[f >= 0]
        seed[f] = li
        explicit[f] = True
    # geodesic weights: long across creases/texture edges
    w_geo_edge = step * (1.0 + 4.0 * (1.0 - edge_ease))
    d_explicit = _geodesic(n, e, w_geo_edge, np.where(explicit)[0]) if explicit.any() else np.full(n, np.inf)
    pal = np.stack([resolve(r).lab for r in spec.labels])
    dist = np.linalg.norm(true_lab[idx][:, None] - pal[None], axis=2)
    cur = np.array([slots.index(s) for s in labels[idx]], dtype=int)

    # Tidy mode only engages when rough strokes (`focus_faces`) are provided; YAML-only seeds use normal solving.
    tidy_active = bool(spec.tidy and focus_faces is not None and len(focus_faces) > 0 and explicit.any())
    if tidy_active:
        # tidy mode: the user's strokes already trace the intended areas. Everything outside the strokes keeps
        # its current label; the solver only settles the strokes' own rims (trims spikes and wobble inward).
        in_stroke = np.zeros(n, bool)
        fl = loc[focus_faces]
        in_stroke[fl[fl >= 0]] = True
        auto = (seed < 0) & ~in_stroke
    else:
        # confident interiors: current label strongly agrees with texture vs the other labels, far from boundaries
        own = dist[np.arange(n), cur]
        other = np.where(np.eye(len(slots), dtype=bool)[cur], np.inf, dist).min(1)
        bnd = np.zeros(n, bool)
        diff = cur[e[:, 0]] != cur[e[:, 1]]
        bnd[e[diff].ravel()] = True
        G1 = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                               shape=(n, n)).tocsr()
        near = bnd.copy()
        for _ in range(spec.auto_seed_rings):
            near = near | ((G1 @ near.astype(np.int8)) > 0)
        auto = (~near) & (other - own >= spec.auto_seed_margin) & (seed < 0) & (d_explicit > spec.free_radius)
    seed[auto] = cur[auto]

    # ---- unary (area-weighted so unary vs edge-length smoothness is invariant to mesh resolution) ----
    local_area = mesh.area_faces[idx]
    area_w = local_area / _REF_AREA_MM2
    U = np.zeros((n, len(slots)))
    lab_local = true_lab[idx]
    for li in range(len(slots)):
        sel_li = seed == li
        train = lab_local[sel_li]
        U[:, li] += spec.w_color * _color_cost(lab_local, train, train_area=local_area[sel_li])
        d = _geodesic(n, e, w_geo_edge, np.where(sel_li)[0])
        U[:, li] += spec.w_geo * np.minimum(d, spec.geo_cap_mm)
    fr = max(spec.free_radius, 1e-6)
    keep_w = spec.w_keep * np.clip((d_explicit - spec.free_radius) / fr, 0, 1)
    U += keep_w[:, None] * (np.arange(len(slots))[None] != cur[:, None])
    U *= area_w[:, None]
    hard = seed >= 0
    U[hard] = 1e4
    U[hard, seed[hard]] = 0.0
    # boundary conditions: neighbors outside the region (fixed colors) pull toward matching labels,
    # modulated by the same crease/texture edge ease as interior edges so creases aren't pulled across.
    adj = mesh.face_adjacency
    cross = region[adj[:, 0]] ^ region[adj[:, 1]]
    if cross.any():
        ins = np.where(region[adj[cross, 0]], adj[cross, 0], adj[cross, 1])
        outs = np.where(region[adj[cross, 0]], adj[cross, 1], adj[cross, 0])
        ev = mesh.face_adjacency_edges[cross]
        blen = np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1)
        b_ang = np.degrees(mesh.face_adjacency_angles[cross])
        b_dE = np.linalg.norm(true_lab[ins] - true_lab[outs], axis=1)
        b_ease = np.exp(-b_ang / spec.crease_deg) * np.exp(-(b_dE / spec.texture_edge_de) ** 2)
        bw = spec.w_smooth * blen * (0.05 + 0.95 * b_ease)
        for li, s in enumerate(slots):
            cost = bw * (labels[outs] != s)
            np.add.at(U[:, li], loc[ins], cost)

    w = spec.w_smooth * length * (0.05 + 0.95 * edge_ease)
    new_local = _alpha_expansion(n, U, e, w, cur, spec.iterations)
    if tidy_active and spec.speck_mm2 > 0:
        new_local = _merge_specks(new_local, e, local_area, spec.speck_mm2, protect=hard, edge_len=length)
    out = labels.copy()
    out[idx] = np.array(slots)[new_local]

    # ---- disagreements: final label against a strong texture signal, no explicit seed nearby ----
    fin_d = dist[np.arange(n), new_local]
    best_d = dist.min(1)
    against = (fin_d - best_d > spec.auto_seed_margin) & (d_explicit > spec.free_radius) & ~hard
    info = {"faces": int(n), "auto_seeds": int(auto.sum()), "explicit_seeds": int(explicit.sum()),
            "changed": int((out != labels).sum()), "against_texture_faces": idx[against]}
    return out, info
