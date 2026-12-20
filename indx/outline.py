"""Paint sculpted eyes and mouths from the geometry's own outlines.

Why: on Meshy figurines the eye and mouth outlines are sculpted (a groove or ridge you can see in
the clay render), while the texture's color there is a smaller, pixelated guess: painted eyes stop
short of their sockets, catchlights are shading-shaped polygons, mouths have no red at all. The
outline is a closed curve around a center the texture does locate well (the black eye, the white
teeth), so it is found as a star-shaped contour:

1. polar_outline: project the surface near the center onto its tangent plane, sample the sculpted
   line score (regionpaint.sculpt_lines) on a polar grid, and pick one radius per angle by dynamic
   programming (max line score, minus a penalty per mm of radius change). Gaps in the groove are
   bridged by the smoothness term. Faces inside the contour are the feature.
2. paint_eye: the feature becomes black out to the outline. White pieces fully inside it
   (catchlights) are kept, as the ellipse with the same area and second moments (Meshy's are
   jagged polygons); white touching the rim (sclera fragments) becomes black.
3. mouth_cavity + paint_mouth: a mouth is a cavity, not a flat patch: its edge is the convex lip ridge
   and the walls under the lips face away. A min cut on the surface between seeds inside (deep recess,
   texture teeth) and the face around runs along that ridge; inside, white teeth where the texture has
   them on open surface (edge snapped to the nearest sculpted line), red for the rest.
4. paint_features: the driver a parts file's `features:` section (prepare) and stage scripts call;
   feature_record keeps what it painted so check.feature_regressions can catch later stages undoing it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .labeling import _alpha_expansion
from .meshrefine import split_long_edges
from .sculpt import local_bump_height, mean_curvature_field


@dataclass
class Outline:
    faces: np.ndarray       # face ids inside the contour
    angles: np.ndarray      # (K,) radians
    radii: np.ndarray       # (K,) mm, contour radius per angle
    score: np.ndarray       # (K,) line score along the contour
    center: np.ndarray      # (3,)
    u: np.ndarray           # tangent-plane basis
    v: np.ndarray
    normal: np.ndarray

    def polar(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = P - self.center
        x, y = d @ self.u, d @ self.v
        return np.hypot(x, y), np.arctan2(y, x)

    def radius_at(self, theta: np.ndarray) -> np.ndarray:
        K = len(self.angles)
        t = (theta % (2 * np.pi)) / (2 * np.pi) * K
        i0 = np.floor(t).astype(int) % K
        f = t - np.floor(t)
        return (1 - f) * self.radii[i0] + f * self.radii[(i0 + 1) % K]


def _basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = n / np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(up, n); u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def surface_patch(mesh: trimesh.Trimesh, center: np.ndarray, normal: np.ndarray, radius_mm: float,
                  min_cos: float = 0.0) -> np.ndarray:
    """Faces within radius_mm of center that face along normal and connect (over the surface) to the face nearest center."""
    C = mesh.triangles_center
    cand = np.flatnonzero((np.linalg.norm(C - center, axis=1) < radius_mm) & (mesh.face_normals @ normal > min_cos))
    if len(cand) == 0:
        return cand
    a, b = mesh.face_adjacency.T
    pos = np.full(len(C), -1); pos[cand] = np.arange(len(cand))
    k = (pos[a] >= 0) & (pos[b] >= 0)
    _, cc = connected_components(sparse.coo_matrix((np.ones(int(k.sum())), (pos[a[k]], pos[b[k]])),
                                                   shape=(len(cand), len(cand))), directed=False)
    seed = int(np.argmin(np.linalg.norm(C[cand] - center, axis=1)))
    return cand[cc == cc[seed]]


def polar_outline(mesh: trimesh.Trimesh, lines: np.ndarray, center, normal, r_lo, r_hi,
                  n_angles: int = 144, dr: float = 0.04, smooth_per_mm: float = 6.0, max_step_mm: float = 0.25,
                  score_cap: float = 5.0, basis=None, r_prior=None, attract_per_mm: float = 0.0) -> Outline:
    """Closed star-shaped contour around `center` along the strongest sculpted line with r_lo <= r <= r_hi.

    r_lo / r_hi are mm, scalars or one value per angle (a band around a prior shape). r_prior (per angle)
    with attract_per_mm pulls the contour toward a prior shape where the sculpt has no line. For nearly
    flat features (eyes); a cavity with undercuts (a mouth) needs mouth_cavity instead."""
    center = np.asarray(center, float); normal = np.asarray(normal, float); normal = normal / np.linalg.norm(normal)
    u, v = basis if basis is not None else _basis(normal)
    th = np.arange(n_angles) * 2 * np.pi / n_angles
    r_lo = np.broadcast_to(np.asarray(r_lo, float), th.shape); r_hi = np.broadcast_to(np.asarray(r_hi, float), th.shape)
    rr = np.arange(max(float(r_lo.min()), dr), float(r_hi.max()) + 1e-9, dr)
    patch = surface_patch(mesh, center, normal, float(r_hi.max()) * 1.25 + 0.5)
    P = mesh.triangles_center[patch] - center
    tree = cKDTree(np.column_stack([P @ u, P @ v]))
    T, R = np.meshgrid(th, rr, indexing="ij")
    dist, nn = tree.query(np.column_stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()]), k=3)
    s = np.minimum(lines[patch][nn], score_cap)
    s[dist > 0.3] = 0.0                                   # no surface there (hole, silhouette): no line
    S = s.mean(1).reshape(T.shape)                        # (K, J) line score
    G = S.copy()
    if r_prior is not None:
        G -= attract_per_mm * np.abs(R - np.asarray(r_prior, float)[:, None])
    G[(R < r_lo[:, None]) | (R > r_hi[:, None])] = -1e9

    # Viterbi over three laps of the circle; the middle lap is the contour (closure without a fixed start)
    K, J = G.shape
    step = max(1, int(round(max_step_mm / dr)))
    off = np.arange(-step, step + 1)
    pen = smooth_per_mm * dr * np.abs(off)
    acc = G[0].copy(); back = np.zeros((3 * K, J), np.int32)
    idx = np.arange(J)
    for t in range(1, 3 * K):
        best = np.full(J, -np.inf); arg = np.zeros(J, np.int32)
        for o, p in zip(off, pen):
            src = idx - o
            ok = (src >= 0) & (src < J)
            cand = np.full(J, -np.inf); cand[ok] = acc[src[ok]] - p
            better = cand > best
            best[better] = cand[better]; arg[better] = src[better]
        acc = best + G[t % K]; back[t] = arg
    path = np.zeros(3 * K, int); path[-1] = int(np.argmax(acc))
    for t in range(3 * K - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    j = path[K:2 * K]
    out = Outline(np.array([], int), th, rr[j], S[np.arange(K), j], center, u, v, normal)
    r, a = out.polar(mesh.triangles_center[patch])
    out.faces = patch[r <= out.radius_at(a)]
    return out


def fit_ellipse(xy: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Weighted direct least-squares ellipse fit (Fitzgibbon, Halir-Flusser form). Returns center, a, b, phi."""
    x, y = xy[:, 0], xy[:, 1]
    sw = np.sqrt(w)[:, None]
    D1 = np.column_stack([x * x, x * y, y * y]) * sw
    D2 = np.column_stack([x, y, np.ones_like(x)]) * sw
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    M = np.array([M[2] / 2, -M[1], M[0] / 2])
    evals, evecs = np.linalg.eig(M)
    evecs = np.real(evecs)
    cond = 4 * evecs[0] * evecs[2] - evecs[1] ** 2
    a1 = evecs[:, np.argmax(cond)]
    A, B, Cc, Dd, E, Fc = np.r_[a1, T @ a1]
    den = B * B - 4 * A * Cc
    cx, cy = (2 * Cc * Dd - B * E) / den, (2 * A * E - B * Dd) / den
    num = 2 * (A * E * E + Cc * Dd * Dd - B * Dd * E + den * Fc)
    root = np.sqrt((A - Cc) ** 2 + B * B)
    ax1 = -np.sqrt(abs(num * (A + Cc + root))) / den
    ax2 = -np.sqrt(abs(num * (A + Cc - root))) / den
    phi = 0.5 * np.arctan2(-B, Cc - A)
    return np.array([cx, cy]), float(abs(ax1)), float(abs(ax2)), float(phi)


def ellipse_radius(theta: np.ndarray, a: float, b: float, phi: float) -> np.ndarray:
    t = theta - phi
    return 1.0 / np.sqrt((np.cos(t) / a) ** 2 + (np.sin(t) / b) ** 2)


def outer_boundary_points(mesh: trimesh.Trimesh, region: np.ndarray, center, u, v, n_bins: int = 180) -> np.ndarray:
    """2D points (tangent plane at center) on the outer boundary of a face region: per direction, the farthest boundary edge."""
    a, b = mesh.face_adjacency.T
    bd = region[a] != region[b]
    ev = mesh.face_adjacency_edges[bd]
    mid = 0.5 * (mesh.vertices[ev[:, 0]] + mesh.vertices[ev[:, 1]]) - center
    xy = np.column_stack([mid @ u, mid @ v])
    r, ang = np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(xy[:, 1], xy[:, 0])
    k = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    order = np.lexsort((-r, k))
    first = np.r_[True, k[order][1:] != k[order][:-1]]
    return xy[order[first]]


def eye_outline(mesh: trimesh.Trimesh, lines: np.ndarray, eye_region: np.ndarray, normal, band_mm: float = 0.45,
                attract_per_mm: float = 3.0, iters: int = 4) -> Outline:
    """The sculpted eye. The texture's eye (eye_region: its black plus enclosed white) is ragged but
    well placed, so an ellipse is fitted to its outer outline (spikes rejected by reweighting); the
    contour then follows the sculpted rim within band_mm of that ellipse, and the ellipse where the
    sculpt has no line (eye rims are faint on Meshy heads, often only the lash arc is strong)."""
    normal = np.asarray(normal, float); normal = normal / np.linalg.norm(normal)
    u, v = _basis(normal)
    c0 = (mesh.triangles_center[eye_region] * mesh.area_faces[eye_region, None]).sum(0) / mesh.area_faces[eye_region].sum()
    xy = outer_boundary_points(mesh, eye_region, c0, u, v)
    w = np.ones(len(xy))
    for _ in range(iters):
        c2, a, b, phi = fit_ellipse(xy, w)
        rel = xy - c2
        res = np.hypot(rel[:, 0], rel[:, 1]) - ellipse_radius(np.arctan2(rel[:, 1], rel[:, 0]), a, b, phi)
        sd = 1.4826 * np.median(np.abs(res)) + 0.05
        w = 1.0 / (1.0 + (res / (2 * sd)) ** 2)
    c3 = c0 + c2[0] * u + c2[1] * v
    th = np.arange(144) * 2 * np.pi / 144
    re = ellipse_radius(th, a, b, phi)
    return polar_outline(mesh, lines, c3, normal, np.maximum(re - band_mm, 0.2), re + band_mm, basis=(u, v),
                         r_prior=re, attract_per_mm=attract_per_mm)


@dataclass
class FeatureSpec:
    w_data: float = 6.0              # cost per mm^2 of moving away from the texture's label
    sclera_switch_mm2: float = 0.6   # sclera: cost of a white/black switch between angular sectors around the iris
    lid_half_angle_deg: float = 50.0 # no sclera within this angle of straight up from the iris (under the lash: dark)
    w_boundary: float = 0.8          # teeth/red smoothing: pieces under ~2 w_b / w_data (0.27 mm) wide go
    catch_min_mm2: float = 0.15      # white piece inside the iris this big is a catchlight (kept, as an ellipse);
    catch_max_mm2: float = 2.5       # bigger white inside the iris is sclera the iris now covers
    iris_max_share: float = 0.95     # iris radius at most this share of the eye's minor semi-axis
    clean_band_mm: float = 1.5       # outside the outline, feature colors within this band go back to the skin...
    lash_reach_mm: float = 2.0       # ...except texture black on the raised lash ridge within this reach
    lash_bump_mm: float = 0.04       # (ridge: this high above the ironed-out face)


def _local_cut(mesh, faces, unary, labels0, w_boundary=1.5, iterations=2, edge_scale=None):
    """Alpha-expansion over `faces` only; unary is (len(faces), L), boundary cost w_boundary * edge length
    (* the mean of edge_scale over the edge's two faces, if given: a full-mesh per-face array)."""
    pos = np.full(len(mesh.faces), -1); pos[faces] = np.arange(len(faces))
    a, b = mesh.face_adjacency.T
    k = (pos[a] >= 0) & (pos[b] >= 0)
    ev = mesh.face_adjacency_edges[k]
    w = w_boundary * np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1)
    if edge_scale is not None:
        w = w * 0.5 * (edge_scale[a[k]] + edge_scale[b[k]])
    return _alpha_expansion(len(faces), unary, np.column_stack([pos[a[k]], pos[b[k]]]), w, labels0, iterations)


def _components(mask: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    a, b = mesh.face_adjacency.T
    k = mask[a] & mask[b]
    n = len(mask)
    return connected_components(sparse.coo_matrix((np.ones(int(k.sum())), (a[k], b[k])), shape=(n, n)), directed=False)[1]


def _dist_to_rim(mesh, inside: np.ndarray) -> np.ndarray:
    a, b = mesh.face_adjacency.T
    bd = inside[a] != inside[b]
    ev = mesh.face_adjacency_edges[bd]
    mid = 0.5 * (mesh.vertices[ev[:, 0]] + mesh.vertices[ev[:, 1]])
    return cKDTree(mid).query(mesh.triangles_center)[0] if len(mid) else np.full(len(inside), np.inf)


def _clean_outside(mesh, labels, inside, colors, keep, band_mm, fixed):
    """Feature colors that spill past the outline (texture spikes) go back to the surrounding skin."""
    d = _dist_to_rim(mesh, inside)
    ring = ~inside & (d > 0.3) & (d < band_mm + 1.0) & ~np.isin(labels, colors)
    skin = int(np.bincount(labels[ring], weights=mesh.area_faces[ring]).argmax())
    spill = ~inside & (d < band_mm) & np.isin(labels, colors) & ~keep & ~fixed
    labels[spill] = skin
    return spill, skin


def _plane_xy(mesh, faces, center, u, v):
    d = mesh.triangles_center[faces] - center
    return np.column_stack([d @ u, d @ v])


def lash_keep(mesh: trimesh.Trimesh, labels: np.ndarray, eye: np.ndarray, black: int,
              spec: FeatureSpec | None = None) -> np.ndarray:
    """Texture black outside the eye that is a lash, not a spike: on the raised ridge along the eye
    (higher than spec.lash_bump_mm above the ironed-out face) within spec.lash_reach_mm of the rim, and
    connected to the eye through such faces. Mom's lash flicks are sculpted; texture spikes are not."""
    sp = spec or FeatureSpec()
    d = _dist_to_rim(mesh, eye)
    near = ~eye & (d < sp.lash_reach_mm + 0.5)
    bump = local_bump_height(mesh, near | eye, smooth_radius_mm=2.0)
    cand = near & (d < sp.lash_reach_mm) & (labels == black) & (bump > sp.lash_bump_mm)
    cc = _components(cand | eye, mesh)
    return cand & np.isin(cc, np.unique(cc[eye]))


def fit_iris(xy: np.ndarray, area: np.ndarray, is_dark: np.ndarray, r_max: float) -> tuple[np.ndarray, float]:
    """Circle (radius 0.6-1.0 r_max) that best separates dark (inside) from light (outside) eye faces, by area. Grid
    search. Faces that are neither (area 0) do not vote."""
    c0 = (xy * (area * is_dark)[:, None]).sum(0) / max((area * is_dark).sum(), 1e-9)
    best = (-np.inf, c0, r_max)
    for dx in np.arange(-0.8, 0.81, 0.1):
        for dy in np.arange(-0.8, 0.81, 0.1):
            c = c0 + [dx, dy]
            r = np.hypot(*(xy - c).T)
            for rad in np.arange(0.6 * r_max, r_max + 1e-9, 0.05):
                ins = r <= rad
                score = (area * (ins == is_dark)).sum()
                if score > best[0]:
                    best = (score, c, rad)
    return best[1], float(best[2])


def paint_eye(mesh: trimesh.Trimesh, labels: np.ndarray, eye: np.ndarray, black: int, white: int,
              fixed: np.ndarray | None = None, spec: FeatureSpec | None = None, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, dict]:
    """Paint one eye from a template, placed by the texture: inside the sculpted outline `eye`,
      iris  a circle fitted to the texture's dark area, black, with its catchlights (texture white
            pieces strictly inside it, catch_min_mm2 to catch_max_mm2) as same-area moment ellipses;
      sclera the rest of the eye, white in the angular sectors around the iris where the texture is mostly
            white (never under the lash, within lid_half_angle_deg of up);
      lash  texture black just outside on the raised ridge stays; other black/white spikes outside
            go back to skin."""
    sp = spec or FeatureSpec()
    fixed = np.zeros(len(labels), bool) if fixed is None else fixed
    lab = labels.copy()
    A = mesh.area_faces
    lash = lash_keep(mesh, lab, eye, black, sp)
    spill, skin = _clean_outside(mesh, lab, eye, [black, white], lash, sp.clean_band_mm, fixed)

    faces = np.flatnonzero(eye & ~fixed)
    nrm = (mesh.face_normals[faces] * A[faces, None]).sum(0); nrm /= np.linalg.norm(nrm)
    u, v = _basis(nrm)
    c3 = (mesh.triangles_center[faces] * A[faces, None]).sum(0) / A[faces].sum()
    xy = _plane_xy(mesh, faces, c3, u, v)
    tex_white = lab[faces] == white
    tex_black = lab[faces] == black                              # anything else (skin the texture left inside) is neutral
    S = (xy * A[faces, None]).T @ xy / A[faces].sum()
    minor = 2 * np.sqrt(np.linalg.eigvalsh(S)[0])               # uniform ellipse: variance = semi-axis^2 / 4
    ic, ir = fit_iris(xy, A[faces] * (tex_white | tex_black), tex_black, sp.iris_max_share * minor)
    in_iris = np.hypot(*(xy - ic).T) <= ir

    # catchlights: texture white pieces inside the iris
    wmask = np.zeros(len(lab), bool); wmask[faces[tex_white & in_iris]] = True
    cc = _components(wmask, mesh)
    def ellipse_of(piece, area):
        w = A[faces][piece]
        c = (xy[piece] * w[:, None]).sum(0) / w.sum()
        S = ((xy[piece] - c) * w[:, None]).T @ (xy[piece] - c) / w.sum()
        ev, R = np.linalg.eigh(S)
        ax = 2 * np.sqrt(np.maximum(ev, 1e-6))
        ax *= np.sqrt(area / (np.pi * ax[0] * ax[1]))           # scaled to `area`
        q = (xy - c) @ R
        return ((q[:, 0] / ax[0]) ** 2 + (q[:, 1] / ax[1]) ** 2 <= 1) & in_iris

    catch = np.zeros(len(faces), bool); n_catch = 0
    deep = (ir - np.hypot(*(xy - ic).T)) >= 0.1
    pieces = [(wmask & (cc == cid))[faces] for cid in np.unique(cc[wmask])]
    for piece in pieces:
        area = A[faces][piece].sum()
        if sp.catch_min_mm2 <= area <= sp.catch_max_mm2 and deep[piece].all():
            catch |= ellipse_of(piece, area); n_catch += 1
    if n_catch == 0 and pieces:                                  # every eye gets a catchlight: the white the iris
        inner = [p & deep for p in pieces]                       # overlaps most, capped at catchlight size
        best = max(inner, key=lambda p: A[faces][p].sum())
        area = A[faces][best].sum()
        if area >= sp.catch_min_mm2:
            catch |= ellipse_of(best, min(area, sp.catch_max_mm2)) & deep; n_catch = 1
    # sclera: outside the iris, white in the angular sectors (around the iris) where the texture is mostly white,
    # so sclera is bounded by the iris arc, the rim and radial cuts, never by the texture's straight pixel edges
    out = ~in_iris
    phi = np.arctan2(xy[:, 1] - ic[1], xy[:, 0] - ic[0])
    K = 72
    sec = ((phi + np.pi) / (2 * np.pi) * K).astype(int) % K
    w_wht = np.bincount(sec[out], weights=(A[faces] * tex_white)[out], minlength=K)
    w_blk = np.bincount(sec[out], weights=(A[faces] * tex_black)[out], minlength=K)
    w_neu = np.bincount(sec[out], weights=(A[faces] * ~(tex_white | tex_black))[out], minlength=K)
    cost = np.stack([w_wht, w_blk + w_neu], 1)                  # cost of black, of white, per sector (skin inside the rim: black)
    best_lab, best = None, np.inf
    for s0 in (0, 1):                                            # ring Viterbi: fix sector 0, close the loop
        acc = np.where(np.arange(2) == s0, cost[0], np.inf); back = np.zeros((K, 2), int)
        for k in range(1, K):
            stay, swap = acc, acc[::-1] + sp.sclera_switch_mm2
            back[k] = np.where(stay <= swap, np.arange(2), 1 - np.arange(2))
            acc = np.minimum(stay, swap) + cost[k]
        acc = acc + sp.sclera_switch_mm2 * (np.arange(2) != s0)
        e = int(np.argmin(acc))
        if acc[e] < best:
            path = np.zeros(K, int); path[-1] = e
            for k in range(K - 1, 0, -1):
                path[k - 1] = back[k, path[k]]
            best, best_lab = acc[e], path
    upv = np.array([np.dot(up, u), np.dot(up, v)]); upv /= np.linalg.norm(upv)
    lid = np.cos(phi - np.arctan2(upv[1], upv[0])) > np.cos(np.radians(sp.lid_half_angle_deg))
    sclera = out & (best_lab[sec] == 1) & ~lid
    before = lab[faces].copy()
    lab[faces] = np.where(catch | sclera, white, black)
    info = {"eye_mm2": round(float(A[eye].sum()), 2), "iris_r_mm": round(ir, 2), "catchlights": n_catch,
            "catch_mm2": round(float(A[faces][catch].sum()), 2), "sclera_mm2": round(float(A[faces][sclera].sum()), 2),
            "changed_inside_mm2": round(float(A[faces[before != lab[faces]]].sum()), 2),
            "lash_mm2": round(float(A[lash].sum()), 2), "spill_to_skin_mm2": round(float(A[spill].sum()), 2), "skin": skin}
    return lab, info


def mouth_recess(mesh: trimesh.Trimesh, center, radius_mm: float = 6.0, recess_mm: float = 0.2,
                 seed_mm: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """The open mouth's deepest part: faces sunk more than recess_mm below the ironed-out face, in the recess
    component with the most area within seed_mm of center. Returns (that mask, bump height per face)."""
    center = np.asarray(center, float)
    near = np.zeros(len(mesh.faces), bool)
    near[surface_patch(mesh, center, np.array([0, 0, 1.0]), radius_mm, min_cos=-2.0)] = True
    bump = local_bump_height(mesh, near, smooth_radius_mm=2.5)
    low = near & (bump < -recess_mm)
    cc = _components(low, mesh)
    close = low & (np.linalg.norm(mesh.triangles_center - center, axis=1) < seed_mm)
    if not close.any():
        return np.zeros(len(low), bool), bump
    return low & (cc == np.bincount(cc[close], weights=mesh.area_faces[close]).argmax()), bump


def mouth_cavity(mesh: trimesh.Trimesh, seeds: np.ndarray, center, normal, radius_mm: float = 7.0,
                 ridge_h0: float = 0.8, floor: float = 0.03, curvature_radius_mm: float = 0.2) -> np.ndarray:
    """The open mouth as a cavity: the surface inside the lip edge, undercuts included.

    A mouth is not flat: the lip is a convex ridge (mean curvature ~2-2.5 rad/mm on Trails, smooth skin ~0)
    that rolls into a cavity, and the walls under the lips face away from the viewer. So it is cut on the
    surface, not in a projection: a min cut between `seeds` (faces surely inside: the deep recess, the
    texture's teeth) and the rim of a radius_mm patch, where crossing an edge costs its length times
    floor + exp(-(H+/ridge_h0)^2). The cheapest closed loop around the seeds runs along the lip ridge."""
    center = np.asarray(center, float)
    patch = surface_patch(mesh, center, np.asarray(normal, float), radius_mm, min_cos=-2.0)
    inp = np.zeros(len(mesh.faces), bool); inp[patch] = True
    sub = mesh.submesh([patch], append=True)
    Hp = np.zeros(len(mesh.faces)); Hp[patch] = np.maximum(mean_curvature_field(sub, curvature_radius_mm), 0.0)
    scale = floor + (1 - floor) * np.exp(-(Hp / ridge_h0) ** 2)
    a, b = mesh.face_adjacency.T
    rim = np.zeros(len(inp), bool); e = inp[a] != inp[b]; rim[a[e]] = True; rim[b[e]] = True; rim &= inp
    unary = np.zeros((len(patch), 2))                              # 0 inside, 1 outside
    unary[seeds[patch], 1] = 1e6
    unary[rim[patch] & ~seeds[patch], 0] = 1e6
    res = _local_cut(mesh, patch, unary, (~seeds[patch]).astype(np.int64), w_boundary=1.0, edge_scale=scale, iterations=1)
    out = np.zeros(len(inp), bool); out[patch[res == 0]] = True
    return out


def teeth_prior(mesh: trimesh.Trimesh, mouth: np.ndarray, tex_white: np.ndarray, open_frac: np.ndarray, up,
                min_open: float = 0.35, col_mm: float = 0.15, edge_h: float = 1.0,
                min_teeth_mm: float = 0.3, rim_clear_mm: float = 0.25, max_height_ratio: float = 1.5) -> np.ndarray:
    """Teeth inside the cavity, column by column across the mouth (columns square to its long axis; `up` only
    says which side is the upper lip), from the upper lip down to the teeth's
    sculpted lower edge: the highest convex ridge (mean curvature > edge_h rad/mm) at least min_teeth_mm
    under the lip and rim_clear_mm inside the cavity's rim (the lips are convex too). Concave lines don't count: the lip rolls into the cavity through a groove right above the
    teeth. The texture only says which columns have teeth: white on surface open to view (deep, enclosed
    parts are the open mouth even where the texture whitened them). A column with no ridge (the ridge fades
    out toward the corners) takes the tooth height of the nearest columns that have one; with no ridge at
    all, teeth go down to the lowest such white. Teeth only get shorter toward the corners, so a column taller than max_height_ratio x
    the median column (a fold lower in the cavity taken for the edge) is cut to that. The edge is median- and Gaussian-smoothed across columns and interpolated per face."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    seed = mouth & tex_white & (open_frac >= min_open)
    faces = np.flatnonzero(mouth)
    if not seed.any():
        return seed
    c = mesh.triangles_center[faces]
    n = (mesh.face_normals[faces] * mesh.area_faces[faces, None]).sum(0); n /= np.linalg.norm(n)
    u, v = _basis(n)
    p = np.column_stack([c @ u, c @ v])
    w = mesh.area_faces[faces]
    p0 = p - (w[:, None] * p).sum(0) / w.sum()
    ax = np.linalg.eigh((w[:, None] * p0).T @ p0)[1][:, 1]                # the mouth's long axis
    upv = np.array([np.asarray(up, float) @ u, np.asarray(up, float) @ v])
    perp_dir = np.array([-ax[1], ax[0]])
    perp = perp_dir * (1.0 if float(perp_dir @ upv) >= 0.0 else -1.0)
    x, y = p @ ax, p @ perp                                                # columns run across the mouth
    col = np.floor((x - x.min()) / col_mm).astype(int)
    K = col.max() + 1
    s_ = seed[faces]
    low = np.full(K, np.inf); np.minimum.at(low, col[s_], y[s_])
    top = np.full(K, -np.inf); np.maximum.at(top, col, y)
    H = mean_curvature_field(mesh.submesh([faces], append=True), 0.2)
    ln = (H > edge_h) & (y < top[col] - min_teeth_mm) & (_dist_to_rim(mesh, mouth)[faces] > rim_clear_mm)
    edge = np.full(K, -np.inf); np.maximum.at(edge, col[ln], y[ln])
    has = np.isfinite(low)
    k = np.flatnonzero(has)
    depth = top[k] - low[k]
    ridge = np.isfinite(edge[k])
    if ridge.any():
        depth = np.interp(k, k[ridge], (top[k] - edge[k])[ridge])
    depth = np.minimum(depth, max_height_ratio * np.median(depth))
    bottom = gaussian_filter1d(median_filter(top[k] - depth, size=7, mode="nearest"), 1.5, mode="nearest")
    xc = x.min() + (k + 0.5) * col_mm
    inside = (x >= xc[0] - col_mm) & (x <= xc[-1] + col_mm)
    out = np.zeros(len(mouth), bool)
    out[faces[inside & (y >= np.interp(x, xc, bottom))]] = True
    return out


def paint_mouth(mesh: trimesh.Trimesh, labels: np.ndarray, mouth: np.ndarray, teeth: np.ndarray,
                white: int, red: int, fixed: np.ndarray | None = None,
                spec: FeatureSpec | None = None) -> tuple[np.ndarray, dict]:
    """Inside the mouth (cavity): teeth white, the rest red; white/red spilling past the lip back to skin.
    `teeth` is a prior (teeth_prior); a two-label cut smooths it."""
    sp = spec or FeatureSpec()
    fixed = np.zeros(len(labels), bool) if fixed is None else fixed
    lab = labels.copy()
    A = mesh.area_faces
    spill, skin = _clean_outside(mesh, lab, mouth, [white, red], np.zeros(len(lab), bool), sp.clean_band_mm, fixed)
    f = mouth & ~fixed
    faces = np.flatnonzero(f)
    t0 = teeth[faces]
    unary = np.zeros((len(faces), 2))                              # 0 teeth, 1 red
    unary[:, 0] = sp.w_data * A[faces] * ~t0
    unary[:, 1] = sp.w_data * A[faces] * t0
    t1 = _local_cut(mesh, faces, unary, (~t0).astype(np.int64), w_boundary=sp.w_boundary) == 0
    teeth = np.zeros(len(lab), bool); teeth[faces[t1]] = True
    lab[f & teeth] = white
    lab[f & ~teeth] = red
    return lab, {"mouth_mm2": round(float(A[mouth].sum()), 2), "teeth_mm2": round(float(A[f & teeth].sum()), 2),
                 "red_mm2": round(float(A[f & ~teeth].sum()), 2), "spill_to_skin_mm2": round(float(A[spill].sum()), 2),
                 "skin": skin}


def drop_specks(mesh: trimesh.Trimesh, labels: np.ndarray, colors, where: np.ndarray, max_mm2: float = 0.6,
                fixed: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Pieces of `colors` smaller than max_mm2 that lie entirely in `where` take the color around them (too small to
    print, and around a face they read as dirt: stray lash ticks, pixel specks under an eye)."""
    fixed = np.zeros(len(labels), bool) if fixed is None else fixed
    lab = labels.copy()
    A = mesh.area_faces
    a, b = mesh.face_adjacency.T
    same = lab[a] == lab[b]
    n = len(lab)
    cc = connected_components(sparse.coo_matrix((np.ones(int(same.sum())), (a[same], b[same])), shape=(n, n)), directed=False)[1]
    area = np.bincount(cc, weights=A)
    outside = np.bincount(cc, weights=~where, minlength=len(area)) > 0
    hit = np.isin(lab, colors) & (area[cc] < max_mm2) & ~outside[cc]
    hit &= ~np.isin(cc, np.unique(cc[fixed]))
    bd = cc[a] != cc[b]
    ia, ib = a[bd], b[bd]
    moved = 0.0
    for cid in np.unique(cc[hit]):
        nb = np.r_[lab[ib[cc[ia] == cid]], lab[ia[cc[ib] == cid]]]
        nb = nb[~np.isin(nb, colors)]
        if len(nb):
            sel = cc == cid
            lab[sel] = np.bincount(nb).argmax(); moved += float(A[sel].sum())
    return lab, moved


# ---- whole-feature driver: what a parts file's `features:` section and stage scripts call -------------------------

@dataclass
class Feature:
    """One sculpted feature to paint. kind "eye": center = the texture's black eye; search_mm bounds the
    texture eye taken as its seed. kind "mouth": center = inside the open mouth (the teeth or the recess)."""
    name: str
    kind: str
    center: np.ndarray
    search_mm: float = 4.5
    black: int = 1
    white: int = 2
    red: int = 5


def refine_near(mesh: trimesh.Trimesh, centers: np.ndarray, radius_mm: float = 6.0,
                max_edge_mm: float = 0.12) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Split edges to max_edge_mm within radius_mm of each center (shapes drawn on decimation slivers come out
    as staircases). Returns the new mesh and parent[i] = the input face output face i came from."""
    c = np.asarray(centers, float).reshape(-1, 3)
    sel = lambda V, F: cKDTree(c).query(V[F].mean(1))[0] < radius_mm
    V, F, info = split_long_edges(mesh.vertices, mesh.faces, sel, max_edge_mm=max_edge_mm, rounds=12)
    return trimesh.Trimesh(V, F, process=False), info["parent"]


def lines_near(mesh: trimesh.Trimesh, centers: np.ndarray, radius_mm: float = 9.0) -> np.ndarray:
    """regionpaint.sculpt_lines on the surface within radius_mm of the centers (0 elsewhere): the whole-model
    field costs a lot on a 2M-face figurine, and features only read it within a few mm."""
    from .regionpaint import sculpt_lines
    near = np.flatnonzero(cKDTree(np.asarray(centers, float).reshape(-1, 3)).query(mesh.triangles_center)[0] < radius_mm)
    out = np.zeros(len(mesh.faces))
    out[near] = sculpt_lines(mesh.submesh([near], append=True))
    return out


def _normal_at(mesh, c, r=3.0):
    s = np.linalg.norm(mesh.triangles_center - c, axis=1) < r
    n = (mesh.face_normals[s] * mesh.area_faces[s, None]).sum(0)
    return n / np.linalg.norm(n)


def texture_eye(mesh: trimesh.Trimesh, tex: np.ndarray, center, normal, radius_mm: float,
                black: int, white: int) -> np.ndarray:
    """The texture's eye: black and white faces connected to the face nearest center, within radius_mm."""
    patch = surface_patch(mesh, np.asarray(center, float), normal, radius_mm)
    reg = np.zeros(len(tex), bool)
    reg[patch] = np.isin(tex[patch], [black, white])
    cc = _components(reg, mesh)
    seed = patch[np.argmin(np.linalg.norm(mesh.triangles_center[patch] - center, axis=1))]
    return reg & (cc == cc[seed])


def paint_features(mesh: trimesh.Trimesh, labels: np.ndarray, tex: np.ndarray, lines: np.ndarray,
                   features: list[Feature], up=(0, 0, 1.0), fixed: np.ndarray | None = None,
                   speck_reach_mm: float = 7.0) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Paint every feature (eyes, then mouths), then send specks near them to their surroundings.

    labels: current paint; tex: the texture's own labels (before cleanups, which can erase teeth and eye
    whites); lines: sculpt_lines score. Returns (labels, {name: feature mask}, {name: info})."""
    from .visibility import openness
    lab = labels.copy()
    masks, report = {}, {}
    for f in sorted(features, key=lambda f: f.kind != "eye"):
        c = np.asarray(f.center, float)
        n = _normal_at(mesh, c)
        if f.kind == "eye":
            o = eye_outline(mesh, lines, texture_eye(mesh, tex, c, n, f.search_mm, f.black, f.white), n)
            m = np.zeros(len(lab), bool); m[o.faces] = True
            lab, info = paint_eye(mesh, lab, m, f.black, f.white, fixed=fixed, up=up)
        elif f.kind == "mouth":
            rec, bump = mouth_recess(mesh, c)
            near = np.zeros(len(lab), bool); near[surface_patch(mesh, c, n, 5.0, min_cos=-2.0)] = True
            # surely inside: the deep recess, and texture teeth sunk below the face (white spilled onto the lip is not)
            m = mouth_cavity(mesh, rec | (near & (tex == f.white) & (bump < -0.1)), c, n)
            cav = np.flatnonzero(m)
            op = np.ones(len(lab)); op[cav] = openness(mesh, n_dirs=48, face_index=cav)
            lab, info = paint_mouth(mesh, lab, m, teeth_prior(mesh, m, tex == f.white, op, up), f.white, f.red, fixed=fixed)
        else:
            raise ValueError(f"feature {f.name!r}: kind must be eye or mouth, not {f.kind!r}")
        masks[f.name] = m
        report[f.name] = info
    if features:
        feat = np.any(np.stack(list(masks.values())), axis=0)
        near = cKDTree(np.array([f.center for f in features], float)).query(mesh.triangles_center)[0] < speck_reach_mm
        colors = sorted({c for f in features for c in (f.black, f.white, f.red)})
        lab, moved = drop_specks(mesh, lab, colors, near & ~feat, fixed=fixed)
        report["specks_to_surroundings_mm2"] = round(moved, 2)
    return lab, masks, report


def feature_record(mesh: trimesh.Trimesh, labels: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    """What each feature painted, for regression checks after later stages: its faces and their slots."""
    return {name: {"faces": np.flatnonzero(m), "slots": labels[m].astype(np.int16)} for name, m in masks.items()}


def parse_features(spec: dict | None, resolve) -> list[Feature]:
    """A parts file's `features:` section, {name: {eye|mouth: [x, y, z], search: mm, black/white/red: slot}},
    in model mm at the job's --height. resolve(ref) -> slot object (details.resolve_slot)."""
    out = []
    for name, p in (spec or {}).items():
        kinds = [k for k in ("eye", "mouth") if k in p]
        if len(kinds) != 1:
            raise ValueError(f"feature {name!r}: give exactly one of eye: [x, y, z] or mouth: [x, y, z]")
        out.append(Feature(name, kinds[0], np.asarray(p[kinds[0]], float), float(p.get("search", 4.5)),
                           resolve(p.get("black", "black")).slot, resolve(p.get("white", "white")).slot,
                           resolve(p.get("red", "red")).slot))
    return out
