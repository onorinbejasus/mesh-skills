"""Turn a textured GLB into a mesh whose every triangle is assigned to an INDX slot.

Steps: load + orient + scale -> optional subdivision -> sample per-face color ->
pick the best subset of loaded filaments -> nearest-color assignment in CIELAB ->
majority smoothing -> remove tiny islands (they cost tool changes for nothing).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components


# ---------- color math ----------

def hex_to_srgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def linear_to_lab(rgb: np.ndarray) -> np.ndarray:
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = rgb @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray,
                 kL: float = 1.0, kC: float = 1.0, kH: float = 1.0) -> np.ndarray:
    """Vectorized CIEDE2000 perceptual color difference (Sharma, Wu & Dalal 2005).

    Supports arbitrary broadcastable shapes ending in 3 (e.g. (F, 1, 3) vs (1, S, 3)).
    Parametric weights (kL, kC, kH): for palette matching on shaded 3D textures, (kL=2.0, kC=0.5)
    tolerates baked lighting shadows while preventing high-chroma spools (e.g. bright red) from
    swallowing muted/shaded skin tones.
    """
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = 0.5 * (C1 + C2)
    Cbar7 = Cbar ** 7
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    prod_C = C1p * C2p
    dh = h2p - h1p
    dhp = np.where(prod_C == 0.0, 0.0,
                   np.where(np.abs(dh) <= 180.0, dh,
                            np.where(dh > 180.0, dh - 360.0, dh + 360.0)))
    dHp = 2.0 * np.sqrt(prod_C) * np.sin(np.radians(0.5 * dhp))

    Lbarp = 0.5 * (L1 + L2)
    Cbarp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hbarp = np.where(prod_C == 0.0, hsum,
                     np.where(np.abs(dh) <= 180.0, 0.5 * hsum,
                              np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0))))

    T = (1.0
         - 0.17 * np.cos(np.radians(hbarp - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hbarp))
         + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0)))

    dtheta = 30.0 * np.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    Cbarp7 = Cbarp ** 7
    RC = 2.0 * np.sqrt(Cbarp7 / (Cbarp7 + 25.0 ** 7))
    Lm50_2 = (Lbarp - 50.0) ** 2
    SL = 1.0 + (0.015 * Lm50_2) / np.sqrt(20.0 + Lm50_2)
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    tL = dLp / (kL * SL)
    tC = dCp / (kC * SC)
    tH = dHp / (kH * SH)
    return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + RT * tC * tH, 0.0))


# Shading-tolerant CIEDE2000 weights for filament assignment on textured 3D meshes:
# baked shadows shift L* heavily while material identity lives in chroma & hue.
_MATCH_KL, _MATCH_KC, _MATCH_KH = 2.0, 0.5, 1.0


# ---------- loading ----------

def _uv_coord(u: np.ndarray) -> np.ndarray:
    """Clamp atlas UVs in [0, 1] without wrapping 1.0 -> 0.0; wrap only genuine tiled UVs outside [0, 1]."""
    in_unit = (u >= -1e-4) & (u <= 1.0 + 1e-4)
    wrapped = np.mod(u, 1.0)
    return np.where(in_unit, np.clip(u, 0.0, 1.0), wrapped)


def _sample_bilinear(lin: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sample on an (H, W, 3) linear-RGB image at normalized UVs."""
    h, w = lin.shape[:2]
    fx = _uv_coord(u) * (w - 1)
    fy = (1.0 - _uv_coord(v)) * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[:, None]
    wy = (fy - y0)[:, None]
    c00 = lin[y0, x0]
    c10 = lin[y0, x1]
    c01 = lin[y1, x0]
    c11 = lin[y1, x1]
    return (c00 * (1.0 - wx) + c10 * wx) * (1.0 - wy) + (c01 * (1.0 - wx) + c11 * wx) * wy


def _face_colors_linear(vis, faces: np.ndarray, uv: np.ndarray | None,
                        vcol: np.ndarray | None, samples: int = 7) -> np.ndarray:
    """Average linear-RGB color per face, sampled from texture, vertex colors or material."""
    mat = getattr(vis, "material", None)
    factor = np.ones(3)
    if mat is not None and getattr(mat, "baseColorFactor", None) is not None:
        bf = np.asarray(mat.baseColorFactor[:3], float)
        factor = bf / 255.0 if bf.max() > 1.0 else bf  # handle uint8 (0..255) or float (0..1)
    tex = getattr(mat, "baseColorTexture", None) if mat is not None else None

    if tex is None or uv is None:
        if vcol is not None:
            return srgb_to_linear(vcol)[faces].mean(1)
        return np.tile(factor, (len(faces), 1))

    img = np.asarray(tex.convert("RGB"), float) / 255.0
    lin = srgb_to_linear(img)
    tri_uv = uv[faces]                             # (F,3,2)
    centroid = tri_uv.mean(1)
    if samples <= 1:
        pts, wts = [centroid], [1.0]
    elif samples >= 7:
        # 7-point symmetric Dunavant triangle quadrature (exact up to degree 3).
        a1, b1 = 0.059715871789770, 0.470142064105115
        a2, b2 = 0.797426985353087, 0.101286507323456
        w0, w1, w2 = 0.225, 0.132394152788506, 0.125939180544827
        v0, v1, v2 = tri_uv[:, 0], tri_uv[:, 1], tri_uv[:, 2]
        pts = [
            centroid,
            a1 * v0 + b1 * v1 + b1 * v2,
            b1 * v0 + a1 * v1 + b1 * v2,
            b1 * v0 + b1 * v1 + a1 * v2,
            a2 * v0 + b2 * v1 + b2 * v2,
            b2 * v0 + a2 * v1 + b2 * v2,
            b2 * v0 + b2 * v1 + a2 * v2,
        ]
        wts = [w0, w1, w1, w1, w2, w2, w2]
    else:
        pts = [centroid] + [(2 * centroid + tri_uv[:, i]) / 3 for i in range(3)]
        wts = [1.0 / len(pts)] * len(pts)

    acc = np.zeros((len(faces), 3))
    for p, wt in zip(pts, wts):
        acc += wt * _sample_bilinear(lin, p[:, 0], p[:, 1])
    return acc * factor


def load_model(path: str, height_mm: float, y_up: bool = True, max_edge_mm: float | None = 1.0,
               max_faces: int = 2_000_000) -> tuple[trimesh.Trimesh, np.ndarray, dict]:
    """Load GLB/OBJ, scale to height, optionally subdivide, sample colors, merge.

    Returns (mesh in mm, Z-up, centered, grounded), per-face linear RGB, and info.
    Subdivision happens before color sampling, with UVs carried along, so the
    smaller triangles let color borders follow the texture more closely.
    Splitting is uniform per level, which keeps the mesh free of T-junctions.
    """
    scene = trimesh.load(path, force="scene")
    parts = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not parts:
        raise ValueError(f"No triangle meshes in {path}")

    rot = (trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]) if y_up else np.eye(4))[:3, :3]
    all_v = np.concatenate([p.vertices for p in parts]) @ rot.T
    scale = height_mm / np.ptp(all_v[:, 2])

    # Pick one subdivision level for all parts based on the 90th percentile edge length.
    total_faces = sum(len(p.faces) for p in parts)
    edges = np.concatenate([np.linalg.norm(p.vertices[p.faces[:, [1, 2, 0]]] - p.vertices[p.faces], axis=2).ravel()
                            for p in parts]) * scale
    p90 = float(np.percentile(edges, 90))
    levels = 0
    if max_edge_mm:
        while p90 / 2 ** levels > max_edge_mm and total_faces * 4 ** (levels + 1) <= max_faces:
            levels += 1

    verts, faces, rgbs, off = [], [], [], 0
    for p in parts:
        v = (p.vertices @ rot.T) * scale
        f = p.faces
        uv = getattr(p.visual, "uv", None)
        vc = None
        if isinstance(p.visual, trimesh.visual.ColorVisuals) and p.visual.kind == "vertex":
            vc = p.visual.vertex_colors[:, :3] / 255.0
        attrs = {k: a for k, a in (("uv", uv), ("vc", vc)) if a is not None}
        for _ in range(levels):
            if attrs:
                v, f, attrs = trimesh.remesh.subdivide(v, f, vertex_attributes=attrs)
            else:
                v, f = trimesh.remesh.subdivide(v, f)
        rgbs.append(_face_colors_linear(p.visual, f, attrs.get("uv"), attrs.get("vc")))
        verts.append(v)
        faces.append(f + off)
        off += len(v)

    mesh = trimesh.Trimesh(np.concatenate(verts), np.concatenate(faces), process=False)
    face_rgb = np.concatenate(rgbs)
    # Weld UV-seam duplicates so the surface is connected (faces keep their order).
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    info = {"parts": len(parts), "source_faces": total_faces, "subdivision_levels": levels,
            "faces": len(mesh.faces), "edge_p90_mm_before": round(p90, 3),
            "size_mm": [round(float(x), 1) for x in mesh.extents]}
    return mesh, face_rgb, info


# ---------- palette assignment ----------

@dataclass
class Slot:
    slot: int
    name: str
    color: str
    preset: str
    lab: np.ndarray = field(repr=False, default=None)

    def __post_init__(self):
        self.lab = linear_to_lab(srgb_to_linear(hex_to_srgb(self.color))[None])[0]


def choose_slots(face_lab: np.ndarray, area: np.ndarray, slots: list[Slot], max_colors: int,
                 min_color_area_mm2: float = 2.0, min_gain_de: float = 8.0) -> list[Slot]:
    """Greedy pick of the slot subset that minimizes area-weighted color error.

    Stops adding filaments only when no remaining one would be clearly better
    (by min_gain_de) on at least min_color_area_mm2 of surface. This is an
    absolute area, so small but distinct details (eyes, a mouth) still earn a filament.
    """
    pal = np.stack([s.lab for s in slots])
    d = delta_e_2000(face_lab[:, None, :], pal[None, :, :], _MATCH_KL, _MATCH_KC, _MATCH_KH)  # (F,S)
    chosen: list[int] = []
    best = np.full(len(face_lab), np.inf)
    for _ in range(min(max_colors, len(slots))):
        if chosen:
            helped = [area[d[:, j] < best - min_gain_de].sum() if j not in chosen else 0.0
                      for j in range(len(slots))]
            if max(helped) < min_color_area_mm2:
                break
        gains = [(area * np.minimum(best, d[:, j])).sum() if j not in chosen else np.inf
                 for j in range(len(slots))]
        j = int(np.argmin(gains))
        chosen.append(j)
        best = np.minimum(best, d[:, j])
    return [slots[j] for j in chosen]


def _adjacency(mesh: trimesh.Trimesh) -> sparse.csr_matrix:
    """Face adjacency weighted by shared edge length (mm)."""
    adj = mesh.face_adjacency
    ev = mesh.face_adjacency_edges
    elen = np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1)
    elen = np.maximum(elen, 1e-9)
    n = len(mesh.faces)
    a = sparse.coo_matrix((np.r_[elen, elen], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                          shape=(n, n))
    return a.tocsr()


def smooth_labels(labels: np.ndarray, A: sparse.csr_matrix, k: int, iters: int) -> np.ndarray:
    """Shared-border-length-weighted majority vote of each face with its neighbors (removes speckle)."""
    n = len(labels)
    deg = np.asarray(A.sum(1)).ravel()
    # Self-weight is 0.5x of a face's incident border perimeter (ties stay with current label).
    M = A + sparse.diags(np.maximum(0.5 * deg, 1e-6), format="csr")
    tie = np.maximum(0.25 * deg, 1e-7)
    for _ in range(iters):
        onehot = sparse.csr_matrix((np.ones(n), (np.arange(n), labels)), shape=(n, k))
        votes = (M @ onehot).toarray()
        votes[np.arange(n), labels] += tie
        labels = votes.argmax(1)
    return labels


def remove_islands(labels: np.ndarray, A: sparse.csr_matrix, area: np.ndarray, pal: np.ndarray,
                   min_area_mm2: float, keep_contrast_de: float = 30.0, tiny_mm2: float = 0.3,
                   passes: int = 3) -> np.ndarray:
    """Merge small same-color patches into their surroundings, unless they are real details.

    A patch under min_area_mm2 is merged only when its color is close to the
    surrounding color (dE2000 < keep_contrast_de), i.e. it is shading noise. High
    contrast patches (white eyes on skin) are kept unless smaller than tiny_mm2,
    which is below what a 0.4 mm nozzle can draw anyway. Neighbor votes are weighted
    by shared border length (A.data), not neighbor triangle area.
    """
    k = len(pal)
    label_de = delta_e_2000(pal[:, None, :], pal[None, :, :])
    A = A.tocoo()
    for _ in range(passes):
        same = labels[A.row] == labels[A.col]
        g = sparse.coo_matrix((np.ones(same.sum()), (A.row[same], A.col[same])), shape=A.shape)
        ncomp, comp = connected_components(g, directed=False)
        comp_area = np.bincount(comp, weights=area, minlength=ncomp)
        small_comp = comp_area < min_area_mm2
        if not small_comp.any():
            break
        small = small_comp[comp]
        # For each small component, weight neighboring labels by shared border length.
        border = small[A.row] & (comp[A.row] != comp[A.col])
        votes = sparse.coo_matrix((A.data[border], (comp[A.row[border]], labels[A.col[border]])),
                                  shape=(ncomp, k)).toarray()
        has_vote = votes.sum(1) > 0
        new_label = votes.argmax(1)
        comp_label = np.zeros(ncomp, int)
        comp_label[comp] = labels
        similar = label_de[comp_label, new_label] < keep_contrast_de
        merge = small_comp & has_vote & (similar | (comp_area < tiny_mm2))
        if not merge.any():
            break
        upd = merge[comp]
        labels = labels.copy()
        labels[upd] = new_label[comp[upd]]
    return labels


@dataclass
class ColorResult:
    mesh: trimesh.Trimesh
    face_slot: np.ndarray            # INDX slot number (1..8) per face
    used: list[Slot]
    area_by_slot: dict[int, float]
    mean_delta_e: float
    true_lab: np.ndarray = field(repr=False, default=None)   # sampled texture color per face (CIELAB)


def cluster_colors(face_lab: np.ndarray, area: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Replace each face color with its color-region centroid (area-weighted k-means in Lab).

    Mapping regions instead of single faces keeps one material (e.g. skin) on one
    filament instead of flickering between the two nearest filaments.
    """
    from scipy.cluster.vq import kmeans2, vq
    rng = np.random.default_rng(seed)
    n = len(face_lab)
    idx = rng.choice(n, size=min(n, 150_000), replace=False, p=area / area.sum())
    cent, _ = kmeans2(face_lab[idx], k, seed=seed, minit="++")
    lbl, _ = vq(face_lab, cent)
    return cent[lbl]


def assign_colors(mesh: trimesh.Trimesh, face_rgb: np.ndarray, slots: list[Slot], max_colors: int = 8,
                  smooth_iters: int = 2, min_island_mm2: float = 4.0, min_color_area_mm2: float = 2.0,
                  regions: int = 16, outlier_de: float = 25.0) -> ColorResult:
    area = mesh.area_faces
    true_lab = linear_to_lab(np.clip(face_rgb, 0, 1))
    region_lab = cluster_colors(true_lab, area, regions) if regions else true_lab
    used = choose_slots(true_lab, area, slots, max_colors, min_color_area_mm2)
    pal = np.stack([s.lab for s in used])

    def nearest(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = delta_e_2000(lab[:, None, :], pal[None, :, :], _MATCH_KL, _MATCH_KC, _MATCH_KH)
        return d.argmin(1), d

    # Region mapping keeps big areas consistent; faces whose own color is far from
    # their region's filament (small distinct details the k-means swallowed) keep their own match.
    labels, _ = nearest(region_lab)
    own, d_own = nearest(true_lab)
    outlier = d_own[np.arange(len(labels)), labels] - d_own[np.arange(len(labels)), own] > outlier_de
    labels = np.where(outlier, own, labels)

    A = _adjacency(mesh)
    if smooth_iters:
        labels = smooth_labels(labels, A, len(used), smooth_iters)
    if min_island_mm2 > 0:
        labels = remove_islands(labels, A, area, pal, min_island_mm2)

    de = delta_e_2000(true_lab, pal[labels])
    slot_no = np.array([s.slot for s in used])[labels]
    area_by = {s.slot: float(area[labels == i].sum()) for i, s in enumerate(used)}
    used = [s for s in used if area_by[s.slot] > 0]
    return ColorResult(mesh, slot_no, used, {k: v for k, v in area_by.items() if v > 0},
                       float((de * area).sum() / area.sum()), true_lab)


def merge_unprintable(mesh, labels: np.ndarray, min_area_mm2: float, protect: np.ndarray | None = None,
                      passes: int = 6) -> tuple[np.ndarray, int, float]:
    """Merge color pieces smaller than the nozzle can draw into their main neighbor (weighted by shared
    border length), whatever their contrast: they can't print as their own color, and each one can cost
    a tool change. Pieces that contain a protected face (the user's hand paint) are left alone.
    Returns (labels, pieces, mm²)."""
    adj = mesh.face_adjacency
    ev = mesh.face_adjacency_edges
    elen = np.maximum(np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1), 1e-9)
    ew = np.r_[elen, elen]
    area = mesh.area_faces
    n = len(labels)
    labels = labels.copy()
    merged, merged_area = 0, 0.0
    for _ in range(passes):
        same = labels[adj[:, 0]] == labels[adj[:, 1]]
        g = sparse.coo_matrix((np.ones(same.sum()), (adj[same, 0], adj[same, 1])), shape=(n, n))
        ncomp, comp = connected_components(g, directed=False)
        comp_area = np.bincount(comp, weights=area, minlength=ncomp)
        small_comp = comp_area < min_area_mm2
        if protect is not None and protect.any():
            small_comp[np.unique(comp[protect])] = False
        if not small_comp.any():
            break
        r, c = np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]]
        border = small_comp[comp[r]] & (comp[r] != comp[c])
        k = int(labels.max()) + 1
        votes = sparse.coo_matrix((ew[border], (comp[r[border]], labels[c[border]])), shape=(ncomp, k)).toarray()
        merge = small_comp & (votes.sum(1) > 0)
        if not merge.any():
            break
        upd = merge[comp]
        merged += int(merge.sum())
        merged_area += float(comp_area[merge].sum())
        labels[upd] = votes.argmax(1)[comp[upd]]
    return labels, merged, merged_area
