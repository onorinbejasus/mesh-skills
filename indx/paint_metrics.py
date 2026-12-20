"""Measurable paint quality, so a cleanup can be judged by numbers before anyone looks at a render.

Per-face metrics (on a fine mesh carrying one label per face):
  fragments        pieces under 1 mm^2 / 5 mm^2 that are not protected features (specks, blotches)
  thin_mm2         area of label regions narrower than the nozzle (unprintable slivers)
  crease_share     share of boundary length that runs within `reach_mm` of a sculpted line
Image metric (what the user sees in PrusaSlicer):
  turning          total absolute turning of label contours per mm of contour, in a rendered view
                   (a circle of radius r scores 1/r; staircases and wobble score far higher)
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from . import subpaint as SP
from .regionpaint import components, thin_faces


def fragments(mesh: trimesh.Trimesh, labels: np.ndarray, protect: np.ndarray | None = None,
              face_mask: np.ndarray | None = None) -> dict:
    k, comp = components(mesh, labels)
    area = np.bincount(comp, weights=mesh.area_faces, minlength=k)
    ok = np.ones(k, bool)
    if protect is not None:
        ok[np.unique(comp[protect])] = False
    if face_mask is not None:
        inside = np.zeros(k, bool)
        inside[np.unique(comp[face_mask])] = True
        ok &= inside
    return {"lt1mm2": int(((area < 1) & ok).sum()), "lt5mm2": int(((area < 5) & ok).sum()),
            "lt5mm2_area": round(float(area[(area < 5) & ok].sum()), 2)}


def thin_area(mesh: trimesh.Trimesh, labels: np.ndarray, min_width_mm: float = 0.4,
              face_mask: np.ndarray | None = None) -> float:
    thin = thin_faces(mesh, labels, min_width_mm)
    if face_mask is not None:
        thin &= face_mask
    return round(float(mesh.area_faces[thin].sum()), 2)


def crease_share(mesh: trimesh.Trimesh, labels: np.ndarray, lines: np.ndarray, line_z: float = 2.5,
                 reach_mm: float = 0.25, face_mask: np.ndarray | None = None) -> float:
    """Share of boundary length within reach_mm of a sculpted-line face (regionpaint.sculpt_lines > line_z)."""
    a, b = mesh.face_adjacency.T
    ev = mesh.face_adjacency_edges
    bd = labels[a] != labels[b]
    if face_mask is not None:
        bd &= face_mask[a] & face_mask[b]
    if not bd.any():
        return 0.0
    mid = 0.5 * (mesh.vertices[ev[bd, 0]] + mesh.vertices[ev[bd, 1]])
    length = np.linalg.norm(mesh.vertices[ev[bd, 0]] - mesh.vertices[ev[bd, 1]], axis=1)
    sculpt = lines > line_z
    d, _ = cKDTree(mesh.triangles_center[sculpt]).query(mid, distance_upper_bound=reach_mm, workers=-1)
    return round(float(length[np.isfinite(d)].sum() / length.sum()), 3)


def label_image(mesh: trimesh.Trimesh, face_label_fn, center, size_mm: float, cam_dir, px_mm: float = 0.03):
    """Orthographic label map: face_label_fn(face_ids, bary) -> labels; 0 where no hit."""
    cd = np.asarray(cam_dir, float)
    cd /= np.linalg.norm(cd)
    up = np.array([0.0, 0.0, 1.0]) if abs(cd[2]) < 0.92 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, cd)
    right /= np.linalg.norm(right)
    up2 = np.cross(cd, right)
    res = int(round(size_mm / px_mm))
    t = (np.arange(res) + 0.5) / res - 0.5
    gx, gy = np.meshgrid(t * size_mm, -t * size_mm)
    org = np.asarray(center, float) + gx.reshape(-1, 1) * right + gy.reshape(-1, 1) * up2 - cd * 200.0
    dirs = np.repeat(cd[None], len(org), axis=0)
    fid, ray, loc = mesh.ray.intersects_id(org, dirs, multiple_hits=False, return_locations=True)
    img = np.zeros(res * res, np.int32)
    if len(fid):
        bary = trimesh.triangles.points_to_barycentric(mesh.triangles[fid], loc)
        img[ray] = face_label_fn(fid, bary)
    return img.reshape(res, res)


def codes_label_fn(codes: np.ndarray, base: int):
    """face_label_fn for PrusaSlicer paint codes (sub-triangle detail included)."""
    def fn(fid, bary):
        out = np.empty(len(fid), np.int32)
        order = np.argsort(fid)
        f_sorted = fid[order]
        starts = np.flatnonzero(np.r_[True, f_sorted[1:] != f_sorted[:-1]])
        ends = np.r_[starts[1:], len(f_sorted)]
        for s, e in zip(starts, ends):
            rows = order[s:e]
            code = str(codes[f_sorted[s]])
            if len(code) <= 2:
                out[rows] = SP.lookup(code, base, bary[rows][:1])[0] if code else base
            else:
                out[rows] = SP.lookup(code, base, bary[rows])
        return out
    return fn


def turning_density(img: np.ndarray, px_mm: float, min_len_mm: float = 1.0, blur_mm: float = 0.1) -> dict:
    """Absolute turning (rad) per mm of label contour, from sub-pixel contours of each label mask
    (masks blurred by blur_mm, about a quarter of the nozzle: detail finer than that cannot print, and
it hides the pixel grid). Contours shorter than
    min_len_mm (specks) are reported separately by count."""
    total_turn, total_len, short = 0.0, 0.0, 0
    for s in np.unique(img):
        if s == 0:
            continue
        m = gaussian_filter((img == s).astype(float), blur_mm / px_mm)
        for c in find_contours(m, 0.5):
            if len(c) < 4:
                short += 1
                continue
            seg = np.diff(c, axis=0)
            ln = np.linalg.norm(seg, axis=1)
            L = ln.sum() * px_mm
            if L < min_len_mm:
                short += 1
                continue
            ang = np.arctan2(seg[:, 0], seg[:, 1])
            d = np.diff(ang)
            d = (d + np.pi) % (2 * np.pi) - np.pi
            total_turn += float(np.abs(d).sum())
            total_len += L
    return {"rad_per_mm": round(total_turn / max(total_len, 1e-9), 3), "contour_mm": round(total_len, 1),
            "short_contours": short}
