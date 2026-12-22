"""Per-face openness: how much of the sky each triangle can see.

For every face, rays are cast from just above the surface in directions spread over
its outward hemisphere. Openness = fraction of rays that escape without hitting the
model. Mouth pouches, ear canals and nostrils score near 0; cheeks score near 1.

Why it matters: Meshy textures come from images projected from outside cameras, so
surfaces no camera can see (low openness) get guessed, smeared colors. Openness lets
the pipeline treat those areas as untrusted and lets edits select a cavity by what
it is (enclosed surface) instead of by a shape drawn from one view.
"""
from __future__ import annotations

import time

import numpy as np
import trimesh


def fibonacci_directions(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def openness(mesh: trimesh.Trimesh, n_dirs: int = 48, face_index: np.ndarray | None = None,
             eps: float = 0.02, verbose: bool = False) -> np.ndarray:
    """Fraction (0..1) of outward-hemisphere rays that escape, per face (or per face_index)."""
    idx = np.arange(len(mesh.faces)) if face_index is None else np.asarray(face_index)
    centers = mesh.triangles_center[idx]
    normals = mesh.face_normals[idx]
    escaped = np.zeros(len(idx))
    cast = np.zeros(len(idx))
    t0 = time.time()
    for d in fibonacci_directions(n_dirs):
        ok = normals @ d > 0.05
        if not ok.any():
            continue
        origins = centers[ok] + normals[ok] * eps
        hit = mesh.ray.intersects_any(origins, np.broadcast_to(d, origins.shape).copy())
        escaped[ok] += ~hit
        cast[ok] += 1
    if verbose:
        print(f"      openness: {len(idx):,} faces x {n_dirs} directions in {time.time() - t0:.1f}s"
              + ("" if "embree" in type(mesh.ray).__module__ else " (slow ray engine; pip install embreex)"))
    return np.where(cast > 0, escaped / np.maximum(cast, 1), 0.0)


def enclosed_components(mesh: trimesh.Trimesh, enclosed: np.ndarray) -> np.ndarray:
    """Label connected patches of enclosed faces (-1 for faces that are not enclosed)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    adj = mesh.face_adjacency
    both = enclosed[adj[:, 0]] & enclosed[adj[:, 1]]
    a = adj[both]
    n = len(mesh.faces)
    g = sparse.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    return np.where(enclosed, comp, -1)


def _continues_open_color(mesh: trimesh.Trimesh, labels: np.ndarray, enclosed: np.ndarray) -> np.ndarray:
    """Enclosed faces in a same-color region that shares an edge with an open face of that color."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    adj = mesh.face_adjacency
    same = labels[adj[:, 0]] == labels[adj[:, 1]]
    inside = same & enclosed[adj[:, 0]] & enclosed[adj[:, 1]]
    n = len(labels)
    g = sparse.coo_matrix((np.ones(inside.sum()), (adj[inside, 0], adj[inside, 1])), shape=(n, n))
    _, region = connected_components(g, directed=False)
    rim = same & (enclosed[adj[:, 0]] != enclosed[adj[:, 1]])
    rim_faces = np.where(enclosed[adj[rim, 0]], adj[rim, 0], adj[rim, 1])
    touches = np.zeros(region.max() + 1, bool)
    touches[region[rim_faces]] = True
    return enclosed & touches[region]


def unify_enclosed(mesh: trimesh.Trimesh, labels: np.ndarray, open_frac: np.ndarray, threshold: float = 0.15,
                   min_area_mm2: float = 1.0, keep: set[int] | None = None) -> tuple[np.ndarray, list[dict]]:
    """Give each enclosed patch one filament: its area-weighted majority.

    The texture inside a cavity is a guess, so per-triangle matching there only adds
    noise and tool changes. Faces on `keep` slots (e.g. white teeth) are left alone, and
    so is color that runs in unbroken from the open surface next to the patch: where an
    arm presses on a shirt, the arm's hidden side is skin in the texture and the shirt's
    is black, and one majority painted the arm black (bellsprout, 2026-12-21).
    """
    keep = keep or set()
    enclosed = open_frac < threshold
    comp = enclosed_components(mesh, enclosed)
    continued = _continues_open_color(mesh, labels, enclosed)
    area = mesh.area_faces
    out = labels.copy()
    log = []
    for c in np.unique(comp[comp >= 0]):
        m = comp == c
        a = area[m].sum()
        if a < min_area_mm2:
            continue
        voters = m & ~np.isin(labels, list(keep))
        cand = voters & ~continued
        if not cand.any():
            continue
        vals, inv = np.unique(labels[voters], return_inverse=True)
        major = vals[np.bincount(inv, weights=area[voters]).argmax()]
        changed = cand & (labels != major)
        out[changed] = major
        if changed.any():
            ctr = mesh.triangles_center[m].mean(0)
            log.append({"center_mm": [round(float(x), 1) for x in ctr], "area_mm2": round(float(a), 1),
                        "slot": int(major), "changed_mm2": round(float(area[changed].sum()), 1)})
    return out, sorted(log, key=lambda d: -d["area_mm2"])
