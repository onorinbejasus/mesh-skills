"""Conforming longest-edge bisection: split long edges where paint boundaries run, keep the mesh watertight.

Why: decimation leaves long slivers (2-3 mm on a 0.4 mm mesh). PrusaSlicer's sub-triangle paint grid on a
sliver is made of slivers too, so one off leaf draws a whisker across the skin and a boundary through a
sliver fan comes out spiky. Splitting the long edges of faces near a boundary, and only there, gives the
paint grid round cells where it needs them at a small face-count cost.
"""
from __future__ import annotations

import numpy as np


def split_long_edges(V: np.ndarray, F: np.ndarray, select_fn, max_edge_mm: float, rounds: int = 12) -> tuple[np.ndarray, np.ndarray, dict]:
    """Bisect the longest edge of every selected face longer than max_edge_mm, round after round.

    select_fn(V, F) -> bool mask of faces that may be refined (re-evaluated every round).
    Each round splits a set of edges no two of which share a face, so every split face becomes two
    faces and neighbors stay conforming (no T-junctions). Orientation is kept. info["parent"][i] is the
    input face that output face i came from (carry per-face data across)."""
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64).copy()
    n0 = len(F)
    parent = np.arange(n0)
    for rnd in range(rounds):
        e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)          # (n, 3, 2) as ordered in the face
        L = np.linalg.norm(V[e[..., 0]] - V[e[..., 1]], axis=2)
        k = L.argmax(1)
        cand = np.flatnonzero(select_fn(V, F) & (L.max(1) > max_edge_mm))
        if not len(cand):
            break
        key = np.sort(e.reshape(-1, 2), axis=1)
        key = key[:, 0] * (len(V) + 1) + key[:, 1]                                   # (3n,) undirected edge ids
        # faces per edge id
        order = np.argsort(key, kind="stable")
        ks = key[order]
        # greedy matching, longest first: an edge is split only if none of its faces is already being split
        cand = cand[np.argsort(-L[cand, k[cand]])]
        touched = np.zeros(len(F), bool)
        split = {}                                                                     # edge id -> new vertex index
        newV = []
        for f in cand:
            if touched[f]:
                continue
            eid = key[3 * f + k[f]]
            lo, hi = np.searchsorted(ks, eid), np.searchsorted(ks, eid, side="right")
            faces = order[lo:hi] // 3
            if touched[faces].any():
                continue
            touched[faces] = True
            a, b = e[f, k[f]]
            split[int(eid)] = len(V) + len(newV)
            newV.append(0.5 * (V[a] + V[b]))
        if not split:
            break
        V = np.vstack([V, np.array(newV)])
        out = [F[~touched]]
        par = [parent[~touched]]
        for f in np.flatnonzero(touched):
            for j in range(3):
                eid = int(key[3 * f + j])
                if eid in split:
                    m = split[eid]
                    a, b = F[f, j], F[f, (j + 1) % 3]
                    c = F[f, (j + 2) % 3]
                    out.append(np.array([[a, m, c], [m, b, c]]))
                    par.append(np.array([parent[f], parent[f]]))
                    break
        F = np.vstack(out)
        parent = np.concatenate(par)
    return V, F, {"faces_before": int(n0), "faces_after": int(len(F)), "rounds": rnd + 1, "parent": parent}
