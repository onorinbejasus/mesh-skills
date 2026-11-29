"""Sub-triangle paint geometry for PrusaSlicer's mmu_segmentation codes (TriangleSelector).

A code is a tree. Split node: 2 bits sides-to-split (1..3), 2 bits special side; children follow.
Leaf: 2 bits state (3 = extended: +4 bits, state 3+n). Child geometry follows TriangleSelector::perform_split
(vertices rotated so the special side comes first); children are serialized in reverse order.
Points are barycentric coordinates in the parent triangle (rows sum to 1).
"""
from __future__ import annotations
import numpy as np
from .userpaint import _bits, _parse

REVERSED = True   # children stored last-to-first (checked against the user's brush strokes)


def children(tri: np.ndarray, split: int, special: int) -> list[np.ndarray]:
    """tri: 3x3 barycentric corners of a node. Returns child corner arrays in creation order."""
    v = [tri[(special + j) % 3] for j in range(3)]
    if split == 1:
        m = (v[1] + v[2]) / 2
        return [np.array([v[0], v[1], m]), np.array([m, v[2], v[0]])]
    if split == 2:
        a = (v[0] + v[1]) / 2; b = (v[0] + v[2]) / 2
        return [np.array([v[0], a, b]), np.array([a, v[1], b]), np.array([v[1], v[2], b])]
    a = (v[0] + v[1]) / 2; b = (v[1] + v[2]) / 2; c = (v[2] + v[0]) / 2
    return [np.array([v[0], a, c]), np.array([a, v[1], b]), np.array([b, v[2], c]), np.array([a, b, c])]


def leaves(code: str, base: int, reversed_order: bool | None = None) -> list[tuple[np.ndarray, int]]:
    """(barycentric corners, extruder) for every leaf of a code."""
    if not code:
        return [(np.eye(3), base)]
    rev = REVERSED if reversed_order is None else reversed_order
    out = []

    def walk(node, tri):
        if node[0] == "leaf":
            out.append((tri, node[1] or base)); return
        _, split, special, kids = node
        geo = children(tri, split, special)
        if rev:
            geo = geo[::-1]
        for k, g in zip(kids, geo):
            walk(k, g)
    walk(_parse(_bits(code)), np.eye(3))
    return out


def _put(out, v, n):
    out.extend((v >> k) & 1 for k in range(n))


def encode(tree) -> str:
    """tree: int (leaf extruder >= 1) or list of 4 subtrees in creation order (4-way split, special 0)."""
    bits: list[int] = []

    def rec(t):
        if isinstance(t, (int, np.integer)):
            s = int(t); _put(bits, 0, 2)
            if s < 3: _put(bits, s, 2)
            else: _put(bits, 3, 2); _put(bits, s - 3, 4)
            return
        _put(bits, 3, 2); _put(bits, 0, 2)
        for k in (t[::-1] if REVERSED else t):
            rec(k)
    rec(tree)
    while len(bits) % 4:
        bits.append(0)
    hexs = "".join(f"{sum(bits[i + k] << k for k in range(4)):X}" for i in range(0, len(bits), 4))
    return hexs[::-1]


# ---------- sampling grid: depth-3 4-way split, leaves in creation order ----------

def grid(depth: int = 3):
    """Barycentric corners of the 4**depth leaves of a full 4-way split, in creation order, plus a
    function that folds per-leaf extruders back into the smallest equivalent code tree."""
    tris = [np.eye(3)]
    for _ in range(depth):
        tris = [ch for t in tris for ch in children(t, 3, 0)]
    corners = np.stack(tris)                       # (4**depth, 3, 3)

    def fold(slots):
        level = [int(s) for s in slots]
        for _ in range(depth):
            nxt = []
            for i in range(0, len(level), 4):
                g = level[i:i + 4]
                nxt.append(g[0] if all(isinstance(x, int) for x in g) and len(set(g)) == 1 else g)
            level = nxt
        return level[0]
    return corners, fold


def lookup(code: str, base: int, bary: np.ndarray) -> np.ndarray:
    """Extruder at barycentric points (n,3) inside one painted triangle."""
    out = np.full(len(bary), base)
    best = np.full(len(bary), -np.inf)
    for tri, s in leaves(code, base):
        # barycentric of the points relative to the leaf triangle: solve tri.T @ w = p
        w = np.linalg.solve(tri.T, bary.T).T
        inside = w.min(1)
        upd = inside > best
        out[upd] = s; best[upd] = inside[upd]
    return out
