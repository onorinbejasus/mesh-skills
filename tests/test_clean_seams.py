"""Unit tests for indx/clean_seams.py (bridge suppression, flat-bottom cleanup, and Gaussian sub-tri projection)."""
from __future__ import annotations

import numpy as np
import trimesh

from indx import clean_seams as CS


def _make_grid_mesh(nx: int = 30, ny: int = 20, size_x: float = 12.0, size_y: float = 8.0) -> trimesh.Trimesh:
    xs = np.linspace(0.0, size_x, nx + 1)
    ys = np.linspace(0.0, size_y, ny + 1)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    V = np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)])
    faces = []
    for i in range(nx):
        for j in range(ny):
            a = i * (ny + 1) + j
            b = (i + 1) * (ny + 1) + j
            c = (i + 1) * (ny + 1) + (j + 1)
            d = i * (ny + 1) + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return trimesh.Trimesh(V, np.array(faces, dtype=np.int32), process=False)


SLOT_RGB = {
    1: np.array([0x1E, 0x1F, 0x20]) / 255.0,  # Black
    2: np.array([0xF4, 0xF4, 0xEC]) / 255.0,  # White
    3: np.array([0xF6, 0xBF, 0x8B]) / 255.0,  # Pastel Peach
    4: np.array([0x4C, 0x62, 0x3B]) / 255.0,  # Dark Green
    5: np.array([0xC5, 0x33, 0x24]) / 255.0,  # Red
    6: np.array([0xFF, 0x96, 0x34]) / 255.0,  # Orange
    7: np.array([0x2F, 0x56, 0xA2]) / 255.0,  # Blue
    8: np.array([0xCF, 0xA6, 0x51]) / 255.0,  # Gold/Tan
}


def test_suppress_bridge_removes_blue_between_black_and_white_keeps_catchlight():
    mesh = _make_grid_mesh(nx=48, ny=32, size_x=12.0, size_y=8.0)
    C = mesh.triangles_center
    lbl = np.full(len(mesh.faces), 1, dtype=np.int32)  # Black background
    # White region on right half (x >= 6.0)
    lbl[C[:, 0] >= 6.0] = 2
    # Thin 0.30 mm Blue anti-alias bridge right along the Black-White seam (5.85..6.15)
    lbl[(C[:, 0] >= 5.85) & (C[:, 0] < 6.15)] = 7
    # Tiny deliberate White catchlight inside Black (centered at (2.5, 4.0), radius 0.35 mm -> ~0.38 mm2)
    catchlight = np.hypot(C[:, 0] - 2.5, C[:, 1] - 4.0) < 0.35
    lbl[catchlight] = 2

    out, info = CS.suppress_bridge_fringes(mesh, lbl, SLOT_RGB)
    assert info["bridges_removed"] >= 1
    assert not (out == 7).any(), "Blue anti-alias bridge between Black and White should be completely removed"
    assert (out[catchlight] == 2).all(), "Tiny high-contrast white catchlight inside black must be preserved"


def test_suppress_bridge_protects_white_teeth_between_peach_and_red():
    mesh = _make_grid_mesh(nx=48, ny=32, size_x=12.0, size_y=8.0)
    C = mesh.triangles_center
    lbl = np.full(len(mesh.faces), 3, dtype=np.int32)  # Peach face
    lbl[C[:, 1] < 3.5] = 5  # Red mouth below
    # Thin 0.35 mm White teeth strip between Peach and Red
    teeth = (C[:, 1] >= 3.5) & (C[:, 1] < 3.85) & (C[:, 0] > 2.0) & (C[:, 0] < 10.0)
    lbl[teeth] = 2

    out, _ = CS.suppress_bridge_fringes(mesh, lbl, SLOT_RGB)
    assert (out[teeth] == 2).all(), "White teeth (brighter than both Peach and Red) must never be treated as a bridge"


def test_clean_flat_bottom_clears_only_bottom_faces():
    box = trimesh.creation.box(extents=[20.0, 20.0, 10.0])
    box.apply_translation([0.0, 0.0, 5.0])  # Z in [0, 10]
    lbl = np.full(len(box.faces), 8, dtype=np.int32)
    codes = np.full(len(box.faces), "C", dtype=object)

    changed = CS.clean_flat_bottom(box, lbl, codes, base=4)
    assert changed > 0
    bot = (box.triangles_center[:, 2] < 0.1) & (box.face_normals[:, 2] < -0.9)
    assert (lbl[bot] == 4).all()
    assert (codes[bot] == "").all()
    assert (lbl[~bot] == 8).all()
