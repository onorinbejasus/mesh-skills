"""Edge smoothing on a flat sheet: ragged edges straighten, drawn strokes and held paint stay."""
import unittest

import numpy as np
import trimesh

from indx import edge_smooth as ES
from indx import subpaint as SP
from indx import userpaint as UP
from indx.threemf import mmu_code

SKIN, BLACK = 3, 1
STEP = 0.2                                  # mm, like Meshy's triangles at the edge


def sheet(w=12.0, h=12.0):
    nx, ny = int(w / STEP), int(h / STEP)
    xs, ys = np.meshgrid(np.arange(nx + 1) * STEP, np.arange(ny + 1) * STEP)
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    idx = np.arange(V.shape[0]).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    return trimesh.Trimesh(V, F, process=False)


def codes_of(labels):
    return np.array(["" if s == SKIN else mmu_code(int(s)) for s in labels], dtype=object)


def black_share(mesh, codes, pts):
    """Paint at sample points (n,2): 1 where black."""
    tri = trimesh.proximity.closest_point(mesh, np.c_[pts, np.zeros(len(pts))])[2]
    out = np.zeros(len(pts))
    for k, (f, p) in enumerate(zip(tri, pts)):
        cd = str(codes[f])
        if not cd:
            continue
        T = mesh.vertices[mesh.faces[f]]
        bary = trimesh.triangles.points_to_barycentric(T[None], np.r_[p, 0][None])
        out[k] = SP.lookup(cd, SKIN, bary)[0] == BLACK
    return out


def edge_wobble(mesh, codes, x_lo=3, x_hi=9):
    """Std (mm) of the black/skin edge position across columns x in [x_lo, x_hi]."""
    ys = np.arange(3.0, 9.0, 0.02)
    pos = []
    for x in np.arange(x_lo, x_hi, 0.25):
        b = black_share(mesh, codes, np.c_[np.full_like(ys, x), ys])
        pos.append(ys[np.argmax(b < 0.5)] if b[0] > 0.5 else np.nan)
    return float(np.nanstd(pos))


class EdgeSmoothTest(unittest.TestCase):
    def test_ragged_edge_gets_straighter_and_keeps_its_area(self):
        mesh = sheet()
        c = mesh.triangles_center
        # black below y=6 with 0.4 mm square teeth, 0.5 mm deep (texture noise at triangle size)
        teeth = np.where((c[:, 0] // 0.4) % 2 == 0, 0.25, -0.25)
        lab = np.where(c[:, 1] < 6 + teeth, BLACK, SKIN)
        before = codes_of(lab)
        after, info = ES.smooth_edges(mesh, before, SKIN)
        self.assertLess(edge_wobble(mesh, after), 0.3 * edge_wobble(mesh, before))
        a = mesh.area_faces
        share = np.array([UP.decode(str(cd), SKIN).get(BLACK, 0.0) if str(cd) else 0.0 for cd in after])
        self.assertAlmostEqual((a * share).sum(), (a * (lab == BLACK)).sum(), delta=1.0)
        self.assertGreater(info["split_faces"], 0)

    def test_strokes_joined_to_a_patch_survive(self):
        """Blush hatching: 0.6 mm strokes and gaps growing out of a solid patch keep their shape."""
        mesh = sheet()
        c = mesh.triangles_center
        comb = (c[:, 1] < 4) | ((c[:, 1] < 8) & (c[:, 0] > 2) & (c[:, 0] < 10) & ((c[:, 0] // 0.6) % 2 == 0))
        before = codes_of(np.where(comb, BLACK, SKIN))
        after, _ = ES.smooth_edges(mesh, before, SKIN)
        xs = np.arange(2.3, 9.8, 0.05)
        got = black_share(mesh, after, np.c_[xs, np.full_like(xs, 6.0)])
        self.assertGreater((got == ((xs // 0.6) % 2 == 0)).mean(), 0.98)

    def test_held_faces_stay_byte_identical(self):
        mesh = sheet()
        c = mesh.triangles_center
        lab = np.where(c[:, 1] < 6 + 0.3 * np.sign(np.sin(c[:, 0] * 3)), BLACK, SKIN)
        before = codes_of(lab)
        held = np.linalg.norm(c[:, :2] - [6, 6], axis=1) < 2
        after, _ = ES.smooth_edges(mesh, before, SKIN, protect=held)
        self.assertTrue((after[held] == before[held]).all())
        self.assertTrue((after[~held] != before[~held]).any())

    def test_the_far_side_of_a_hand_painted_edge_stays(self):
        """The user painted the black side of a ragged edge clean (x < 6); the skin faces beside their line
        are part of it, so nothing within 1 mm of their paint changes. The rest of the edge is smoothed."""
        mesh = sheet()
        c = mesh.triangles_center
        lab = np.where(c[:, 1] < 6 + np.where((c[:, 0] // 0.4) % 2 == 0, 0.25, -0.25), BLACK, SKIN)
        before = codes_of(lab)
        hand = (c[:, 0] < 6) & (lab == BLACK) & (c[:, 1] > 5)
        after, _ = ES.smooth_edges(mesh, before, SKIN, protect=hand)
        beside = (c[:, 0] < 5.5) & (np.abs(c[:, 1] - 6) < 0.8)
        self.assertTrue((after[beside] == before[beside]).all())
        self.assertTrue((after[c[:, 0] > 8] != before[c[:, 0] > 8]).any())


if __name__ == "__main__":
    unittest.main()
