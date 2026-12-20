"""Synthetic proofs for indx/regionpaint.py and indx/paint_metrics.py.

Each test builds a small sculpted sheet (jittered Delaunay grid, ~0.15 mm triangles, like a
decimated Meshy mesh) where the right answer is known, then checks one claim:
  snap          a ragged boundary 0.3 mm off a sculpted groove moves onto the groove
  blotch        an unsculpted 1 mm blotch (shading) disappears
  feature       a sculpted feature of the same size stays
  catchlight    a 0.35 mm white dot inside black stays (protected)
  ribbon        a 0.3 mm highlight ribbon is absorbed; a 1.5 mm stripe stays
  fixed         faces the caller fixes never change
  metrics       fragments / thin area / crease share / turning respond the right way
"""
from __future__ import annotations

import unittest

import numpy as np
import trimesh
from scipy.spatial import Delaunay

from indx import paint_metrics as PM
from indx import regionpaint as RP

L = {1: 12.0, 2: 96.0, 3: 81.0, 8: 70.0}   # L* of black, white, peach, tan


def sheet(height_fn, size=12.0, h=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = int(size / h)
    g = np.linspace(-size / 2, size / 2, n + 1)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel()])
    inner = (np.abs(P) < size / 2 - 1e-6).all(1)
    P[inner] += rng.uniform(-0.3 * h, 0.3 * h, (inner.sum(), 2))
    tri = Delaunay(P).simplices
    V = np.column_stack([P, height_fn(P[:, 0], P[:, 1])])
    m = trimesh.Trimesh(V, tri, process=False)
    m.fix_normals()
    return m


def groove(r0, depth=0.25, width=0.12):
    return lambda x, y: -depth * np.exp(-((np.hypot(x, y) - r0) / width) ** 2)


def flat(x, y):
    return np.zeros_like(x)


def radius(m):
    c = m.triangles_center
    return np.hypot(c[:, 0], c[:, 1])


def ring_lines(m, r0, cx=0.0, width=0.12):
    """Idealized sculpt_lines output: z peaks at 4.3 on a ring (Gaussian profile), 0.3 elsewhere (the detector is tested on its own;
    on the real Trails mesh sculpted lines score 3-5 and smooth skin < 1, see jobs/_trails_v4/diag_lines.png)."""
    c = m.triangles_center
    return 0.3 + 4.0 * np.exp(-((np.hypot(c[:, 0] - cx, c[:, 1]) - r0) / width) ** 2)


def boundary_radii(m, lab):
    a, b = m.face_adjacency.T
    ev = m.face_adjacency_edges
    bd = lab[a] != lab[b]
    mid = 0.5 * (m.vertices[ev[bd, 0]] + m.vertices[ev[bd, 1]])
    return np.hypot(mid[:, 0], mid[:, 1])


class Detector(unittest.TestCase):
    def test_groove_faces_score_far_above_flat_faces(self):
        m = sheet(groove(2.0))
        r = radius(m)
        S = RP.sculpt_lines(m)
        self.assertGreater(np.median(S[np.abs(r - 2.0) < 0.1]), 5 * np.median(S[(r < 1.5) | (r > 2.5)]))


class SnapAndBlotch(unittest.TestCase):
    def test_ragged_boundary_snaps_to_groove(self):
        m = sheet(groove(2.0))
        r = radius(m)
        rng = np.random.default_rng(1)
        lab = np.where(r < 2.3 + rng.uniform(-0.15, 0.15, len(r)), 8, 3)  # 0.3 mm off, ragged
        lines = ring_lines(m, 2.0)
        out, info = RP.clean_regions(m, lab, L, lines=lines)
        rb = boundary_radii(m, out)
        self.assertAlmostEqual(float(np.median(rb)), 2.0, delta=0.06)                  # was 2.3
        spread = lambda r_: float(np.percentile(r_, 95) - np.percentile(r_, 5))
        self.assertLess(spread(rb), 0.6 * spread(boundary_radii(m, lab)))               # wobble cut by >40%
        self.assertGreater(PM.crease_share(m, out, lines), PM.crease_share(m, lab, lines) + 0.3)

    def test_unsculpted_blotch_removed_sculpted_feature_kept(self):
        m = sheet(lambda x, y: groove(0.9)(x - 3, y))
        c = m.triangles_center
        lab = np.full(len(c), 8)
        lab[np.hypot(c[:, 0] + 3, c[:, 1]) < 1.0] = 3     # shading blotch, flat surface
        lab[np.hypot(c[:, 0] - 3, c[:, 1]) < 0.9] = 3     # sculpted feature, same color and size
        lines = ring_lines(m, 0.9, cx=3.0)
        out, _ = RP.merge_shading_blotches(m, lab, L, lines=lines)
        out, _ = RP.clean_regions(m, out, L, lines=lines)
        blot = np.hypot(c[:, 0] + 3, c[:, 1]) < 1.0
        feat = np.hypot(c[:, 0] - 3, c[:, 1]) < 0.85
        self.assertEqual(int((out[blot] == 3).sum()), 0)
        self.assertGreater((out[feat] == 3).mean(), 0.95)


class Protection(unittest.TestCase):
    def test_catchlight_survives_inside_pupil(self):
        m = sheet(flat)
        r = radius(m)
        lab = np.where(r < 2.5, 1, 3)
        dot = np.hypot(m.triangles_center[:, 0] - 0.8, m.triangles_center[:, 1] - 0.8) < 0.35
        lab[dot] = 2
        out, info = RP.clean_regions(m, lab, L)
        self.assertGreater(info["protected_faces"], 0)
        kept = m.area_faces[(out == 2) & (np.hypot(m.triangles_center[:, 0] - 0.8, m.triangles_center[:, 1] - 0.8) < 0.6)].sum()
        self.assertGreater(kept / m.area_faces[dot].sum(), 0.7)     # survives; its outline may smooth
        self.assertGreater((out[r < 2.3] == 1).mean(), 0.9)

    def test_fixed_faces_never_change(self):
        m = sheet(flat)
        c = m.triangles_center
        lab = np.full(len(c), 8)
        speck = np.hypot(c[:, 0], c[:, 1]) < 0.6
        lab[speck] = 3
        out, _ = RP.clean_regions(m, lab, L, fixed=speck)
        self.assertTrue((out[speck] == 3).all())
        out2, _ = RP.merge_shading_blotches(m, lab, L)
        self.assertEqual(int((out2[speck] == 3).sum()), 0)


class Ribbons(unittest.TestCase):
    def test_thin_highlight_absorbed_wide_stripe_kept(self):
        m = sheet(flat)
        x = m.triangles_center[:, 0]
        lab = np.where(x < -2, 3, 8)
        lab[(x >= -2) & (x < -1.7)] = 2        # 0.3 mm highlight between peach and tan
        lab[(x > 1.0) & (x < 2.5)] = 2         # 1.5 mm real stripe
        out, _ = RP.clean_regions(m, lab, L)
        self.assertLess(m.area_faces[(out == 2) & (x < 0)].sum(), 0.2)
        self.assertGreater(((out == 2) & (x > 1.1) & (x < 2.4)).sum() / ((x > 1.1) & (x < 2.4)).sum(), 0.97)
        self.assertLess(PM.thin_area(m, out), PM.thin_area(m, lab))


class MinimumWidth(unittest.TestCase):
    def test_sub_nozzle_ribbon_removed(self):
        m = sheet(flat)
        x = m.triangles_center[:, 0]
        lab = np.where(x < 0, 4, 3)                    # green | peach, like a neckline
        lab[(x >= 0) & (x < 0.3)] = 2                  # 0.3 mm white highlight in the groove
        out, info = RP.remove_thin(m, lab, L | {4: 39.0})
        self.assertLess(m.area_faces[out == 2].sum(), 0.05)
        self.assertGreater(info["thin_faces"], 0)

    def test_wide_stripe_and_protected_dot_survive(self):
        m = sheet(flat)
        c = m.triangles_center
        lab = np.where(c[:, 0] < 0, 3, 8)
        lab[(c[:, 0] > 2) & (c[:, 0] < 2.6)] = 2                       # 0.6 mm stripe
        lab[np.hypot(c[:, 0] + 3, c[:, 1]) < 1.5] = 1
        lab[np.hypot(c[:, 0] + 3, c[:, 1] - 0.5) < 0.18] = 2           # 0.36 mm catchlight, protected
        out, _ = RP.remove_thin(m, lab, L)
        self.assertGreater((out[(c[:, 0] > 2.1) & (c[:, 0] < 2.5)] == 2).mean(), 0.95)
        self.assertTrue((out[np.hypot(c[:, 0] + 3, c[:, 1] - 0.5) < 0.18] == 2).all())


class Metrics(unittest.TestCase):
    def test_fragments_counts_specks_not_protected(self):
        m = sheet(flat)
        c = m.triangles_center
        lab = np.full(len(c), 8)
        lab[np.hypot(c[:, 0] - 2, c[:, 1]) < 0.3] = 3
        lab[np.hypot(c[:, 0] + 2, c[:, 1]) < 0.3] = 1
        prot = np.hypot(c[:, 0] + 2, c[:, 1]) < 0.3
        f = PM.fragments(m, lab, protect=prot)
        self.assertEqual(f["lt1mm2"], 1)

    def test_turning_density_ranks_ragged_above_smooth(self):
        m = sheet(flat, size=8.0)
        r = radius(m)
        rng = np.random.default_rng(3)
        smooth = np.where(r < 2.0, 1, 3)
        ragged = np.where(r < 2.0 + rng.uniform(-0.2, 0.2, len(r)), 1, 3)
        fn = lambda lab: (lambda fid, bary: lab[fid])
        t_s = PM.turning_density(PM.label_image(m, fn(smooth), [0, 0, 0], 6.0, [0, 0, -1]), 0.03)
        t_r = PM.turning_density(PM.label_image(m, fn(ragged), [0, 0, 0], 6.0, [0, 0, -1]), 0.03)
        print("turning smooth/ragged", t_s, t_r)
        self.assertGreater(t_r["rad_per_mm"], 2 * t_s["rad_per_mm"])


class LayerSavers(unittest.TestCase):
    def test_merges_low_contrast_solo_layer_piece_and_exempts_high_contrast_and_fixed(self):
        # Stand the sheet upright (z along height) so pieces span print layers.
        m = sheet(flat, size=12.0, h=0.2)
        m.vertices = m.vertices[:, [0, 2, 1]]  # (x, 0, z) with z in [-6, 6]
        c = m.triangles_center
        lab = np.full(len(c), 3)  # peach background (L*=81)
        # 1. Low-contrast tan strip (L*=70, |dL*|=11 < 40) spanning 2 mm (10 layers), ~4 mm^2 -> merged
        stray = (np.abs(c[:, 0] + 3.0) < 1.0) & (c[:, 2] > 1.0) & (c[:, 2] < 3.0)
        lab[stray] = 8
        # 2. High-contrast black brow (L*=12, |dL*|=69 >= 40) spanning 2 mm -> exempt
        brow = (np.abs(c[:, 0] - 0.0) < 1.0) & (c[:, 2] > 1.0) & (c[:, 2] < 3.0)
        lab[brow] = 1
        # 3. Low-contrast tan strip that is fixed -> exempt
        fixed_strip = (np.abs(c[:, 0] - 3.0) < 1.0) & (c[:, 2] > 1.0) & (c[:, 2] < 3.0)
        lab[fixed_strip] = 8
        out, info = RP.merge_layer_savers(m, lab, L, layer_height=0.2, fixed=fixed_strip)
        self.assertEqual(info["merged"], 1)
        self.assertGreaterEqual(info["solo_layers_saved"], 8)
        self.assertTrue((out[stray] == 3).all())
        self.assertTrue((out[brow] == 1).all())
        self.assertTrue((out[fixed_strip] == 8).all())


if __name__ == "__main__":
    unittest.main()
