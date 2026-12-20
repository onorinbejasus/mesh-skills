"""Synthetic proofs for indx/outline.py (eyes and mouths painted from the sculpt).

Each test builds a small sheet (tests/test_regionpaint.sheet: jittered ~0.15 mm triangles) with an
idealized sculpted-line map where the right answer is known, then checks one claim:
  ellipse      fit_ellipse recovers a known ellipse from noisy points
  bridge       a groove with a 90 degree gap still gives a closed contour on the groove
  eye rim      a ragged, undersized texture eye snaps out to the sculpted rim
  eye paint    black fills to the rim, spikes outside go, the catchlight stays round, sclera only at the side
  fixed        faces the caller fixes never change
  cavity       a mouth sunk into the face is cut along its lip ridge, walls included, past an undersized seed
               and a texture spill onto the skin
  teeth        teeth run from the upper lip to the sculpted teeth ridge; stray texture white below stays red
  specks       sub-0.6 mm2 black specks near a face go to the surrounding color; bigger pieces and others stay
  driver       paint_features paints a sunk mouth red with teeth from its texture; parse_features rejects
               a feature that is both an eye and a mouth
  guard        check.feature_regressions fails when a later stage erases a feature's color, not for a
               sub-0.3 mm2 nibble or for the user's hand paint
"""
from __future__ import annotations

import unittest

import numpy as np

from indx import check as K
from indx import outline as OL
from tests.test_regionpaint import flat, radius, ring_lines, sheet

Z = np.array([0.0, 0.0, 1.0])
BLACK, WHITE, SKIN, RED = 1, 2, 3, 5


class Ellipse(unittest.TestCase):
    def test_recovers_known_ellipse(self):
        rng = np.random.default_rng(1)
        t = rng.uniform(0, 2 * np.pi, 400)
        a, b, phi, c = 2.5, 1.5, 0.4, np.array([0.3, -0.2])
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        xy = (np.column_stack([a * np.cos(t), b * np.sin(t)]) @ R.T) + c + rng.normal(0, 0.03, (400, 2))
        c2, a2, b2, phi2 = OL.fit_ellipse(xy, np.ones(400))
        self.assertLess(np.linalg.norm(c2 - c), 0.05)
        self.assertAlmostEqual(max(a2, b2), a, delta=0.05)
        self.assertAlmostEqual(min(a2, b2), b, delta=0.05)


class Contour(unittest.TestCase):
    def test_gap_in_groove_is_bridged(self):
        m = sheet(flat)
        c = m.triangles_center
        lines = ring_lines(m, 2.0)
        gap = np.abs(np.arctan2(c[:, 1], c[:, 0]) - np.pi / 2) < np.pi / 4      # 90 degrees of groove missing
        lines[gap] = 0.3
        o = OL.polar_outline(m, lines, [0, 0, 0], Z, 1.0, 3.0)
        self.assertLess(np.abs(o.radii - 2.0).max(), 0.15)
        inside = np.zeros(len(c), bool); inside[o.faces] = True
        r = radius(m)
        self.assertTrue(inside[r < 1.8].all())
        self.assertFalse(inside[r > 2.2].any())

    def test_ragged_undersized_texture_eye_snaps_to_rim(self):
        m = sheet(flat)
        c = m.triangles_center
        r, th = radius(m), np.arctan2(c[:, 1], c[:, 0])
        rng = np.random.default_rng(2)
        jag = np.repeat(rng.uniform(-0.3, 0.3, 36), 1)[((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36]
        tex_eye = r < 1.75 + jag                                                   # pixelated, 0.25 mm short of the rim
        o = OL.eye_outline(m, ring_lines(m, 2.0), tex_eye, Z)
        self.assertLess(abs(np.median(o.radii) - 2.0), 0.08)
        self.assertLess(np.percentile(np.abs(o.radii - 2.0), 90), 0.15)
        # no sculpted rim at all: the contour is the smooth ellipse through the texture's outline
        o2 = OL.eye_outline(m, np.full(len(c), 0.3), tex_eye, Z)
        self.assertLess(np.std(o2.radii), 0.5 * np.std(1.75 + jag[np.argsort(th)]))


def eye_scene():
    """A 3 mm eye (Trails eyes are 2.9-3.9 mm), looking left: texture black undersized and off-center,
    sclera on the right, one catchlight, a highlight under the lash, black spikes outside."""
    m = sheet(flat)
    c = m.triangles_center
    r = radius(m)
    lab = np.full(len(c), SKIN)
    lab[np.hypot(c[:, 0] + 0.5, c[:, 1]) < 2.2] = BLACK
    lab[(r < 3.0) & (c[:, 0] > 1.6) & (c[:, 1] < 0.8)] = WHITE
    lab[np.hypot(c[:, 0] + 1.0, c[:, 1] - 0.8) < 0.45] = WHITE
    lab[(r < 3.0) & (c[:, 1] > 2.0) & (c[:, 0] > -1.4) & (c[:, 0] < 1.8)] = WHITE   # shading highlight under the lash
    th = np.arctan2(c[:, 1], c[:, 0])
    lab[(r > 3.2) & (r < 3.9) & (np.abs(np.sin(6 * th)) > 0.97)] = BLACK
    return m, lab, r < 3.0


class EyePaint(unittest.TestCase):
    def test_fills_to_rim_keeps_catchlight_drops_spikes(self):
        m, lab, eye = eye_scene()
        c, A, r = m.triangles_center, m.area_faces, radius(m)
        out, info = OL.paint_eye(m, lab, eye, BLACK, WHITE, up=(0, 1, 0))
        self.assertTrue(np.isin(out[r < 2.95], [BLACK, WHITE]).all())             # no skin left inside the rim
        self.assertFalse(np.isin(out[(r > 3.1) & (r < 4.4)], [BLACK, WHITE]).any())   # spikes gone
        dot = np.hypot(c[:, 0] + 1.0, c[:, 1] - 0.8) < 0.8
        self.assertAlmostEqual(A[dot & (out == WHITE)].sum(), np.pi * 0.45 ** 2, delta=0.3 * np.pi * 0.45 ** 2)
        side = eye & (c[:, 0] > 2.3) & (c[:, 1] < 0.3)
        self.assertGreater(A[side & (out == WHITE)].sum() / A[side].sum(), 0.7)  # sclera kept at the side
        top = eye & (c[:, 1] > 1.8)
        self.assertFalse((out[top] == WHITE).any())                              # never under the lash

    def test_fixed_faces_never_change(self):
        m, lab, eye = eye_scene()
        fixed = radius(m) < 1.5
        out, _ = OL.paint_eye(m, lab, eye, BLACK, WHITE, fixed=fixed, up=(0, 1, 0))
        self.assertTrue((out[fixed] == lab[fixed]).all())


def _smooth(t, a, b):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mouth_height(x, y):
    """A 6 x 4 mm mouth sunk into a flat face: steep walls between normalized radius 0.85 and 1 (the lip
    edge is the convex top of the wall), teeth as a shelf 0.3 mm down in the upper part whose lower edge
    (a convex ridge at y ~ 0.3) drops to the 0.8 mm deep floor."""
    r = np.sqrt(x ** 2 / 9 + y ** 2 / 4)
    inside = -0.8 + 0.5 * _smooth(y, 0.05, 0.35)
    return (1 - _smooth(r, 0.85, 1.0)) * inside


class Mouth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = sheet(mouth_height, size=9.0, h=0.08)
        c = cls.m.triangles_center
        cls.x, cls.y = c[:, 0], c[:, 1]
        cls.r = np.sqrt(cls.x ** 2 / 9 + cls.y ** 2 / 4)
        cls.seeds = c[:, 2] < -0.6                                                 # the deep recess only

    def cavity(self, **kw):
        return OL.mouth_cavity(self.m, self.seeds, [0, 0, -0.5], Z, radius_mm=4.0, **kw)

    def test_cavity_follows_lip_ridge_walls_included(self):
        A, r = self.m.area_faces, self.r
        mouth = self.cavity()
        self.assertGreater(A[mouth & (r < 0.93)].sum() / A[r < 0.93].sum(), 0.98)  # floor and walls
        self.assertLess(A[mouth & (r > 1.1)].sum(), 0.05)                          # nothing past the lip

    def test_cavity_without_ridge_term_stops_at_seed(self):
        # mutation check: with every edge equally cheap the shortest loop hugs the seed and the walls are lost
        A, r = self.m.area_faces, self.r
        mouth = self.cavity(floor=1.0)
        self.assertLess(A[mouth & (r < 0.93)].sum() / A[r < 0.93].sum(), 0.9)

    def test_teeth_from_lip_to_ridge_stray_white_stays_red(self):
        A, x, y = self.m.area_faces, self.x, self.y
        mouth = self.cavity()
        tex_white = (y > 0.9) | ((np.abs(x) < 0.4) & (y < -0.9))                   # undersized teeth + a stray patch low
        teeth = OL.teeth_prior(self.m, mouth, tex_white, np.ones(len(y)), [0, 1, 0])
        self.assertGreater(A[mouth & (y > 0.45) & teeth].sum() / A[mouth & (y > 0.45)].sum(), 0.9)
        self.assertLess(A[mouth & (y < 0.1) & teeth].sum() / A[mouth & (y < 0.1)].sum(), 0.05)
        lab = np.full(len(y), SKIN)
        lab[(self.r > 1.0) & (self.r < 1.25) & (x > 0)] = RED                       # texture red spilling onto the skin
        out, info = OL.paint_mouth(self.m, lab, mouth, teeth, WHITE, RED)
        self.assertTrue((out[mouth & (y < 0.0)] == RED).all())
        self.assertFalse(np.isin(out[self.r > 1.1], [RED, WHITE]).any())

    def test_teeth_prior_handles_vertical_up_parallel_to_long_axis(self):
        # When `up` aligns with the mouth's principal axis (dot == 0 with perp), teeth_prior must not collapse y to 0.
        mouth = self.cavity()
        tex_white = (self.y > 0.9)
        teeth = OL.teeth_prior(self.m, mouth, tex_white, np.ones(len(self.y)), [1, 0, 0])
        self.assertTrue(teeth.any())
        self.assertLess(teeth.sum(), mouth.sum())


class Specks(unittest.TestCase):
    def test_small_specks_near_feature_take_surroundings(self):
        m = sheet(flat)
        c = m.triangles_center
        lab = np.full(len(c), SKIN)
        speck = np.hypot(c[:, 0] - 2, c[:, 1] - 2) < 0.3                         # 0.28 mm2
        big = np.hypot(c[:, 0] + 2, c[:, 1] + 2) < 0.8                           # 2 mm2: a real feature
        far = np.hypot(c[:, 0] - 4.5, c[:, 1] + 4.5) < 0.3                       # small, but not near the face
        lab[speck | big | far] = BLACK
        out, moved = OL.drop_specks(m, lab, [BLACK], radius(m) < 4.0)
        self.assertTrue((out[speck] == SKIN).all())
        self.assertTrue((out[big] == BLACK).all())
        self.assertTrue((out[far] == BLACK).all())


class Driver(unittest.TestCase):
    def test_paint_features_mouth(self):
        m = sheet(mouth_height, size=14.0, h=0.08)
        c = m.triangles_center
        x, y = c[:, 0], c[:, 1]
        r = np.sqrt(x ** 2 / 9 + y ** 2 / 4)
        tex = np.full(len(c), SKIN)
        tex[(r < 1.0) & (y > 0.9)] = WHITE                                         # texture teeth, undersized
        tex[(r > 1.0) & (r < 1.2) & (x > 0)] = RED                                 # texture red spilled on the skin
        lines = np.zeros(len(c))
        out, masks, info = OL.paint_features(m, tex.copy(), tex, lines,
                                             [OL.Feature("mouth", "mouth", np.array([0.0, 0.0, -0.5]))], up=(0, 1, 0))
        A = m.area_faces
        self.assertGreater(A[(out == RED) & (r < 0.93) & (y < 0.0)].sum() / A[(r < 0.93) & (y < 0.0)].sum(), 0.98)
        self.assertGreater(A[(out == WHITE) & (r < 0.9) & (y > 0.5)].sum() / A[(r < 0.9) & (y > 0.5)].sum(), 0.9)
        self.assertFalse(np.isin(out[r > 1.1], [RED, WHITE]).any())

    def test_parse_rejects_ambiguous_feature(self):
        res = lambda ref: type("S", (), {"slot": {"black": 1, "white": 2, "red": 5}[ref]})
        self.assertEqual(OL.parse_features({"m": {"mouth": [0, 0, 0]}}, res)[0].red, 5)
        with self.assertRaises(ValueError):
            OL.parse_features({"x": {"eye": [0, 0, 0], "mouth": [0, 0, 0]}}, res)


class Guard(unittest.TestCase):
    def setUp(self):
        self.m = sheet(flat)
        c = self.m.triangles_center
        self.teeth = (np.abs(c[:, 0]) < 2) & (np.abs(c[:, 1]) < 0.5)               # 8 mm2 of white
        self.lab = np.full(len(c), RED)
        self.lab[self.teeth] = WHITE
        self.rec = OL.feature_record(self.m, self.lab, {"mouth": self.teeth | (radius(self.m) < 3)})
        self.x = c[:, 0]

    def test_erased_teeth_fail(self):
        later = self.lab.copy()
        later[self.teeth & (self.x > 0)] = RED                                     # a cleanup eats half the teeth
        v = K.feature_regressions(self.m, later, self.rec, {WHITE: "white"})
        self.assertEqual(len(v), 1)
        self.assertTrue(K.is_failure(v[0]))
        self.assertIn("white", v[0].check)

    def test_small_nibble_and_hand_paint_pass(self):
        later = self.lab.copy()
        nib = self.teeth & (self.x > 1.85)                                         # < 0.3 mm2
        later[nib] = RED
        self.assertEqual(K.feature_regressions(self.m, later, self.rec), [])
        later = self.lab.copy()
        later[self.teeth & (self.x > 0)] = RED                                     # the user repainted half
        hand = np.flatnonzero(self.teeth & (self.x > 0))
        self.assertEqual(K.feature_regressions(self.m, later, self.rec, hand_painted=hand), [])


if __name__ == "__main__":
    unittest.main()
