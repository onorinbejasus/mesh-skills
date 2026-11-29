"""Regression tests for Phase 2 paint-quality math fixes across colorize, labeling, segment, and details."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from indx import colorize as C
from indx import details as D
from indx import labeling as LB
from indx import segment as G


class TestColorizeMath(unittest.TestCase):
    def test_ciede2000_sharma_2005_reference_pairs(self):
        # Published Sharma, Wu & Dalal (2005) Table 1 reference pairs
        a = np.array([
            [50.0, 2.6772, -79.7751],
            [50.0, 3.1571, -77.2803],
            [50.0, -1.3802, -84.2814],
            [60.0, 10.0, 20.0],
        ])
        b = np.array([
            [50.0, 0.0, -82.7485],
            [50.0, 0.0, -82.7485],
            [50.0, 0.0, -82.7485],
            [60.0, 10.0, 20.0],
        ])
        de = C.delta_e_2000(a, b)
        self.assertAlmostEqual(float(de[0]), 2.0425, places=3)
        self.assertAlmostEqual(float(de[1]), 2.8615, places=3)
        self.assertAlmostEqual(float(de[2]), 1.0000, places=3)
        self.assertAlmostEqual(float(de[3]), 0.0, places=10)
        # Symmetry check
        np.testing.assert_allclose(de, C.delta_e_2000(b, a), atol=1e-10)

    def test_shading_tolerant_match_keeps_dark_skin_off_bright_red(self):
        # Regression from manfig: shadowed skin (L=48.8, a=30.8, b=25.7) must match Skin PLA, not bright Red PLA.
        skin = C.Slot(1, "Skin PLA", "#FDA87E", "p")
        red = C.Slot(5, "Red PLA", "#F80007", "p")
        shaded_skin = np.array([[48.8, 30.8, 25.7]])
        pal = np.stack([skin.lab, red.lab])
        d = C.delta_e_2000(shaded_skin[:, None, :], pal[None, :, :], C._MATCH_KL, C._MATCH_KC, C._MATCH_KH)[0]
        self.assertLess(d[0], d[1], f"shaded skin matched Red ({d[1]:.1f}) over Skin ({d[0]:.1f})")

    def test_uv_clamping_and_bilinear_sampling_no_wrap_at_one(self):
        # 2x2 texture: left column is pure red (u=0), right column is pure blue (u=1)
        arr = np.zeros((2, 2, 3), np.uint8)
        arr[:, 0] = [255, 0, 0]
        arr[:, 1] = [0, 0, 255]
        tex = Image.fromarray(arr)
        # Float baseColorFactor [1.0, 1.0, 1.0] must NOT be divided by 255
        vis = SimpleNamespace(material=SimpleNamespace(baseColorTexture=tex, baseColorFactor=[1.0, 1.0, 1.0]))
        # Triangle sitting right on u=1.0 edge
        uv = np.array([[1.0, 0.0], [1.0, 0.5], [1.0, 1.0]])
        faces = np.array([[0, 1, 2]])
        col = C._face_colors_linear(vis, faces, uv, None, samples=7)[0]
        # Must sample blue (right edge), NOT wrap to red (left edge), and NOT be divided by 255
        self.assertLess(col[0], 0.01)
        self.assertGreater(col[2], 0.99)

        # Midpoint triangle at u=0.5 must bilinearly blend red and blue (~0.5, 0, 0.5 in linear RGB)
        uv_mid = np.array([[0.5, 0.2], [0.5, 0.5], [0.5, 0.8]])
        col_mid = C._face_colors_linear(vis, faces, uv_mid, None, samples=1)[0]
        self.assertAlmostEqual(float(col_mid[0]), 0.5, places=2)
        self.assertAlmostEqual(float(col_mid[2]), 0.5, places=2)

    def test_merge_unprintable_votes_by_shared_border_length_not_neighbor_area(self):
        # Small triangle T0 shares a LONG edge (len 10) with modest triangle T1 (slot 1),
        # and a SHORT edge (len 1) with a HUGE triangle T2 (slot 2).
        # T0 must merge into slot 1 (longer shared border), not slot 2 (larger neighbor area).
        verts = np.array([
            [0.0, 0.0, 0.0],     # 0
            [10.0, 0.0, 0.0],    # 1
            [0.5, 0.08, 0.0],    # 2  -> T0=(0,1,2) area=0.4 mm² (actually small); edge(0,1)=10, edge(0,2)~0.51
            [5.0, -2.0, 0.0],    # 3  -> T1=(0,3,1) shares edge(0,1) len=10, area=10 mm²
            [-100.0, 50.0, 0.0], # 4  -> T2=(0,2,4) shares edge(0,2) len~0.51, HUGE area ~50 mm²
        ])
        faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 4]])
        mesh = trimesh.Trimesh(verts, faces, process=False)
        labels = np.array([3, 1, 2])
        out, n_m, _ = C.merge_unprintable(mesh, labels, min_area_mm2=1.0)
        self.assertEqual(n_m, 1)
        self.assertEqual(int(out[0]), 1)


class TestLabelingMath(unittest.TestCase):
    def test_color_cost_log_sigma_prevents_broad_cluster_bleeding(self):
        rng = np.random.default_rng(42)
        tight = rng.normal(loc=[70.0, 10.0, 15.0], scale=2.5, size=(500, 3))
        broad = rng.normal(loc=[45.0, 5.0, 5.0], scale=20.0, size=(500, 3))
        # Query point is dE=6 from tight mean, dE=20 from broad mean -> clearly belongs to tight!
        q = np.array([[76.0, 10.0, 15.0]])
        c_tight = LB._color_cost(q, tight)[0]
        c_broad = LB._color_cost(q, broad)[0]
        self.assertLess(c_tight, c_broad)

    def test_color_cost_underseeded_returns_neutral_penalty_not_zero(self):
        q = np.array([[50.0, 0.0, 0.0]])
        tiny = np.array([[50.0, 0.0, 0.0], [51.0, 0.0, 0.0]])
        self.assertGreater(LB._color_cost(q, tiny)[0], 0.0)

    def test_yaml_seeds_without_strokes_do_not_freeze_under_tidy_true(self):
        # 2D subdivided plane in XY: left side seeded slot 1, right side seeded slot 2, middle unseeded.
        v = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        for _ in range(3):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(v, f, process=False)
        cx = mesh.triangles_center[:, 0]
        slots = [C.Slot(1, "Skin", "#FDA87E", "p"), C.Slot(2, "Yellow", "#F2D21B", "p")]
        # Start everything on slot 1, with yellow texture on x > 5, and YAML seed at x=9 (no focus_faces).
        labels = np.ones(len(mesh.faces), int)
        true_lab = np.where((cx > 5.0)[:, None], slots[1].lab, slots[0].lab)
        spec = LB.LabelingSpec(
            labels=[1, 2],
            region={},
            seeds=[{"label": 2, "at": [9.0, 5.0, 0.0], "radius": 2.0}],
            tidy=True,
            auto_seed_margin=5.0,
            auto_seed_rings=1,
        )
        out, info = LB.run_labeling(
            mesh, labels, true_lab, spec, D.select, lambda r: D.resolve_slot(r, slots),
            focus_faces=None,
        )
        # Must NOT be frozen: yellow seed should propagate across the yellow half (x > 5)
        self.assertGreater(info["changed"], 0)
        self.assertGreater((out[cx > 6.0] == 2).mean(), 0.7)

    def test_empty_region_does_not_crash(self):
        box = trimesh.creation.box(extents=[5, 5, 5])
        slots = [C.Slot(1, "A", "#FFFFFF", "p"), C.Slot(2, "B", "#000000", "p")]
        spec = LB.LabelingSpec(labels=[1, 2], region={"box": {"min": [100, 100, 100], "max": [110, 110, 110]}})
        out, info = LB.run_labeling(
            box, np.ones(len(box.faces), int), np.zeros((len(box.faces), 3)), spec,
            D.select, lambda r: D.resolve_slot(r, slots),
        )
        self.assertEqual(info["faces"], 0)
        self.assertEqual(info["changed"], 0)

    def test_merge_specks_protects_hard_seeds(self):
        v = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        for _ in range(3):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(v, f, process=False)
        lab = np.zeros(len(mesh.faces), int)
        lab[0] = 1
        protect = np.zeros(len(mesh.faces), bool)
        protect[0] = True
        out = LB._merge_specks(lab, mesh.face_adjacency, mesh.area_faces, min_mm2=10.0, protect=protect)
        self.assertEqual(int(out[0]), 1)


class TestSegmentAndDetailsMath(unittest.TestCase):
    def test_close_does_not_dilate_to_open_mesh_boundary(self):
        # Open flat strip: x in [0, 10], y in [0, 2]; open boundary along all 4 sides.
        v = np.array([[0, 0, 0], [10, 0, 0], [10, 2, 0], [0, 2, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        for _ in range(3):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(v, f, process=False)
        cx = mesh.triangles_center[:, 0]
        # Paint only x in [0, 4] as slot 2; leave x in [4, 10] as slot 1 (all the way to the open x=10 edge).
        # Morphological closing with mm=1.0 must NOT expand slot 2 out toward x=5..10.
        labels = np.where(cx < 4.0, 2, 1)
        slots = [C.Slot(1, "Skin", "#FDA87E", "p"), C.Slot(2, "Yellow", "#F2D21B", "p")]
        parts = {"fill": {"close": {"color": "yellow", "mm": 1.0}, "to": "yellow"}}
        out, _, _ = G.apply_parts(mesh, labels, None, parts, lambda r: D.resolve_slot(r, slots), select=D.select)
        # Faces near the open right boundary (x > 6) must stay slot 1
        self.assertTrue(np.all(out[cx > 6.0] == 1))

    def test_apply_edits_except_does_not_bleed_during_smooth(self):
        v = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        for _ in range(2):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(v, f, process=False)
        cx = mesh.triangles_center[:, 0]
        # Left 70% is slot 3 (excluded white teeth); right 30% is slot 1 (skin)
        labels = np.where(cx < 7.0, 3, 1)
        slots = [C.Slot(1, "Skin", "#FDA87E", "p"), C.Slot(3, "White", "#FFFFFF", "p")]
        edits = [{"name": "smooth non-white", "region": {}, "except": ["white"], "smooth": 3}]
        out, _ = D.apply_edits(mesh, labels, np.zeros((len(mesh.faces), 3)), slots, edits)
        # White must NEVER bleed onto the skin faces
        self.assertTrue(np.all(out[cx >= 7.0] == 1))

    def test_shape_diameter_measures_thin_wall_accurately(self):
        # Thin plate 0.015 mm thick (previously failed because eps=0.02 pierced right through -> 1e6!)
        plate = trimesh.creation.box(extents=[10.0, 10.0, 0.015])
        D.CONTEXT.clear()
        sdf = D.shape_diameter(plate)
        # Top and bottom faces (|nz| > 0.9) should measure ~0.014 mm, NOT 1e6!
        top_bot = np.abs(plate.face_normals[:, 2]) > 0.9
        self.assertTrue(np.all(sdf[top_bot] < 0.05), f"expected thin SDF < 0.05 mm, got {sdf[top_bot]}")


if __name__ == "__main__":
    unittest.main()
