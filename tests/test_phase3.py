"""Regression and equivalence tests for Phase 3 performance optimizations."""
from __future__ import annotations

import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import indx_pipeline as IP
from indx import check as K
from indx import colorize as C
from indx import cut as CT
from indx import details as D
from indx import userpaint as UP


class TestPhase3LocalOptimizations(unittest.TestCase):
    def test_decode_cache_returns_isolated_dicts(self):
        d1 = UP.decode("4", base=1)
        d1[99] = 123.0  # mutating returned dict must not poison cache
        d2 = UP.decode("4", base=1)
        self.assertEqual(d2, {1: 1.0})

    def test_slice_stats_reads_head_and_tail_of_large_gcode(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.gcode"
            # > 1 MB dummy middle body so seek path is exercised
            filler = "G1 X10 Y10 E0.1\n" * 80_000
            content = (
                "; header comment\n"
                + filler
                + "; filament used [g] = 12.5, 3.2, 0.0\n"
                + "; total filament used [g] = 15.7\n"
                + "; total toolchanges = 42\n"
                + "; estimated printing time (normal mode) = 2h 15m 10s\n"
            )
            p.write_text(content)
            st = IP.slice_stats(p)
            self.assertEqual(st["grams_per_slot"], [12.5, 3.2, 0.0])
            self.assertEqual(st["total_grams"], 15.7)
            self.assertEqual(st["toolchanges"], 42)
            self.assertEqual(st["print_time"], "2h 15m 10s")

    def test_check_optimized_generic_finds_island_and_respects_hand_paint(self):
        box = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
        v, f = box.vertices, box.faces
        for _ in range(3):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(v, f, process=False)
        labels = np.ones(len(mesh.faces), int)
        # Single tiny triangle (area ~0.031 mm²) -> island (< 0.1 mm²)
        labels[0] = 2
        labels[100] = 2
        slots = [C.Slot(1, "Skin", "#FDA87E", "p"), C.Slot(2, "White", "#FFFFFF", "p")]
        vio_all = K.run_checks(
            mesh, labels, np.zeros((len(mesh.faces), 3)), None, {}, [],
            np.ones(len(mesh.faces), bool), lambda r: D.resolve_slot(r, slots),
            D.select, {1: "Skin", 2: "White"}, shape_checks=False,
        )
        islands = [v for v in vio_all if v.kind == "island"]
        self.assertEqual(len(islands), 2)

        # Marking face 0 as hand-painted must exclude only that island
        vio_hand = K.run_checks(
            mesh, labels, np.zeros((len(mesh.faces), 3)), None, {}, [],
            np.ones(len(mesh.faces), bool), lambda r: D.resolve_slot(r, slots),
            D.select, {1: "Skin", 2: "White"}, hand_painted=np.array([0]), shape_checks=False,
        )
        islands_h = [v for v in vio_hand if v.kind == "island"]
        self.assertEqual(len(islands_h), 1)
        self.assertIn(100, islands_h[0].faces)


class TestPhase3CutOptimizations(unittest.TestCase):
    def test_find_section_kdtree_matches_bruteforce(self):
        cyl = trimesh.creation.cylinder(radius=10.0, height=40.0, sections=32)
        cyl.apply_translation([0, 0, 20.0])
        c = np.array([0.0, 0.0, 20.0])
        n = np.array([0.1, -0.2, 1.0])
        tree = cKDTree(cyl.triangles_center)
        s_brute = CT.find_section(cyl.vertices, cyl.faces, cyl.triangles_center, cyl.face_normals, c, n, R=25.0)
        s_fast = CT.find_section(cyl.vertices, cyl.faces, cyl.triangles_center, cyl.face_normals, c, n, R=25.0,
                                 cent_tree=tree, compute_pole=False)
        self.assertIsNotNone(s_brute)
        self.assertIsNotNone(s_fast)
        np.testing.assert_array_equal(np.sort(s_brute.band), np.sort(s_fast.band))
        self.assertAlmostEqual(s_brute.area, s_fast.area, places=6)
        self.assertAlmostEqual(s_brute.length, s_fast.length, places=6)
        self.assertIsNone(s_fast.pole)

    def test_contact_links_only_joins_overlapping_different_shells(self):
        # Two overlapping boxes (shells 0 & 1) and one far-away box (shell 2)
        b0 = trimesh.creation.box(extents=[10, 10, 10])
        b1 = trimesh.creation.box(extents=[10, 10, 10])
        b1.apply_translation([9.5, 0, 0])
        b2 = trimesh.creation.box(extents=[10, 10, 10])
        b2.apply_translation([50.0, 0, 0])
        # Subdivide slightly so face centers lie within tol on the touching faces
        parts = []
        for b in (b0, b1, b2):
            v, f = b.vertices, b.faces
            for _ in range(2):
                v, f = trimesh.remesh.subdivide(v, f)
            parts.append(trimesh.Trimesh(v, f, process=False))
        mesh = trimesh.util.concatenate(parts)
        nf = len(parts[0].faces)
        links = CT.contact_links(mesh, tol=1.5)
        self.assertGreater(len(links), 0)
        # Every link must connect shell 0 (< nf) and shell 1 (nf .. 2*nf - 1), never intra-shell or shell 2
        s0 = links[:, 0] // nf
        s1 = links[:, 1] // nf
        self.assertTrue(np.all(s0 != s1))
        self.assertTrue(np.all((s0 <= 1) & (s1 <= 1)))

    def test_support_cost_batched_trapped_detection(self):
        # U-shaped cavity: floor at z=0, two close walls at x=±3 (distance 3 < trap_mm=6), roof bridge at z=10
        floor = trimesh.creation.box(extents=[12, 12, 2]); floor.apply_translation([0, 0, 1])
        w_l = trimesh.creation.box(extents=[2, 12, 10]); w_l.apply_translation([-4, 0, 6])
        w_r = trimesh.creation.box(extents=[2, 12, 10]); w_r.apply_translation([4, 0, 6])
        w_b = trimesh.creation.box(extents=[10, 2, 10]); w_b.apply_translation([0, 5, 6])
        roof = trimesh.creation.box(extents=[10, 12, 2]); roof.apply_translation([0, 0, 11])
        mesh = trimesh.util.concatenate([floor, w_l, w_r, w_b, roof])
        vis = np.ones(len(mesh.faces), float)
        sc = CT.support_cost(mesh, np.array([0.0, 0.0, 1.0]), vis, CT.Weights())
        self.assertGreater(sc["trapped_mm2"], 0.0)


class TestPhase3GojoService(unittest.TestCase):
    def test_serve_py_compiles_and_exposes_optimizations(self):
        serve_path = ROOT / "tools/gojo_seg/serve.py"
        py_compile.compile(str(serve_path), doraise=True)
        src = serve_path.read_text()
        self.assertIn("torch.bfloat16", src)
        self.assertIn("def detect_batch", src)
        self.assertIn("get_image_embeddings", src)
        self.assertIn("threading.Lock()", src)
        self.assertIn("with gpu_lock:", src)
        self.assertIn("cpu_fallback", src)


if __name__ == "__main__":
    unittest.main()
