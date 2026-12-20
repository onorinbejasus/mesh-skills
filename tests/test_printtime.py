"""Synthetic proofs for the print-time commands built on main's library functions (Bosnia, 2026-12-19):
  merge-save   strokes win, the zone goes back to what the save was painted on, drops are dropped,
               nothing else changes; one-color fills without brush detail are listed
  fold-edges   a texture edge 0.3 mm off a sculpted groove moves onto it in tiles; held faces never change;
               a backdrop's own pattern is held
  paintfile    region strings; a copy rewrites only changed triangles and never overwrites
(layer-saver and engraved-text are covered in test_regionpaint.py and test_engrave.py.)
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from indx import paintfile as PF
from indx import regionpaint as RP
from indx import subpaint as SP
from indx import userpaint as UP
from indx.threemf import mmu_code, write_painted_3mf
from tests.test_regionpaint import L, flat, groove, sheet


def wall(w=20.0, h=20.0, step=0.25):
    """A flat vertical sheet facing -y: x across, z up."""
    xs, zs = np.arange(0, w + 1e-9, step), np.arange(0, h + 1e-9, step)
    X, Z = np.meshgrid(xs, zs)
    V = np.c_[X.ravel(), np.zeros(X.size), Z.ravel()]
    nx = len(xs)
    F = []
    for j in range(len(zs) - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            F += [(a, b, d), (a, d, c)]
    return trimesh.Trimesh(V, np.array(F), process=False)


def upright(m):
    """sheet() lies in x-y with height in z; stand it up as an x-z wall (fold-edges tiles in x-z)."""
    V = m.vertices
    return trimesh.Trimesh(np.c_[V[:, 0], V[:, 2], V[:, 1]], m.faces, process=False)


def split_code(a=1, b=2):
    """A face painted half `a`, half `b` at sub-triangle depth 1 (brush detail)."""
    _, fold = SP.grid(1)
    return SP.encode(fold(np.array([a, b, b, a])))


def box_faces(mesh, x0, x1, z0, z1):
    c = mesh.triangles_center
    return (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 2] > z0) & (c[:, 2] < z1)


class MergeSave(unittest.TestCase):
    def test_strokes_zone_drop(self):
        m = wall()
        n = len(m.faces)
        written = np.array([mmu_code(2)] * n, dtype=object)
        written[box_faces(m, 0, 20, 0, 5)] = mmu_code(1)
        onto = written.copy()                               # newer version: an automatic fix moved the edge up
        onto[box_faces(m, 0, 20, 0, 6)] = mmu_code(1)
        saved = written.copy()
        stroke = box_faces(m, 5, 8, 7, 9)
        saved[stroke] = mmu_code(3)
        accident = box_faces(m, 0, 20, 15, 20)
        saved[accident] = mmu_code(4)
        drop = box_faces(m, 0, 20, 14, 20.5)
        out, keep, info = UP.merge_save(m, onto, saved, written, drop, zone_mm=2.0)
        self.assertTrue((keep == stroke).all())
        self.assertTrue((out[stroke] == mmu_code(3)).all())
        self.assertTrue((out[accident] == onto[accident]).all())
        self.assertEqual(info["changed_outside_zone_and_strokes"], 0)
        # within 2 mm of the stroke the fix's slot-1 row at z 5-6 goes back to what the save was painted on
        near = box_faces(m, 5.5, 7.5, 5.2, 5.8)
        self.assertTrue((out[near] == mmu_code(2)).all())
        far = box_faces(m, 15, 20, 5.2, 5.8)
        self.assertTrue((out[far] == mmu_code(1)).all())
        self.assertGreater(info["zone_faces_reverted"], 0)
        # zone 0: strokes only
        out0, _, info0 = UP.merge_save(m, onto, saved, written, drop, zone_mm=0)
        self.assertTrue((out0[stroke] == mmu_code(3)).all())
        self.assertTrue((out0[near] == mmu_code(1)).all())
        self.assertEqual(info0["zone_faces_reverted"], 0)

    def test_lists_one_color_fills_without_brush_detail(self):
        m = wall()
        n = len(m.faces)
        written = np.array([mmu_code(2)] * n, dtype=object)
        saved = written.copy()
        fill = box_faces(m, 0, 20, 15, 20)                  # 100 mm² bucket fill
        saved[fill] = mmu_code(4)
        brushed = box_faces(m, 2, 8, 2, 8)                  # 36 mm² with sub-triangle detail: not a fill
        saved[brushed] = split_code()
        labels = np.where(fill, 4, 2)
        fills = UP.suspect_fills(m, saved != written, saved, labels, np.full(n, 2), min_mm2=20)
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0]["to"], 4)
        self.assertAlmostEqual(fills[0]["mm2"], 100, delta=3)


class FoldEdges(unittest.TestCase):
    def test_edge_moves_onto_groove_and_holds_stay(self):
        m = upright(sheet(groove(2.0), size=12.0, h=0.15))
        c = m.triangles_center
        r = np.hypot(c[:, 0], c[:, 2])
        lab = np.where(r < 2.3, 8, 3)                       # texture edge 0.3 mm outside the sculpted groove
        hold = (c[:, 0] > 1.0) & (np.abs(c[:, 2]) < 0.6)   # a held strip across the ring on the right
        out, info = RP.clean_regions_tiled(m, lab, L, hold=hold)
        self.assertTrue((out[hold] == lab[hold]).all())
        free = ~hold & (np.abs(c[:, 2]) > 1.0)
        moved = free & (r > 2.05) & (r < 2.25)              # between the groove and the old edge
        self.assertGreater(float((out[moved] == 3).mean()), 0.8)
        self.assertGreater(info["changed_mm2"], 0)
        self.assertIn((8, 3), info["by_pair"])

    def test_backdrop_pattern_held_away_from_figure(self):
        m = upright(sheet(flat, size=20.0, h=0.25))
        c = m.triangles_center
        backdrop = c[:, 0] < 0
        lab = np.where(backdrop, 4, 2)
        patch = np.hypot(c[:, 0] + 8, c[:, 2]) < 3          # 28 mm² pattern piece, 5 mm from the figure
        lab[patch] = 8
        hold = RP.fold_holds(m, lab, backdrop=backdrop, min_piece_mm2=10)
        self.assertTrue(hold[patch].all())
        self.assertFalse(hold[c[:, 0] > 5].any())                 # the figure is free


class PaintFile(unittest.TestCase):
    def test_region_strings(self):
        m = wall()
        n = len(m.faces)
        self.assertEqual(PF.region_mask(m, "below=5").sum(), box_faces(m, -1, 21, -1, 5).sum())
        both = PF.region_mask(m, "box=0,10,-inf,inf,0,20&above=10")
        self.assertTrue((both == box_faces(m, 0, 10, 10, 20)).all())
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "m.npy"
            np.save(f, np.arange(5))
            self.assertEqual(PF.region_mask(m, f"mask={f}").sum(), 5)
        self.assertEqual(PF.regions_mask(m, None).sum(), 0)
        self.assertEqual(len(PF.regions_mask(m, ["sphere=10,0,10,1"])), n)

    def test_copy_rewrites_changed_triangles_and_never_overwrites(self):
        m = wall(w=4, h=4, step=1.0)
        slots = np.full(len(m.faces), 2)
        slots[:4] = 5
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.3mf"
            write_painted_3mf(src, m.vertices, m.faces, slots, base_extruder=2,
                              face_codes={7: split_code(5, 2)})                    # one face with brush detail
            p = PF.load(src)
            self.assertTrue((p.labels[:4] == 5).all())
            lab = p.labels.copy()
            lab[0] = 2                                                  # back to the object default
            lab[10] = 3
            out = Path(td) / "out.3mf"
            n = PF.write(p, out, PF.relabeled_codes(p, lab))
            self.assertEqual(n, 2)
            q = PF.load(out)
            self.assertTrue((q.labels == lab).all())
            self.assertEqual(q.codes[7], p.codes[7])                    # untouched detail kept
            with self.assertRaises(SystemExit):
                PF.write(p, out, p.codes)
            with self.assertRaises(SystemExit):
                PF.write(p, src, p.codes)


if __name__ == "__main__":
    unittest.main()
