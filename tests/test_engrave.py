"""Tests for indx/engrave.py: depth-based engraved lettering, layer tool reports, and G-code front-wall rendering."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from indx import engrave as EG
from indx import userpaint as UP
from indx.threemf import mmu_code
from tests.test_regionpaint import sheet


class EngravedText(unittest.TestCase):
    def test_paints_engraved_ring_at_half_depth_keeping_counter_open(self):
        # Plaque facing -Y: vertices (x, y, z) where engraving pushes into +Y by 1.0 mm with sloped walls.
        # Shape: an "O" ring (outer r=2.5 mm, inner counter r=1.0 mm) engraved into a flat front face.
        def depth_fn(x, z):
            r = np.hypot(x, z)
            # Outer wall ramps from r=2.7 (0) to r=2.3 (1.0); inner counter wall ramps from r=1.2 (1.0) to r=0.8 (0).
            outer = np.clip((2.7 - r) / 0.4, 0.0, 1.0)
            inner = np.clip((r - 0.8) / 0.4, 0.0, 1.0)
            return outer * inner * 1.0

        m = sheet(depth_fn, size=10.0, h=0.25)
        # Map sheet (x, y_sheet, depth) -> plaque (x, y=depth, z=y_sheet) so front faces -Y and depth is +Y.
        V = m.vertices.copy()
        m.vertices = np.column_stack([V[:, 0], V[:, 2], V[:, 1]])
        c = m.triangles_center
        reg = (np.abs(c[:, 0]) < 4.5) & (np.abs(c[:, 2]) < 4.5)

        fi, slots, codes, info = EG.paint_engraved_text(
            m, reg, bg_slot=4, text_slot=6, depth_axis=1, inward_sign=1.0,
            edge_mm=-0.5, core_mm=-0.7, px_mm=0.05, sub_depth=2,
        )
        self.assertEqual(info["letter_pieces"], 1)
        self.assertGreater(info["split_faces"], 0)

        # At half depth (-0.5 mm), outer radius is 2.5 and inner radius is 1.0 -> ring area = pi*(2.5^2 - 1.0^2) ~ 16.5 mm^2.
        self.assertAlmostEqual(info["letter_area_mm2"], np.pi * (2.5 ** 2 - 1.0 ** 2), delta=1.5)

        # Verify the inner counter (r < 0.7) stays background (slot 4) and the ring core (1.4 < r < 2.1) is text (slot 6).
        r = np.hypot(c[fi, 0], c[fi, 2])
        self.assertTrue((slots[r < 0.7] == 4).all())
        self.assertTrue((slots[(r > 1.4) & (r < 2.1)] == 6).all())

        # Every split face encodes a valid sub-triangle code mixing only slots 4 and 6.
        for code in codes:
            if len(code) > 2:
                shares = UP.decode(str(code), 4)
                self.assertTrue(set(shares).issubset({4, 6}))


    def test_extent_sets_grid_and_base_slot_sets_unpainted_code(self):
        # A 6 x 1 mm bar engraved 1 mm into a plaque; region chosen by a box, as engraved-text does.
        def depth_fn(x, z):
            return np.where((np.abs(x) < 3) & (np.abs(z) < 0.5), 1.0, 0.0)

        m = sheet(depth_fn, size=10.0, h=0.2)
        V = m.vertices.copy()
        m.vertices = np.column_stack([V[:, 0], V[:, 2], V[:, 1]])
        c = m.triangles_center
        reg = (np.abs(c[:, 0]) < 4.5) & (np.abs(c[:, 2]) < 4.5)
        kw = dict(bg_slot=4, text_slot=6, px_mm=0.05)
        fi, s_box, c_box, _ = EG.paint_engraved_text(m, reg, extent=(-4.5, 4.5, -4.5, 4.5), **kw)
        # no extent = the region's vertex bounds
        vi = np.unique(m.faces[fi])
        vb = (m.vertices[vi, 0].min(), m.vertices[vi, 0].max(), m.vertices[vi, 2].min(), m.vertices[vi, 2].max())
        _, _, c_def, _ = EG.paint_engraved_text(m, reg, **kw)
        _, _, c_vb, _ = EG.paint_engraved_text(m, reg, extent=vb, **kw)
        self.assertTrue(np.array_equal(c_def, c_vb))
        bar = (np.abs(c[fi, 0]) < 2.6) & (np.abs(c[fi, 2]) < 0.3)
        self.assertTrue((s_box[bar] == 6).all())
        self.assertTrue((s_box[np.abs(c[fi, 2]) > 1.0] == 4).all())
        # background faces are '' only when the background is the object's default extruder
        self.assertTrue((c_box[s_box == 4] == "").sum() > 0)
        _, s_b2, c_b2, _ = EG.paint_engraved_text(m, reg, extent=(-4.5, 4.5, -4.5, 4.5), base_slot=2, **kw)
        pure_bg = np.array([cd == mmu_code(4) for cd in c_b2])
        self.assertTrue(pure_bg.sum() > 0)
        self.assertFalse(any(cd == "" for cd in c_b2))


class GcodeAudit(unittest.TestCase):
    def test_layer_tool_report_counts_swaps_cheap_visits_and_bands(self):
        gcode = "\n".join([
            "M83",
            ";Z:0.2",
            "  T0 S1 L0 D0",
            "G1 X10 Y10 E25.0",
            "  T1 S1 L0 D0",
            "G1 X12 Y10 E5.0",
            ";Z:0.4",
            "G1 X14 Y10 E30.0",
            ";Z:10.2",
            "  T0 S1 L0 D0",
            "G1 X15 Y10 E40.0",
        ]) + "\n"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.gcode"
            p.write_text(gcode)
            rep = EG.layer_tool_report(p, min_mm=20.0)
        self.assertEqual(rep["layers"], 3)
        self.assertEqual(rep["swaps"], 2)
        self.assertEqual(rep["cheap_visits"], 1)
        self.assertEqual(rep["cheap_by_tool"], {2: {"count": 1, "z_min": 0.2, "z_max": 0.2}})
        self.assertEqual(rep["mean_tools_by_10mm_band"], {0: 1.5, 10: 1.0})

    def test_render_gcode_face_draws_frontmost_external_perimeter(self):
        gcode = "\n".join([
            "M83",
            ";TYPE:External perimeter",
            "T3",  # slot 4 (green)
            "G0 X100 Y90 Z1.0",
            "G1 X110 Y90 Z1.0 E5.0",
            "T5",  # slot 6 (chocolate) in front of green on x=103..107
            "G0 X103 Y89.5 Z1.0",
            "G1 X107 Y89.5 Z1.0 E2.0",
            ";TYPE:Internal infill",
            "T0",  # should be ignored (not External perimeter)
            "G0 X100 Y88 Z1.0",
            "G1 X110 Y88 Z1.0 E5.0",
        ]) + "\n"
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "a.gcode"
            out = Path(td) / "face.png"
            gp.write_text(gcode)
            EG.render_gcode_face([gp], out, x_range=(0, 10), z_range=(0, 2), y_max=-5.0,
                                 bed_origin=(100.0, 100.0), scale_px_mm=20, layer_height=0.2)
            im = np.array(Image.open(out))
        # At z=1.0 -> row ~ H/2, x=5 (chocolate in front) vs x=1 (green)
        row = im.shape[0] // 2 + 1
        self.assertEqual(tuple(im[row, 20]), EG.DEFAULT_SLOT_RGB[4])
        self.assertEqual(tuple(im[row, 100]), EG.DEFAULT_SLOT_RGB[6])


if __name__ == "__main__":
    unittest.main()
