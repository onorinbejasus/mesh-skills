"""Tests for indx/audit.py (macro paint audit, paint-zoom, transfer-paint) and scale-aware keep-paint."""
from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import trimesh

from indx import audit as AU
from indx import subpaint as SP
from indx import threemf as T3
from indx import userpaint as UP


def _stepped_block_mesh() -> trimesh.Trimesh:
    """Watertight subdivided 80 mm box with a stepped concave crease on the underside for audit testing."""
    m = trimesh.creation.box(extents=[80.0, 80.0, 80.0])
    # 5 subdivisions -> 2.5 mm grid spacing, ~12k faces
    for _ in range(5):
        m = m.subdivide()
    v = m.vertices.copy()
    mask = (v[:, 2] < -39.5) & (np.abs(v[:, 0]) < 16.0) & (np.abs(v[:, 1]) < 16.0)
    v[mask, 2] += 4.0
    return trimesh.Trimesh(v, m.faces, process=False)


class AuditAndPaintZoomTests(unittest.TestCase):
    def test_audit_detects_underside_bleed_and_micro_island(self):
        mesh = _stepped_block_mesh()
        fc = mesh.triangles_center
        slots = np.ones(len(mesh.faces), dtype=np.int32)
        # Paint recessed pocket slot 2, plus spill 1 ring past the concave valley onto flat bottom!
        in_recess = (fc[:, 2] < -34.0) & (np.abs(fc[:, 0]) < 18.0) & (np.abs(fc[:, 1]) < 18.0)
        slots[in_recess] = 2
        # Add a tiny stray micro-island (slot 3, ~0.8 mm²) on the top face
        top_idx = np.flatnonzero(fc[:, 2] > 39.5)
        d_top = np.hypot(fc[top_idx, 0] - 10.0, fc[top_idx, 1] - 10.0)
        slots[top_idx[np.argmin(d_top)]] = 3

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "sample.3mf"
            T3.write_painted_3mf(
                src, mesh.vertices, mesh.faces, slots, base_extruder=1,
                config={"extruder_colour": "#244191;#DEBBA2;#FFFF0A"},
            )
            rep = AU.audit_3mf(src, tdp / "audit", top_k=6, res=160)
            self.assertGreater(rep["summary"]["reported_hotspots"], 0)
            self.assertTrue((tdp / "audit" / "audit_macro.png").exists())
            self.assertTrue((tdp / "audit" / "audit_6views.png").exists())
            self.assertTrue((tdp / "audit" / "audit_report.json").exists())
            views = {h["view_label"] for h in rep["hotspots"]}
            self.assertTrue("Underside" in views or "Top" in views, f"Expected underside/top hotspot, got {views}")

    def test_paint_zoom_transfer_and_scale_aware_keep_paint(self):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
        n_f = len(mesh.faces)
        slots = np.ones(n_f, dtype=np.int32)
        slots[mesh.triangles_center[:, 2] > 0] = 2

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            orig = tdp / "orig.3mf"
            T3.write_painted_3mf(
                orig, mesh.vertices, mesh.faces, slots, base_extruder=1,
                config={"extruder_colour": "#244191;#DEBBA2;#FFFF0A", "filament_colour": "#244191;#DEBBA2;#FFFF0A"},
            )
            # Add a custom pause XML to orig to prove transfer-paint preserves it verbatim!
            pause_xml = '<custom_gcodes_per_print_z><code print_z="10.0" type="1" extruder="1" extra="KeepMe"/></custom_gcodes_per_print_z>'
            with zipfile.ZipFile(orig, "a", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml", pause_xml)

            zoom = tdp / "zoom250.3mf"
            AU.make_paint_zoom_3mf(orig, zoom, scale=2.5, contrast=True)
            pr_z = T3.read_project(zoom)
            # Height should be ~2.5x larger (~100 mm vs ~40 mm)
            h_orig = float(mesh.bounds[1, 2] - mesh.bounds[0, 2])
            h_zoom = float(pr_z["vertices"][:, 2].max() - pr_z["vertices"][:, 2].min())
            self.assertAlmostEqual(h_zoom / h_orig, 2.5, places=2)
            self.assertIn("#FF1E56", pr_z["config"]["extruder_colour"])

            # Simulate user painting 5 faces + 1 sub-triangle face on the enlarged 2.5x 3MF
            new_codes = pr_z["codes"].copy()
            new_codes[0] = T3.mmu_code(3)
            new_codes[1] = "14C"  # multi-nibble sub-triangle code
            zoom_saved = tdp / "zoom250_saved.3mf"
            from indx import sculpt as SC
            SC.patch_3mf_paint(zoom, zoom_saved, new_codes, orig_codes=pr_z["codes"])

            # 1) Test transfer-paint back onto orig -> out (must preserve scale=1.0, orig colors, and pause XML!)
            restored = tdp / "restored.3mf"
            info = AU.transfer_paint_3mf(zoom_saved, orig, restored)
            self.assertEqual(info["updated_faces"], 2)
            pr_r = T3.read_project(restored)
            h_rest = float(pr_r["vertices"][:, 2].max() - pr_r["vertices"][:, 2].min())
            self.assertAlmostEqual(h_rest / h_orig, 1.0, places=2)
            self.assertEqual(pr_r["codes"][0], T3.mmu_code(3))
            self.assertEqual(pr_r["codes"][1], "14C")
            self.assertEqual(pr_r["config"]["extruder_colour"], "#244191;#DEBBA2;#FFFF0A")
            with zipfile.ZipFile(restored) as zf:
                self.assertIn("KeepMe", zf.read("Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml").decode())

            # 2) Test scale-aware userpaint.extract_overrides when vertices themselves are scaled 2.5x
            baked_zoom = tdp / "baked_zoom.3mf"
            T3.write_painted_3mf(
                baked_zoom, mesh.vertices * 2.5, mesh.faces,
                np.where(np.arange(n_f) == 0, 3, slots), base_extruder=1,
            )
            ov_path = tdp / "ov.npz"
            res = UP.extract_overrides(baked_zoom, mesh.vertices, mesh.faces, slots, ov_path, T3.mmu_code)
            self.assertEqual(res["faces"], 1)


class SubCodeDecodingTest(unittest.TestCase):
    def test_renderer_reads_what_the_encoder_wrote(self):
        rng = np.random.default_rng(0)
        for depth in (1, 2, 3, 4):
            corners, fold = SP.grid(depth)
            want = rng.choice([1, 2, 7], len(corners))
            code = SP.encode(fold(want))
            got = [AU._eval_sub_code(code, 1, *b) for b in corners.mean(1)]
            np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
    unittest.main()
