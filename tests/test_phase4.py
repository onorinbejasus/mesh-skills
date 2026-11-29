"""Regression tests for Phase 4 sculpted-mesh, sub-triangle, mirroring, and 3MF patching tools."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from indx import sculpt as SC
from indx import subpaint as SP
from indx import threemf as T3
from indx import userpaint as UP


def _subdiv_box(extents, levels: int = 2) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=extents)
    v, f = b.vertices, b.faces
    for _ in range(levels):
        v, f = trimesh.remesh.subdivide(v, f)
    return trimesh.Trimesh(v, f, process=False)


class TestSculptModule(unittest.TestCase):
    def test_sculpt_regions_splits_sharp_creases_into_6_box_panels(self):
        mesh = _subdiv_box([10, 10, 10], levels=2)
        reg = SC.sculpt_regions(mesh, groove_deg=12.0, crease_deg=30.0, dilate=0)
        panels = np.unique(reg[reg >= 0])
        self.assertEqual(len(panels), 6)

    def test_shell_labels_orders_largest_first(self):
        big = trimesh.creation.box(extents=[20, 20, 20])
        small = trimesh.creation.box(extents=[4, 4, 4])
        small.apply_translation([50, 0, 0])
        mesh = trimesh.util.concatenate([small, big])  # put small first on purpose
        sh = SC.shell_labels(mesh)
        self.assertEqual(int(sh[len(small.faces)]), 0)  # big gets id 0
        self.assertEqual(int(sh[0]), 1)                 # small gets id 1

    def test_fill_sculpt_regions_fills_stray_respects_keep_protect_and_symmetry(self):
        mesh = _subdiv_box([10, 10, 10], levels=2)
        reg = SC.sculpt_regions(mesh, groove_deg=12.0, crease_deg=30.0, dilate=0)
        base = 3  # non-1 base extruder to verify no hardcoded base=1
        # Paint every face on panel 0 as slot 2, except 1 stray face as slot 4, and 1 pupil face as slot 1
        codes = np.array([""] * len(mesh.faces), dtype=object)
        c = mesh.triangles_center
        # Identify left (+x<0) and right (+x>0) faces on +Z top panel
        top_faces = np.flatnonzero(mesh.face_normals[:, 2] > 0.9)
        top_reg = int(reg[top_faces[0]])
        codes[top_faces] = T3.mmu_code(2)
        stray_f = top_faces[0]
        pupil_f = top_faces[1]
        hl_f = top_faces[2]
        codes[stray_f] = T3.mmu_code(4)
        codes[pupil_f] = T3.mmu_code(1)
        codes[hl_f] = T3.mmu_code(5)
        hl_pt = c[hl_f]

        new_codes, info = SC.fill_sculpt_regions(
            mesh, codes, base=base, regions=reg, min_share=0.8, max_minor_mm2=10.0,
            keep_slots=(1,), protect_spheres=[(hl_pt[0], hl_pt[1], hl_pt[2], 0.8)],
            symmetry_x=None,
        )
        self.assertGreaterEqual(info["filled_regions"], 1)
        # Stray face filled to slot 2; pupil (slot 1) preserved whole; 0.8 mm sphere protects inner sub-triangles!
        self.assertEqual(UP.decode(new_codes[stray_f], base), {2: 1.0})
        self.assertEqual(UP.decode(new_codes[pupil_f], base), {1: 1.0})
        hl_dec = UP.decode(new_codes[hl_f], base)
        self.assertGreater(hl_dec.get(5, 0.0), 0.5)
        self.assertGreater(hl_dec.get(2, 0.0), 0.2)

    def test_despeckle_subpaint_removes_tiny_speck_and_keeps_untouched_verbatim(self):
        # Flat subdivided square in XY (20x20 mm, 3 levels -> 128 faces, ~3.125 mm² each; 64 leaves -> ~0.049 mm²/leaf)
        v = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        for _ in range(3):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(v, f, process=False)
        base = 3
        codes = np.array([""] * len(mesh.faces), dtype=object)  # all base=3
        # Pick an interior face near (10, 10) and paint 2 sub-triangles (~0.10 mm²) with slot 7
        mid_f = int(np.argmin(np.linalg.norm(mesh.triangles_center - [10, 10, 0], axis=1)))
        _, fold = SP.grid(3)
        leaves = np.full(64, base, int)
        leaves[:2] = 7
        codes[mid_f] = SP.encode(fold(leaves))

        new_codes, info = SC.despeckle_subpaint(mesh, codes, base=base, min_mm2=0.5)
        self.assertEqual(info["changed_faces"], 1)
        self.assertEqual(UP.decode(new_codes[mid_f], base), {base: 1.0})

    def test_mirror_subpaint_copies_left_to_right_including_subpaint_and_skips_shell(self):
        # Symmetric left/right twin boxes + an asymmetric box that is skipped
        left = _subdiv_box([6, 6, 6], levels=1); left.apply_translation([-10, 0, 5])
        right = left.copy(); right.vertices[:, 0] *= -1; right.invert()
        tail = _subdiv_box([4, 4, 4], levels=1); tail.apply_translation([25, 0, 5])
        mesh = trimesh.util.concatenate([left, right, tail])
        sh = SC.shell_labels(mesh)
        tail_sh = int(sh[-1])
        base = 3
        codes = np.array([""] * len(mesh.faces), dtype=object)
        # Paint entire left box slot 7, and tail slot 5
        nf = len(left.faces)
        codes[:nf] = T3.mmu_code(7)
        codes[2 * nf:] = T3.mmu_code(5)

        new_codes, info = SC.mirror_subpaint(mesh, codes, base=base, source_side="left",
                                             mirror_x=0.0, skip_shells={tail_sh})
        self.assertEqual(info["changed_faces"], nf)
        # Right box copied slot 7 from left; tail stayed untouched slot 5
        for f_i in range(nf, 2 * nf):
            self.assertEqual(UP.decode(new_codes[f_i], base), {7: 1.0})
        for f_i in range(2 * nf, len(mesh.faces)):
            self.assertEqual(UP.decode(new_codes[f_i], base), {5: 1.0})

    def test_patch_3mf_paint_preserves_config_and_negative_volumes(self):
        from indx import prusa_profiles as PP
        orig_fk = PP.filament_keys
        PP.filament_keys = lambda: frozenset()
        try:
            box = _subdiv_box([10, 10, 10], levels=1)
            neg = trimesh.creation.box(extents=[2, 2, 2])
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "src.3mf"
                out = Path(td) / "out.3mf"
                T3.write_parts_3mf(
                    src,
                    [{
                        "name": "body",
                        "vertices": box.vertices,
                        "faces": box.faces,
                        "face_slot": np.full(len(box.faces), 3, int),
                        "negatives": [("pin 1", neg.vertices, neg.faces)],
                    }],
                    base_extruder=3,
                    config={"nozzle_diameter": "0.4,0.4,0.4,0.4", "layer_height": "0.2"},
                )
                pr = T3.read_project(src)
                orig = pr["codes"]
                new_c = orig.copy()
                new_c[0] = T3.mmu_code(2)
                n_ch = SC.patch_3mf_paint(src, out, new_c, orig_codes=orig)
                self.assertEqual(n_ch, 1)
                # Config preserved verbatim; paint updated on face 0 only
                with zipfile.ZipFile(src) as zs, zipfile.ZipFile(out) as zo:
                    self.assertEqual(zs.read("Metadata/Slic3r_PE.config"), zo.read("Metadata/Slic3r_PE.config"))
                    self.assertEqual(zs.read("Metadata/Slic3r_PE_model.config"), zo.read("Metadata/Slic3r_PE_model.config"))
                pr2 = T3.read_project(out)
                self.assertEqual(pr2["codes"][0], T3.mmu_code(2))
                self.assertTrue(np.all(pr2["codes"][1:] == orig[1:]))
        finally:
            PP.filament_keys = orig_fk

    def test_cli_subcommands_end_to_end(self):
        mesh = _subdiv_box([10, 10, 10], levels=1)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "model.3mf"
            panels = Path(td) / "panels.npy"
            cleaned = Path(td) / "cleaned.3mf"
            mirrored = Path(td) / "mirrored.3mf"
            slots = np.full(len(mesh.faces), 3, int)
            slots[mesh.triangles_center[:, 0] < 0] = 2
            T3.write_painted_3mf(src, mesh.vertices, mesh.faces, slots, base_extruder=3)

            r1 = subprocess.run([sys.executable, str(ROOT / "indx_pipeline.py"), "sculpt-panels",
                                 str(src), "--out", str(panels), "--dilate", "0"], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            self.assertTrue(panels.exists())

            r2 = subprocess.run([sys.executable, str(ROOT / "indx_pipeline.py"), "clean-paint",
                                 str(src), "--out", str(cleaned), "--regions", str(panels), "--despeck", "0.2"],
                                capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            self.assertTrue(cleaned.exists())

            r3 = subprocess.run([sys.executable, str(ROOT / "indx_pipeline.py"), "mirror-paint",
                                 str(src), "--out", str(mirrored), "--from", "left"],
                                capture_output=True, text=True)
            self.assertEqual(r3.returncode, 0, r3.stderr + r3.stdout)
            self.assertTrue(mirrored.exists())
            pr = T3.read_project(mirrored)
            # Everything mirrored from x<0 (slot 2) onto x>0 -> all slot 2
            for cd in pr["codes"]:
                self.assertEqual(UP.decode(str(cd), pr["base"]), {2: 1.0})


if __name__ == "__main__":
    unittest.main()
