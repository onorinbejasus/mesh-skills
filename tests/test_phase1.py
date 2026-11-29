"""Regression tests for Phase 1 correctness fixes across indx/ and indx_pipeline.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import indx_pipeline as IP
from indx import check as K
from indx import colorize as C
from indx import cut as CT
from indx import details as D
from indx import propose as PR
from indx import prusa_profiles as PP
from indx import subpaint as SP
from indx import threemf as T3
from indx import trim as TR
from indx import userpaint as UP


def _tri_bary_area(tri: np.ndarray) -> float:
    """Area fraction of a sub-triangle given 3x3 barycentric corners (parent area = 1)."""
    # In 2D barycentric projection (u, v), parent has corners (1,0), (0,1), (0,0) -> area 0.5
    p = tri[:, :2]
    d1, d2 = p[1] - p[0], p[2] - p[0]
    return float(abs(d1[0] * d2[1] - d1[1] * d2[0]))


def _make_split2_code(leaf_slots: list[int]) -> str:
    """Serialize a 3-way split (split=2, special=0) with 3 leaf extruders in creation order."""
    assert len(leaf_slots) == 3
    bits: list[int] = []

    def put(v, n):
        bits.extend((v >> k) & 1 for k in range(n))

    put(2, 2)  # split = 2 (3-way)
    put(0, 2)  # special side = 0
    for s in reversed(leaf_slots):  # REVERSED = True
        put(0, 2)
        if s < 3:
            put(s, 2)
        else:
            put(3, 2)
            put(s - 3, 4)
    while len(bits) % 4:
        bits.append(0)
    hexs = "".join(f"{sum(bits[i + k] << k for k in range(4)):X}" for i in range(0, len(bits), 4))
    return hexs[::-1]


class TestPrusaProfiles(unittest.TestCase):
    def test_write_ini_applies_per_tool_and_drops_comments(self):
        # Monkeypatch filament_keys so the test is independent of host PrusaSlicer vendor files.
        orig = PP.filament_keys
        PP.filament_keys = lambda: frozenset({"idle_temperature", "start_filament_gcode"})
        try:
            cfg = {
                "nozzle_diameter": "0.25,0.25,0.25,0.25,0.25",
                "idle_temperature": "170",
                "start_filament_gcode": '";start";;""',
                "; commented_key": "bad",
                "bad key": "bad",
            }
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "test.ini"
                PP.write_ini(cfg, p)
                txt = p.read_text()
            self.assertIn("idle_temperature = 170,170,170,170,170\n", txt)
            # 3-element semicolon vector must not be overwritten as if length == 1
            self.assertIn('start_filament_gcode = ";start";;""\n', txt)
            self.assertNotIn("commented_key", txt)
            self.assertNotIn("bad key", txt)
        finally:
            PP.filament_keys = orig


class TestUserpaintAndSubpaint(unittest.TestCase):
    def test_decode_matches_exact_subpaint_leaf_areas_for_3way_split(self):
        # Creation order: [slot 1 (area 1/4), slot 2 (area 1/4), slot 3 (area 1/2)]
        code = _make_split2_code([1, 2, 3])
        dec = UP.decode(code, base=1)
        geom: dict[int, float] = {}
        for tri, s in SP.leaves(code, base=1):
            geom[s] = geom.get(s, 0.0) + _tri_bary_area(tri)
        for s in (1, 2, 3):
            self.assertAlmostEqual(dec[s], geom[s], places=10)
        self.assertAlmostEqual(dec[3], 0.5, places=10)
        self.assertAlmostEqual(dec[1], 0.25, places=10)
        self.assertAlmostEqual(dec[2], 0.25, places=10)

    def test_empty_code_handled_safely(self):
        self.assertEqual(UP.decode("", base=3), {3: 1.0})
        self.assertEqual(UP.explicit_code("", base=3), "")
        self.assertEqual(len(SP.leaves("", base=3)), 1)
        self.assertEqual(SP.leaves("", base=3)[0][1], 3)

    def test_vtx_regex_handles_scientific_notation_and_spaces(self):
        sample = b'<vertex x="1.5e+01" y="-2.5E-02" z="0" />'
        m = UP._VTX.findall(sample)
        self.assertEqual(m, [(b"1.5e+01", b"-2.5E-02", b"0")])

    def test_saved_base_extruder_prefers_object_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.3mf"
            cfg = (
                '<?xml version="1.0"?><config><object id="1">'
                '<volume firstid="0" lastid="1"><metadata type="volume" key="extruder" value="0"/></volume>'
                '<metadata type="object" key="extruder" value="4"/>'
                '</object></config>'
            )
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("Metadata/Slic3r_PE_model.config", cfg)
            with zipfile.ZipFile(p) as z:
                self.assertEqual(UP.saved_base_extruder(z), 4)

    def test_extract_overrides_rejects_multi_mesh(self):
        box = trimesh.creation.box(extents=[10, 10, 10])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "multi.3mf"
            T3.write_parts_3mf(p, [
                {"name": "a", "vertices": box.vertices, "faces": box.faces, "face_slot": np.ones(len(box.faces), int)},
                {"name": "b", "vertices": box.vertices, "faces": box.faces, "face_slot": np.ones(len(box.faces), int)},
            ], base_extruder=1)
            with self.assertRaises(ValueError):
                UP.read_project_paint(p)


class TestThreeMF(unittest.TestCase):
    def test_xml_escaping_and_read_project_filters_negative_volumes_and_grounds(self):
        box = trimesh.creation.box(extents=[10, 10, 20])  # z in [-10, 10]
        neg = trimesh.creation.box(extents=[2, 2, 2])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weird.3mf"
            T3.write_parts_3mf(
                p,
                [{
                    "name": 'Part <1> & "quote"',
                    "vertices": box.vertices,
                    "faces": box.faces,
                    "face_slot": np.ones(len(box.faces), int),
                    "negatives": [('pin & "1"', neg.vertices, neg.faces)],
                }],
                base_extruder=1,
                title='Title <A&B>',
            )
            with zipfile.ZipFile(p) as z:
                # Must parse cleanly as XML
                ET.fromstring(z.read("3D/3dmodel.model"))
                ET.fromstring(z.read("Metadata/Slic3r_PE_model.config"))
            pr = T3.read_project(p)
            # Negative volume triangles must be filtered out; z centered [-10, 10] must be grounded to [0, 20]
            self.assertEqual(len(pr["faces"]), len(box.faces))
            self.assertAlmostEqual(float(pr["vertices"][:, 2].min()), 0.0, places=3)
            self.assertAlmostEqual(float(pr["vertices"][:, 2].max()), 20.0, places=3)

    def test_mmu_code_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            T3.mmu_code(19)


class TestCutAndTrim(unittest.TestCase):
    def test_mirror_cache_does_not_collide_on_symmetric_limbs(self):
        # Create two mirror-symmetric tilted prisms at x=-20 and x=+20 (tilted in opposite X directions)
        left = trimesh.creation.box(extents=[6, 6, 30])
        left.apply_transform(trimesh.transformations.rotation_matrix(np.radians(25), [0, 1, 0]))
        left.apply_translation([-20, 0, 20])
        right = left.copy()
        right.vertices[:, 0] *= -1
        right.invert()  # keep outward normals after X-reflection

        mesh = trimesh.util.concatenate([left, right])
        slot = np.ones(len(mesh.faces), int)
        planner = CT.Planner(mesh, slot, CT.Weights(), main_up=None, log=lambda *a: None)
        ev = planner.evaluate([])
        self.assertEqual(len(ev["parts"]), 2)
        up0, up1 = np.asarray(ev["parts"][0]["up"]), np.asarray(ev["parts"][1]["up"])
        # Because left and right tilt opposite in X, their optimal print-up X components must be opposite (or both 0)
        if abs(up0[0]) > 0.05:
            self.assertLess(up0[0] * up1[0], 0, f"mirrored parts collided in cache: up0={up0}, up1={up1}")

    def test_cap_visibility_is_zero_in_evaluate(self):
        cyl = trimesh.creation.cylinder(radius=10.0, height=40.0, sections=32)
        cyl.apply_translation([0, 0, 20.0])
        sec = CT.find_section(cyl.vertices, cyl.faces, cyl.triangles_center, cyl.face_normals,
                              np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, 1.0]), R=25.0)
        self.assertIsNotNone(sec)
        vis = np.ones(len(cyl.faces), float)  # vis[0] == 1.0
        parts, _ = CT.apply_cuts(cyl.vertices, cyl.faces, [sec], {"vis": vis},
                                 cap_attr=lambda _n, _a: 0.0)
        self.assertEqual(len(parts), 2)
        for p in parts:
            cap_mask = p["src"] == -1
            self.assertTrue(cap_mask.any())
            self.assertTrue(np.all(p["attr"]["vis"][cap_mask] == 0.0))

    def test_pin_cylinder_is_single_sided_per_part(self):
        cyl = trimesh.creation.cylinder(radius=10.0, height=40.0, sections=32)
        cyl.apply_translation([0, 0, 20.0])
        sec = CT.find_section(cyl.vertices, cyl.faces, cyl.triangles_center, cyl.face_normals,
                              np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, 1.0]), R=25.0)
        cyls, why = CT.pin_cylinder(cyl, sec, diameter=2.0, depth=6.0)
        self.assertIsInstance(cyls, dict, why)
        self.assertIn(+1, cyls)
        self.assertIn(-1, cyls)
        # +1 side cylinder stays on +z side of z=20 (only 0.2 mm past cap), -1 side stays on -z side
        self.assertGreaterEqual(cyls[+1].bounds[0, 2], 19.7)
        self.assertGreater(cyls[+1].bounds[1, 2], 24.0)
        self.assertLessEqual(cyls[-1].bounds[1, 2], 20.3)
        self.assertLess(cyls[-1].bounds[0, 2], 16.0)

    def test_trim_drops_inverted_height_ranges(self):
        cyl = trimesh.creation.cylinder(radius=10.0, height=40.0, sections=32)
        cyl.apply_translation([0, 0, 20.0])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cyl.3mf"
            T3.write_painted_3mf(
                p, cyl.vertices, cyl.faces, np.ones(len(cyl.faces), int),
                layer_ranges=[(0.0, 10.0, 0.1), (15.0, 35.0, 0.08), (50.0, 60.0, 0.05)],
            )
            with zipfile.ZipFile(p) as z:
                entries = {n: z.read(n) for n in z.namelist()}
            out = TR.keep_above(entries, z_print=20.0, log=lambda *a: None)
            rr = ET.fromstring(out["Metadata/Prusa_Slicer_layer_config_ranges.xml"])
            ranges = [(float(r.get("min_z")), float(r.get("max_z"))) for r in rr.findall(".//range")]
            self.assertEqual(len(ranges), 1)
            self.assertAlmostEqual(ranges[0][0], 0.0, places=2)
            self.assertAlmostEqual(ranges[0][1], 15.0, places=2)


class TestChecksAndCLI(unittest.TestCase):
    def test_scattered_violations_do_not_false_pass(self):
        # Fine grid of tiny triangles (each < 0.01 mm²), total > 0.05 mm²
        box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        v, f = box.vertices, box.faces
        for _ in range(4):
            v, f = trimesh.remesh.subdivide(v, f)
        mesh = trimesh.Trimesh(v, f, process=False)
        # Pick 30 disconnected tiny triangles (each ~0.002 mm², total ~0.06 mm² > 0.02 mm²)
        labels = np.ones(len(mesh.faces), int)
        picked = np.arange(0, len(mesh.faces), max(1, len(mesh.faces) // 40))[:40]
        labels[picked] = 2
        self.assertGreater(mesh.area_faces[picked].sum(), 0.02)
        slots = [C.Slot(1, "Skin PLA", "#FDA87E", "p"), C.Slot(2, "White PLA", "#FFFFFF", "p")]
        checks = [{"name": "no white", "color": "white", "zone": {}, "max_mm2": 0.02}]
        vio = K.run_checks(
            mesh, labels, np.zeros((len(mesh.faces), 3)), None, {}, checks,
            np.ones(len(mesh.faces), bool), lambda r: D.resolve_slot(r, slots),
            D.select, {1: "Skin", 2: "White"}, shape_checks=False,
        )
        self.assertTrue(any(K.is_failure(v) for v in vio))

    def test_summarize_reports_skipped_when_zero_faces_checked(self):
        self.assertTrue(K.summarize([], checked_faces=0).startswith("SKIPPED"))
        self.assertTrue(K.summarize([], checked_faces=100).startswith("PASS"))

    def test_find_job_3mf_resolves_standard_job_folder(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "roar-200mm-xl-v3"
            d.mkdir()
            f = d / "roar.3mf"
            f.write_bytes(b"zip")
            self.assertEqual(IP._find_job_3mf(d), f)

    def test_resolve_slot_exact_match_before_substring(self):
        slots = [C.Slot(1, "Blue", "#0000FF", "p"), C.Slot(2, "Dark Blue", "#000080", "p")]
        self.assertEqual(D.resolve_slot("blue", slots).slot, 1)

    def test_propose_head_flag_logic(self):
        # Verify the fixed source expression directly via AST/inspect without needing gojo SSH.
        import inspect
        src = inspect.getsource(PR.propose)
        self.assertIn("head = center is None and size is None", src)

    def test_blender_preview_sets_clip_end(self):
        txt = (ROOT / "indx/blender_preview.py").read_text()
        self.assertIn("clip_end", txt)


if __name__ == "__main__":
    unittest.main()
