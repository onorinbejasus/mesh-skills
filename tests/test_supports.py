"""Tests for FDM and pin modeled breakaway supports (`indx/supports.py` and `add-supports` CLI)."""
from __future__ import annotations

import subprocess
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

from indx import supports as SUP
from indx import threemf as T3
from indx import userpaint as UP


def _make_T_overhang() -> trimesh.Trimesh:
    """T-shaped figurine: central pillar (x in [-4,4], z in [0,30]) + horizontal arms
    (x in [-24,24], z in [24,30]) creating two clear elongated overhangs on left and right."""
    trunk = trimesh.creation.box(extents=[8, 8, 30])
    trunk.apply_translation([0, 0, 15])
    arms = trimesh.creation.box(extents=[48, 8, 6])
    arms.apply_translation([0, 0, 27])
    v, f = arms.vertices, arms.faces
    for _ in range(2):
        v, f = trimesh.remesh.subdivide(v, f)
    arms_sub = trimesh.Trimesh(v, f, process=False)
    return trimesh.util.concatenate([trunk, arms_sub])


class TestModeledSupports(unittest.TestCase):
    def test_fdm_pillar_respects_z_gap_and_contact_modes(self):
        mesh = _make_T_overhang()
        spec_gap = SUP.SupportSpec(style="fdm", contact="gap", z_gap=0.20)
        plan = SUP.route_strut(mesh, np.array([-18.0, 0.0, 24.0]), spec_gap, index=1)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.kind, "vertical-bed")
        self.assertTrue(plan.base_on_bed)

        sm_gap = SUP.build_strut_mesh(plan, spec_gap, z_gap=0.20, mesh=mesh)
        self.assertAlmostEqual(float(sm_gap.bounds[0, 2]), 0.0, places=3)
        self.assertAlmostEqual(float(sm_gap.bounds[1, 2]), 23.80, places=2)

        # Clip-tab mode embeds a thin breakaway tooth slightly above z=24
        spec_tab = SUP.SupportSpec(style="fdm", contact="clip-tab", tip_embed=0.15)
        sm_tab = SUP.build_strut_mesh(plan, spec_tab, z_gap=0.0, mesh=mesh)
        self.assertAlmostEqual(float(sm_tab.bounds[0, 2]), 0.0, places=3)
        self.assertAlmostEqual(float(sm_tab.bounds[1, 2]), 24.15, places=2)

        # Dissimilar filament mode sits flush at z=24.0 (0-gap)
        spec_dis = SUP.SupportSpec(style="fdm", contact="dissimilar")
        sm_dis = SUP.build_strut_mesh(plan, spec_dis, z_gap=0.0, mesh=mesh)
        self.assertAlmostEqual(float(sm_dis.bounds[1, 2]), 24.0, places=2)

    def test_fdm_ridge_fins_detect_and_build_watertight_under_wings(self):
        mesh = _make_T_overhang()
        spec = SUP.SupportSpec(style="fdm", contact="gap", z_gap=0.20, fin_min_length_mm=8.0)
        fins = SUP.find_ridge_fins(mesh, spec)
        # Should generate one contour fin under left arm and one under right arm
        self.assertGreaterEqual(len(fins), 2)
        self.assertTrue(any(f.to_dict()["tip_mm"][0] < -8 for f in fins))
        self.assertTrue(any(f.to_dict()["tip_mm"][0] > 8 for f in fins))

        fm = SUP.build_fin_mesh(fins[0], spec, z_gap=0.20, mesh=mesh)
        self.assertGreater(len(fm.faces), 40)
        self.assertAlmostEqual(float(fm.bounds[0, 2]), 0.0, places=3)
        self.assertAlmostEqual(float(fm.bounds[1, 2]), 23.80, places=2)

    def test_fdm_truss_cross_bracing_links_tall_pillars(self):
        mesh = _make_T_overhang()
        spec = SUP.SupportSpec(style="fdm", brace_min_height_mm=15.0, brace_max_dist_mm=30.0)
        p1 = SUP.StrutPlan(1, "vertical-bed", [-22.0, 0.0, 24.0], [[-22.0, 0.0, 24.0], [-22.0, 0.0, 0.0]], True, 24.0, 0.0)
        p2 = SUP.StrutPlan(2, "vertical-bed", [-12.0, 0.0, 24.0], [[-12.0, 0.0, 24.0], [-12.0, 0.0, 0.0]], True, 24.0, 0.0)
        trusses = SUP.plan_and_build_trusses(mesh, [p1, p2], spec)
        self.assertEqual(len(trusses), 1)
        tp, tm = trusses[0]
        self.assertTrue(tp.has_bed_tie)
        self.assertGreaterEqual(tp.n_diagonals, 2)
        self.assertAlmostEqual(float(tm.bounds[0, 2]), 0.0, places=3)

    def test_pin_style_legacy_mode_still_works(self):
        mesh = _make_T_overhang()
        spec = SUP.SupportSpec(style="pin", spacing_mm=10.0, min_island_mm2=2.0, max_angle_deg=42.0, foot_diameter=7.0)
        plan = SUP.route_strut(mesh, np.array([-18.0, 0.0, 24.0]), spec, index=1)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.kind, "vertical-bed")
        sm = SUP.build_strut_mesh(plan, spec)
        self.assertAlmostEqual(float(sm.bounds[0, 2]), 0.0, places=3)
        self.assertAlmostEqual(float(sm.bounds[1, 2]), 24.0 + spec.tip_embed, places=2)

    def test_dogleg_routes_around_obstacle_to_bed(self):
        # Upper shelf at z=35 directly above a narrow obstacle block at z=12..16
        top = trimesh.creation.box(extents=[8, 8, 4]); top.apply_translation([0, 0, 37])
        mid = trimesh.creation.box(extents=[8, 8, 4]); mid.apply_translation([0, 0, 14])
        mesh = trimesh.util.concatenate([top, mid])
        spec = SUP.SupportSpec(style="fdm", max_angle_deg=28.0, clearance_mm=1.0)
        plan = SUP.route_strut(mesh, np.array([0.0, 0.0, 35.0]), spec, index=1)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.kind, "dogleg-bed")
        self.assertTrue(plan.base_on_bed)
        self.assertLessEqual(plan.max_lean_deg, 28.0)

    def test_model_to_model_fallback_when_enclosed(self):
        base_slab = trimesh.creation.box(extents=[160, 160, 4]); base_slab.apply_translation([0, 0, 2])
        roof = trimesh.creation.box(extents=[10, 10, 4]); roof.apply_translation([0, 0, 22])
        mesh = trimesh.util.concatenate([base_slab, roof])
        spec = SUP.SupportSpec(style="fdm", max_angle_deg=28.0, allow_on_model=True)
        plan = SUP.route_strut(mesh, np.array([0.0, 0.0, 20.0]), spec, index=1)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.kind, "model-to-model")
        self.assertFalse(plan.base_on_bed)
        self.assertAlmostEqual(plan.waypoints[-1][2], 4.0, places=2)
        sm = SUP.build_strut_mesh(plan, spec, z_gap=0.20, mesh=mesh)
        # Opt-in model-to-model seats its bottom cleanly into the lower surface (no floating-bridge warning)
        self.assertAlmostEqual(float(sm.bounds[0, 2]), 4.0 - spec.tip_embed, places=2)
        self.assertAlmostEqual(float(sm.bounds[1, 2]), 19.80, places=2)

    def test_low_tips_do_not_starve_elevated_overhang_islands(self):
        # 8 low hanging cones at z=5..7 (ankle tufts) + 1 elevated flat palate roof at z=30
        parts = []
        for i in range(8):
            c = trimesh.creation.cone(radius=1.5, height=4.0, sections=8)
            c.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
            c.apply_translation([-35.0 + i * 10.0, 20.0, 9.0])
            parts.append(c)
        palate = trimesh.creation.box(extents=[12, 12, 3])
        palate.apply_translation([0.0, -20.0, 31.5])
        parts.append(palate)
        mesh = trimesh.util.concatenate(parts)
        spec = SUP.SupportSpec(style="fdm", max_struts=3, spacing_mm=10.0)
        targets = SUP.find_overhang_targets(mesh, spec)
        # First target must cover the elevated palate island (z ~ 30), NOT be starved by the 8 low cones
        self.assertTrue(any(abs(p[2] - 30.0) < 0.5 for p in targets[:3]),
                        f"elevated island starved by low tips: {[p.round(1).tolist() for p in targets[:5]]}")

    def test_midair_islands_only_catches_floating_tip_and_skips_continuous_slope(self):
        # Inverted frustum (continuous 45° overhang growing from bed — NOT a mid-air island)
        # plus a separate hanging fang cone starting at z=16 and joining at z=24 (TRUE mid-air island!)
        ramp = trimesh.creation.cylinder(radius=6.0, height=28.0, sections=16)
        ramp.apply_translation([0.0, 0.0, 14.0])
        # Flare top outward continuously so it's a 45° overhang with zero disconnected mid-air births
        v = ramp.vertices.copy()
        top_m = v[:, 2] > 14.0
        v[top_m, :2] *= 2.2
        ramp = trimesh.Trimesh(v, ramp.faces, process=False)

        fang = trimesh.creation.cone(radius=3.5, height=10.0, sections=12)
        fang.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
        fang.apply_translation([20.0, 0.0, 26.0])  # tip hangs at z = 16.0, top at z = 26.0
        bridge = trimesh.creation.box(extents=[22, 6, 4])
        bridge.apply_translation([10.0, 0.0, 26.0])
        mesh = trimesh.util.concatenate([ramp, fang, bridge])

        spec = SUP.SupportSpec(style="fdm", islands_only=True, min_height_mm=6.0, island_slice_dz=0.5)
        islands = SUP.find_midair_islands(mesh, spec)
        self.assertEqual(len(islands), 1, f"expected only the hanging fang island, got: {islands}")
        tip = islands[0]["tip"]
        self.assertAlmostEqual(float(tip[0]), 20.0, delta=1.5)
        self.assertAlmostEqual(float(tip[2]), 16.0, delta=1.0)
        self.assertGreaterEqual(islands[0]["prominence_mm"], 6.0)

    def test_match_color_assigns_each_support_to_touched_paint_slot(self):
        mesh = _make_T_overhang()
        # Left arm (x < 0) painted slot 2, right arm (x >= 0) painted slot 5, base extruder 1
        slots = np.where(mesh.triangles_center[:, 0] < 0, 2, 5)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "twocolor.3mf"
            out = Path(td) / "twocolor-sup.3mf"
            T3.write_painted_3mf(src, mesh.vertices, mesh.faces, slots, base_extruder=1, place_rot_deg=-35.0)
            res = SUP.add_supports_to_3mf(
                src, out,
                spec=SUP.SupportSpec(style="fdm", use_fins=False, use_braces=False),
                at_points=[[-18.0, 0.0, 24.0], [18.0, 0.0, 24.0]],
                slot=None,  # auto-match touched paint color
            )
            self.assertTrue(res["match_color"])
            self.assertEqual(len(res["struts"]), 2)
            by_x = sorted(res["struts"], key=lambda s: s["tip_mm"][0])
            self.assertEqual(by_x[0]["extruder"], 2)
            self.assertEqual(by_x[1]["extruder"], 5)
            # Confirm XML metadata carries the exact per-volume extruders
            with zipfile.ZipFile(out) as z:
                mcfg = ET.fromstring(z.read("Metadata/Slic3r_PE_model.config").decode())
            sup_exts = [
                int(next(m.get("value") for m in v.findall("metadata") if m.get("key") == "extruder"))
                for v in mcfg.findall(".//volume")
                if any(m.get("value", "").startswith("modeled support") for m in v.findall("metadata"))
            ]
            self.assertEqual(sorted(sup_exts), [2, 5])

    def test_inject_fdm_preserves_paint_and_respects_place_rot_end_to_end(self):
        mesh = _make_T_overhang()
        slots = np.where(mesh.triangles_center[:, 0] < 0, 2, 1)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tmodel.3mf"
            out = Path(td) / "tmodel-sup.3mf"
            T3.write_painted_3mf(src, mesh.vertices, mesh.faces, slots, base_extruder=1, place_rot_deg=-47.0)
            r = subprocess.run(
                [sys.executable, str(ROOT / "indx_pipeline.py"), "add-supports",
                 str(src), "--out", str(out), "--auto", "--spacing", "12", "--slot", "4", "--no-render"],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue(out.exists())

            with zipfile.ZipFile(out) as z:
                model = z.read("3D/3dmodel.model")
                ET.fromstring(model)
                mcfg = ET.fromstring(z.read("Metadata/Slic3r_PE_model.config").decode())
            vols = mcfg.findall(".//volume")
            sup_vols = [v for v in vols if any(m.get("value", "").startswith("modeled support")
                                               for m in v.findall("metadata"))]
            self.assertGreaterEqual(len(sup_vols), 2)
            # Should include FDM ridge fins on the two arms
            self.assertTrue(any("fdm-fin" in m.get("value", "")
                                for v in sup_vols for m in v.findall("metadata")))
            for sv in sup_vols:
                ext = next(m.get("value") for m in sv.findall("metadata") if m.get("key") == "extruder")
                self.assertEqual(ext, "4")

            # Verify every injected support lands flush on z=0 in world/bed space after <item transform>
            M, t = SUP._parse_item_transform(model)
            verts_all = np.array([[float(a), float(b), float(c)] for a, b, c in UP._VTX.findall(model)])
            tris_all = np.array([(int(a), int(b), int(c)) for a, b, c, _ in UP._TRI.findall(model)])
            first_lo = int(sup_vols[0].get("firstid"))
            first_hi = int(sup_vols[0].get("lastid"))
            sup_verts_world = (verts_all[np.unique(tris_all[first_lo:first_hi + 1])] @ M) + t
            self.assertAlmostEqual(float(sup_verts_world[:, 2].min()), 0.0, places=2)


if __name__ == "__main__":
    unittest.main()
