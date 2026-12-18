"""Unit and CLI regression tests for indx/seams.py (valley-floor min-cut + sub-triangle seam snapping)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from indx import seams as SM
from indx import subpaint as SP
from indx import threemf as T3
from indx import userpaint as UP


def _grid_heightfield(nx: int, ny: int, size_x: float, size_y: float, z_fn) -> trimesh.Trimesh:
    """Create a triangulated heightfield mesh (normals pointing +Z) with known concave/convex folds."""
    xs = np.linspace(-size_x / 2, size_x / 2, nx)
    ys = np.linspace(-size_y / 2, size_y / 2, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = z_fn(xx, yy)
    verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v11 = (i + 1) * ny + (j + 1)
            v01 = i * ny + (j + 1)
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    mesh = trimesh.Trimesh(verts, np.array(faces, dtype=np.int32), process=False)
    # Ensure consistent +Z normals
    if mesh.face_normals[:, 2].mean() < 0:
        mesh.invert()
    return mesh


class TestSeamsModule(unittest.TestCase):
    def test_raised_strap_snaps_off_convex_bevel_into_concave_valley(self):
        """Classic raised beige strap (z=1.5) sitting on flat backpack (z=0) with beveled sidewalls.

        The concave valley floor lies at |x| = 4.0; the convex top bevel corner lies at |x| = 3.0.
        We deliberately mispaint the beveled sidewalls (|x| in [3.2, 4.0]) with the base color (slot 7)
        just like AO-darkened texture thresholds do. Valley-floor min-cut must push slot 4 (raised strap)
        all the way down the bevel to the concave valley at |x| = 4.0!
        """
        def z_fn(x, y):
            # Flat top z=1.5 for |x|<=3.0, sloped bevel down to z=0.0 at |x|=4.0, flat base z=0.0 for |x|>=4.0
            ax = np.abs(x)
            return np.where(ax <= 3.0, 1.5, np.where(ax >= 4.0, 0.0, 1.5 * (4.0 - ax)))

        mesh = _grid_heightfield(nx=49, ny=25, size_x=16.0, size_y=10.0, z_fn=z_fn)
        c = mesh.triangles_center
        # Displaced initial labels: seam sits partway up the bevel (|x|=3.3) instead of valley (|x|=4.0)
        labels0 = np.where(np.abs(c[:, 0]) < 3.3, 4, 7).astype(np.int32)
        truth = np.where(np.abs(c[:, 0]) < 4.0, 4, 7).astype(np.int32)

        before_err = float(mesh.area_faces[labels0 != truth].sum())
        self.assertGreater(before_err, 10.0)

        snapped, info = SM.snap_seams_to_valleys(
            mesh, labels0, spec=SM.SeamSnapSpec(band_mm=1.2, valley_deg=8.0, valley_min_deg=12.0, w_keep_valley=0.35)
        )
        after_err = float(mesh.area_faces[snapped != truth].sum())
        self.assertGreater(info["changed_mm2"], 10.0)
        # Should eliminate almost all bevel bleed and lock onto |x|=4.0!
        self.assertLess(after_err, before_err * 0.15)

    def test_perpendicular_decorative_groove_does_not_hijack_flat_stripe(self):
        """A flat horizontal black stripe crossing a vertical concave cap-panel seam must NOT warp."""
        def z_fn(x, y):
            # Vertical V-groove along x = 0 (perpendicular to the horizontal stripe at y in [-1.5, 1.5])
            return -0.6 * np.maximum(0.0, 1.0 - np.abs(x) / 0.8)

        mesh = _grid_heightfield(nx=41, ny=41, size_x=12.0, size_y=12.0, z_fn=z_fn)
        c = mesh.triangles_center
        labels0 = np.where(np.abs(c[:, 1]) < 1.5, 3, 2).astype(np.int32)
        # Provide flat texture contrast matching the horizontal stripe
        lab = np.where((np.abs(c[:, 1]) < 1.5)[:, None], np.array([15.0, 0.0, 0.0]), np.array([78.0, 0.0, 70.0]))

        snapped, info = SM.snap_seams_to_valleys(
            mesh, labels0, spec=SM.SeamSnapSpec(band_mm=0.8, align_min_cos=0.55), true_lab=lab
        )
        changed_mm2 = float(mesh.area_faces[snapped != labels0].sum())
        # Perpendicular groove must be ignored (essentially zero drift!)
        self.assertLess(changed_mm2, 0.5)

    def test_thin_island_medial_core_never_collapses(self):
        """A thin feature (e.g. eyebrow/catchlight) narrower than 2*band_mm must retain its core."""
        def z_fn(x, y):
            # Subtle concave groove around a thin raised eyebrow strip (|y| <= 0.6)
            ay = np.abs(y)
            return np.where(ay <= 0.5, 0.5, np.where(ay >= 0.8, 0.0, 0.5 * (0.8 - ay) / 0.3))

        mesh = _grid_heightfield(nx=33, ny=33, size_x=10.0, size_y=8.0, z_fn=z_fn)
        c = mesh.triangles_center
        labels0 = np.where((np.abs(c[:, 0]) < 2.5) & (np.abs(c[:, 1]) < 0.6), 5, 4).astype(np.int32)

        snapped, _ = SM.snap_seams_to_valleys(mesh, labels0, spec=SM.SeamSnapSpec(band_mm=1.0))
        # Eyebrow must survive intact (core anchored!)
        self.assertGreater((snapped == 5).sum(), (labels0 == 5).sum() * 0.8)

    def test_local_two_slot_restriction_blocks_non_adjacent_color_bleed(self):
        """A 3rd color in the same connected band cannot bleed onto an unrelated 2-color seam."""
        def z_fn(x, y):
            return -0.5 * np.maximum(0.0, 1.0 - np.abs(x) / 0.6)

        mesh = _grid_heightfield(nx=33, ny=33, size_x=10.0, size_y=10.0, z_fn=z_fn)
        c = mesh.triangles_center
        # Left half x<0 is slot 4; right top (y>=0) is slot 5; right bottom (y<0) is slot 7
        labels0 = np.where(c[:, 0] < 0.0, 4, np.where(c[:, 1] >= 0.0, 5, 7)).astype(np.int32)

        snapped, _ = SM.snap_seams_to_valleys(mesh, labels0, spec=SM.SeamSnapSpec(band_mm=0.9))
        # Far upper-left (y > 2.0, x < 0) should NEVER contain slot 7!
        far_top = c[:, 1] > 2.0
        self.assertFalse(np.any(snapped[far_top] == 7))

    def test_far_side_of_displaced_seam_does_not_drop_out_as_interior_pin(self):
        """Faces slightly beyond 1.0*band_mm from the valley (on the far side of a displaced seam)
        must stay free inside the seam band rather than turning into immovable hard-anchor pins."""
        def z_fn(x, y):
            # Concave valley at x = 0; raised flat shelf on x > 0
            return np.where(x <= 0.0, 0.0, np.minimum(1.0, x * 1.2))

        mesh = _grid_heightfield(nx=41, ny=21, size_x=12.0, size_y=8.0, z_fn=z_fn)
        c = mesh.triangles_center
        # Seam displaced 0.65 mm right of valley (x = 0.65); band_mm = 0.85 reaches x in [-0.2, 1.5],
        # so faces around x = 0.90 are 0.90 mm from valley (> 1.0*band_mm) yet only 0.25 mm from seam!
        labels0 = np.where(c[:, 0] < 0.65, 3, 8).astype(np.int32)
        truth = np.where(c[:, 0] < 0.0, 3, 8).astype(np.int32)
        snapped, _ = SM.snap_seams_to_valleys(mesh, labels0, spec=SM.SeamSnapSpec(band_mm=0.85, w_keep_valley=0.35))
        # Seam must snap all the way to x = 0.0 with zero stranded slot-3 pins left on x > 0.1
        self.assertLess(float(mesh.area_faces[snapped != truth].sum()), 2.0)

    def test_subpaint_seams_splits_smooth_diagonal_and_leaves_interiors_uniform(self):
        """Diagonal seam on a flat grid gets sub-triangle quadtree splits ONLY along the border."""
        mesh = _grid_heightfield(nx=15, ny=15, size_x=14.0, size_y=14.0, z_fn=lambda x, y: np.zeros_like(x))
        c = mesh.triangles_center
        labels = np.where(c[:, 0] + c[:, 1] > 0.2, 2, 1).astype(np.int32)

        codes, info = SM.subpaint_seams(mesh, labels, base=1, depth=2, smooth_iters=2, crease_deg=15.0)
        self.assertGreater(info["split_faces"], 0)
        self.assertLess(info["split_faces"], len(mesh.faces) // 3)
        # Verify every split face decodes cleanly to a multi-slot area split with both slots 1 and 2
        n_multi = 0
        for cd in codes:
            if len(str(cd)) > 2:
                dec = UP.decode(str(cd), base=1)
                self.assertEqual(set(dec.keys()), {1, 2})
                self.assertAlmostEqual(sum(dec.values()), 1.0, places=5)
                n_multi += 1
        self.assertEqual(n_multi, info["split_faces"])

    def test_cli_snap_seams_roundtrip_preserves_3mf_and_subpaint(self):
        """End-to-end CLI `indx_pipeline.py snap-seams --subpaint 2` writes valid round-trippable 3MF."""
        def z_fn(x, y):
            ax = np.abs(x)
            return np.where(ax <= 3.0, 1.5, np.where(ax >= 4.0, 0.0, 1.5 * (4.0 - ax)))

        mesh = _grid_heightfield(nx=25, ny=15, size_x=16.0, size_y=10.0, z_fn=z_fn)
        c = mesh.triangles_center
        labels0 = np.where(np.abs(c[:, 0]) < 3.2, 4, 1).astype(np.int32)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.3mf"
            dst = Path(td) / "out.3mf"
            T3.write_painted_3mf(src, mesh.vertices, mesh.faces, labels0, name="strap", base_extruder=1)
            r = subprocess.run(
                [sys.executable, str(ROOT / "indx_pipeline.py"), "snap-seams", str(src),
                 "--out", str(dst), "--band", "1.2", "--subpaint", "2"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 0, f"CLI failed:\n{r.stdout}\n{r.stderr}")
            self.assertTrue(dst.exists())
            v2, f2, dom2, share2 = UP.read_project_paint(dst)
            self.assertEqual(len(f2), len(mesh.faces))
            # Valley snapping should have expanded slot 4 down the bevel toward |x|=4.0
            self.assertGreater((dom2 == 4).sum(), (labels0 == 4).sum())


if __name__ == "__main__":
    unittest.main()
