"""Tests for multi-color FDM halftone texture processor (`indx/halftone.py` and `tools/halftone_postprocess.py`)."""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from indx import halftone as HT


def _make_synthetic_gcode(path: Path, n_layers: int = 5, radius: float = 12.0,
                          abs_e: bool = False) -> Path:
    """Write a minimal multi-tool ASCII G-code cylinder (CCW external perimeters, M83 or M82)."""
    lines = [
        "G28\n",
        "M82\n" if abs_e else "M83\n",
        "G92 E0\n",
    ]
    e_acc = 0.0
    n_seg = 96
    for lay in range(n_layers):
        z = round((lay + 1) * 0.1, 3)
        tool = lay % 5
        lines.append(";LAYER_CHANGE\n")
        lines.append(f";Z:{z:g}\n")
        lines.append(f"T{tool} S1 L0 D0\n")
        lines.append(";TYPE:Perimeter\n")
        lines.append(f"G1 X{radius - 1.0:.3f} Y0.000 E0.05000 F1800\n")
        lines.append(";TYPE:External perimeter\n")
        # Move to start of loop (travel)
        lines.append(f"G1 X{radius:.3f} Y0.000 F7200\n")
        for k in range(1, n_seg + 1):
            ang = 2.0 * math.pi * k / n_seg
            x = radius * math.cos(ang)
            y = radius * math.sin(ang)
            dE = 0.04
            e_acc += dE
            e_val = e_acc if abs_e else dE
            f_str = " F1200" if k == 1 else ""
            lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e_val:.5f}{f_str}\n")
        lines.append(";TYPE:Internal infill\n")
        lines.append("G1 X0.000 Y0.000 E0.02000\n")
    path.write_text("".join(lines))
    return path


class TestHalftoneProcessor(unittest.TestCase):
    def test_cmykw_separation_pure_and_gray_colors(self):
        samples = np.array([
            [1.0, 1.0, 1.0],  # white
            [0.0, 0.0, 0.0],  # black
            [0.0, 1.0, 1.0],  # cyan
            [1.0, 0.0, 0.0],  # red -> M + Y
            [0.5, 0.5, 0.5],  # mid gray -> K + W
        ])
        w = HT.rgb_to_cmykw(samples)
        self.assertEqual(w.shape, (5, 5))
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-6)
        self.assertGreater(w[0, 4], 0.99)   # white -> W
        self.assertGreater(w[1, 3], 0.99)   # black -> K
        self.assertGreater(w[2, 0], 0.99)   # cyan -> C
        self.assertAlmostEqual(w[3, 1], 0.5, places=3)  # red -> 50% M + 50% Y
        self.assertAlmostEqual(w[3, 2], 0.5, places=3)
        self.assertAlmostEqual(w[4, 3], 0.5, places=3)  # gray -> 50% K + 50% W
        self.assertAlmostEqual(w[4, 4], 0.5, places=3)

    def test_arbitrary_palette_separator_recovers_primaries_and_simplex(self):
        # 5-color RYGKW palette (like Medium Things' Green/Red/Yellow/Black/White vase!)
        pal = ["#18A849", "#E52421", "#F7D31E", "#1A1A1A", "#F5F5F5"]
        sep = HT.PaletteSeparator(pal, mode="palette")
        primaries = np.stack([HT.hex_to_srgb(h) for h in pal], axis=0)
        w = sep.weights(primaries)
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-5)
        self.assertTrue((w >= -1e-9).all())
        for i in range(5):
            self.assertGreater(w[i, i], 0.90, f"primary {i} did not map cleanly to itself: {w[i]}")
        # Blend test: orange should mix red + yellow
        orange_w = sep.weights(np.array([[0.95, 0.50, 0.12]]))[0]
        self.assertGreater(orange_w[1] + orange_w[2], 0.80)

    def test_process_gcode_displaces_proud_outward_and_hidden_inward_preserving_non_ext(self):
        # Solid pure-cyan image -> in CMYKW, T0 (Cyan) should be proud (+0.10), T1 (Magenta) recessed (-0.30)
        cmykw = ["#00FFFF", "#FF00FF", "#FFFF00", "#000000", "#FFFFFF"]
        sep = HT.PaletteSeparator(cmykw, mode="cmykw")
        spec = HT.HalftoneSpec(mode="cmykw", screen="amplitude", step_mm=0.5,
                               protrude_mm=0.10, recess_mm=0.30, skip_first_mm=0.12, seam_taper_mm=0.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            img_p = td / "cyan.png"
            Image.fromarray(np.broadcast_to(np.array([0, 255, 255], dtype=np.uint8), (32, 64, 3))).save(img_p)
            in_gc = _make_synthetic_gcode(td / "in.gcode", n_layers=6, radius=12.0, abs_e=False)
            out_gc = td / "out.gcode"
            sampler = HT.ImageSampler(img_p, mapping="cylinder", center_xy=(0.0, 0.0), z_range=(0.0, 0.6))
            res = HT.process_gcode(in_gc, out_gc, sampler=sampler, separator=sep, spec=spec)
            self.assertEqual(res["loops_modulated"], 5)  # layer 0 (z=0.1 <= 0.12) skipped!

            # Inspect radii on layer 1 (T1 Magenta -> hidden/recessed) vs layer 5 (T0 Cyan -> proud/outward)
            radii_by_z: dict[float, list[float]] = {}
            in_ext, cz = False, 0.0
            for ln in out_gc.read_text().splitlines():
                if ln.startswith(";Z:"):
                    cz = float(ln[3:])
                elif ln.startswith(";TYPE:"):
                    in_ext = ln == ";TYPE:External perimeter"
                elif in_ext and ln.startswith("G1 ") and "E" in ln:
                    vals = {k: float(v) for k, v in HT._RE_COORD.findall(ln)}
                    if "X" in vals and "Y" in vals:
                        radii_by_z.setdefault(cz, []).append(math.hypot(vals["X"], vals["Y"]))

            # Layer 0 (z=0.1) untouched at r=12.0
            self.assertAlmostEqual(float(np.median(radii_by_z[0.1])), 12.0, delta=0.015)
            # Layer 1 (z=0.2, T1=Magenta, w=0) recessed to r ~ 11.70 EVERYWHERE including seam start/end!
            self.assertAlmostEqual(float(np.median(radii_by_z[0.2])), 11.70, delta=0.015)
            self.assertLess(max(radii_by_z[0.2]), 11.75, "hidden tool poked out at Z-seam!")
            # Layer 5 (z=0.6, T0=Cyan, w=1) proud at r ~ 12.10 EVERYWHERE including seam start/end!
            self.assertAlmostEqual(float(np.median(radii_by_z[0.6])), 12.10, delta=0.015)
            self.assertGreater(min(radii_by_z[0.6]), 12.05, "proud tool dipped at Z-seam!")

    def test_mid_loop_m104_and_seam_gap_never_split_closed_loop(self):
        # Regression test: PrusaSlicer XL injects `M104.1` lookahead preheats mid-loop and leaves
        # a ~0.8 mm seam gap at the end of closed external perimeters. Neither may poke a hidden tool out!
        cmykw = ["#00FFFF", "#FF00FF", "#FFFF00", "#000000", "#FFFFFF"]
        sep = HT.PaletteSeparator(cmykw, mode="cmykw")
        spec = HT.HalftoneSpec(mode="cmykw", screen="weave", step_mm=0.35,
                               protrude_mm=0.08, recess_mm=0.42, skip_first_mm=0.05, seam_taper_mm=0.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            img_p = td / "black.png"
            Image.fromarray(np.zeros((32, 64, 3), dtype=np.uint8)).save(img_p)
            r = 25.0
            lines = ["G28\n", "M83\n", "G92 E0\n", ";LAYER_CHANGE\n", ";Z:0.2\n", "T0 S1 L0 D0\n",
                     ";TYPE:External perimeter\n", f"G1 X{r:.3f} Y0.000 F7200\n"]
            # Stop 1 segment (~1.0 mm) short of start_xy to mimic PrusaSlicer seam gap,
            # and inject M104.1 right in the middle of the loop!
            n_seg = 150
            for k in range(1, n_seg):
                if k == 50:
                    lines.append("M73 P17 R442\n")
                if k == 100:
                    lines.append("M104.1 T4 P72 Q72 S205\n")
                a = 2.0 * math.pi * k / n_seg
                lines.append(f"G1 X{r * math.cos(a):.3f} Y{r * math.sin(a):.3f} E0.02000\n")
            in_gc, out_gc = td / "m104.gcode", td / "m104_out.gcode"
            in_gc.write_text("".join(lines))
            sampler = HT.ImageSampler(img_p, mapping="cylinder", center_xy=(0.0, 0.0), z_range=(0.0, 1.0))
            res = HT.process_gcode(in_gc, out_gc, sampler=sampler, separator=sep, spec=spec)
            self.assertEqual(res["loops_modulated"], 1, "M73 / M104.1 must not split one loop into two!")
            out_txt = out_gc.read_text()
            self.assertIn("M73 P17 R442", out_txt)
            self.assertIn("M104.1 T4 P72 Q72 S205", out_txt)
            # Tool 0 (Cyan) on pure-black image must stay buried at r ~ 24.58 EVERYWHERE (0 pokes!)
            radii = []
            for ln in out_txt.splitlines():
                if ln.startswith("G1 ") and "E" in ln:
                    vals = {k: float(v) for k, v in HT._RE_COORD.findall(ln)}
                    if "X" in vals and "Y" in vals:
                        radii.append(math.hypot(vals["X"], vals["Y"]))
            self.assertLess(max(radii), r - 0.35, f"hidden tool poked out at M104.1 or seam gap: max_r={max(radii):.3f}")

    def test_ign_partitioning_assigns_exactly_one_proud_tool_per_cell(self):
        # For any weights summing to 1, IGN with softness=0 partitions every cell cleanly across tools (0 holes)
        w = np.tile(np.array([[0.0, 0.35, 0.30, 0.15, 0.20]]), (200, 1))
        s = np.arange(200, dtype=float) * 1.1 + 0.2
        spec = HT.HalftoneSpec(screen="ign", pitch_mm=1.1, softness=0.0)
        shows = np.stack([HT._halftone_show_factor(w, s, t, 5, 7, spec) for t in range(5)], axis=-1)
        # Every single cell has exactly 1 active proud tool (sum == 1), and tool 0 (weight 0) is NEVER proud
        np.testing.assert_allclose(shows.sum(axis=1), 1.0, atol=1e-6)
        self.assertEqual(float(shows[:, 0].sum()), 0.0)

    def test_weave_partition_of_unity_and_column_alignment_on_flaring_vase(self):
        # 1. Exact smooth partition of unity & exact area fraction across a column
        w = np.tile(np.array([[0.01, 0.40, 0.58, 0.0, 0.01]]), (1000, 1))
        s = np.linspace(0.0, 1.2, 1000, endpoint=False)
        spec = HT.HalftoneSpec(screen="weave", pitch_mm=1.2, softness=0.14)
        shows = np.stack([HT._halftone_show_factor(w, s, t, 5, 0, spec) for t in range(5)], axis=-1)
        # Trace weights (< 2.5%) are dropped cleanly so tools 0 & 4 stay 0.0 everywhere
        self.assertEqual(float(shows[:, 0].sum()), 0.0)
        self.assertEqual(float(shows[:, 4].sum()), 0.0)
        # Active tools partition [0, 1) smoothly with sum == 1.0 everywhere and exact area fractions
        np.testing.assert_allclose(shows.sum(axis=1), 1.0, atol=1e-5)
        self.assertAlmostEqual(float(shows[:, 1].mean()), 0.40 / 0.98, delta=0.01)
        self.assertAlmostEqual(float(shows[:, 2].mean()), 0.58 / 0.98, delta=0.01)

        # 2. Exact basket-weave checkerboard: even cycles align vertically, odd cycles shift by 0.5 column
        shows_c2 = np.stack([HT._halftone_show_factor(w, s, t, 5, 2, spec) for t in range(5)], axis=-1)
        shows_c1 = np.stack([HT._halftone_show_factor(w, s, t, 5, 1, spec) for t in range(5)], axis=-1)
        np.testing.assert_allclose(shows, shows_c2, atol=1e-9)
        np.testing.assert_allclose(shows_c1.sum(axis=1), 1.0, atol=1e-5)
        self.assertGreater(float(np.mean(np.abs(shows - shows_c1))), 0.20)

        # 3. Fixed angular columns stay vertically aligned even when vase radius flares from 12 -> 24 mm
        pal = ["#00FFFF", "#FF00FF", "#FFFF00", "#000000", "#FFFFFF"]
        sep = HT.PaletteSeparator(pal, mode="cmykw")
        spec_g = HT.HalftoneSpec(mode="cmykw", screen="weave", pitch_mm=1.2, columns=48,
                                 step_mm=0.25, protrude_mm=0.10, recess_mm=0.50,
                                 softness=0.10, skip_first_mm=0.05, seam_taper_mm=0.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # 50/50 red (M+Y) image -> tool 1 (Magenta) has identical peak angles on r=12 (cycle 0) and r=24 (cycle 2)!
            img_p = td / "red.png"
            Image.fromarray(np.broadcast_to(np.array([255, 0, 0], dtype=np.uint8), (32, 64, 3))).save(img_p)
            lines = ["G28\n", "M83\n", "G92 E0\n"]
            # Emit layers 0..11 (layer 1 is cycle 0 T1 at r=12; layer 11 is cycle 2 T1 at r=24)
            for lay in range(12):
                r = 12.0 if lay < 6 else 24.0
                z = round((lay + 1) * 0.1, 3)
                lines += [";LAYER_CHANGE\n", f";Z:{z:g}\n", f"T{lay % 5} S1 L0 D0\n",
                          ";TYPE:External perimeter\n", f"G1 X{r:.3f} Y0.000 F7200\n"]
                for k in range(1, 97):
                    a = 2.0 * math.pi * k / 96
                    lines.append(f"G1 X{r * math.cos(a):.3f} Y{r * math.sin(a):.3f} E0.04000\n")
            in_gc, out_gc = td / "cone.gcode", td / "cone_out.gcode"
            in_gc.write_text("".join(lines))
            sampler = HT.ImageSampler(img_p, mapping="cylinder", center_xy=(0.0, 0.0), z_range=(0.0, 1.5))
            HT.process_gcode(in_gc, out_gc, sampler=sampler, separator=sep, spec=spec_g)
            # Check angle of proud peaks on z=0.2 (r=12, cycle 0, T1) vs z=1.2 (r=24, cycle 2, T1)
            by_z: dict[float, list[tuple[float, float]]] = {}
            in_ext, cz = False, 0.0
            for ln in out_gc.read_text().splitlines():
                if ln.startswith(";Z:"):
                    cz = float(ln[3:])
                elif ln.startswith(";TYPE:"):
                    in_ext = ln == ";TYPE:External perimeter"
                elif in_ext and ln.startswith("G1 ") and "E" in ln:
                    vals = {k: float(v) for k, v in HT._RE_COORD.findall(ln)}
                    if "X" in vals and "Y" in vals:
                        by_z.setdefault(cz, []).append((math.atan2(vals["Y"], vals["X"]), math.hypot(vals["X"], vals["Y"])))
            # Fraction of vertices proud (show > 0.5 => offset > -0.20) at same angular bin must agree tightly!
            def _proud_mask(pts, base_r):
                bins = np.zeros(48)
                cnt = np.zeros(48)
                for a, rr in pts:
                    b = int(((a / (2.0 * math.pi)) + 0.5) * 48) % 48
                    bins[b] += (1.0 if rr > base_r - 0.20 else 0.0)
                    cnt[b] += 1.0
                return bins / np.maximum(cnt, 1.0)
            m12 = _proud_mask(by_z[0.2], 12.0)
            m24 = _proud_mask(by_z[1.2], 24.0)
            # Both radii should have ~50% proud in every single column bin (zero stretch/Moiré!)
            self.assertGreater(float(np.mean(m12)), 0.44)
            self.assertLess(float(np.mean(m12)), 0.56)
            self.assertGreater(float(np.mean(m24)), 0.44)
            self.assertLess(float(np.mean(m24)), 0.56)
            # Check exact angular phase alignment at sample angles
            def _proud_at_angle(pts, base_r, target_a):
                best = min(pts, key=lambda p: abs(((p[0] - target_a + math.pi) % (2 * math.pi)) - math.pi))
                return best[1] > base_r - 0.20
            agree = sum(_proud_at_angle(by_z[0.2], 12.0, a) == _proud_at_angle(by_z[1.2], 24.0, a)
                        for a in np.linspace(-math.pi + 0.05, math.pi - 0.05, 96))
            self.assertGreaterEqual(agree / 96.0, 0.92, f"columns drifted across flare: agree={agree}/96")

    def test_sparse_max_colors_and_image_preconditioning(self):
        cmykw = ["#00A6D6", "#E6007E", "#FFD500", "#1A1A1A", "#F5F5F5"]
        sep4 = HT.PaletteSeparator(cmykw, mode="palette", max_colors=4)
        # Test random RGB colors -> at most 4 non-zero spools per pixel, exact simplex sum
        rng = np.random.default_rng(42)
        samples = rng.uniform(0.0, 1.0, size=(200, 3))
        w = sep4.weights(samples)
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-5)
        nnz = np.sum(w > 1e-6, axis=1)
        self.assertTrue((nnz <= 4).all(), f"expected <=4 active spools, saw max {nnz.max()}")
        # Grain-minimizing separation keeps warm skin completely FREE of Cyan dots and uses White!
        skin_w = sep4.weights(np.array([[0.90, 0.72, 0.62]]))[0]
        self.assertLess(float(skin_w[0]), 0.01, f"cyan polluted warm skin: {skin_w}")
        self.assertGreater(float(skin_w[4]), 0.30, f"expected strong white base in bright skin: {skin_w}")
        # Pure white stays pure white (zero chromatic speckles)
        white_w = sep4.weights(np.array([[0.99, 0.99, 0.99]]))[0]
        self.assertGreater(float(white_w[4]), 0.99, f"white not pure: {white_w}")

        # Verify white_balance, gamma lift, guided smooth, and frame_back front framing
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Cool blue-tinted off-white top half, dark warm bottom half
            arr = np.zeros((64, 48, 3), dtype=np.uint8)
            arr[:32, :, :] = [190, 205, 220]  # cool blue-tinted white hat
            arr[32:, :, :] = [110, 75, 65]    # dim skin tone
            img_p = td / "test_portrait.png"
            Image.fromarray(arr).save(img_p)
            prepped = HT.prepare_halftone_image(
                img_p, gamma=0.68, white_balance=True, smooth=1.0,
                frame_back="#1A1A1A", circumference_mm=232.0, canvas_height_mm=96.0,
            )
            pa = np.asarray(prepped, dtype=float) / 255.0
            # Framed canvas should be wider than original (padded with solid #1A1A1A back on left/right edges)
            self.assertGreater(prepped.width, 48 * 2)
            # Far left/right back edges should match #1A1A1A
            np.testing.assert_allclose(pa[10, 0], HT.hex_to_srgb("#1A1A1A"), atol=0.02)
            np.testing.assert_allclose(pa[10, -1], HT.hex_to_srgb("#1A1A1A"), atol=0.02)
            # Center-top (hat) should now be bright neutral white (R ~= G ~= B > 0.92)
            hat = pa[16, prepped.width // 2]
            self.assertGreater(float(hat.min()), 0.92, f"hat not neutralized to bright white: {hat}")
            # Center-bottom (skin) should be lifted brighter than original (110/255 = 0.43 -> > 0.55)
            skin = pa[48, prepped.width // 2]
            self.assertGreater(float(skin[0]), 0.55, f"gamma did not lift dim skin: {skin}")

    def test_parametric_vase_meshes_are_watertight_and_gentle_slope(self):
        for shape in ("bottle", "cylinder", "tumbler"):
            m = HT.make_vase_mesh(shape=shape, height_mm=150.0)
            self.assertTrue(m.is_watertight, f"{shape} not watertight")
            self.assertAlmostEqual(float(m.extents[2]), 150.0, places=3)
            self.assertGreater(m.volume, 1e5)

    def test_swatch_mesh_and_cyclic_xml_and_postprocess_cli(self):
        m = HT.make_swatch_mesh(diameter_mm=36.0, height_mm=20.0)
        self.assertTrue(m.is_watertight)
        self.assertGreater(m.volume, 1000.0)

        xml = HT.build_cyclic_toolchange_xml(z_max=1.0, layer_height=0.1, first_layer_height=0.1,
                                             slots=[1, 2, 3, 4, 5])
        root = ET.fromstring(xml)
        codes = root.findall("code")
        self.assertEqual(len(codes), 9)
        self.assertEqual([int(c.get("extruder")) for c in codes[:5]], [2, 3, 4, 5, 1])

        # End-to-end standalone PrusaSlicer post-processing script
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            chart = HT.make_test_gradient_image(td / "chart.png", width=64, height=32)
            gc = _make_synthetic_gcode(td / "plate.gcode", n_layers=6, radius=12.0, abs_e=True)
            r = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "halftone_postprocess.py"),
                 "--image", str(chart), "--printer", "xl-025", "--mapping", "cylinder", str(gc)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertIn("; halftone_postprocess:", gc.read_text().splitlines()[0])


if __name__ == "__main__":
    unittest.main()
