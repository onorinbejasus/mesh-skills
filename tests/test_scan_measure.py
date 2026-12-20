"""End-to-end synthetic proofs for indx/scan_measure.py (calibration mat -> warped phone photo -> mm metrology)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.transform import ProjectiveTransform, warp

from indx import scan_measure as SM


class ScanMatAndMetrology(unittest.TestCase):
    def test_generates_printable_pdf_and_recovers_exact_mm_from_tilted_rotated_shaded_photo(self):
        spec = SM.SHEET_SPECS["letter"]
        dpi = 150
        px_per_mm = dpi / 25.4

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Verify printable PDF generation works cleanly.
            pdf_path = SM.generate_scan_sheet(td_p / "mat.pdf", page="letter", dpi=dpi)
            self.assertTrue(pdf_path.exists())
            self.assertGreater(pdf_path.stat().st_size, 10_000)

            # 2. Generate a PNG scan mat and place two synthetic physical objects at exact mm sizes:
            #    - Blue wheel/washer: Ø50.0 mm outer, Ø18.0 mm inner bore, centered at (80, 75) mm on scan frame
            #    - Dark rectangular bracket: 40.0 x 25.0 mm, centered at (80, 150) mm on scan frame
            mat_png = SM.generate_scan_sheet(td_p / "mat.png", page="letter", dpi=dpi)
            im = Image.open(mat_png).convert("RGB")
            dr = ImageDraw.Draw(im)
            ox, oy = spec.origin_x_mm, spec.origin_y_mm

            def circle(cx_mm, cy_mm, diam_mm, rgb):
                r = (diam_mm / 2.0) * px_per_mm
                cx, cy = (ox + cx_mm) * px_per_mm, (oy + cy_mm) * px_per_mm
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb)

            circle(80.0, 75.0, 50.0, (42, 84, 158))   # Ø50 mm outer wheel
            circle(80.0, 75.0, 18.0, (250, 250, 250)) # Ø18 mm bore (shows paper underneath)

            bx0, by0 = (ox + 60.0) * px_per_mm, (oy + 137.5) * px_per_mm
            bx1, by1 = (ox + 100.0) * px_per_mm, (oy + 162.5) * px_per_mm
            dr.rectangle([bx0, by0, bx1, by1], fill=(55, 58, 64))  # 40 x 25 mm bracket

            # 3. Simulate a real phone photo: rotate 90° CW, apply strong perspective tilt, and add uneven shadow!
            rot = im.rotate(-90, expand=True)
            arr = np.asarray(rot, dtype=np.float32)
            H, W, _ = arr.shape
            src_quad = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float64)
            dst_quad = np.array([
                [W * 0.08, H * 0.06],
                [W * 0.94, H * 0.11],
                [W * 0.89, H * 0.93],
                [W * 0.05, H * 0.88],
            ], dtype=np.float64)
            tf = (ProjectiveTransform.from_estimate(dst_quad, src_quad)
                  if hasattr(ProjectiveTransform, "from_estimate")
                  else ProjectiveTransform())
            if not hasattr(ProjectiveTransform, "from_estimate"):
                tf.estimate(dst_quad, src_quad)
            warped = warp(arr, tf, output_shape=(H, W), preserve_range=True, mode="constant", cval=120.0)
            # Add a strong diagonal lighting gradient (0.65x to 1.0x brightness across the photo).
            yy, xx = np.meshgrid(np.linspace(0.70, 1.0, H), np.linspace(0.80, 1.0, W), indexing="ij")
            shaded = np.clip(warped * (0.5 * (xx + yy))[..., None], 0, 255).astype(np.uint8)
            photo_path = td_p / "phone_photo.jpg"
            Image.fromarray(shaded).save(photo_path, quality=92)

            # 4. Run full measurement pipeline!
            out_dir = td_p / "scan_out"
            rep = SM.measure_scan_photo(photo_path, out_dir, page="letter", px_per_mm=8.0)

            self.assertEqual(len(rep["parts"]), 2)
            # Largest part by area is the Ø50 mm wheel (area ~ 1709 mm^2) vs bracket (1000 mm^2)
            wheel = rep["parts"][0]
            bracket = rep["parts"][1]
            self.assertTrue(wheel["circle_fit"]["is_circular"])
            self.assertAlmostEqual(wheel["circle_fit"]["diameter_mm"], 50.0, delta=0.8)
            self.assertEqual(len(wheel["holes"]), 1)
            self.assertTrue(wheel["holes"][0]["circle_fit"]["is_circular"])
            self.assertAlmostEqual(wheel["holes"][0]["circle_fit"]["diameter_mm"], 18.0, delta=0.8)

            self.assertAlmostEqual(bracket["width_mm"], 40.0, delta=0.9)
            self.assertAlmostEqual(bracket["height_mm"], 25.0, delta=0.9)

            self.assertTrue(Path(rep["files"]["rectified_png"]).exists())
            self.assertTrue(Path(rep["files"]["overlay_png"]).exists())
            svg = Path(rep["files"]["profile_svg"]).read_text()
            self.assertIn("<polygon", svg)

            # 5. Verify --scale-check calibration factor scales measured dimensions proportionally.
            rep_scaled = SM.measure_scan_photo(photo_path, td_p / "scan_scaled", page="letter",
                                               px_per_mm=8.0, scale_check_mm=98.0)
            self.assertAlmostEqual(
                rep_scaled["parts"][0]["circle_fit"]["diameter_mm"],
                wheel["circle_fit"]["diameter_mm"] * 0.98,
                delta=0.4,
            )


if __name__ == "__main__":
    unittest.main()
