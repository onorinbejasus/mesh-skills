"""Tests for indx/review_html.py: live spool-swap diffing and offline REVIEW.html / CUT.html generation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from indx import review_html as RH


class SpoolDiff(unittest.TestCase):
    def test_classifies_ready_swap_and_unused_slots(self):
        loaded = {
            "printer": {"preset": "INDX 8T", "physical_printer": "Indx"},
            "slots": {
                1: {"name": "Black PLA", "color": "#1E1F20", "preset": "Elegoo PLA - INDX"},
                2: {"name": "White PLA", "color": "#F4F4EC", "preset": "Overture PLA White - INDX"},
                3: {"name": "Blue PLA", "color": "#2F56A2", "preset": "Elegoo PLA Blue - INDX"},
                4: {"name": "Red PLA", "color": "#C53324", "preset": "Overture PLA - INDX"},
            },
        }
        job_slots = [
            {"slot": 1, "name": "Black PLA", "color": "#1E1F20", "preset": "Elegoo PLA - INDX", "grams": 25.0},
            {"slot": 2, "name": "Matte Skin", "color": "#E8CFA8", "preset": "Overture PLA Matte Skin - INDX", "grams": 30.0},
            {"slot": 3, "name": "Blue PLA", "color": "#2F56A2", "preset": "Sunlu PLA - INDX", "grams": 10.0},
            {"slot": 4, "name": "Green PLA", "color": "#4C623B", "preset": "Overture PLA - INDX", "grams": 0.0},
        ]
        rows = {r["slot"]: r for r in RH.diff_spools(job_slots, loaded)}
        self.assertEqual(rows[1]["status"], "READY")
        self.assertEqual(rows[2]["status"], "SWAP")     # color differs
        self.assertEqual(rows[3]["status"], "SWAP")     # preset differs
        self.assertEqual(rows[4]["status"], "UNUSED")   # 0 g -> no swap needed


class DashboardHtml(unittest.TestCase):
    def _tiny_png(self, path: Path, rgb: tuple[int, int, int]) -> None:
        Image.new("RGB", (32, 24), rgb).save(path)

    def test_builds_offline_review_html_with_spools_slider_and_layer_chart(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "config" / "printers"
            pdir.mkdir(parents=True)
            (pdir / "indx.yaml").write_text(
                "printer:\n"
                "  preset: Prusa CORE One INDX 8T\n"
                "  physical_printer: Indx\n"
                "slots:\n"
                "  1: { name: Black PLA, color: '#1E1F20', preset: 'Elegoo PLA - INDX', loaded: true }\n"
                "  2: { name: White PLA, color: '#F4F4EC', preset: 'Overture PLA White - INDX', loaded: true }\n"
            )
            job = root / "jobs" / "demo-v2"
            job.mkdir(parents=True)
            self._tiny_png(job / "preview.png", (40, 120, 200))
            self._tiny_png(job / "before.png", (200, 80, 40))
            report = {
                "printer": "Prusa CORE One INDX 8T",
                "print_preset": "0.20mm Balanced",
                "nozzle_mm": 0.4,
                "mesh": {"size_mm": [80, 60, 120], "faces": 500000},
                "slots_used": [
                    {"slot": 1, "name": "Black PLA", "color": "#1E1F20", "preset": "Elegoo PLA - INDX", "surface_share": 0.6, "grams": 40.0},
                    {"slot": 2, "name": "Red PLA", "color": "#C53324", "preset": "Overture PLA - INDX", "surface_share": 0.4, "grams": 22.0},
                ],
                "slice": {"print_time": "6h 10m", "total_grams": 62.0, "toolchanges": 420, "grams_per_slot": [40.0, 22.0]},
                "checks": {"summary": "PASS", "passed": True, "violations": []},
                "layer_tools": {
                    "layers": 100, "swaps": 420, "min_mm": 20.0, "cheap_visits": 2,
                    "cheap_by_tool": {2: {"count": 2, "z_min": 10.0, "z_max": 10.4}},
                    "mean_tools_by_10mm_band": {0: 1.5, 10: 2.0, 20: 1.8},
                },
            }
            (job / "report.json").write_text(json.dumps(report))

            out = RH.build_dashboard(
                job,
                printer="indx",
                compare_pair=(job / "before.png", job / "preview.png", "v1", "v2"),
                embed_images=True,
                root=root,
            )
            self.assertEqual(out.name, "REVIEW.html")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("1 spool to swap", txt)
            self.assertIn("T2", txt)
            self.assertIn("ba-wrap", txt)               # interactive before/after slider
            self.assertIn("band-chart", txt)            # inline SVG layer chart
            self.assertIn("data:image/png;base64,", txt)
            self.assertNotIn("https://", txt)           # 100% offline, zero external CDNs
            self.assertNotIn("http://", txt)

    def test_builds_cut_html_for_cut_job(self):
        with tempfile.TemporaryDirectory() as td:
            job = Path(td) / "demo-cut"
            job.mkdir()
            cut_data = {
                "physical_printer": "Indx",
                "print_settings": "0.20mm Balanced",
                "pin_diameter_mm": 2.0,
                "cuts": [{"center": [0, 0, 50], "seam_mm": 80.0, "seam_visible_mm": 20.0,
                          "cross_section_mm2": 400.0, "along_color_edge": 0.85, "pin": "Ø2 mm, 6+6 mm"}],
                "parts": [{"name": "main", "size_mm": [100, 80, 90], "print_up": [0, 0, 1],
                           "support_scars": 100, "trapped_mm2": 0, "support_cm3": 12.0}],
                "before": {"support_scars": 900, "trapped_mm2": 400, "support_cm3": 50.0},
                "after": {"support_scars": 100, "trapped_mm2": 0, "support_cm3": 12.0},
                "plate_main": {"slice": {"print_time": "5h", "total_grams": 90, "toolchanges": 300}},
                "plate_parts": {"slice": {"print_time": "2h", "total_grams": 30, "toolchanges": 80}},
                "warnings": [],
            }
            (job / "cut.json").write_text(json.dumps(cut_data))
            out = RH.build_dashboard(job, root=Path(td))
            self.assertEqual(out.name, "CUT.html")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("Cut Plan", txt)
            self.assertIn("Two-plate estimate", txt)


if __name__ == "__main__":
    unittest.main()
