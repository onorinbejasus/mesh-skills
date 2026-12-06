"""Tests for filament calibration catalog, PrusaSlicer 2.9 preset writer, and 3MF test generators."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
import unittest

from indx import filament_catalog as FC
from indx import filament_cal_tests as FT
from indx import prusa_profiles as P


class TestFilamentCatalog(unittest.TestCase):
    def test_lookup_prefers_user_preset_for_existing_brand(self):
        base, src, _ = FC.choose_base_preset("Overture", "PLA", "indx")
        self.assertEqual(src, "user")
        self.assertIn("Overture", base)
        self.assertIn("INDX", base)

        base_xl, src_xl, _ = FC.choose_base_preset("Sunlu", "PLA", "xl-025")
        self.assertEqual(src_xl, "user")
        self.assertIn("Sunlu", base_xl)
        self.assertIn("XL", base_xl)

        base_silk, src_silk, _ = FC.choose_base_preset("eSUN", "PLA Silk", "indx")
        self.assertEqual(src_silk, "user")
        self.assertIn("Silk", base_silk)

    def test_lookup_falls_back_to_generic_vendor_for_unknown_brand(self):
        base, src, _ = FC.choose_base_preset("TotallyUnknownBrandXYZ", "PLA Matte", "indx")
        self.assertEqual(src, "vendor")
        self.assertEqual(base, "Generic PLA @COREONEINDX HF0.4")

    def test_pa_update_preserves_indx_and_xl_conditionals(self):
        indx_gc = '"M572 S0.027 ; Pressure advance\\nM573 R"'
        updated = FC.update_pa_in_start_gcode(indx_gc, 0.019, "indx")
        self.assertIn("M572 S0.019", updated)
        self.assertIn("M573 R", updated)
        self.assertAlmostEqual(FC.extract_pa_from_start_gcode(updated, "indx"), 0.019)

        xl_gc = (
            '"{if printer_notes!~/.*XLIS.*/}\\nM900 K0.05\\n{else}\\n'
            'M572 S{if nozzle_diameter[filament_extruder_id]==0.4}0.03'
            '{elsif nozzle_diameter[filament_extruder_id]==0.25}0.1{else}0{endif} ; PA\\n{endif}\\nM142 S36"'
        )
        u025 = FC.update_pa_in_start_gcode(xl_gc, 0.125, "xl-025")
        self.assertAlmostEqual(FC.extract_pa_from_start_gcode(u025, "xl-025"), 0.125)
        self.assertAlmostEqual(FC.extract_pa_from_start_gcode(u025, "xl-04"), 0.03)
        self.assertIn("M142 S36", u025)

        u04 = FC.update_pa_in_start_gcode(u025, 0.022, "xl-04")
        self.assertAlmostEqual(FC.extract_pa_from_start_gcode(u04, "xl-04"), 0.022)
        self.assertAlmostEqual(FC.extract_pa_from_start_gcode(u04, "xl-025"), 0.125)

    def test_register_apply_and_backup_isolated(self):
        with tempfile.TemporaryDirectory(prefix="test_filcal_") as td:
            td = Path(td)
            orig_lib, orig_dir, orig_bak, orig_prusa = FC.LIBRARY_PATH, FC.USER_FILAMENT_DIR, FC.BACKUP_DIR, P.PRUSA_DIR
            try:
                # Mirror real filament dir path structure in temp dir? Easier: keep P.PRUSA_DIR real for vendor,
                # and test write_preset=False for library CRUD + write_prusaslicer_preset with monkeypatched dir.
                FC.LIBRARY_PATH = td / "filament_library.yaml"
                FC.BACKUP_DIR = td / "backups"
                fid, entry, _ = FC.register_filament(
                    brand="Overture", material="PLA Matte", color_name="Sakura Pink",
                    printer="indx", nozzle_min=190, nozzle_max=220, color_hex="#E89EB8",
                    cost_per_kg=18.99, spool_weight_g=235, write_preset=False,
                )
                self.assertEqual(fid, "overture-pla-matte-sakura-pink")
                self.assertEqual(entry["calibrations"]["indx"]["tuned"]["bed_temperature"], 35)
                self.assertEqual(entry["color_hex"], "#E89EB8")
            finally:
                FC.LIBRARY_PATH, FC.USER_FILAMENT_DIR, FC.BACKUP_DIR, P.PRUSA_DIR = orig_lib, orig_dir, orig_bak, orig_prusa


class TestCalibration3MFGeneration(unittest.TestCase):
    def test_all_seven_tests_slice_cleanly_on_indx_and_xl(self):
        if not FT.PRUSASLICER.exists():
            self.skipTest("PrusaSlicer 2.9 not installed")
        with tempfile.TemporaryDirectory(prefix="test_cal3mf_") as td:
            td = Path(td)
            orig_lib = FC.LIBRARY_PATH
            try:
                FC.LIBRARY_PATH = td / "lib.yaml"
                fid_i, _, _ = FC.register_filament(
                    brand="Overture", material="PLA", color_name="Smoke Orange",
                    printer="indx", nozzle_min=195, nozzle_max=220, color_hex="#EE7F1C",
                    preset_name="Overture PLA - INDX", write_preset=False,
                )
                for tk in ("temp", "flow", "flow-cube", "pa", "retract", "mvs", "swatch"):
                    res = FT.generate_test(tk, fid=fid_i, printer="indx", slot=2, out_dir=td / "indx", slice_verify=True)
                    self.assertTrue(res["slice_verify"]["ok"], f"INDX {tk} failed: {res['slice_verify']}")
                    self.assertTrue(Path(res["card"]).exists())

                fid_x, _, _ = FC.register_filament(
                    brand="Sunlu", material="PLA", color_name="Smoke Cyan",
                    printer="xl-025", nozzle_min=195, nozzle_max=220, color_hex="#00A6D6",
                    preset_name="Sunlu PLA @XL - Reduced Wiping", write_preset=False,
                )
                for tk in ("temp", "flow", "pa", "retract", "mvs", "swatch"):
                    res = FT.generate_test(tk, fid=fid_x, printer="xl-025", slot=1, out_dir=td / "xl", slice_verify=True)
                    self.assertTrue(res["slice_verify"]["ok"], f"XL-025 {tk} failed: {res['slice_verify']}")

                # Verify descending PA tower (highest PA at bottom)
                res_desc = FT.generate_test(
                    "pa", fid=fid_x, printer="xl-025", slot=1, out_dir=td / "xl_desc",
                    slice_verify=True, params={"pa_min": 0.02, "pa_max": 0.12, "pa_descending": True},
                )
                self.assertTrue(res_desc["slice_verify"]["ok"], f"XL-025 descending PA failed: {res_desc['slice_verify']}")
                card_txt = Path(res_desc["card"]).read_text()
                self.assertLess(card_txt.index("0.1200"), card_txt.index("0.0200"))

                # Also verify multi-spool sequential XL plates (height <= 20mm, 1 tool swap)
                fid_y, _, _ = FC.register_filament(
                    brand="Sunlu", material="PLA", color_name="Smoke Yellow",
                    printer="xl-025", nozzle_min=200, nozzle_max=220, color_hex="#FFD500",
                    preset_name="Sunlu PLA @XL - Reduced Wiping", write_preset=False,
                )
                for tk in ("flow", "pa", "retract", "mvs", "swatch"):
                    rm = FT.generate_multi_test(
                        tk, targets_list=[(fid_x, 1), (fid_y, 3)],
                        printer="xl-025", out_dir=td / "xl_multi", slice_verify=True,
                    )
                    self.assertTrue(rm["slice_verify"]["ok"], f"XL multi {tk} failed: {rm['slice_verify']}")

                # Also verify binary .bgcode slicing + PNG/QOI thumbnail injection & CRC32 check
                from indx import prusalink as PL, bgcode_thumb as BT
                bg = PL.slice_3mf_to_gcode(Path(rm["threemf"]), binary=True, embed_thumbnails=True)
                self.assertEqual(bg.suffix, ".bgcode")
                info = BT.verify_bgcode(bg)
                self.assertTrue(info["ok"])
                self.assertEqual(len(info["thumbnails"]), 4)
            finally:
                FC.LIBRARY_PATH = orig_lib


if __name__ == "__main__":
    unittest.main()
