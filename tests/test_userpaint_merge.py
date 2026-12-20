"""Tests for user-save zone merging and per-slot filament preset verification/restoration in indx/userpaint.py."""
from __future__ import annotations

import unittest

import numpy as np

from indx import userpaint as UP
from tests.test_regionpaint import flat, sheet


class HandZoneMerge(unittest.TestCase):
    def test_reverts_automatic_changes_within_radius_of_hand_strokes_only(self):
        m = sheet(flat, size=12.0, h=0.2)
        c = m.triangles_center
        base = np.full(len(c), 4)
        # User hand-painted a small patch at (-3, 0)
        hand = np.flatnonzero(np.hypot(c[:, 0] + 3.0, c[:, 1]) < 0.5)
        # A newer automatic fix changed two spots: one 1.0 mm from the hand stroke, one 6.0 mm away.
        new = base.copy()
        near_auto = np.hypot(c[:, 0] + 2.0, c[:, 1]) < 0.4
        far_auto = np.hypot(c[:, 0] - 3.0, c[:, 1]) < 0.5
        new[near_auto] = 7
        new[far_auto] = 7

        merged, info = UP.merge_hand_zone(m, new, base, hand, radius_mm=2.0)
        self.assertGreater(info["reverted_faces"], 0)
        self.assertTrue((merged[near_auto] == 4).all())   # reverted inside 2 mm halo
        self.assertTrue((merged[far_auto] == 7).all())    # kept outside 2 mm halo


class SlotPresetAudit(unittest.TestCase):
    def setUp(self):
        self.ref = {
            "filament_settings_id": '"Gray - INDX";"White - INDX";"Blue - INDX"',
            "filament_colour": "#808080;#FFFFFF;#2F56A2",
            "temperature": "215,215,215",
            "first_layer_temperature": "220,220,220",
            "bed_temperature": "35,35,35",
            "retract_length": "0.8,0.8,0.8",
            "layer_height": "0.2",
        }
        # User deliberately changed layer_height to 0.15, slot 2 kept its preset wrapped by PrusaSlicer
        # with the 3MF filename, and slot 3 was accidentally switched to orange Sunlu.
        self.saved = dict(self.ref)
        self.saved["layer_height"] = "0.15"
        self.saved["filament_settings_id"] = '"Gray - INDX";"job.3mf (White - INDX)";"Sunlu Orange"'
        self.saved["filament_colour"] = "#808080;#FFFFFF;#FF7700"
        self.saved["temperature"] = "215,215,198"
        self.saved["retract_length"] = "0.8,0.8,2.3"

    def test_check_slot_presets_flags_only_drifted_slot(self):
        drifts = UP.check_slot_presets(self.saved, self.ref)
        self.assertEqual(len(drifts), 1)
        self.assertEqual(drifts[0]["slot"], 3)
        self.assertEqual(drifts[0]["changes"]["filament_settings_id"], ("Blue - INDX", "Sunlu Orange"))
        self.assertEqual(drifts[0]["changes"]["temperature"], ("215", "198"))

    def test_restore_slot_settings_restores_slot_and_keeps_deliberate_edits(self):
        restored, changed = UP.restore_slot_settings(self.saved, self.ref, [3])
        self.assertEqual(restored["layer_height"], "0.15")  # kept user edit
        self.assertEqual(restored["filament_settings_id"], '"Gray - INDX";"job.3mf (White - INDX)";"Blue - INDX"')
        self.assertEqual(restored["filament_colour"], self.ref["filament_colour"])
        self.assertEqual(restored["temperature"], self.ref["temperature"])
        self.assertEqual(restored["retract_length"], self.ref["retract_length"])
        self.assertIn("temperature", changed)
        self.assertEqual(UP.check_slot_presets(restored, self.ref), [])


if __name__ == "__main__":
    unittest.main()
