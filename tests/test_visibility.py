"""Enclosed-patch unification: cavity noise is unified, colors that continue from open surfaces are kept."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indx import visibility as V

SKIN, BLACK, RED = 3, 1, 5


def strip(cols: int = 12, rows: int = 3) -> trimesh.Trimesh:
    """A flat strip of 2*cols*rows triangles; column k spans x in [k, k+1]."""
    xs, ys = np.meshgrid(np.arange(cols + 1), np.arange(rows + 1))
    verts = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)].astype(float)
    faces = []
    for r in range(rows):
        for k in range(cols):
            v = r * (cols + 1) + k
            faces += [[v, v + 1, v + cols + 2], [v, v + cols + 2, v + cols + 1]]
    return trimesh.Trimesh(verts, np.array(faces), process=False)


class TestUnifyEnclosed(unittest.TestCase):
    def setUp(self):
        self.mesh = strip()
        col = np.floor(self.mesh.triangles_center[:, 0]).astype(int)
        # Columns 0-1 open skin, 2-9 enclosed, 10-11 open black: a contact gap between an arm and a shirt.
        self.open = np.where((col < 2) | (col > 9), 1.0, 0.0)
        self.labels = np.where(col < 6, SKIN, BLACK)
        self.col = col

    def test_contact_gap_keeps_both_sides(self):
        out, _ = V.unify_enclosed(self.mesh, self.labels, self.open)
        np.testing.assert_array_equal(out, self.labels)

    def test_noise_island_takes_the_patch_majority(self):
        labels = self.labels.copy()
        speck = (self.col == 7) & (np.floor(self.mesh.triangles_center[:, 1]) == 1)   # one cell, mid-row
        labels[speck] = RED                      # touches no open red face: texture noise
        out, log = V.unify_enclosed(self.mesh, labels, self.open)
        self.assertTrue(np.all(out[speck] == SKIN))     # patch: skin 4 columns, black 4 minus the speck
        self.assertEqual(log[0]["slot"], SKIN)
        np.testing.assert_array_equal(out[~speck], labels[~speck])

    def test_closed_cavity_is_one_color(self):
        labels = np.where(self.col % 2 == 0, RED, SKIN)
        opn = np.zeros(len(labels))              # nothing open: a pouch no camera sees
        out, _ = V.unify_enclosed(self.mesh, labels, opn)
        self.assertEqual(len(np.unique(out)), 1)


if __name__ == "__main__":
    unittest.main()
