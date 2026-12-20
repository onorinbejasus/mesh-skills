import unittest

import numpy as np
import trimesh

from indx.meshrefine import split_long_edges


class SplitLongEdges(unittest.TestCase):
    def setUp(self):
        m = trimesh.creation.icosphere(subdivisions=3, radius=5.0)
        m.vertices[:, 0] *= 4.0                                   # stretch into slivers
        self.m = m

    def test_selected_region_refined_mesh_stays_closed(self):
        m = self.m
        sel = lambda V, F: V[F].mean(1)[:, 0] > 0                 # refine one half only
        V, F, info = split_long_edges(m.vertices, m.faces, sel, max_edge_mm=0.8)
        r = trimesh.Trimesh(V, F, process=False)
        self.assertTrue(r.is_watertight)
        self.assertTrue(r.is_winding_consistent)
        self.assertAlmostEqual(r.area, m.area, places=6)          # bisection is planar
        self.assertAlmostEqual(r.volume, m.volume, places=6)
        c = r.triangles_center[:, 0]
        edges = r.edges_unique_length[r.faces_unique_edges].max(1)
        # strictly inside the selected half every face is short; the other half keeps its faces
        self.assertLess(edges[c > 2.0].max(), 0.8 + 1e-9)
        self.assertGreater(edges[c < -2.0].max(), 2.0)
        self.assertGreater(info["faces_after"], info["faces_before"])

    def test_parent_maps_each_output_face_into_its_input_face(self):
        m = self.m
        V, F, info = split_long_edges(m.vertices, m.faces, lambda V, F: V[F].mean(1)[:, 0] > 0, max_edge_mm=0.8)
        par = info["parent"]
        self.assertEqual(len(par), len(F))
        r = trimesh.Trimesh(V, F, process=False)
        # children cover their parent exactly: same total area, same plane
        self.assertTrue(np.allclose(np.bincount(par, weights=r.area_faces, minlength=len(m.faces)), m.area_faces))
        self.assertTrue(np.all(np.einsum("ij,ij->i", r.face_normals, m.face_normals[par]) > 0.999))


if __name__ == "__main__":
    unittest.main()
