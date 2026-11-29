"""Modeled breakaway supports: add FDM-native ribbed pillars, contour-following breakaway fins,
and cross-braced trusses (or legacy tapered pin struts) directly into a 3MF as editable
ModelPart sub-volumes instead of relying solely on slicer auto-supports.

Why: slicer organic/grid supports often wobble, scar surfaces, or fail on tall overhanging wings
and sharp hanging tips (fangs, claws, mustache wings, weapons). Modeled FDM supports use:
- Cross-ribbed (`+`-profile) columns with wide Cryo-friendly bed feet so tall supports resist
  lateral FDM nozzle forces.
- Flat beveled top landing pads spaced 1 layer height below the overhang (`contact="gap"`, default
  auto-read from the 3MF's `layer_height`), OR thin clip-off breakaway tabs (`contact="clip-tab"`),
  OR flush 0-gap cradles for a dissimilar breakaway filament like PETG (`contact="dissimilar"`).
- Contour-following breakaway fins with perpendicular stabilizer ribs under long overhang ridges.
- Diagonal X-truss cross-braces (`<= 45°`, zero horizontal bridging) and bed tie-bars tying
  nearby tall pillars into rigid frames.

Each support is appended as its own named ModelPart volume inside the existing 3MF object:
- The original mesh's vertices, triangles and exact sub-triangle MMU paint stay untouched.
- Every pillar, fin, and truss is individually movable, scalable, deletable, and assignable to
  any filament slot in PrusaSlicer.
- Coordinates are computed in true print/bed space (respecting `<item transform>` rotation,
  scaling, and intentional bed-sink) and mapped back into local object space so feet land flush
  on z = 0.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components


@dataclass
class SupportSpec:
    # Mode & FDM contact style
    style: str = "fdm"               # "fdm" (ribbed pillars, fins, trusses) or "pin" (legacy tapered round pins)
    contact: str = "gap"             # "gap" (1-layer air gap), "clip-tab" (thin breakaway tooth), "dissimilar" (0-gap PETG/PVA)
    z_gap: float | None = None       # explicit Z air gap (mm); None = auto from 3MF layer_height (0.20 fallback) for gap, 0.0 otherwise

    # FDM pillar & fin dimensions
    pad_diameter: float = 4.0        # flat top landing pad diameter for FDM pillars (mm)
    wall_thickness: float = 1.6      # rib & fin wall thickness (mm; 1.6 = 4 perimeters on 0.4 mm nozzle — avoids "Thin fragile part")
    rib_span: float = 6.0            # overall arm-to-arm width of `+`-ribbed FDM pillar (mm)
    foot_diameter: float = 10.0      # bed pad diameter at z=0 (mm)
    foot_height: float = 1.0         # bed pad thickness (mm)
    use_fins: bool = True            # generate contour-following breakaway fins under elongated overhang ridges
    fin_min_length_mm: float = 9.0   # minimum ridge length to form a continuous fin (mm)
    fin_shelf_width: float = 2.6     # flat top shelf width of a breakaway fin (mm)
    fin_foot_width: float = 9.5      # bed foot strip width of a breakaway fin (mm)
    fin_rib_spacing_mm: float = 10.0 # spacing of perpendicular stabilizing ribs along a fin (mm)
    fin_rib_out_mm: float = 4.5      # perpendicular rib reach from fin centerline at the bed (mm)
    use_braces: bool = True          # link nearby tall bed pillars with <=45° X-trusses & bed tie-bars
    brace_max_dist_mm: float = 30.0  # max horizontal spacing to cross-brace two tall pillars (mm)
    brace_min_height_mm: float = 18.0 # only cross-brace pillars at least this tall (mm)

    # Legacy pin-style parameters (used when style="pin", or clip-tab embed)
    tip_diameter: float = 0.7        # breakaway contact tip diameter for pin mode (mm)
    tip_length: float = 2.2          # tapered neck length for pin mode (mm)
    tip_embed: float = 0.15          # positive = embed into model; negative = air gap (mm)
    shaft_diameter: float = 2.8      # main cylinder diameter for pin mode (mm)

    # Routing & overhang detection
    islands_only: bool = False       # only support true mid-air starting islands (leave sloping overhangs to slicer)
    island_slice_dz: float = 0.5     # vertical slice step for 2D mid-air island detection (mm)
    island_min_prominence: float = 1.2 # min free-floating height before merging into body (mm)
    island_min_area_mm2: float = 4.0 # or min initial slice area (mm²) to count as a real mid-air island
    max_angle_deg: float = 25.0      # conservative lean from vertical (keeps buttresses compact, symmetric, and curl-free)
    clearance_mm: float = 1.5        # minimum radial clearance from model walls along the shaft
    overhang_deg: float = 45.0       # faces flatter than this (from horizontal) need support
    spacing_mm: float = 12.0         # minimum spacing between auto-placed support tips (mm)
    min_island_mm2: float = 6.0      # ignore tiny overhang patches smaller than this (mm²)
    min_height_mm: float = 8.0       # focus on elevated overhangs (skip low bed-adjacent ankle tufts by default)
    allow_on_model: bool = False     # bed-grounded only by default (prevents floating ModelPart warnings in PrusaSlicer)
    max_struts: int = 16             # clean cap on auto-generated bed pillars (+ separate cap for fins)
    sections: int = 12               # radial segments per frustum/pad


@dataclass
class StrutPlan:
    index: int
    kind: str                        # "vertical-bed", "dogleg-bed", "model-to-model", "explicit"
    tip: list[float]                 # contact point on overhang (bed/world mm)
    waypoints: list[list[float]]     # polyline from tip down to base (bed/world mm)
    base_on_bed: bool
    length_mm: float
    max_lean_deg: float

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "kind": self.kind,
            "tip_mm": [round(float(x), 2) for x in self.tip],
            "base_mm": [round(float(x), 2) for x in self.waypoints[-1]],
            "waypoints_mm": [[round(float(x), 2) for x in w] for w in self.waypoints],
            "base_on_bed": self.base_on_bed,
            "length_mm": round(float(self.length_mm), 1),
            "max_lean_deg": round(float(self.max_lean_deg), 1),
        }


@dataclass
class FinPlan:
    index: int
    spine: list[list[float]]         # polyline along underside ridge in bed/world mm
    arc_length_mm: float
    min_z_mm: float
    max_z_mm: float

    def to_dict(self) -> dict:
        mid = self.spine[len(self.spine) // 2]
        return {
            "index": self.index,
            "kind": "fdm-fin",
            "tip_mm": [round(float(x), 2) for x in mid],
            "base_mm": [round(float(mid[0]), 2), round(float(mid[1]), 2), 0.0],
            "spine_mm": [[round(float(x), 2) for x in p] for p in self.spine],
            "base_on_bed": True,
            "length_mm": round(float(self.max_z_mm), 1),
            "arc_length_mm": round(float(self.arc_length_mm), 1),
            "max_lean_deg": 0.0,
        }


@dataclass
class TrussPlan:
    index: int
    pillar_a: int
    pillar_b: int
    distance_mm: float
    has_bed_tie: bool
    n_diagonals: int

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "kind": "fdm-truss",
            "pillars": [self.pillar_a, self.pillar_b],
            "distance_mm": round(float(self.distance_mm), 1),
            "has_bed_tie": self.has_bed_tie,
            "n_diagonals": self.n_diagonals,
        }


# ---------- 3MF transform & config helpers ----------

def _parse_item_transform(model_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Return (M 3x3 linear matrix, t 3-vector) from `<item transform="...">`, row-vector convention:
    p_world = p_local @ M + t."""
    m = re.search(rb'<item [^>]*transform="([^"]+)"', model_bytes)
    if not m:
        return np.eye(3), np.zeros(3)
    vals = [float(x) for x in m.group(1).split()]
    if len(vals) != 12:
        return np.eye(3), np.zeros(3)
    return np.array(vals[:9], float).reshape(3, 3), np.array(vals[9:12], float)


def _read_3mf_layer_height(src_3mf: Path) -> float | None:
    """Read `layer_height` from embedded `Metadata/Slic3r_PE.config` if present."""
    try:
        with zipfile.ZipFile(src_3mf) as z:
            if "Metadata/Slic3r_PE.config" not in z.namelist():
                return None
            txt = z.read("Metadata/Slic3r_PE.config").decode(errors="ignore")
        m = re.search(r"^;\s*layer_height\s*=\s*([0-9.]+)", txt, flags=re.M)
        if m:
            lh = float(m.group(1))
            if 0.04 <= lh <= 0.60:
                return lh
    except Exception:
        pass
    return None


def resolve_z_gap(spec: SupportSpec, layer_height: float | None = None) -> float:
    """Effective Z air gap (mm) between support top and overhang underside for FDM mode."""
    if spec.z_gap is not None:
        return float(spec.z_gap)
    if spec.contact == "gap":
        return float(layer_height) if layer_height is not None else 0.20
    return 0.0


def _bed_frame_mesh_with_codes(
    src_3mf: Path,
) -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray, np.ndarray, int, list[str], np.ndarray]:
    """Load the ModelPart mesh in centered print coordinates along with per-face MMU paint codes
    and per-face base extruders so supports can automatically match the painted color they touch."""
    with zipfile.ZipFile(src_3mf) as z:
        model = z.read("3D/3dmodel.model")
        from indx import userpaint as UP
        base = UP.saved_base_extruder(z)
    if model.count(b"<mesh>") != 1:
        raise ValueError(f"{src_3mf} holds {model.count(b'<mesh>')} meshes; add-supports expects 1 object")

    M, t = _parse_item_transform(model)
    vtx = re.findall(rb'<vertex x="([-\d.eE+]+)" y="([-\d.eE+]+)" z="([-\d.eE+]+)"\s*/>', model)
    tri = re.findall(rb'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"([^/]*)/>', model)
    V_loc = np.array(vtx, float)
    F_all = np.array([x[:3] for x in tri], np.int64)
    attr_all = [x[3] for x in tri]
    face_base_all = np.full(len(F_all), base, dtype=np.int32)

    with zipfile.ZipFile(src_3mf) as z:
        mcfg = z.read("Metadata/Slic3r_PE_model.config").decode() if "Metadata/Slic3r_PE_model.config" in z.namelist() else ""
    keep_mask = np.ones(len(F_all), dtype=bool)
    if mcfg:
        try:
            root = ET.fromstring(mcfg)
            obj = root.find("object")
            vols = obj.findall("volume") if obj is not None else []
            keep_ranges, has_non = [], False
            for v in vols:
                vt = next((md.get("value") for md in v.findall("metadata") if md.get("key") == "volume_type"), "ModelPart")
                vname = next((md.get("value") for md in v.findall("metadata") if md.get("key") == "name"), "")
                vext_s = next((md.get("value") for md in v.findall("metadata") if md.get("key") == "extruder"), "0")
                vext = int(vext_s) if vext_s.isdigit() else 0
                lo_i, hi_i = int(v.get("firstid")), int(v.get("lastid"))
                if vt == "ModelPart" and not vname.startswith("modeled support"):
                    keep_ranges.append((lo_i, hi_i))
                    if vext > 0:
                        face_base_all[lo_i:hi_i + 1] = vext
                else:
                    has_non = True
            if has_non and keep_ranges:
                keep_mask[:] = False
                for lo_i, hi_i in keep_ranges:
                    keep_mask[lo_i:hi_i + 1] = True
        except ET.ParseError:
            pass

    F_kept = F_all[keep_mask]
    kept_idx = np.flatnonzero(keep_mask)
    face_base = face_base_all[kept_idx]
    seg_re = UP._SEG
    face_codes = [
        (m.group(1).decode() if (m := seg_re.search(attr_all[i])) else "")
        for i in kept_idx
    ]

    V_world = V_loc @ M + t
    used = np.unique(F_kept)
    if len(used):
        lo = V_world[used].min(0)
        hi = V_world[used].max(0)
        # If the user intentionally sunk the model below z=0 on the bed (e.g. -1.5 mm for flat paws),
        # keep z=0 as the build plate so support feet sit flush on the bed instead of underground.
        z_bed = 0.0 if -10.0 < lo[2] < -0.05 else lo[2]
        origin = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, z_bed])
    else:
        origin = np.zeros(3)
    V_print = V_world - origin
    mesh = trimesh.Trimesh(V_print, F_kept, process=False)
    mesh.remove_unreferenced_vertices()
    return mesh, M, t, origin, base, face_codes, face_base


def _bed_frame_mesh(src_3mf: Path) -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load the ModelPart mesh in centered print coordinates (rotated/scaled per `<item transform>`,
    XY centered at (0, 0), grounded at z = 0), returning (print_mesh, M, t, origin_world, base_extruder).

    Centered print point `p_print` maps back to stored local 3MF coordinates via:
        p_local = (p_print + origin_world - t) @ inv(M)
    """
    mesh, M, t, origin, base, _, _ = _bed_frame_mesh_with_codes(src_3mf)
    return mesh, M, t, origin, base


def sample_paint_slot(mesh: trimesh.Trimesh, face_codes: list[str], face_base: np.ndarray,
                      points: list[list[float]] | np.ndarray,
                      tree=None, default_slot: int = 1) -> int:
    """Return the dominant 1-based filament slot painted on `mesh` at the given contact `points`."""
    from scipy.spatial import cKDTree
    from indx import userpaint as UP

    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0 or len(mesh.faces) == 0:
        return int(default_slot)
    if tree is None:
        tree = cKDTree(mesh.triangles_center)
    k = min(8, len(mesh.faces))
    dists, idxs = tree.query(pts, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    areas = mesh.area_faces
    nz = mesh.face_normals[:, 2]
    votes: dict[int, float] = {}
    for row_d, row_i in zip(dists, idxs):
        for d, fi in zip(row_d, row_i):
            fi = int(fi)
            # Prefer faces right at the contact point, with a slight boost for downward-facing surfaces
            w = float(areas[fi]) / (float(d) + 0.15) ** 2
            if nz[fi] < -0.1:
                w *= 1.5
            for sl, frac in UP.decode(face_codes[fi], int(face_base[fi])).items():
                if sl > 0:
                    votes[sl] = votes.get(sl, 0.0) + w * frac
    if not votes:
        return int(default_slot)
    return int(max(votes.items(), key=lambda kv: kv[1])[0])


# ---------- collision & clearance ray helpers ----------

def _segment_clear(mesh: trimesh.Trimesh, p0: np.ndarray, p1: np.ndarray, clearance: float,
                   skip_top: float = 1.5, skip_bot: float = 0.5) -> bool:
    """True if a cylinder of radius `clearance` around segment p0->p1 does not intersect `mesh`
    (excluding short neighborhoods around endpoints where the support attaches)."""
    vec = p1 - p0
    L = float(np.linalg.norm(vec))
    if L <= skip_top + skip_bot + 0.1:
        return True
    d = vec / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    # 8 rotationally symmetric radial rays + center ray so rotated models (e.g. -47 deg) route symmetrically
    angs = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    offs = [np.zeros(3)] + [(math.cos(a) * u + math.sin(a) * v) * clearance for a in angs]
    t_len = L - skip_top - skip_bot
    origins = np.array([p0 + d * skip_top + off for off in offs])
    dirs = np.broadcast_to(d, origins.shape).copy()
    loc, ri, ti = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    if not len(ri):
        return True
    dists = np.linalg.norm(loc - origins[ri], axis=1)
    if dists.min() < t_len:
        return False
    # If any ray hits a backface first (dot(normal, d) > 0), that ray started INSIDE the solid mesh
    hit_dots = (mesh.face_normals[ti] * d[None]).sum(axis=1)
    if (hit_dots > 0.05).any():
        return False
    return True


def _local_radial_clearance(mesh: trimesh.Trimesh, center: np.ndarray, max_r: float) -> float:
    """Minimum horizontal distance from `center` to any mesh surface (capped at `max_r`)."""
    angs = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    dirs = np.column_stack([np.cos(angs), np.sin(angs), np.zeros(len(angs))])
    orig = np.broadcast_to(np.asarray(center, float), dirs.shape).copy()
    loc, ri, _ = mesh.ray.intersects_location(orig, dirs, multiple_hits=False)
    if not len(ri):
        return float(max_r)
    dists = np.linalg.norm(loc - orig[ri], axis=1)
    return float(min(max_r, dists.min()))


def _ray_clear_distance(mesh: trimesh.Trimesh, origin: np.ndarray, direction: np.ndarray, max_d: float) -> float:
    """Distance along unit `direction` from `origin` before hitting `mesh` (capped at `max_d`)."""
    d = np.asarray(direction, float)
    nrm = float(np.linalg.norm(d))
    if nrm < 1e-9:
        return 0.0
    d = d / nrm
    loc, ri, _ = mesh.ray.intersects_location([np.asarray(origin, float)], [d], multiple_hits=False)
    if not len(ri):
        return float(max_d)
    return float(min(max_d, np.linalg.norm(loc[0] - origin)))


# ---------- overhang & local-minimum detection ----------

def _unburied_overhang_mask(mesh: trimesh.Trimesh, spec: SupportSpec) -> np.ndarray:
    """Boolean mask of exposed downward-facing overhang faces above `spec.min_height_mm`
    (filtering out internal/buried faces of overlapping shells within 3 mm below)."""
    n = mesh.face_normals
    c = mesh.triangles_center
    cos_lim = math.cos(math.radians(spec.overhang_deg))
    ov = (n[:, 2] < -cos_lim) & (c[:, 2] >= spec.min_height_mm)
    if not ov.any():
        return ov
    ov_all = np.flatnonzero(ov)
    orig = c[ov_all] + np.array([0.0, 0.0, -0.05])
    dirs = np.broadcast_to(np.array([0.0, 0.0, -1.0]), orig.shape).copy()
    loc, ri, _ = mesh.ray.intersects_location(orig, dirs, multiple_hits=False)
    if len(ri):
        below_d = np.linalg.norm(loc - orig[ri], axis=1)
        ov[ov_all[ri[below_d < 3.0]]] = False
    return ov


def _hanging_vertex_tips(mesh: trimesh.Trimesh, spec: SupportSpec, radius_mm: float = 3.5) -> list[np.ndarray]:
    """Find sharp hanging downward tips (e.g. fangs, claws, pointed mask corners, wing tips) that
    print in mid-air even when their side walls are steeper than `overhang_deg`."""
    from scipy.spatial import cKDTree
    V = mesh.vertices
    if len(V) == 0:
        return []
    vn = mesh.vertex_normals
    cand = np.flatnonzero((V[:, 2] >= spec.min_height_mm) & (vn[:, 2] < -0.15))
    if not len(cand):
        return []
    edges = mesh.edges_unique
    min_nb = np.full(len(V), np.inf)
    np.minimum.at(min_nb, edges[:, 0], V[edges[:, 1], 2])
    np.minimum.at(min_nb, edges[:, 1], V[edges[:, 0], 2])
    local = cand[V[cand, 2] <= min_nb[cand] + 1e-4]
    if not len(local):
        return []

    tree = cKDTree(V)
    strict = []
    for vi in local[np.argsort(-V[local, 2])]:
        p = V[vi]
        nb = tree.query_ball_point(p, radius_mm)
        if p[2] <= V[nb, 2].min() + 0.05 and (V[nb, 2].max() - p[2] >= 0.8):
            strict.append(vi)
    if not strict:
        return []

    strict_arr = np.array(strict, dtype=np.int64)
    orig = V[strict_arr] + np.array([0.0, 0.0, -0.05])
    dirs = np.broadcast_to(np.array([0.0, 0.0, -1.0]), orig.shape).copy()
    loc, ri, _ = mesh.ray.intersects_location(orig, dirs, multiple_hits=False)
    buried = np.zeros(len(strict_arr), bool)
    if len(ri):
        below_d = np.linalg.norm(loc - orig[ri], axis=1)
        buried[ri[below_d < 3.0]] = True
    return [V[vi].copy() for vi, b in zip(strict_arr, buried) if not b]


def _overhang_components(mesh: trimesh.Trimesh, ov: np.ndarray) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Return ({comp_id: face_indices}, comp_area_array) for connected components of `ov`."""
    if not ov.any():
        return {}, np.zeros(0)
    adj = mesh.face_adjacency
    both = ov[adj[:, 0]] & ov[adj[:, 1]]
    e = adj[both]
    nf = len(mesh.faces)
    g = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nf, nf))
    nc, comp = connected_components(g, directed=False)
    ov_idx = np.flatnonzero(ov)
    cids = comp[ov_idx]
    carea = np.bincount(cids, weights=mesh.area_faces[ov_idx], minlength=nc)
    order = np.argsort(cids, kind="mergesort")
    ov_s, cids_s = ov_idx[order], cids[order]
    u_cids, starts = np.unique(cids_s, return_index=True)
    return dict(zip(u_cids.tolist(), np.split(ov_s, starts[1:]))), carea


def find_ridge_fins(mesh: trimesh.Trimesh, spec: SupportSpec,
                    ov_mask: np.ndarray | None = None,
                    max_fins: int | None = None) -> list[FinPlan]:
    """Detect elongated downward-facing overhang ridges (wings, flat arms, collars, bellies)
    that have a clear vertical drop to z=0 and turn each into a contour-following breakaway fin."""
    ov = _unburied_overhang_mask(mesh, spec) if ov_mask is None else ov_mask
    if not ov.any():
        return []
    groups, carea = _overhang_components(mesh, ov)
    c = mesh.triangles_center
    a = mesh.area_faces
    n = mesh.face_normals
    fin_cap = max_fins if max_fins is not None else max(8, min(16, spec.max_struts // 2))
    clear_r = spec.wall_thickness / 2.0 + 1.1

    # Prioritize islands with the largest downward-projected area
    ranked = []
    for cid, f_list in groups.items():
        if float(carea[cid]) < max(spec.min_island_mm2, 6.0):
            continue
        score = float((a[f_list] * np.abs(n[f_list, 2])).sum())
        ranked.append((score, f_list))
    ranked.sort(key=lambda x: -x[0])

    fins: list[FinPlan] = []
    existing_spines: list[np.ndarray] = []

    for _, f_list in ranked:
        if len(fins) >= fin_cap:
            break
        pts = c[f_list]
        w = a[f_list]
        xy = pts[:, :2]
        mean_xy = (xy * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        rel = xy - mean_xy
        cov = (rel * w[:, None]).T @ rel / max(w.sum(), 1e-9)
        evals, evecs = np.linalg.eigh(cov)
        u_xy = evecs[:, 1]  # principal horizontal axis
        s = rel @ u_xy
        span = float(s.max() - s.min())
        if span < spec.fin_min_length_mm:
            continue

        # Bin along the principal axis every ~2.5 mm and track the bed-clear underside ridge
        step = 2.5
        n_bins = max(3, int(round(span / step)))
        edges = np.linspace(float(s.min()), float(s.max()), n_bins + 1)
        raw_pts: list[np.ndarray] = []
        for bi in range(n_bins):
            m = (s >= edges[bi]) & (s <= edges[bi + 1])
            if not m.any():
                continue
            bp = pts[m]
            bw = w[m]
            z_lo = float(bp[:, 2].min())
            low = bp[:, 2] <= z_lo + 1.2
            p_xy = (bp[low, :2] * bw[low, None]).sum(0) / max(bw[low].sum(), 1e-9)
            cand_p = np.array([p_xy[0], p_xy[1], z_lo])

            def _snap_and_check(pt_try: np.ndarray) -> np.ndarray | None:
                ro = np.array([pt_try[0], pt_try[1], max(0.5, pt_try[2] - 2.0)])
                loc, ri, _ = mesh.ray.intersects_location([ro], [[0.0, 0.0, 1.0]], multiple_hits=False)
                out_p = pt_try.copy()
                if len(ri) and abs(float(loc[0, 2]) - pt_try[2]) <= 2.2:
                    out_p[2] = float(loc[0, 2])
                if out_p[2] < spec.min_height_mm:
                    return None
                if _segment_clear(mesh, out_p, np.array([out_p[0], out_p[1], 0.0]),
                                  clearance=clear_r, skip_top=1.5, skip_bot=0.2):
                    return out_p
                return None

            ok_p = _snap_and_check(cand_p)
            if ok_p is None and len(bp) > 1:
                # If the bin center sits above a lower limb/paw, hug the lowest bed-clear edge of this slice
                ord_bp = bp[np.argsort(bp[:, 2])]
                stride = max(1, len(ord_bp) // 10)
                for pt_alt in ord_bp[::stride]:
                    ok_p = _snap_and_check(pt_alt)
                    if ok_p is not None:
                        break
            if ok_p is not None:
                raw_pts.append(ok_p)

        if len(raw_pts) < 3:
            continue

        # Split into contiguous bed-clear runs (verifying intermediate samples across coarser meshes)
        runs: list[list[np.ndarray]] = []
        cur_run: list[np.ndarray] = [raw_pts[0]]
        for p in raw_pts[1:]:
            prev = cur_run[-1]
            dxy = float(np.hypot(p[0] - prev[0], p[1] - prev[1]))
            dz = abs(float(p[2] - prev[2]))
            ok_link = dxy <= 10.5 and dz / max(dxy, 0.5) <= 1.60
            mid_pts: list[np.ndarray] = []
            if ok_link and dxy > 3.5:
                n_sub = int(math.ceil(dxy / 3.0))
                for si in range(1, n_sub):
                    frac = si / n_sub
                    mp = prev * (1.0 - frac) + p * frac
                    ro = np.array([mp[0], mp[1], max(0.5, mp[2] - 2.0)])
                    loc, ri, _ = mesh.ray.intersects_location([ro], [[0.0, 0.0, 1.0]], multiple_hits=False)
                    if not len(ri) or abs(float(loc[0, 2]) - mp[2]) > 2.2:
                        ok_link = False
                        break
                    mp[2] = float(loc[0, 2])
                    if not _segment_clear(mesh, mp, np.array([mp[0], mp[1], 0.0]),
                                          clearance=clear_r, skip_top=1.5, skip_bot=0.2):
                        ok_link = False
                        break
                    mid_pts.append(mp)
            if ok_link:
                cur_run.extend(mid_pts)
                cur_run.append(p)
            else:
                runs.append(cur_run)
                cur_run = [p]
        runs.append(cur_run)

        for run in runs:
            if len(fins) >= fin_cap or len(run) < 3:
                continue
            arr = np.array(run, float)
            seg_dxy = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
            arc_len = float(seg_dxy.sum())
            if arc_len < spec.fin_min_length_mm:
                continue

            # Light 1-pass XY smoothing (endpoints fixed) + re-snap Z to underside
            sm = arr.copy()
            if len(sm) >= 3:
                sm[1:-1, :2] = 0.25 * arr[:-2, :2] + 0.5 * arr[1:-1, :2] + 0.25 * arr[2:, :2]
                for i in range(1, len(sm) - 1):
                    ro = np.array([sm[i, 0], sm[i, 1], max(0.5, sm[i, 2] - 2.0)])
                    loc, ri, _ = mesh.ray.intersects_location([ro], [[0.0, 0.0, 1.0]], multiple_hits=False)
                    if len(ri) and abs(float(loc[0, 2]) - arr[i, 2]) <= 2.2:
                        cand_sm = np.array([sm[i, 0], sm[i, 1], float(loc[0, 2])])
                        if _segment_clear(mesh, cand_sm, np.array([cand_sm[0], cand_sm[1], 0.0]),
                                          clearance=clear_r, skip_top=1.5, skip_bot=0.2):
                            sm[i] = cand_sm
                        else:
                            sm[i] = arr[i]
                    else:
                        sm[i] = arr[i]

            # Skip if it overlaps an existing fin footprint
            if existing_spines:
                overlaps = False
                for es in existing_spines:
                    dmat = np.linalg.norm(sm[:, None, :2] - es[None, :, :2], axis=2)
                    if float((dmat.min(axis=1) < 4.0).mean()) > 0.5:
                        overlaps = True
                        break
                if overlaps:
                    continue

            existing_spines.append(sm)
            fins.append(FinPlan(
                index=len(fins) + 1,
                spine=sm.tolist(),
                arc_length_mm=arc_len,
                min_z_mm=float(sm[:, 2].min()),
                max_z_mm=float(sm[:, 2].max()),
            ))

    return fins


def _covered_by_fins(pt: np.ndarray, fins: list[FinPlan], xy_radius: float = 6.0) -> bool:
    """True if overhang point `pt` is already supported by a nearby breakaway fin."""
    for fin in fins:
        sp = np.asarray(fin.spine, float)
        dxy = np.hypot(sp[:, 0] - pt[0], sp[:, 1] - pt[1])
        idx = int(np.argmin(dxy))
        if dxy[idx] <= xy_radius and -2.5 <= (pt[2] - sp[idx, 2]) <= 4.5:
            return True
    return False


def find_overhang_targets(mesh: trimesh.Trimesh, spec: SupportSpec,
                          max_candidates: int | None = None,
                          ov_mask: np.ndarray | None = None,
                          fins: list[FinPlan] | None = None) -> list[np.ndarray]:
    """Automatically locate unsupported overhangs in priority order so low ankle/hoof nubs
    never starve major elevated overhangs (wings, mouth palates, chests, bellies):

    1. First pass: one seed point on every major uncovered overhang island (area >= 15 mm²).
    2. Elevated sharp hanging vertex tips (z >= max(min_height_mm, 12 mm): fangs, wing tips, claws).
    3. Round-robin fill across ALL overhang islands at `spacing_mm` (covers mid-wings, palates, bellies).
    4. Low sharp hanging tips (min_height_mm <= z < 12 mm) last, only if budget remains.
    """
    limit = max_candidates or max(spec.max_struts * 4, 64)
    fins = fins or []
    chosen: list[np.ndarray] = []
    tip_min_sep = min(spec.spacing_mm * 0.65, 6.0)

    def _try_add(pt: np.ndarray, sep: float) -> bool:
        if len(chosen) >= limit:
            return False
        if fins and _covered_by_fins(pt, fins):
            return False
        if any(np.linalg.norm(pt - q) < sep for q in chosen):
            return False
        chosen.append(pt.copy())
        return True

    # Collect overhang islands
    ov = _unburied_overhang_mask(mesh, spec) if ov_mask is None else ov_mask
    cand_comps: list[tuple[float, float, np.ndarray]] = []
    c = mesh.triangles_center
    if ov.any():
        groups, carea = _overhang_components(mesh, ov)
        n = mesh.face_normals
        a = mesh.area_faces
        nf = len(mesh.faces)

        adj_all = mesh.face_adjacency
        min_nb_z = np.full(nf, np.inf)
        np.minimum.at(min_nb_z, adj_all[:, 0], c[adj_all[:, 1], 2])
        np.minimum.at(min_nb_z, adj_all[:, 1], c[adj_all[:, 0], 2])
        is_local_min = ov & (c[:, 2] <= min_nb_z + 0.05)

        for cid, f_list in groups.items():
            ar = float(carea[cid])
            has_min = bool(is_local_min[f_list].any())
            if ar < spec.min_island_mm2 and not (has_min and ar >= 0.4):
                continue
            f_ord = f_list[np.argsort(c[f_list, 2])]
            steep_score = float((a[f_list] * np.abs(n[f_list, 2])).sum())
            # Weight elevated overhangs above low bed-adjacent tufts
            z_med = float(np.median(c[f_list, 2]))
            elev_mult = 2.0 if z_med >= 12.0 else 0.6
            priority = steep_score * elev_mult * (2.0 if has_min else 1.0)
            cand_comps.append((priority, ar, f_ord))
        cand_comps.sort(key=lambda x: -x[0])

    # Collect sharp hanging vertex tips, split into elevated vs low bed-adjacent tufts
    all_tips = _hanging_vertex_tips(mesh, spec)
    elev_z = max(spec.min_height_mm, 12.0)
    high_tips = [pt for pt in all_tips if pt[2] >= elev_z]
    low_tips = [pt for pt in all_tips if pt[2] < elev_z]

    # Pass 1: guarantee at least one target on every major uncovered overhang island (palate, mid-wings, chest)
    cursors = [0] * len(cand_comps)
    for ci, (_, ar, f_ord) in enumerate(cand_comps):
        if ar < 15.0:
            continue
        cur = cursors[ci]
        while cur < len(f_ord):
            pt = c[f_ord[cur]]
            cur += 1
            if _try_add(pt, spec.spacing_mm):
                break
        cursors[ci] = cur

    # Pass 2: elevated sharp hanging tips (fangs, wing corners, mask spikes, claws)
    for pt in high_tips:
        _try_add(pt, tip_min_sep)

    # Pass 3: round-robin fill across ALL overhang islands until covered at spacing_mm
    while len(chosen) < limit:
        added_any = False
        for ci, (_, _, f_ord) in enumerate(cand_comps):
            if len(chosen) >= limit:
                break
            cur = cursors[ci]
            while cur < len(f_ord):
                pt = c[f_ord[cur]]
                cur += 1
                if _try_add(pt, spec.spacing_mm):
                    added_any = True
                    break
            cursors[ci] = cur
        if not added_any:
            break

    # Pass 4: low bed-adjacent hanging tips (ankle tufts) only if budget remains
    for pt in low_tips:
        _try_add(pt, tip_min_sep)

    return chosen


# ---------- collision-free strut routing ----------

def route_strut(mesh: trimesh.Trimesh, tip: np.ndarray, spec: SupportSpec, index: int) -> StrutPlan | None:
    """Route a breakaway support pillar from `tip` down to the bed (z=0) or to a lower model surface.

    Preference order:
    1. Straight vertical down to bed z=0 (strongest, 0 deg lean).
    2. Gentle dogleg / angled buttress around obstacle to bed z=0 at <= `spec.max_angle_deg`.
    3. Straight vertical down to the model surface below (if `spec.allow_on_model`).
    """
    tip = np.asarray(tip, float)
    if tip[2] < 0.5:
        return None
    bed_pt = np.array([tip[0], tip[1], 0.0])
    body_r = (spec.rib_span / 2.0) if spec.style == "fdm" else (spec.shaft_diameter / 2.0)
    rad = body_r + spec.clearance_mm

    # 1. Straight vertical to bed
    if _segment_clear(mesh, tip, bed_pt, clearance=rad, skip_top=max(1.8, spec.tip_length), skip_bot=0.2):
        return StrutPlan(index, "vertical-bed", tip.tolist(), [tip.tolist(), bed_pt.tolist()],
                         base_on_bed=True, length_mm=float(tip[2]), max_lean_deg=0.0)

    # 2. Angled buttress / dogleg to bed at <= max_angle_deg from vertical
    neck_drop = 2.0 if spec.style == "fdm" else spec.tip_length
    neck_z = max(0.8, tip[2] - neck_drop)
    neck_pt = np.array([tip[0], tip[1], neck_z])
    lean_steps = sorted({min(16.0, spec.max_angle_deg), min(24.0, spec.max_angle_deg), spec.max_angle_deg})
    best_dogleg = None
    for lean_deg in lean_steps:
        if lean_deg <= 0.5:
            continue
        tan_a = math.tan(math.radians(lean_deg))
        for k_az in range(16):
            az = 2.0 * math.pi * k_az / 16.0
            dx, dy = math.cos(az), math.sin(az)
            # Option A: single straight angled leg all the way to bed z=0
            r_bed = neck_z * tan_a
            p_bed = np.array([neck_pt[0] + dx * r_bed, neck_pt[1] + dy * r_bed, 0.0])
            if _segment_clear(mesh, neck_pt, p_bed, clearance=rad, skip_top=0.8, skip_bot=0.2):
                cost = float(np.linalg.norm(p_bed - neck_pt)) + 0.5 * lean_deg
                if best_dogleg is None or cost < best_dogleg[0]:
                    wps = [tip.tolist(), neck_pt.tolist(), p_bed.tolist()]
                    L = float(neck_drop + np.linalg.norm(p_bed - neck_pt))
                    best_dogleg = (cost, StrutPlan(index, "dogleg-bed", tip.tolist(), wps,
                                                   base_on_bed=True, length_mm=L, max_lean_deg=lean_deg))
                continue
            # Option B: angle out to a knee at z_knee, then drop vertically to bed
            for frac in (0.65, 0.40):
                z_knee = neck_z * frac
                if z_knee < 2.0:
                    continue
                r_k = (neck_z - z_knee) * tan_a
                knee = np.array([neck_pt[0] + dx * r_k, neck_pt[1] + dy * r_k, z_knee])
                p_bot = np.array([knee[0], knee[1], 0.0])
                if (_segment_clear(mesh, neck_pt, knee, clearance=rad, skip_top=0.8, skip_bot=0.0) and
                        _segment_clear(mesh, knee, p_bot, clearance=rad, skip_top=0.0, skip_bot=0.2)):
                    L = float(neck_drop + np.linalg.norm(knee - neck_pt) + z_knee)
                    cost = L + 0.5 * lean_deg + 5.0
                    if best_dogleg is None or cost < best_dogleg[0]:
                        wps = [tip.tolist(), neck_pt.tolist(), knee.tolist(), p_bot.tolist()]
                        best_dogleg = (cost, StrutPlan(index, "dogleg-bed", tip.tolist(), wps,
                                                       base_on_bed=True, length_mm=L, max_lean_deg=lean_deg))
        if best_dogleg is not None:
            break
    if best_dogleg is not None:
        return best_dogleg[1]

    # 3. Model-to-model vertical pillar landing on the first surface below
    if spec.allow_on_model:
        orig = tip + np.array([0.0, 0.0, -0.3])
        loc, ri, _ = mesh.ray.intersects_location([orig], [[0.0, 0.0, -1.0]], multiple_hits=False)
        if len(ri):
            hit = loc[0]
            dist = float(tip[2] - hit[2])
            if dist >= 1.5:
                return StrutPlan(index, "model-to-model", tip.tolist(), [tip.tolist(), hit.tolist()],
                                 base_on_bed=False, length_mm=dist, max_lean_deg=0.0)
    return None


# ---------- watertight geometry primitives ----------

def _frustum(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, sections: int = 12) -> trimesh.Trimesh:
    """Closed watertight tapered frustum from p0 (radius r0) to p1 (radius r1)."""
    vec = p1 - p0
    L = float(np.linalg.norm(vec))
    if L < 1e-6:
        return trimesh.creation.icosphere(subdivisions=1, radius=max(r0, r1)).apply_translation(p0)
    d = vec / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    angs = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    ca, sa = np.cos(angs)[:, None], np.sin(angs)[:, None]
    ring = ca * u[None] + sa * v[None]
    v0 = p0[None] + r0 * ring
    v1 = p1[None] + r1 * ring
    verts = np.vstack([v0, v1, p0[None], p1[None]])
    c0, c1 = 2 * sections, 2 * sections + 1
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        faces.append([i, j, sections + j])
        faces.append([i, sections + j, sections + i])
        faces.append([c0, j, i])
        faces.append([c1, sections + i, sections + j])
    m = trimesh.Trimesh(verts, np.array(faces, dtype=np.int64), process=False)
    if m.volume < 0:
        m.invert()
    return m


def _tapered_prism(p0: np.ndarray, p1: np.ndarray,
                   wu0: float, wv0: float, wu1: float, wv1: float,
                   u: np.ndarray | None = None, v: np.ndarray | None = None) -> trimesh.Trimesh:
    """Closed watertight rectangular prism from p0 (wu0 x wv0) to p1 (wu1 x wv1)."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    vec = p1 - p0
    L = float(np.linalg.norm(vec))
    if L < 1e-6:
        return trimesh.creation.box(extents=[max(wu0, wu1, 0.2), max(wv0, wv1, 0.2), 0.2]).apply_translation(p0)
    d = vec / L
    if u is None or v is None:
        if abs(d[2]) > 0.98:
            u = np.array([1.0, 0.0, 0.0])
            v = np.array([0.0, 1.0, 0.0])
        else:
            ref = np.array([0.0, 0.0, 1.0])
            u = np.cross(d, ref)
            u /= np.linalg.norm(u)
            v = np.cross(d, u)
    hu0, hv0 = wu0 / 2.0, wv0 / 2.0
    hu1, hv1 = wu1 / 2.0, wv1 / 2.0
    verts = np.array([
        p0 - hu0 * u - hv0 * v,
        p0 + hu0 * u - hv0 * v,
        p0 + hu0 * u + hv0 * v,
        p0 - hu0 * u + hv0 * v,
        p1 - hu1 * u - hv1 * v,
        p1 + hu1 * u - hv1 * v,
        p1 + hu1 * u + hv1 * v,
        p1 - hu1 * u + hv1 * v,
    ], dtype=float)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom cap
        [4, 5, 6], [4, 6, 7],  # top cap
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int64)
    m = trimesh.Trimesh(verts, faces, process=False)
    if m.volume < 0:
        m.invert()
    return m


def _cross_rib_segment(p0: np.ndarray, p1: np.ndarray,
                       span0: float, span1: float, wall: float) -> list[trimesh.Trimesh]:
    """Two orthogonal rectangular webs forming a rigid `+`-profile column/beam from p0 to p1."""
    return [
        _tapered_prism(p0, p1, span0, wall, span1, wall),
        _tapered_prism(p0, p1, wall, span0, wall, span1),
    ]


# ---------- FDM pillar, fin & truss mesh builders ----------

def _build_pin_strut_mesh(plan: StrutPlan, spec: SupportSpec) -> trimesh.Trimesh:
    """Legacy SLA/resin-style tapered round pin strut."""
    pts = [np.asarray(w, float) for w in plan.waypoints]
    r_tip = spec.tip_diameter / 2.0
    r_shaft = spec.shaft_diameter / 2.0
    r_foot = spec.foot_diameter / 2.0
    parts: list[trimesh.Trimesh] = []

    d0 = pts[1] - pts[0]
    L0 = float(np.linalg.norm(d0))
    d0_u = d0 / max(L0, 1e-9)
    p_top = pts[0] - d0_u * spec.tip_embed
    neck_len = min(spec.tip_length, max(0.5, L0 * 0.45))
    p_neck = pts[0] + d0_u * neck_len
    parts.append(_frustum(p_top, p_neck, r_tip, r_shaft, spec.sections))

    seg_pts = [p_neck] + pts[1:]
    for idx in range(len(seg_pts) - 1):
        a, b = seg_pts[idx], seg_pts[idx + 1]
        is_last = idx == len(seg_pts) - 2
        if is_last and not plan.base_on_bed:
            dv = b - a
            Lb = float(np.linalg.norm(dv))
            du = dv / max(Lb, 1e-9)
            b_neck = b - du * min(spec.tip_length, Lb * 0.45)
            b_end = b + du * spec.tip_embed
            if np.linalg.norm(b_neck - a) > 0.1:
                parts.append(_frustum(a, b_neck, r_shaft, r_shaft, spec.sections))
            parts.append(_frustum(b_neck, b_end, r_shaft, r_tip, spec.sections))
        else:
            if np.linalg.norm(b - a) > 0.05:
                parts.append(_frustum(a, b, r_shaft, r_shaft, spec.sections))
        if not is_last:
            sp = trimesh.creation.icosphere(subdivisions=2, radius=r_shaft)
            sp.apply_translation(b)
            parts.append(sp)

    if plan.base_on_bed:
        bx, by, _ = pts[-1]
        p0 = np.array([bx, by, 0.0])
        p1 = np.array([bx, by, spec.foot_height])
        p2 = np.array([bx, by, spec.foot_height + min(2.0, max(0.6, r_foot - r_shaft))])
        parts.append(_frustum(p0, p1, r_foot, r_foot, spec.sections))
        if pts[0][2] > p2[2] + 0.5:
            parts.append(_frustum(p1, p2, r_foot, r_shaft, spec.sections))

    return trimesh.util.concatenate(parts)


def _build_fdm_pillar_mesh(plan: StrutPlan, spec: SupportSpec,
                           z_gap: float, mesh: trimesh.Trimesh | None = None) -> trimesh.Trimesh:
    """Build an FDM-native cross-ribbed (`+`-profile) support pillar/buttress with a flat beveled
    top landing pad (or clip-off breakaway tab) and a wide Cryo-friendly bed foot."""
    pts = [np.asarray(w, float) for w in plan.waypoints]
    wall = max(0.8, spec.wall_thickness)
    span = max(wall * 2.2, spec.rib_span)
    parts: list[trimesh.Trimesh] = []

    tip = pts[0]
    pad_thick = 0.8
    # Top contact Z
    if spec.contact == "clip-tab":
        z_pad_top = max(pts[-1][2] + 1.2, tip[2] - 1.4)
    else:
        z_pad_top = max(pts[-1][2] + 0.8, tip[2] - z_gap)

    # Check local radial clearance so the flat top pad doesn't clip adjacent walls
    pad_r = spec.pad_diameter / 2.0
    if mesh is not None:
        clr = _local_radial_clearance(mesh, np.array([tip[0], tip[1], max(0.5, z_pad_top - 0.4)]), pad_r + 0.6)
        pad_r = max(1.0, min(pad_r, clr - 0.35))

    # Flat top landing pad + 45° support-free underside bevel
    z_pad_mid = max(pts[-1][2] + 0.4, z_pad_top - pad_thick)
    core_r = min(pad_r, max(wall * 0.9, span * 0.35))
    bevel_h = max(0.4, abs(pad_r - core_r))
    z_pad_bot = max(pts[-1][2] + 0.2, z_pad_mid - bevel_h)

    p_pad_top = np.array([tip[0], tip[1], z_pad_top])
    p_pad_mid = np.array([tip[0], tip[1], z_pad_mid])
    p_pad_bot = np.array([tip[0], tip[1], z_pad_bot])
    parts.append(_frustum(p_pad_top, p_pad_mid, pad_r, pad_r, spec.sections))
    if z_pad_mid - z_pad_bot > 0.05:
        parts.append(_frustum(p_pad_mid, p_pad_bot, pad_r, core_r, spec.sections))

    # Optional clip-off sacrificial breakaway tooth (1-2 perimeters wide)
    if spec.contact == "clip-tab":
        tooth_bot = np.array([tip[0], tip[1], z_pad_top - 0.25])
        tooth_top = np.array([tip[0], tip[1], tip[2] + max(0.05, spec.tip_embed)])
        parts.append(_tapered_prism(tooth_bot, tooth_top, 1.8, 0.55, 1.4, 0.55))

    # Determine shaft start point right below the top pad
    if len(pts) == 2 and plan.base_on_bed and np.hypot(pts[1][0] - tip[0], pts[1][1] - tip[1]) < 0.1:
        # Pure vertical bed pillar: taper `+`-ribs neatly into pad collar
        z_taper_bot = max(spec.foot_height + 0.5, z_pad_bot - max(0.8, (span / 2.0 - core_r)))
        if z_pad_bot > z_taper_bot + 0.1:
            parts.extend(_cross_rib_segment(
                np.array([tip[0], tip[1], z_pad_bot]),
                np.array([tip[0], tip[1], z_taper_bot]),
                min(span, pad_r * 2.0), span, wall,
            ))
        else:
            z_taper_bot = z_pad_bot
        if z_taper_bot > 0.05:
            parts.extend(_cross_rib_segment(
                np.array([tip[0], tip[1], z_taper_bot]),
                np.array([tip[0], tip[1], 0.0]),
                span, span, wall,
            ))
    else:
        # Multi-segment buttress / dogleg / explicit / model-to-model
        # Skip neck_pt waypoints right next to the top pad so we never place a bulky knee sphere near the overhang
        seg_pts = [p_pad_bot]
        for w in pts[1:-1]:
            if w[2] < z_pad_bot - 2.5:
                seg_pts.append(w)
        seg_pts.append(pts[-1])

        # If model-to-model (opt-in), seat bottom cleanly into lower surface (narrow breakaway foot)
        # so PrusaSlicer never flags it as a floating ModelPart ("Floating bridge anchors").
        if not plan.base_on_bed:
            bot = pts[-1]
            embed_b = max(0.15, spec.tip_embed)
            z_bot_seat = bot[2] - embed_b
            z_bot_top = min(z_pad_bot - 0.2, bot[2] + 1.0)
            p_b_lo = np.array([bot[0], bot[1], z_bot_seat])
            p_b_hi = np.array([bot[0], bot[1], z_bot_top])
            parts.append(_frustum(p_b_lo, p_b_hi, min(pad_r, 1.0), pad_r, spec.sections))
            seg_pts[-1] = p_b_hi

        slim_m2m = (not plan.base_on_bed) and plan.length_mm < 12.0
        for idx in range(len(seg_pts) - 1):
            a, b = seg_pts[idx], seg_pts[idx + 1]
            if np.linalg.norm(b - a) > 0.08:
                s0 = min(span, pad_r * 2.0) if (idx == 0 or slim_m2m) else span
                s1 = min(span, pad_r * 2.0) if slim_m2m else span
                parts.extend(_cross_rib_segment(a, b, s0, s1, wall))
            if idx < len(seg_pts) - 2:
                sp = trimesh.creation.icosphere(subdivisions=2, radius=span * 0.42)
                sp.apply_translation(b)
                parts.append(sp)

    # Wide Cryo bed foot pad at z=0 (clamped if model is close to the foot on the bed)
    if plan.base_on_bed:
        bx, by, _ = pts[-1]
        r_foot = spec.foot_diameter / 2.0
        if mesh is not None:
            clr_b = _local_radial_clearance(mesh, np.array([bx, by, 0.5]), r_foot + 0.6)
            r_foot = max(2.6, min(r_foot, clr_b - 0.4))
        p0 = np.array([bx, by, 0.0])
        p1 = np.array([bx, by, spec.foot_height])
        collar_top = min(z_pad_bot, spec.foot_height + max(0.8, r_foot - span * 0.45))
        p2 = np.array([bx, by, collar_top])
        parts.append(_frustum(p0, p1, r_foot, r_foot, spec.sections))
        if collar_top > spec.foot_height + 0.15:
            parts.append(_frustum(p1, p2, r_foot, max(wall, span * 0.45), spec.sections))

    return trimesh.util.concatenate(parts)


def build_strut_mesh(plan: StrutPlan, spec: SupportSpec,
                     z_gap: float | None = None,
                     mesh: trimesh.Trimesh | None = None) -> trimesh.Trimesh:
    """Build the 3D geometry of a modeled support pillar/strut in bed coordinates."""
    if spec.style == "pin":
        return _build_pin_strut_mesh(plan, spec)
    eff_gap = resolve_z_gap(spec) if z_gap is None else float(z_gap)
    return _build_fdm_pillar_mesh(plan, spec, z_gap=eff_gap, mesh=mesh)


def _polyline_normals_xy(xy: np.ndarray) -> np.ndarray:
    """Miter-clamped unit-ish perpendicular normals in XY for a 2D polyline `xy` (k, 2)."""
    k = len(xy)
    seg_n = np.zeros((k - 1, 2), float)
    for i in range(k - 1):
        d = xy[i + 1] - xy[i]
        L = float(np.hypot(d[0], d[1]))
        if L < 1e-9:
            seg_n[i] = np.array([0.0, 1.0])
        else:
            seg_n[i] = np.array([-d[1] / L, d[0] / L])
    normals = np.zeros((k, 2), float)
    normals[0] = seg_n[0]
    normals[-1] = seg_n[-1]
    for i in range(1, k - 1):
        avg = seg_n[i - 1] + seg_n[i]
        L = float(np.hypot(avg[0], avg[1]))
        if L < 1e-6:
            normals[i] = seg_n[i]
        else:
            avg /= L
            denom = max(0.72, float(np.dot(avg, seg_n[i])))
            normals[i] = avg / denom
    return normals


def build_fin_mesh(plan: FinPlan, spec: SupportSpec,
                   z_gap: float, mesh: trimesh.Trimesh | None = None) -> trimesh.Trimesh:
    """Build a watertight contour-following FDM breakaway fin wall with a wide flared bed foot,
    45°-beveled flat top landing shelf (or serrated breakaway teeth), and perpendicular
    stabilizing buttress ribs."""
    sp = np.asarray(plan.spine, float)
    k = len(sp)
    xy = sp[:, :2]
    normals = _polyline_normals_xy(xy)

    hw_w = max(0.4, spec.wall_thickness / 2.0)
    hw_f = max(hw_w + 0.6, spec.fin_foot_width / 2.0)
    if spec.contact == "clip-tab":
        hw_s = max(hw_w, 0.9)
        z_tops = np.maximum(2.2, sp[:, 2] - 1.4)
    else:
        hw_s = max(hw_w, spec.fin_shelf_width / 2.0)
        z_tops = np.maximum(2.0, sp[:, 2] - z_gap)

    # Check bed clearance along spine so foot strip doesn't poke into nearby paws
    foot_hw_arr = np.full(k, hw_f, float)
    if mesh is not None:
        for i in range(k):
            n_u = normals[i] / max(float(np.linalg.norm(normals[i])), 1e-9)
            n3 = np.array([n_u[0], n_u[1], 0.0])
            c_bot = np.array([xy[i, 0], xy[i, 1], 0.5])
            d_pos = _ray_clear_distance(mesh, c_bot, n3, hw_f + 0.5)
            d_neg = _ray_clear_distance(mesh, c_bot, -n3, hw_f + 0.5)
            foot_hw_arr[i] = max(hw_w + 0.4, min(hw_f, min(d_pos, d_neg) - 0.35))

    # Build single closed 12-point cross-section loft along the spine
    M = 12
    ring_verts = np.zeros((k, M, 3), float)
    for i in range(k):
        zt = float(z_tops[i])
        hf = float(foot_hw_arr[i])
        z0 = 0.0
        z1 = min(spec.foot_height, zt * 0.20)
        z2 = min(z1 + max(0.4, hf - hw_w), zt - 0.9)
        z4 = max(z2 + 0.15, zt - 0.55)
        z3 = max(z2 + 0.08, z4 - max(0.2, hw_s - hw_w))
        # Ensure strictly increasing Z levels
        zs = [z0, z1, z2, z3, z4, zt]
        for j in range(1, len(zs)):
            if zs[j] <= zs[j - 1] + 0.04:
                zs[j] = zs[j - 1] + 0.04
        scale_z = zt / zs[-1]
        z0, z1, z2, z3, z4, z5 = [v * scale_z for v in zs]

        profile = [
            (-hf, z0), (hf, z0), (hf, z1), (hw_w, z2), (hw_w, z3), (hw_s, z4),
            (hw_s, z5), (-hw_s, z5), (-hw_s, z4), (-hw_w, z3), (-hw_w, z2), (-hf, z1),
        ]
        n2 = normals[i]
        for m_i, (off, zz) in enumerate(profile):
            ring_verts[i, m_i, 0] = xy[i, 0] + off * n2[0]
            ring_verts[i, m_i, 1] = xy[i, 1] + off * n2[1]
            ring_verts[i, m_i, 2] = zz

    verts_list = [ring_verts.reshape(-1, 3)]
    # Start & end cap centers
    c_start = np.array([[xy[0, 0], xy[0, 1], float(z_tops[0]) * 0.5]])
    c_end = np.array([[xy[-1, 0], xy[-1, 1], float(z_tops[-1]) * 0.5]])
    c_start_id = k * M
    c_end_id = k * M + 1
    verts = np.vstack(verts_list + [c_start, c_end])

    faces: list[list[int]] = []
    for i in range(k - 1):
        b0 = i * M
        b1 = (i + 1) * M
        for m_i in range(M):
            m_j = (m_i + 1) % M
            faces.append([b0 + m_i, b0 + m_j, b1 + m_j])
            faces.append([b0 + m_i, b1 + m_j, b1 + m_i])
    # End caps
    for m_i in range(M):
        m_j = (m_i + 1) % M
        faces.append([c_start_id, m_j, m_i])
        b_last = (k - 1) * M
        faces.append([c_end_id, b_last + m_i, b_last + m_j])

    fin_body = trimesh.Trimesh(verts, np.array(faces, dtype=np.int64), process=False)
    if fin_body.volume < 0:
        fin_body.invert()
    parts: list[trimesh.Trimesh] = [fin_body]

    # Arc-length cumulative coordinate along spine
    seg_lens = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_L = float(cum[-1])

    def _interp_spine(s_val: float) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
        idx = int(np.searchsorted(cum, s_val, side="right")) - 1
        idx = max(0, min(k - 2, idx))
        frac = (s_val - cum[idx]) / max(seg_lens[idx], 1e-9)
        p_xy = xy[idx] * (1.0 - frac) + xy[idx + 1] * frac
        zt = float(z_tops[idx] * (1.0 - frac) + z_tops[idx + 1] * frac)
        zs_raw = float(sp[idx, 2] * (1.0 - frac) + sp[idx + 1, 2] * frac)
        t_v = xy[idx + 1] - xy[idx]
        t_u = t_v / max(float(np.hypot(t_v[0], t_v[1])), 1e-9)
        n_u = np.array([-t_u[1], t_u[0]])
        return p_xy, zt, zs_raw, t_u, n_u

    # Perpendicular stabilizing buttress ribs along the fin (tapered inward toward the fin wall)
    n_ribs = max(2, int(total_L / max(spec.fin_rib_spacing_mm, 5.0)) + 1)
    rib_positions = np.linspace(min(2.5, total_L * 0.2), max(total_L - 2.5, total_L * 0.8), n_ribs)
    rib_thick = max(1.0, spec.wall_thickness)
    for s_pos in rib_positions:
        p_xy, zt, _, t_u, n_u = _interp_spine(float(s_pos))
        z_rib_top = zt - 2.5
        if z_rib_top < 3.5:
            continue
        t3 = np.array([t_u[0], t_u[1], 0.0])
        n3 = np.array([n_u[0], n_u[1], 0.0])
        for sgn in (1.0, -1.0):
            out_d = spec.fin_rib_out_mm
            if mesh is not None:
                for z_chk in (1.5, z_rib_top * 0.45, z_rib_top * 0.85):
                    clr = _ray_clear_distance(mesh, np.array([p_xy[0], p_xy[1], z_chk]), sgn * n3, out_d + 1.2)
                    out_d = min(out_d, clr - 1.0)
            if out_d < hw_w + 1.0:
                continue
            # Build a closed 6-vertex tapered right-triangular buttress prism on this side of the fin
            c_bot = np.array([p_xy[0], p_xy[1], 0.0]) + sgn * n3 * (out_d * 0.5)
            c_top = np.array([p_xy[0], p_xy[1], z_rib_top]) + sgn * n3 * (hw_w * 0.5)
            parts.append(_tapered_prism(
                c_bot, c_top,
                out_d, rib_thick,
                hw_w, rib_thick,
                u=sgn * n3, v=t3,
            ))

    # Serrated breakaway teeth along top edge when contact == "clip-tab"
    if spec.contact == "clip-tab":
        n_teeth = max(2, int(round(total_L / 4.5)) + 1)
        for s_pos in np.linspace(1.0, max(1.0, total_L - 1.0), n_teeth):
            p_xy, zt, zs_raw, t_u, n_u = _interp_spine(float(s_pos))
            t3 = np.array([t_u[0], t_u[1], 0.0])
            n3 = np.array([n_u[0], n_u[1], 0.0])
            parts.append(_tapered_prism(
                np.array([p_xy[0], p_xy[1], zt - 0.3]),
                np.array([p_xy[0], p_xy[1], zs_raw + max(0.05, spec.tip_embed)]),
                1.8, 0.55, 1.4, 0.55,
                u=t3, v=n3,
            ))

    return trimesh.util.concatenate(parts)


# ---------- FDM X-truss cross-bracing between tall bed pillars ----------

def _point_on_plan_at_z(plan: StrutPlan, z: float) -> np.ndarray:
    """Interpolate (x, y, z) along a pillar's waypoints at height `z`."""
    wps = [np.asarray(w, float) for w in plan.waypoints]
    if z >= wps[0][2]:
        return np.array([wps[0][0], wps[0][1], z])
    if z <= wps[-1][2]:
        return np.array([wps[-1][0], wps[-1][1], z])
    for i in range(len(wps) - 1):
        z0, z1 = wps[i][2], wps[i + 1][2]
        if (z0 >= z >= z1) or (z1 >= z >= z0):
            denom = z1 - z0
            frac = (z - z0) / denom if abs(denom) > 1e-9 else 0.0
            p = wps[i] * (1.0 - frac) + wps[i + 1] * frac
            p[2] = z
            return p
    return np.array([wps[-1][0], wps[-1][1], z])


def plan_and_build_trusses(mesh: trimesh.Trimesh, pillars: list[StrutPlan],
                           spec: SupportSpec) -> list[tuple[TrussPlan, trimesh.Trimesh]]:
    """Link neighboring tall bed-grounded pillars with <=45° diagonal X-truss braces (zero
    horizontal bridging!) and bed-level tie-bars, collision-checked against `mesh`."""
    tall = [p for p in pillars if p.base_on_bed and p.tip[2] >= spec.brace_min_height_mm]
    if len(tall) < 2:
        return []

    # Candidate pairs sorted by horizontal distance at mid-height
    pairs: list[tuple[float, StrutPlan, StrutPlan]] = []
    for i in range(len(tall)):
        for j in range(i + 1, len(tall)):
            a, b = tall[i], tall[j]
            z_mid = min(a.tip[2], b.tip[2]) * 0.5
            pa = _point_on_plan_at_z(a, z_mid)
            pb = _point_on_plan_at_z(b, z_mid)
            d_xy = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
            if 6.0 <= d_xy <= spec.brace_max_dist_mm:
                pairs.append((d_xy, a, b))
    pairs.sort(key=lambda x: x[0])

    deg: dict[int, int] = {p.index: 0 for p in tall}
    results: list[tuple[TrussPlan, trimesh.Trimesh]] = []
    brace_w = max(2.2, spec.wall_thickness * 1.4)

    for d_xy, a, b in pairs:
        if deg[a.index] >= 2 or deg[b.index] >= 2:
            continue
        z_max = min(a.tip[2], b.tip[2]) - 4.5
        parts: list[trimesh.Trimesh] = []
        has_tie = False
        n_diag = 0

        # 1. Bed-level tie-bar (z = 0..1.0 mm) uniting feet into a single anchored Cryo raft
        pa0 = _point_on_plan_at_z(a, 0.0)
        pb0 = _point_on_plan_at_z(b, 0.0)
        if _segment_clear(mesh, pa0 + np.array([0.0, 0.0, 0.5]), pb0 + np.array([0.0, 0.0, 0.5]),
                          clearance=2.0, skip_top=2.5, skip_bot=2.5):
            # Build horizontal flat tie-bar resting cleanly on z=0..foot_height
            dv = pb0 - pa0
            L_tie = float(np.hypot(dv[0], dv[1]))
            if L_tie > 2.0:
                u_tie = np.array([-dv[1] / L_tie, dv[0] / L_tie, 0.0])
                v_tie = np.array([0.0, 0.0, 1.0])
                c0 = np.array([pa0[0], pa0[1], spec.foot_height * 0.5])
                c1 = np.array([pb0[0], pb0[1], spec.foot_height * 0.5])
                parts.append(_tapered_prism(c0, c1, 4.0, spec.foot_height, 4.0, spec.foot_height,
                                            u=u_tie, v=v_tie))
                has_tie = True

        # 2. Diagonal X-brace bays (bay height >= 1.05 * d_xy -> slope <= 43.6° from vertical, zero bridging)
        dz_bay = max(12.0, d_xy * 1.05)
        z_lo = max(spec.foot_height + 1.0, 2.0)
        while z_lo + dz_bay <= z_max:
            z_hi = z_lo + dz_bay
            a0 = _point_on_plan_at_z(a, z_lo)
            b1 = _point_on_plan_at_z(b, z_hi)
            b0 = _point_on_plan_at_z(b, z_lo)
            a1 = _point_on_plan_at_z(a, z_hi)
            if _segment_clear(mesh, a0, b1, clearance=1.8, skip_top=2.0, skip_bot=2.0):
                parts.append(_tapered_prism(a0, b1, brace_w, brace_w, brace_w, brace_w))
                n_diag += 1
            if _segment_clear(mesh, b0, a1, clearance=1.8, skip_top=2.0, skip_bot=2.0):
                parts.append(_tapered_prism(b0, a1, brace_w, brace_w, brace_w, brace_w))
                n_diag += 1
            z_lo = z_hi

        if parts:
            deg[a.index] += 1
            deg[b.index] += 1
            tp = TrussPlan(
                index=len(results) + 1,
                pillar_a=a.index,
                pillar_b=b.index,
                distance_mm=d_xy,
                has_bed_tie=has_tie,
                n_diagonals=n_diag,
            )
            results.append((tp, trimesh.util.concatenate(parts)))

    return results


# ---------- byte-preserving 3MF multi-volume injection ----------

def inject_support_volumes(src_3mf: Path, out_3mf: Path,
                           support_meshes_local: list[tuple[str, trimesh.Trimesh] | tuple[str, trimesh.Trimesh, int]],
                           extruder: int = 0) -> int:
    """Copy `src_3mf` to `out_3mf`, keeping every original vertex, triangle, and MMU paint attribute
    byte-for-byte intact, and append each `(name, mesh_local[, vol_extruder])` as a new editable
    `ModelPart` volume inside object 1.

    `extruder = 0` inherits the object's base extruder; `extruder >= 1` assigns a specific filament
    slot. Individual items may supply a 3rd tuple element `vol_extruder` to override `extruder`
    per support volume (e.g. matching the painted color each support touches).
    """
    with zipfile.ZipFile(src_3mf) as zin:
        names = set(zin.namelist())
        model = zin.read("3D/3dmodel.model")
        if model.count(b"<mesh>") != 1:
            raise ValueError(f"{src_3mf} holds {model.count(b'<mesh>')} meshes; expected 1 object")
        if "Metadata/Slic3r_PE_model.config" not in names:
            raise ValueError(f"{src_3mf} lacks Metadata/Slic3r_PE_model.config (save as PrusaSlicer 2.x 3MF first)")
        mcfg_bytes = zin.read("Metadata/Slic3r_PE_model.config")

        v_end = model.index(b"</vertices>")
        t_start = model.index(b"<triangles>")
        t_end = model.index(b"</triangles>", t_start)
        n_verts = model[:v_end].count(b"<vertex ")
        n_tris = model[t_start:t_end].count(b"<triangle ")

        extra_v_chunks: list[bytes] = []
        extra_t_chunks: list[bytes] = []
        vol_records: list[tuple[str, int, int, int]] = []
        v_off = n_verts
        t_off = n_tris

        for item in support_meshes_local:
            if len(item) == 3:
                name, sm, vol_ext = item
            else:
                name, sm = item
                vol_ext = extruder
            vs = sm.vertices
            fs = sm.faces + v_off
            extra_v_chunks.append(
                "\n".join(f'     <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in vs).encode()
            )
            extra_t_chunks.append(
                "\n".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in fs.tolist()).encode()
            )
            vol_records.append((name, t_off, t_off + len(fs) - 1, int(vol_ext)))
            v_off += len(vs)
            t_off += len(fs)

        new_model = (
            model[:v_end]
            + b"\n" + b"\n".join(extra_v_chunks) + b"\n    "
            + model[v_end:t_end]
            + b"\n" + b"\n".join(extra_t_chunks) + b"\n    "
            + model[t_end:]
        )

        root = ET.fromstring(mcfg_bytes.decode())
        obj = root.find("object")
        if obj is None:
            raise ValueError(f"{src_3mf} has no <object> in Slic3r_PE_model.config")
        for vname, lo, hi, vol_ext in vol_records:
            vol = ET.SubElement(obj, "volume", firstid=str(lo), lastid=str(hi))
            ET.SubElement(vol, "metadata", type="volume", key="name", value=vname)
            ET.SubElement(vol, "metadata", type="volume", key="volume_type", value="ModelPart")
            ET.SubElement(vol, "metadata", type="volume", key="extruder", value=str(vol_ext))
        new_mcfg = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")

        out_3mf.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_3mf, "w", zipfile.ZIP_DEFLATED) as zo:
            for it in zin.infolist():
                if it.filename == "3D/3dmodel.model":
                    data = new_model
                elif it.filename == "Metadata/Slic3r_PE_model.config":
                    data = new_mcfg
                elif it.filename == "Metadata/thumbnail.png":
                    continue
                else:
                    data = zin.read(it.filename)
                zo.writestr(it, data, compress_type=zipfile.ZIP_DEFLATED)

    return len(support_meshes_local)


def _measure_coverage(mesh: trimesh.Trimesh, ov_mask: np.ndarray,
                      fins: list[FinPlan], plans: list[StrutPlan],
                      radius_mm: float = 8.0) -> tuple[float, list[dict]]:
    """Measure % of exposed overhang area supported within `radius_mm` of any fin spine or pillar tip,
    and list any remaining uncovered overhang islands >= 25 mm²."""
    if not ov_mask.any():
        return 100.0, []
    from scipy.spatial import cKDTree
    sup_pts = []
    for fn in fins:
        sup_pts.extend(fn.spine)
    for pl in plans:
        sup_pts.append(pl.tip)
    if not sup_pts:
        return 0.0, []
    sup_arr = np.asarray(sup_pts, float)
    tree = cKDTree(sup_arr)

    ov_idx = np.flatnonzero(ov_mask)
    c = mesh.triangles_center[ov_idx]
    a = mesh.area_faces[ov_idx]
    d, _ = tree.query(c, k=1)
    cov_face = d <= radius_mm
    tot_area = float(a.sum())
    cov_pct = 100.0 * float(a[cov_face].sum()) / max(tot_area, 1e-9)

    groups, carea = _overhang_components(mesh, ov_mask)
    cov_by_global = np.zeros(len(mesh.faces), bool)
    cov_by_global[ov_idx] = cov_face
    uncovered = []
    for cid, f_list in groups.items():
        ar = float(carea[cid])
        if ar < 25.0:
            continue
        frac = float(mesh.area_faces[f_list][cov_by_global[f_list]].sum()) / max(ar, 1e-9)
        if frac < 0.40:
            pts = mesh.triangles_center[f_list]
            uncovered.append({
                "area_mm2": round(ar, 1),
                "covered_pct": round(100.0 * frac, 1),
                "center_mm": [round(float(x), 1) for x in pts.mean(0)],
                "z_range_mm": [round(float(pts[:, 2].min()), 1), round(float(pts[:, 2].max()), 1)],
            })
    uncovered.sort(key=lambda x: -x["area_mm2"])
    return round(cov_pct, 1), uncovered[:8]


def find_midair_islands(mesh: trimesh.Trimesh, spec: SupportSpec) -> list[dict]:
    """Detect true mid-air starting islands (features that begin printing completely disconnected
    from the layer below, like hanging fangs, mask tips, mouth teeth/lips, and dipping wing tips)
    by slicing 2D layer unions upward in Z.

    Handles multi-shell overlapping meshes accurately (any shell starting buried inside the body
    overlaps the previous slice's union and is automatically ignored) and ignores continuous
    sloping overhangs so PrusaSlicer auto-supports can handle those.

    Returns a list of dicts `{tip, z_birth, prominence_mm, area0_mm2, max_area_mm2}` sorted by
    priority (highest prominence & Z first).
    """
    from shapely.ops import unary_union

    z_max = float(mesh.bounds[1, 2])
    dz = max(0.25, float(spec.island_slice_dz))
    if z_max <= spec.min_height_mm + dz:
        return []

    heights = np.arange(dz * 0.5, z_max - dz * 0.5, dz)
    if len(heights) < 2:
        return []
    secs = mesh.section_multiplane(plane_origin=[0.0, 0.0, 0.0], plane_normal=[0.0, 0.0, 1.0], heights=heights)

    prev_union = None
    active: list[dict] = []
    finished: list[dict] = []

    for h, sec in zip(heights, secs):
        if sec is None:
            prev_union = None
            continue
        polys = [
            (poly.buffer(0) if not poly.is_valid else poly)
            for poly in sec.polygons_full
            if poly.area >= 0.04
        ]
        cur_union = unary_union(polys) if polys else None
        if cur_union is None or cur_union.is_empty:
            prev_union = None
            continue
        geoms = list(cur_union.geoms) if hasattr(cur_union, "geoms") else [cur_union]

        if prev_union is not None:
            prev_buf = prev_union.buffer(0.15)
            still: list[dict] = []
            for isl in active:
                hit_g = [g for g in geoms if g.intersects(isl["poly"].buffer(0.2))]
                if not hit_g:
                    isl["merged_z"] = float(h)
                    finished.append(isl)
                    continue
                g_big = max(hit_g, key=lambda x: x.area)
                if g_big.area > isl["max_area"] * 2.5 + 15.0 and not isl["poly"].buffer(0.2).contains(g_big):
                    other_prev = prev_union.difference(isl["poly"].buffer(0.6))
                    if not other_prev.is_empty and g_big.intersects(other_prev.buffer(0.15)):
                        isl["merged_z"] = float(h)
                        finished.append(isl)
                        continue
                isl["poly"] = g_big
                isl["max_area"] = max(isl["max_area"], float(g_big.area))
                still.append(isl)
            active = still

            if h >= spec.min_height_mm:
                for g in geoms:
                    if g.area >= 0.08 and not g.intersects(prev_buf):
                        cp = g.representative_point()
                        active.append({
                            "birth_z": float(h),
                            "cx": float(cp.x),
                            "cy": float(cp.y),
                            "area0": float(g.area),
                            "max_area": float(g.area),
                            "poly": g,
                            "merged_z": z_max,
                        })
        prev_union = cur_union

    all_isl = finished + active
    results: list[dict] = []
    for x in all_isl:
        prom = float(x["merged_z"] - x["birth_z"])
        if prom < spec.island_min_prominence and x["area0"] < spec.island_min_area_mm2:
            continue
        # Snap exact bottom surface Z via short upward ray-cast from just below the birth slice
        ro = np.array([x["cx"], x["cy"], max(0.2, x["birth_z"] - max(1.2, 2.5 * dz))])
        loc, ri, _ = mesh.ray.intersects_location([ro], [[0.0, 0.0, 1.0]], multiple_hits=False)
        z_exact = float(loc[0, 2]) if (len(ri) and abs(float(loc[0, 2]) - x["birth_z"]) <= max(1.5, 3.0 * dz)) else x["birth_z"]
        if z_exact < spec.min_height_mm:
            continue
        results.append({
            "tip": np.array([x["cx"], x["cy"], z_exact], dtype=float),
            "z_birth": z_exact,
            "prominence_mm": prom,
            "area0_mm2": float(x["area0"]),
            "max_area_mm2": float(x["max_area"]),
        })

    # Prioritize prominent & elevated mid-air islands; deduplicate very close points (<= 4.5 mm)
    results.sort(key=lambda r: (-(min(r["prominence_mm"], 25.0) + 0.15 * r["area0_mm2"]), -r["z_birth"]))
    dedup: list[dict] = []
    min_sep = min(spec.spacing_mm * 0.5, 4.5)
    for r in results:
        if all(np.linalg.norm(r["tip"] - q["tip"]) >= min_sep for q in dedup):
            dedup.append(r)
    return dedup


def _auto_plan_pillars(mesh: trimesh.Trimesh, spec: SupportSpec,
                       ov_mask: np.ndarray, fins: list[FinPlan],
                       existing: list[StrutPlan]) -> list[StrutPlan]:
    """Plan and route FDM/pin pillars with live `route_strut` verification and area-weighted
    priority so large elevated overhangs (wings above paws, mouth palates, chests, shoulders)
    are fully covered before small bumps or low bed-adjacent ankle tufts consume the budget."""
    plans = list(existing)
    if len(plans) >= spec.max_struts:
        return plans

    c = mesh.triangles_center
    n = mesh.face_normals
    a = mesh.area_faces
    nf = len(mesh.faces)
    tip_min_sep = min(spec.spacing_mm * 0.65, 6.0)

    def _is_covered(pt: np.ndarray, sep: float) -> bool:
        if fins and _covered_by_fins(pt, fins):
            return True
        return any(np.linalg.norm(pt - np.asarray(pl.tip)) < sep for pl in plans)

    # Build uncovered overhang islands ranked by uncovered area * elevation priority
    major_comps: list[tuple[float, np.ndarray]] = []
    minor_comps: list[tuple[float, np.ndarray]] = []
    if ov_mask.any():
        groups, carea = _overhang_components(mesh, ov_mask)
        adj_all = mesh.face_adjacency
        min_nb_z = np.full(nf, np.inf)
        np.minimum.at(min_nb_z, adj_all[:, 0], c[adj_all[:, 1], 2])
        np.minimum.at(min_nb_z, adj_all[:, 1], c[adj_all[:, 0], 2])
        is_local_min = ov_mask & (c[:, 2] <= min_nb_z + 0.05)

        for cid, f_list in groups.items():
            ar = float(carea[cid])
            has_min = bool(is_local_min[f_list].any())
            if ar < spec.min_island_mm2 and not (has_min and ar >= 0.4):
                continue
            # Filter to faces not already covered by a contour fin
            if fins:
                keep_f = np.array([not _covered_by_fins(c[fi], fins) for fi in f_list], dtype=bool)
                f_uncov = f_list[keep_f]
                if not len(f_uncov):
                    continue
            else:
                f_uncov = f_list
            uncov_ar = float(a[f_uncov].sum())
            if uncov_ar < spec.min_island_mm2 and not (has_min and uncov_ar >= 0.4):
                continue
            # Order faces lowest-Z first so hanging ridges/lips get supported first
            f_ord = f_uncov[np.argsort(c[f_uncov, 2])]
            z_med = float(np.median(c[f_uncov, 2]))
            steep_score = float((a[f_uncov] * np.abs(n[f_uncov, 2])).sum())
            elev_mult = 2.5 if z_med >= 12.0 else 0.5
            priority = steep_score * elev_mult * (1.8 if has_min else 1.0)
            if uncov_ar >= 25.0 and z_med >= 12.0:
                major_comps.append((priority, f_ord))
            else:
                minor_comps.append((priority, f_ord))
        major_comps.sort(key=lambda x: -x[0])
        minor_comps.sort(key=lambda x: -x[0])

    major_cursors = [0] * len(major_comps)
    minor_cursors = [0] * len(minor_comps)

    def _fill_comps(comps: list[tuple[float, np.ndarray]], cursors: list[int],
                    max_rounds: int | None = None) -> None:
        if not comps:
            return
        rnd = 0
        while len(plans) < spec.max_struts:
            if max_rounds is not None and rnd >= max_rounds:
                break
            added_any = False
            for ci, (_, f_ord) in enumerate(comps):
                if len(plans) >= spec.max_struts:
                    break
                cur = cursors[ci]
                tries = 0
                while cur < len(f_ord) and tries < 6:
                    pt = c[f_ord[cur]]
                    cur += 1
                    if _is_covered(pt, spec.spacing_mm):
                        continue
                    tries += 1
                    plan = route_strut(mesh, pt, spec, index=len(plans) + 1)
                    if plan is not None:
                        plans.append(plan)
                        added_any = True
                        break
                cursors[ci] = cur
            if not added_any:
                break
            rnd += 1

    # Stage A1: first round on every elevated overhang island >= 25 mm² (wings, palate, chest, mask horns)
    _fill_comps(major_comps, major_cursors, max_rounds=1)

    # Stage B: elevated sharp hanging tips (fangs, wing spikes, mask points, claws)
    all_tips = _hanging_vertex_tips(mesh, spec)
    elev_z = max(spec.min_height_mm, 12.0)
    for pt in all_tips:
        if len(plans) >= spec.max_struts:
            break
        if pt[2] < elev_z:
            continue
        if _is_covered(pt, tip_min_sep):
            continue
        plan = route_strut(mesh, pt, spec, index=len(plans) + 1)
        if plan is not None:
            plans.append(plan)

    # Stage A2: fill remaining spans across major elevated islands (mid-wings above paws, palate, belly)
    _fill_comps(major_comps, major_cursors)

    # Stage C: smaller overhang islands
    _fill_comps(minor_comps, minor_cursors)

    # Stage D: low bed-adjacent hanging tips (ankle tufts) only if budget remains
    for pt in all_tips:
        if len(plans) >= spec.max_struts:
            break
        if pt[2] >= elev_z:
            continue
        if _is_covered(pt, tip_min_sep):
            continue
        plan = route_strut(mesh, pt, spec, index=len(plans) + 1)
        if plan is not None:
            plans.append(plan)

    return plans


# ---------- high-level entry point ----------

def add_supports_to_3mf(src_3mf: Path, out_3mf: Path, spec: SupportSpec | None = None,
                        at_points: list[list[float]] | None = None,
                        explicit_struts: list[tuple[list[float], list[float]]] | None = None,
                        auto: bool = False, slot: int | None = None) -> dict:
    """Plan, build, and inject modeled breakaway supports into `src_3mf` -> `out_3mf`.

    - `at_points`: list of `[x, y, z]` overhang points (bed mm) to route down automatically.
    - `explicit_struts`: list of `([x0, y0, z0], [x1, y1, z1])` explicit start->end beams (bed mm).
    - `auto`: also auto-detect hanging tips, elongated ridges (FDM fins), and overhang islands.
    - `slot`: extruder for support volumes:
      - `None` (default): automatically match each support volume to the painted color it touches
        (cross-color trusses inherit the object base extruder).
      - `0`: inherit the object base extruder for all supports.
      - `1..N`: force all supports onto that specific toolhead (e.g. a dedicated PETG spool).
    """
    spec = spec or SupportSpec()
    bed_mesh, M, t, origin, base, face_codes, face_base = _bed_frame_mesh_with_codes(src_3mf)
    layer_h = _read_3mf_layer_height(src_3mf)
    eff_z_gap = resolve_z_gap(spec, layer_height=layer_h)
    M_inv = np.linalg.inv(M)
    det_neg = float(np.linalg.det(M)) < 0

    plans: list[StrutPlan] = []
    fins: list[FinPlan] = []
    trusses: list[tuple[TrussPlan, trimesh.Trimesh]] = []
    ov_mask = _unburied_overhang_mask(bed_mesh, spec)

    # 1. Explicit --at targets always get routed first
    for pt in (at_points or []):
        plan = route_strut(bed_mesh, np.asarray(pt, float), spec, index=len(plans) + 1)
        if plan is not None:
            plans.append(plan)

    # 2. Auto-detection: either true mid-air starting islands only, or full ridge fins + overhang pillars
    if auto or (not at_points and not explicit_struts):
        if spec.islands_only:
            islands = find_midair_islands(bed_mesh, spec)
            for isl in islands:
                if len(plans) >= spec.max_struts:
                    break
                pt = isl["tip"]
                if any(np.linalg.norm(pt - np.asarray(pl.tip)) < min(spec.spacing_mm * 0.5, 4.5) for pl in plans):
                    continue
                plan = route_strut(bed_mesh, pt, spec, index=len(plans) + 1)
                if plan is not None:
                    plans.append(plan)
        else:
            if spec.style == "fdm" and spec.use_fins:
                fins = find_ridge_fins(bed_mesh, spec, ov_mask=ov_mask)
            plans = _auto_plan_pillars(bed_mesh, spec, ov_mask=ov_mask, fins=fins, existing=plans)

    # 3. Explicit --strut beams
    for p0_l, p1_l in explicit_struts or []:
        p0, p1 = np.asarray(p0_l, float), np.asarray(p1_l, float)
        if p1[2] > p0[2]:
            p0, p1 = p1, p0
        vec = p1 - p0
        L = float(np.linalg.norm(vec))
        horiz = float(np.hypot(vec[0], vec[1]))
        lean = math.degrees(math.atan2(horiz, max(abs(vec[2]), 1e-6)))
        plans.append(StrutPlan(
            index=len(plans) + 1,
            kind="explicit",
            tip=p0.tolist(),
            waypoints=[p0.tolist(), p1.tolist()],
            base_on_bed=(p1[2] <= 0.2),
            length_mm=L,
            max_lean_deg=lean,
        ))

    if not plans and not fins:
        return {"struts": [], "fins": [], "trusses": [], "count": 0,
                "out_3mf": None, "bed_mesh": bed_mesh, "strut_meshes_bed": []}

    # 4. Cross-bracing X-trusses & bed tie-bars between nearby tall pillars (FDM mode)
    if spec.style == "fdm" and spec.use_braces and len(plans) >= 2:
        trusses = plan_and_build_trusses(bed_mesh, plans, spec)

    def _to_local(sm_bed: trimesh.Trimesh) -> trimesh.Trimesh:
        v_loc = (sm_bed.vertices + origin - t) @ M_inv
        sm_loc = trimesh.Trimesh(v_loc, sm_bed.faces.copy(), process=False)
        if det_neg:
            sm_loc.invert()
        return sm_loc

    from scipy.spatial import cKDTree
    match_color = slot is None
    face_tree = cKDTree(bed_mesh.triangles_center) if (match_color and len(bed_mesh.faces)) else None
    fixed_ext = 0 if slot is None else int(slot)

    bed_meshes: list[trimesh.Trimesh] = []
    local_vols: list[tuple[str, trimesh.Trimesh, int]] = []
    fin_dicts: list[dict] = []
    strut_dicts: list[dict] = []
    truss_dicts: list[dict] = []
    pillar_slots: dict[int, int] = {}

    for fn in fins:
        fm_bed = build_fin_mesh(fn, spec, z_gap=eff_z_gap, mesh=bed_mesh)
        bed_meshes.append(fm_bed)
        v_ext = (
            sample_paint_slot(bed_mesh, face_codes, face_base, fn.spine, tree=face_tree, default_slot=base)
            if match_color else fixed_ext
        )
        local_vols.append((f"modeled support fin {fn.index} (fdm-fin)", _to_local(fm_bed), v_ext))
        fd = fn.to_dict()
        fd["extruder"] = v_ext if v_ext > 0 else base
        fin_dicts.append(fd)

    for pl in plans:
        sm_bed = build_strut_mesh(pl, spec, z_gap=eff_z_gap, mesh=bed_mesh)
        bed_meshes.append(sm_bed)
        v_ext = (
            sample_paint_slot(bed_mesh, face_codes, face_base, [pl.tip], tree=face_tree, default_slot=base)
            if match_color else fixed_ext
        )
        pillar_slots[pl.index] = v_ext if v_ext > 0 else base
        tag = f"fdm-{pl.kind}" if spec.style == "fdm" else pl.kind
        local_vols.append((f"modeled support {pl.index} ({tag})", _to_local(sm_bed), v_ext))
        sd = pl.to_dict()
        sd["extruder"] = pillar_slots[pl.index]
        strut_dicts.append(sd)

    for tp, tm_bed in trusses:
        bed_meshes.append(tm_bed)
        if match_color:
            sa = pillar_slots.get(tp.pillar_a, base)
            sb = pillar_slots.get(tp.pillar_b, base)
            # Same-color truss matches its pillars; cross-color truss uses the object base extruder
            v_ext = sa if sa == sb else 0
        else:
            v_ext = fixed_ext
        local_vols.append((f"modeled support truss {tp.pillar_a}-{tp.pillar_b} (fdm-truss)", _to_local(tm_bed), v_ext))
        td = tp.to_dict()
        td["extruder"] = v_ext if v_ext > 0 else base
        truss_dicts.append(td)

    cov_pct, uncovered = _measure_coverage(bed_mesh, ov_mask, fins, plans,
                                           radius_mm=max(7.5, spec.spacing_mm * 0.75))
    inject_support_volumes(src_3mf, out_3mf, local_vols, extruder=fixed_ext)
    return {
        "source": str(src_3mf.resolve()),
        "out_3mf": str(out_3mf.resolve()),
        "style": spec.style,
        "contact": spec.contact,
        "z_gap_mm": round(eff_z_gap, 3),
        "layer_height_mm": layer_h,
        "overhang_coverage_pct": cov_pct,
        "uncovered_islands": uncovered,
        "count": len(local_vols),
        "pillar_count": len(plans),
        "fin_count": len(fins),
        "truss_count": len(trusses),
        "match_color": match_color,
        "extruder": "matched" if match_color else (slot if slot > 0 else base),
        "spec": asdict(spec),
        "fins": fin_dicts,
        "struts": strut_dicts,
        "trusses": truss_dicts,
        "bed_mesh": bed_mesh,
        "strut_meshes_bed": bed_meshes,
    }
