"""Split a region of the surface into patches along texture edges, creases and enclosure changes.

The computer finds the boundaries from the data; Claude (or the user) names the patches
("upper teeth", "lower lip") and a parts file maps names to filaments. This replaces
coordinate-guessing edits for features whose boundaries don't line up with any single rule.

Algorithm: graph-based segmentation (Felzenszwalb & Huttenlocher 2004) on the face-adjacency
graph. Edge weight between neighboring faces =
    texture color difference (dE)
  + crease_w * (1 - cos angle between normals) * 100
  + open_w * |openness difference| * 100
Components merge while the joining edge is cheaper than their internal variation plus
k / max(area, a0), so small regions merge easily and large uniform regions stop at real edges.
The a0 floor matters with fine meshes: without it a newborn 0.02 mm² patch has a huge allowance
and thin features (a teeth band next to a lip) get swallowed before they can form. Patches smaller
than min_area are then merged into their cheapest neighbor.

Patch ids are deterministic for the same mesh, texture and parameters, so a parts file can refer
to them by number and be re-applied on every `prepare` run.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import trimesh


@dataclass
class SegmentSpec:
    center: list
    radius: float
    k: float = 1.5
    min_area: float = 0.15
    a0: float = 0.5          # area floor in k / max(area, a0): tiny patches can't swallow strong edges
    crease_w: float = 1.0
    open_w: float = 0.4

    @classmethod
    def from_dict(cls, d: dict) -> "SegmentSpec":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


class _DSU:
    def __init__(self, n: int, area: np.ndarray):
        self.p = np.arange(n)
        self.area = area.astype(float).copy()
        self.internal = np.zeros(n)

    def find(self, a: int) -> int:
        p = self.p
        root = a
        while p[root] != root:
            root = p[root]
        while p[a] != root:
            p[a], a = root, p[a]
        return root

    def union(self, a: int, b: int, w: float) -> int:
        if self.area[a] < self.area[b]:
            a, b = b, a
        self.p[b] = a
        self.area[a] += self.area[b]
        self.internal[a] = max(self.internal[a], self.internal[b], w)
        return a


def segment(mesh: trimesh.Trimesh, true_lab: np.ndarray, openness: np.ndarray | None,
            spec: SegmentSpec) -> np.ndarray:
    """Return a patch id per face (1..N inside the region, 0 outside)."""
    # Use exactly the precision stored in a job's state.npz, so `segment` (reading the state) and
    # `prepare` (computing fresh) produce identical patches and ids.
    true_lab = true_lab.astype(np.float32).astype(float)
    openness = None if openness is None else openness.astype(np.float32).astype(float)
    c = mesh.triangles_center
    roi = np.linalg.norm(c - np.asarray(spec.center, float), axis=1) <= spec.radius
    idx = np.where(roi)[0]
    local = -np.ones(len(c), int)
    local[idx] = np.arange(len(idx))

    adj = mesh.face_adjacency
    adj = adj[roi[adj[:, 0]] & roi[adj[:, 1]]]
    i, j = adj[:, 0], adj[:, 1]
    n = mesh.face_normals
    w = np.linalg.norm(true_lab[i] - true_lab[j], axis=1)
    cos_ang = np.clip(np.einsum("ij,ij->i", n[i], n[j]), -1.0, 1.0)
    w += spec.crease_w * (1.0 - cos_ang) * 100
    if openness is not None:
        w += spec.open_w * np.abs(openness[i] - openness[j]) * 100
    order = np.argsort(w, kind="stable")
    li, lj, w = local[i][order], local[j][order], w[order]

    area = mesh.area_faces[idx]
    dsu = _DSU(len(idx), area)
    for a, b, wt in zip(li.tolist(), lj.tolist(), w.tolist()):
        ra, rb = dsu.find(a), dsu.find(b)
        if ra == rb:
            continue
        ta = dsu.internal[ra] + spec.k / max(dsu.area[ra], spec.a0)
        tb = dsu.internal[rb] + spec.k / max(dsu.area[rb], spec.a0)
        if wt <= min(ta, tb):
            dsu.union(ra, rb, wt)
    # Merge patches below min_area into their cheapest neighbor (edges are already sorted).
    for _ in range(3):
        merged = False
        for a, b, wt in zip(li.tolist(), lj.tolist(), w.tolist()):
            ra, rb = dsu.find(a), dsu.find(b)
            if ra != rb and (dsu.area[ra] < spec.min_area or dsu.area[rb] < spec.min_area):
                dsu.union(ra, rb, wt)
                merged = True
        if not merged:
            break

    roots = np.array([dsu.find(a) for a in range(len(idx))])
    uniq, inv = np.unique(roots, return_inverse=True)
    # Deterministic, readable numbering: top to bottom, then left to right (by area-weighted centroid).
    cent = np.zeros((len(uniq), 3))
    tot = np.maximum(np.bincount(inv, weights=area), 1e-12)
    for d in range(3):
        cent[:, d] = np.bincount(inv, weights=area * c[idx, d]) / tot
    rank = np.lexsort((cent[:, 0].round(1), -cent[:, 2].round(1)))
    new_id = np.empty(len(uniq), int)
    new_id[rank] = np.arange(1, len(uniq) + 1)
    out = np.zeros(len(c), int)
    out[idx] = new_id[inv]
    return out


def signature(patches: np.ndarray) -> str:
    """Short fingerprint of a segmentation; a parts file stores it to detect drifted patch ids."""
    import hashlib
    return hashlib.sha1(patches.astype(np.int32).tobytes()).hexdigest()[:12]


def patch_table(mesh: trimesh.Trimesh, patches: np.ndarray, true_lab: np.ndarray, openness: np.ndarray | None,
                face_slot: np.ndarray, slot_names: dict[int, str]) -> list[dict]:
    from .details import lab_to_srgb8
    rows = []
    c, n, a = mesh.triangles_center, mesh.face_normals, mesh.area_faces
    for pid in np.unique(patches[patches > 0]):
        m = patches == pid
        asum = max(float(a[m].sum()), 1e-12)
        aw = a[m] / asum
        lab = (true_lab[m] * aw[:, None]).sum(0)
        rgb = lab_to_srgb8(lab[None])[0]
        slots, inv = np.unique(face_slot[m], return_inverse=True)
        share = np.bincount(inv, weights=a[m]) / asum
        nrm = (n[m] * aw[:, None]).sum(0)
        rows.append({
            "id": int(pid), "area_mm2": round(float(a[m].sum()), 2),
            "texture": "#" + "".join(f"{v:02X}" for v in rgb),
            "now": ", ".join(f"{slot_names.get(int(s), s)} {100 * sh:.0f}%" for s, sh in
                             sorted(zip(slots, share), key=lambda t: -t[1]) if sh >= 0.05),
            "center_mm": [round(float(v), 1) for v in (c[m] * aw[:, None]).sum(0)],
            "normal": [round(float(v), 2) for v in nrm / max(np.linalg.norm(nrm), 1e-9)],
            "openness": round(float(np.median(openness[m])), 2) if openness is not None else None,
        })
    return rows


def _region_adjacency(mesh: trimesh.Trimesh, mask: np.ndarray):
    from scipy import sparse
    adj = mesh.face_adjacency
    e = adj[mask[adj[:, 0]] & mask[adj[:, 1]]]
    n = len(mesh.faces)
    return e, sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                                shape=(n, n)).tocsr()


def smoothed_field(mesh: trimesh.Trimesh, field: np.ndarray, region: np.ndarray, iterations: int) -> np.ndarray:
    """Area-weighted average of a per-face field with its neighbors inside `region`. Level sets of
    the result are smooth curves that do not warp with local triangulation density."""
    from scipy import sparse
    _, A = _region_adjacency(mesh, region)
    A = A + sparse.identity(len(field), format="csr")
    W = A @ sparse.diags(mesh.area_faces)
    deg = np.maximum(np.asarray(W.sum(1)).ravel(), 1e-12)
    s = field.astype(np.float32).astype(float)
    for _ in range(iterations):
        s = np.where(region, (W @ s) / deg, s)
    return s


def _largest_component(mesh: trimesh.Trimesh, mask: np.ndarray) -> np.ndarray:
    from scipy.sparse.csgraph import connected_components
    _, A = _region_adjacency(mesh, mask)
    _, comp = connected_components(A, directed=False)
    if not mask.any():
        return mask
    best = np.bincount(comp[mask], weights=mesh.area_faces[mask]).argmax()
    return mask & (comp == best)


def concave_fold_edges(mesh: trimesh.Trimesh, min_deg: float) -> np.ndarray:
    """Boolean per face-adjacency edge: a concave fold sharper than min_deg (a crease)."""
    return (~mesh.face_adjacency_convex) & (np.degrees(mesh.face_adjacency_angles) > min_deg)


def _band(mesh: trimesh.Trimesh, inside: np.ndarray, edge_of: np.ndarray, width: float,
          barrier_deg: float | None = None) -> np.ndarray:
    """Faces in `inside` within `width` mm (along the surface) of the boundary with `edge_of`.
    With barrier_deg, the band cannot cross concave folds sharper than that (e.g. a lip crease)."""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    adj = mesh.face_adjacency
    c = mesh.triangles_center
    touch = (inside[adj[:, 0]] & edge_of[adj[:, 1]]) | (inside[adj[:, 1]] & edge_of[adj[:, 0]])
    seeds = np.unique(np.where(inside[adj[touch, 0]], adj[touch, 0], adj[touch, 1]))
    if not len(seeds):
        return np.zeros(len(inside), bool)
    keep = inside[adj[:, 0]] & inside[adj[:, 1]]
    if barrier_deg is not None:
        keep &= ~concave_fold_edges(mesh, barrier_deg)
    e = adj[keep]
    w = np.linalg.norm(c[e[:, 0]] - c[e[:, 1]], axis=1)
    idx = np.where(inside)[0]
    loc = -np.ones(len(inside), int)
    loc[idx] = np.arange(len(idx))
    G = sparse.coo_matrix((np.r_[w, w], (np.r_[loc[e[:, 0]], loc[e[:, 1]]], np.r_[loc[e[:, 1]], loc[e[:, 0]]])),
                          shape=(len(idx), len(idx))).tocsr()
    d = dijkstra(G, indices=loc[seeds], min_only=True, limit=width)
    out = np.zeros(len(inside), bool)
    out[idx[np.isfinite(d)]] = True
    return out


def _dilate(mesh: trimesh.Trimesh, mask: np.ndarray, rings: int) -> np.ndarray:
    from scipy import sparse
    adj = mesh.face_adjacency
    n = len(mask)
    G = sparse.coo_matrix((np.ones(len(adj) * 2), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                          shape=(n, n)).tocsr()
    x = mask.copy()
    for _ in range(rings):
        x = x | ((G @ x.astype(np.int8)) > 0)
    return x


def _majority_smooth(mesh: trimesh.Trimesh, labels: np.ndarray, region: np.ndarray, iters: int,
                     only_colors: list[int] | None = None) -> np.ndarray:
    from scipy import sparse
    if only_colors:                            # vote only among these colors; others stay put
        region = region & np.isin(labels, only_colors)
    _, A = _region_adjacency(mesh, region)
    n = len(labels)
    A = A + sparse.identity(n, format="csr")
    uniq, inv = np.unique(labels, return_inverse=True)
    w = mesh.area_faces
    for _ in range(iters):
        onehot = sparse.csr_matrix((w, (np.arange(n), inv)), shape=(n, len(uniq)))
        votes = (A @ onehot).toarray()
        votes[np.arange(n), inv] += 0.5 * w
        inv = np.where(region, votes.argmax(1), inv)
    return uniq[inv]


def apply_parts(mesh: trimesh.Trimesh, face_slot: np.ndarray, patches: np.ndarray | None, parts: dict, resolve,
                openness: np.ndarray | None = None, expected_signature: str | None = None,
                select=None) -> tuple[np.ndarray, list[dict], dict[str, np.ndarray]]:
    """Apply named parts in order. Each part is selected by any combination of:
      patches: [ids]                     segmentation patches (needs the `segment` section)
      region: {...}                      a details.select region (sphere, box, view shape, enclosed, toward...)
      contour: {smooth: N, below|above: T, largest: bool}
                                         level set of the openness field smoothed N times inside `region`;
                                         gives crisp, continuous boundaries (lip edge of a mouth)
      band: {inside: <part>, from: <part>, width: mm}
                                         faces of part `inside` within `width` mm of its edge with part `from`
      not: [<part>, ...]                 exclude faces of earlier parts
      smooth: N                          after painting, majority-smooth all colors inside `region` N times
                                         (a part with no `to` only smooths; `colors:` limits the vote)
      close: {color, mm}                 fill gaps in `color` narrower than ~2*mm inside the region
      band.barrier_deg: D                the band cannot cross concave folds sharper than D degrees
      crease_extent: {region, min_deg, axis, margin, min_len}
                                         keep only the span along `axis` covered by fold chains at least
                                         min_len mm long (default 0.2; ignores stray folds)
      only / except: [slots]
    and painted `to` a slot. Later parts override earlier ones.
    """
    if patches is not None and expected_signature and signature(patches) != expected_signature:
        raise ValueError(f"segmentation signature {signature(patches)} != {expected_signature} in the parts file: "
                         "patch ids changed (different model, height, texture or settings). Re-run `segment` and rename.")
    out = face_slot.copy()
    masks: dict[str, np.ndarray] = {}
    log = []
    known = set() if patches is None else set(np.unique(patches[patches > 0]).tolist())
    smooth_cache: dict = {}
    for name, p in parts.items():
        m = np.ones(len(out), bool)
        if "patches" in p:
            if patches is None:
                raise ValueError(f"part {name!r} uses patches but the parts file has no segment section")
            ids = [int(i) for i in p["patches"]]
            missing = sorted(set(ids) - known)
            if missing:
                raise ValueError(f"part {name!r} refers to patches {missing} that don't exist; re-run `segment`")
            m &= np.isin(patches, ids)
        if "region" in p:
            m &= select(mesh, p["region"], openness)
        if "contour" in p:
            if openness is None:
                raise ValueError(f"part {name!r} uses a contour but there is no openness data")
            ct = p["contour"]
            key = (str(p.get("region")), int(ct.get("smooth", 60)))
            if key not in smooth_cache:
                reg = select(mesh, p["region"], openness) if "region" in p else np.ones(len(out), bool)
                smooth_cache[key] = smoothed_field(mesh, openness, reg, key[1])
            f = smooth_cache[key]
            if "below" in ct:
                m &= f < float(ct["below"])
            if "above" in ct:
                m &= f >= float(ct["above"])
            if ct.get("largest"):
                m = _largest_component(mesh, m)
        if "not" in p:  # exclude faces already claimed by earlier parts
            for other in p["not"]:
                m &= ~masks[other]
        if "band" in p:
            b = p["band"]
            m &= _band(mesh, masks[b["inside"]], masks[b["from"]], float(b["width"]), b.get("barrier_deg"))
        if "crease_extent" in p:
            # keep only the span (along an axis) where a concave fold exists inside a region,
            # so a feature bounded by a crease (a teeth row above the lip crease) ends where the crease ends
            ce = p["crease_extent"]
            reg = select(mesh, ce["region"], openness)
            adj = mesh.face_adjacency
            folds = concave_fold_edges(mesh, float(ce.get("min_deg", 25))) & reg[adj[:, 0]] & reg[adj[:, 1]]
            ax = "xyz".index(ce.get("axis", "x"))
            if folds.any():
                # use only real crease segments: chains of fold edges (connected through shared vertices)
                # at least min_len mm long; tiny stray folds nearby would otherwise stretch the extent
                from scipy import sparse
                from scipy.sparse.csgraph import connected_components
                ev = mesh.face_adjacency_edges[folds]
                nv = len(mesh.vertices)
                g = sparse.coo_matrix((np.ones(len(ev)), (ev[:, 0], ev[:, 1])), shape=(nv, nv))
                _, vcomp = connected_components(g, directed=False)
                ecomp = vcomp[ev[:, 0]]
                elen = np.linalg.norm(mesh.vertices[ev[:, 0]] - mesh.vertices[ev[:, 1]], axis=1)
                clen = np.bincount(ecomp, weights=elen)
                main = clen[ecomp] >= float(ce.get("min_len", 0.2))
                if not main.any():
                    main = ecomp == clen.argmax()
                pts = mesh.vertices[ev[main]].reshape(-1, 3)[:, ax]
                lo, hi = pts.min(), pts.max()
                mg = float(ce.get("margin", 0.0))
                v = mesh.triangles_center[:, ax]
                m &= (v >= lo - mg) & (v <= hi + mg)
            else:
                m &= False
        if "only" in p:
            m &= np.isin(out, [resolve(r).slot for r in p["only"]])
        if "except" in p:
            m &= ~np.isin(out, [resolve(r).slot for r in p["except"]])
        if "close" in p:
            # morphological closing of one color inside the region: grow it by ~mm, shrink it back.
            # Fills gaps narrower than ~2*mm (scalp between hair locks, notches in a ragged edge)
            # without reaching into wide areas of another color (the forehead).
            cl = p["close"]
            col = resolve(cl["color"]).slot
            adj = mesh.face_adjacency
            c_all = mesh.triangles_center
            step_med = float(np.median(np.linalg.norm(c_all[adj[:, 0]] - c_all[adj[:, 1]], axis=1)))
            rings = max(1, int(round(float(cl["mm"]) / max(step_med, 1e-6))))
            region_m = select(mesh, p["region"], openness) if "region" in p else np.ones(len(out), bool)
            have = out == col
            dilated = _dilate(mesh, have, rings)
            # On open meshes, seed erosion from open boundary faces that weren't in `have` so closing
            # doesn't degenerate into pure dilation along open edges.
            open_face = np.bincount(adj.ravel(), minlength=len(out)) < 3
            erode_seed = (~dilated) | (open_face & ~have)
            m &= ~_dilate(mesh, erode_seed, rings)
            m &= ~have & region_m
        masks[name] = m
        smooth_colors = [resolve(cc).slot for cc in p["colors"]] if p.get("colors") else None

        def _smooth_area():
            shape = {k: v for k, v in (p.get("region") or {}).items()
                     if k in ("box", "sphere", "view", "rect", "polygon", "depth", "min_facing", "outside")}
            area_m = select(mesh, shape, openness) if shape else m.copy()
            for other in p.get("not") or []:
                area_m &= ~masks[other]
            return area_m

        if "to" not in p:                      # smoothing-only part
            if p.get("smooth"):
                out = _majority_smooth(mesh, out, _smooth_area(), int(p["smooth"]), smooth_colors)
            log.append({"name": name, "faces": 0, "mm2": 0.0, "changed_faces": 0})
            continue
        slot = resolve(p["to"]).slot
        changed = m & (out != slot)
        out[m] = slot
        if p.get("smooth"):
            # majority-smooth colors inside the part's region shape (respecting `outside:` and `not:`),
            # to take the zigzag out of an edge drawn from a noisy field (raw openness)
            out = _majority_smooth(mesh, out, _smooth_area(), int(p["smooth"]), smooth_colors)
        log.append({"name": name, "faces": int(m.sum()), "mm2": round(float(mesh.area_faces[m].sum()), 2),
                    "changed_faces": int(changed.sum())})
    return out, log, masks
