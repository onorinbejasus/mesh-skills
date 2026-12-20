"""Automatic second pass: verify a painted job against written expectations and generic rules.

Renders show what Claude happens to look at; these checks measure every face. They run at the end
of `prepare` (when a parts or edits file is used) and via `indx_pipeline.py check JOB`.

Per-model expectations live in the parts file:

  checks:
    - name: lower teeth stay off the lip corners
      color: white
      zone: {box: {min: [1.7, -12.6, 174.6], max: [3, -10.8, 176.2]}}   # any details.select region
      max_mm2: 0.05
    - name: center of the lower teeth is all teeth
      color: white
      zone: {box: {min: [-1.0, -12.05, 174.95], max: [1.0, -11.5, 175.6]}, normal: {dir: [0, -1, 0], min: 0.5}}
      min_fraction: 0.9               # the opposite direction: catches gaps and notches
      max_gap_mm2: 0.03               # and no single pocket of another color bigger than this
    - name: lower teeth are one row
      part: lower teeth front          # a named part from this file
      pieces: 1                        # at most this many connected pieces >= min_piece_mm2
      min_piece_mm2: 0.05
    - name: no red on the outer lips
      color: red
      zone: {part: lips, open: 0.8}    # `part:` = faces of a named part, plus optional region keys
      max_mm2: 0.05

Generic checks (no setup) run inside every part's region:
  - islands: same-color pieces under min_island_mm2 (unprintable specks)
  - slivers: pieces thinner than the nozzle (2 * area / perimeter < sliver_mm)
  - straight cuts: color boundaries that run along a constant x, y or z plane over smooth,
    evenly textured surface. Real edges follow a texture change or a fold; a straight cut is
    almost always a region box edge showing on the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components


@dataclass
class Violation:
    check: str
    kind: str
    area_mm2: float
    center_mm: list
    detail: str
    faces: np.ndarray = field(repr=False, default=None)

    def to_dict(self) -> dict:
        return {"check": self.check, "kind": self.kind, "area_mm2": round(self.area_mm2, 3),
                "center_mm": [round(float(v), 2) for v in self.center_mm], "detail": self.detail}


def _components(mesh: trimesh.Trimesh, mask: np.ndarray) -> tuple[int, np.ndarray]:
    adj = mesh.face_adjacency
    e = adj[mask[adj[:, 0]] & mask[adj[:, 1]]]
    n = len(mask)
    g = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    k, comp = connected_components(g, directed=False)
    return k, np.where(mask, comp, -1)


def _clusters(mesh: trimesh.Trimesh, mask: np.ndarray, min_mm2: float = 0.0):
    if not mask.any():
        return
    _, comp = _components(mesh, mask)
    a = mesh.area_faces
    nz = np.flatnonzero(comp >= 0)
    if not len(nz):
        return
    cids = comp[nz]
    order = np.argsort(cids, kind="mergesort")
    nz_sorted = nz[order]
    cids_sorted = cids[order]
    uniq, starts = np.unique(cids_sorted, return_index=True)
    groups = np.split(nz_sorted, starts[1:])
    for f in groups:
        if a[f].sum() >= min_mm2:
            yield f


def _cluster_violation(mesh, faces, check, kind, detail) -> Violation:
    a = mesh.area_faces[faces]
    ctr = (mesh.triangles_center[faces] * a[:, None]).sum(0) / a.sum()
    return Violation(check, kind, float(a.sum()), ctr.tolist(), detail, faces)


def local_share(mesh: trimesh.Trimesh, labels: np.ndarray, region: np.ndarray, iters: int = 6) -> np.ndarray:
    """Per face: share of its surroundings (about iters face-rings, area-weighted) with the same color.
    Low values mark jags and wedges: thin tongues of one color poking into another."""
    adj = mesh.face_adjacency
    e = adj[region[adj[:, 0]] & region[adj[:, 1]]]
    n = len(labels)
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                          shape=(n, n)).tocsr() + sparse.identity(n, format="csr")
    deg = np.asarray(A @ mesh.area_faces).ravel()
    uniq, inv = np.unique(labels, return_inverse=True)
    P = sparse.csr_matrix((np.ones(n), (np.arange(n), inv)), shape=(n, len(uniq))).toarray().astype(np.float32)
    for _ in range(iters):
        P = np.asarray(A @ (P * mesh.area_faces[:, None])) / np.maximum(deg, 1e-12)[:, None]
    return P[np.arange(n), inv]


def run_checks(mesh: trimesh.Trimesh, labels: np.ndarray, true_lab: np.ndarray, openness: np.ndarray | None,
               masks: dict[str, np.ndarray], checks: list[dict], audit_region: np.ndarray, resolve, select,
               slot_names: dict[int, str], part_slots: dict[str, int] | None = None,
               min_island_mm2: float = 0.1, sliver_mm: float = 0.3,
               hand_painted: np.ndarray | None = None, shape_checks: bool = True) -> list[Violation]:
    """hand_painted: faces the user painted by hand (overrides). They are authoritative, so they are
    left out of every zone and generic check; the user decided those."""
    out: list[Violation] = []
    a = mesh.area_faces
    keep = np.ones(len(labels), bool)
    if hand_painted is not None and len(hand_painted):
        keep[hand_painted] = False

    def zone_mask(z: dict) -> np.ndarray:
        z = dict(z)
        m = keep.copy()
        if "part" in z:
            m &= masks[z.pop("part")]
        if z:
            m &= select(mesh, z, openness)
        return m

    # ---- per-model expectations ----
    for ck in checks:
        name = ck.get("name", "check")
        if "color" in ck and "max_mm2" in ck:
            slot = resolve(ck["color"]).slot
            m = zone_mask(ck.get("zone", {})) & (labels == slot)
            total = float(a[m].sum())
            if total > float(ck.get("max_mm2", 0.0)):
                clusters = sorted(_clusters(mesh, m, 0.01), key=lambda f: -a[f].sum())[:4]
                if not clusters:
                    clusters = [np.where(m)[0]]
                for f in clusters:
                    out.append(_cluster_violation(mesh, f, name, "color in zone",
                                                  f"{slot_names.get(slot, slot)} where it should not be "
                                                  f"({total:.2f} mm² total, allowed {ck.get('max_mm2', 0)})"))
        if "min_fraction" in ck or "max_gap_mm2" in ck:
            # the opposite direction: a zone that must BE this color (catches gaps and notches)
            if "color" not in ck:
                raise ValueError(f"check {name!r} with min_fraction/max_gap_mm2 requires 'color'")
            slot = resolve(ck["color"]).slot
            z = zone_mask(ck.get("zone", {}))
            have = float(a[z & (labels == slot)].sum())
            need = float(ck.get("min_fraction", 0)) * float(a[z].sum())
            if "max_gap_mm2" in ck:
                for f in _clusters(mesh, z & (labels != slot), 0.0):
                    if a[f].sum() > float(ck["max_gap_mm2"]):
                        out.append(_cluster_violation(mesh, f, name, "gap",
                                                      f"{a[f].sum():.2f} mm² pocket that is not "
                                                      f"{slot_names.get(slot, slot)} (allowed {ck['max_gap_mm2']})"))
            if a[z].sum() > 0 and have < need:
                gap_mask = z & (labels != slot)
                clusters = sorted(_clusters(mesh, gap_mask, 0.005), key=lambda f: -a[f].sum())[:4]
                if not clusters and gap_mask.any():
                    clusters = [np.where(gap_mask)[0]]
                for f in clusters:
                    out.append(_cluster_violation(mesh, f, name, "gap",
                                                  f"zone is {100 * have / a[z].sum():.0f}% {slot_names.get(slot, slot)}, "
                                                  f"expected >= {100 * float(ck['min_fraction']):.0f}%"))
        if "pieces" in ck:
            p_slot = (part_slots or {}).get(ck["part"], -1)
            m = masks[ck["part"]] & (labels == p_slot)
            pieces = [f for f in _clusters(mesh, m, float(ck.get("min_piece_mm2", 0.05))) if keep[f].all()]
            want_pieces = int(ck["pieces"])
            if len(pieces) > want_pieces:
                for f in sorted(pieces, key=lambda f: a[f].sum())[: len(pieces) - want_pieces]:
                    out.append(_cluster_violation(mesh, f, name, "extra piece",
                                                  f"{ck['part']} has {len(pieces)} pieces, expected {want_pieces}"))
            elif len(pieces) == 0 and want_pieces >= 1 and (masks[ck["part"]] & keep).any():
                pf = np.where(masks[ck["part"]] & keep)[0]
                out.append(_cluster_violation(mesh, pf, name, "missing piece",
                                              f"{ck['part']} has 0 pieces of expected color, expected {want_pieces}"))

    # ---- generic checks inside the audited region ----
    # Pieces are measured over all faces (excluding hand paint first would fragment ordinary areas into
    # fake specks); pieces that contain any hand-painted face are the user's and are skipped.
    reg = audit_region
    adj = mesh.face_adjacency
    el = np.linalg.norm(mesh.vertices[mesh.face_adjacency_edges[:, 0]] -
                        mesh.vertices[mesh.face_adjacency_edges[:, 1]], axis=1)
    for slot in np.unique(labels[reg]):
        m = reg & (labels == slot)
        _, comp = _components(mesh, m)
        nz = np.flatnonzero(comp >= 0)
        if not len(nz):
            continue
        cids_nz = comp[nz]
        n_comp = int(cids_nz.max()) + 1
        comp_area = np.bincount(cids_nz, weights=a[nz], minlength=n_comp)
        # perimeter = boundary edges of the piece (edges to faces of another piece/color)
        ca, cb = comp[adj[:, 0]], comp[adj[:, 1]]
        per = np.zeros(n_comp)
        ma = (ca >= 0) & (ca != cb)
        mb = (cb >= 0) & (ca != cb)
        np.add.at(per, ca[ma], el[ma])
        np.add.at(per, cb[mb], el[mb])
        # Pre-filter candidate components before touching face lists (O(F) total instead of O(C * F)).
        is_island = (comp_area >= 0.01) & (per > 0) & (comp_area < min_island_mm2)
        is_sliver = (comp_area >= 0.01) & (per > 0) & (~is_island) & (comp_area < 1.0) & \
                    (2.0 * comp_area / np.maximum(per, 1e-12) < sliver_mm)
        cand = is_island | is_sliver
        if not cand.any():
            continue
        # Reject any candidate component containing hand-painted faces in O(F)
        if not keep.all():
            hand_nz = nz[~keep[nz]]
            if len(hand_nz):
                cand[comp[hand_nz]] = False
        if not cand.any():
            continue
        sel_nz = nz[cand[cids_nz]]
        sel_cids = comp[sel_nz]
        order = np.argsort(sel_cids, kind="mergesort")
        sel_nz = sel_nz[order]
        sel_cids = sel_cids[order]
        u_cids, starts = np.unique(sel_cids, return_index=True)
        for cid, f in zip(u_cids, np.split(sel_nz, starts[1:])):
            ar = comp_area[cid]
            if is_island[cid]:
                out.append(_cluster_violation(mesh, f, "generic", "island",
                                              f"{slot_names.get(int(slot), slot)} speck of {ar:.2f} mm² (unprintable)"))
            else:
                out.append(_cluster_violation(mesh, f, "generic", "sliver",
                                              f"{slot_names.get(int(slot), slot)} sliver ~{2 * ar / per[cid]:.2f} mm wide"))

    if not shape_checks:
        return out
    # jagged edges: clusters of faces mostly surrounded by another color (peninsulas, wedges)
    share = local_share(mesh, labels, reg)
    jag = reg & keep & (share < 0.3)
    for f in _clusters(mesh, jag, 0.02):
        sl = int(np.bincount(labels[f]).argmax())
        out.append(_cluster_violation(mesh, f, "generic", "jagged edge",
                                      f"{slot_names.get(sl, sl)} jag or wedge into another color "
                                      f"({a[f].sum():.2f} mm², <30% of its surroundings share its color)"))

    # straight cuts: boundary edges with low texture contrast and no fold, lying on an axis plane
    i, j = adj[:, 0], adj[:, 1]
    bnd_idx = np.flatnonzero(reg[i] & reg[j] & keep[i] & keep[j] & (labels[i] != labels[j]))
    if len(bnd_idx):
        bi, bj = i[bnd_idx], j[bnd_idx]
        dE = np.linalg.norm(true_lab[bi] - true_lab[bj], axis=1)
        fold = np.degrees(mesh.face_adjacency_angles[bnd_idx])
        unexp = (dE < 12) & (fold < 20)
        if unexp.any():
            ui, uj = bi[unexp], bj[unexp]
            ev = mesh.vertices[mesh.face_adjacency_edges[bnd_idx[unexp]]]    # (U,2,3)
            mid = ev.mean(1)
            for axis in range(3):
                # an edge lies in an axis plane when both of its endpoints share that coordinate
                flat = np.abs(ev[:, 0, axis] - ev[:, 1, axis]) < 0.02
                if flat.sum() < 4:
                    continue
                flat_idx = np.flatnonzero(flat)
                vals = np.round(mid[flat_idx, axis] / 0.05) * 0.05
                for v in np.unique(vals):
                    sel = flat_idx[vals == v]
                    length = float(np.linalg.norm(ev[sel, 0] - ev[sel, 1], axis=1).sum())
                    if length >= 0.5:
                        faces = np.unique(np.r_[ui[sel], uj[sel]])
                        vio = _cluster_violation(mesh, faces, "generic", "straight cut",
                                                 f"{length:.2f} mm color edge along {'xyz'[axis]} = {v:.2f} with no "
                                                 f"texture change or fold (a region box edge?)")
                        vio.area_mm2 = length  # report length for this kind
                        out.append(vio)
    return out


FAILURE_KINDS = {"color in zone", "extra piece", "missing piece", "gap", "feature shrank"}   # must pass
# generic kinds (island, sliver, straight cut) are warnings: worth a look, not a gate


def feature_regressions(mesh: trimesh.Trimesh, labels: np.ndarray, record: dict, names: dict | None = None,
                        hand_painted: np.ndarray | None = None, max_loss: float = 0.15,
                        min_mm2: float = 0.3) -> list[Violation]:
    """A later stage (speck merge, a model-wide cleanup, projection onto a print mesh) must not undo a painted
    feature: v7's crease-aware cleanup erased most of Trails' teeth and nobody noticed for a version.
    record = outline.feature_record(...) taken right after the feature was painted. Per feature and color,
    fail when the faces painted that color lost more than max(min_mm2, max_loss x its area). The user's hand
    paint is exempt (their edits are authoritative)."""
    names = names or {}
    keep = np.ones(len(labels), bool)
    if hand_painted is not None and len(hand_painted):
        keep[hand_painted] = False
    A = mesh.area_faces
    out = []
    for fname, r in record.items():
        faces, slots = np.asarray(r["faces"]), np.asarray(r["slots"])
        k = keep[faces]
        faces, slots = faces[k], slots[k]
        for s in np.unique(slots):
            had = faces[slots == s]
            lost = had[labels[had] != s]
            before, gone = float(A[had].sum()), float(A[lost].sum())
            if gone > max(min_mm2, max_loss * before):
                out.append(_cluster_violation(mesh, lost, f"{fname} keeps its {names.get(int(s), f'T{int(s)}')}",
                                              "feature shrank", f"lost {gone:.2f} of {before:.2f} mm²"))
    return out


def is_failure(v: Violation) -> bool:
    return v.kind in FAILURE_KINDS


def ordered(violations: list[Violation]) -> list[Violation]:
    """Failures first (largest first), then warnings."""
    return sorted(violations, key=lambda v: (not is_failure(v), -v.area_mm2))


def summarize(violations: list[Violation], checked_faces: int | None = None) -> str:
    fails = [v for v in violations if is_failure(v)]
    warns = [v for v in violations if not is_failure(v)]
    if not violations:
        if checked_faces == 0:
            return "SKIPPED: 0 faces checked (all audited faces overridden by hand paint)"
        return "PASS: all checks passed, no warnings"
    head = f"FAIL: {len(fails)} failed" if fails else "PASS"
    by: dict[str, int] = {}
    for v in warns:
        by[v.kind] = by.get(v.kind, 0) + 1
    tail = ", ".join(f"{n} {k}{'s' if n > 1 else ''}" for k, n in by.items())
    return head + (f" ({tail} as warnings)" if tail else "")
