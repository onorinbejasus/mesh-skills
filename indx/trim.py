"""Keep only the part of a saved project above a height, for a short test print (e.g. a head).

Works on the 3MF bytes: every triangle above the cut keeps its exact attributes (MMU paint with brush
detail, painted supports, seams); triangles the plane crosses are split and take their parent's main
color; the cut is capped flat. Other volumes (pin holes, modifiers) are kept if they lie above the cut.
Height ranges move down with the model. PrusaSlicer's own `--cut` drops the paint, and the CLI puts a
sunk object back on the bed, so neither works for this.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from indx import cut as CUT
from indx.threemf import mmu_code
from indx.userpaint import decode

_V = re.compile(rb'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"\s*/>')
_T = re.compile(rb'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"([^/]*)/>')
_SEG = re.compile(rb'slic3rpe:mmu_segmentation="([0-9A-Fa-f]*)"')


def keep_above(entries: dict[str, bytes], z_print: float, log=print) -> dict[str, bytes]:
    model = entries["3D/3dmodel.model"]
    if len(re.findall(rb"<object ", model)) != 1:
        raise SystemExit("--keep-above works on a project with one object")
    item = re.search(rb'<item [^>]*transform="([^"]+)"', model)
    t = [float(x) for x in item.group(1).split()] if item else [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    if abs(t[6]) > 1e-3 or abs(t[7]) > 1e-3 or abs(t[2]) > 1e-3 or abs(t[5]) > 1e-3:
        raise SystemExit("--keep-above requires an upright object (no X/Y tilt in the build transform)")
    sz = float(np.linalg.norm(t[6:9]))                      # z scale of the build item
    cfg = entries["Metadata/Slic3r_PE_model.config"].decode()
    root = ET.fromstring(cfg)
    obj = root.find("object")
    base = int(next((m.get("value") for m in obj.findall("metadata") if m.get("key") == "extruder"), "1") or 1) or 1
    vols = obj.findall("volume")
    kinds = [next((m.get("value") for m in v.findall("metadata") if m.get("key") == "volume_type"), "ModelPart")
             for v in vols]
    if kinds[0] != "ModelPart" or kinds[1:].count("ModelPart"):
        raise SystemExit("--keep-above expects one model part (plus pin holes or modifiers)")

    V = np.array(_V.findall(model), float)
    tris = _T.findall(model)
    F = np.array([(int(a), int(b), int(c)) for a, b, c, _ in tris])
    rest = [r for *_, r in tris]
    lo, hi = int(vols[0].get("firstid")), int(vols[0].get("lastid"))
    Fm = F[lo:hi + 1]
    zmin = V[np.unique(Fm)][:, 2].min()
    zc = zmin + z_print / sz                                # cut height in the stored mesh's units

    mesh = trimesh.Trimesh(V, Fm, process=False)
    sec2d = mesh.section([0, 0, 1], [0, 0, zc])
    if sec2d is None:
        raise SystemExit(f"nothing to cut at {z_print} mm")
    planar, to3d = sec2d.to_2D()
    sections = []
    for poly in planar.polygons_full:
        p = np.array(poly.representative_point().coords[0])
        c = (to3d @ np.array([p[0], p[1], 0, 1]))[:3]
        s = CUT.find_section(V, Fm, mesh.triangles_center, mesh.face_normals, c, np.array([0, 0, 1.0]), R=1e6)
        if s is not None and not any(np.intersect1d(s.band, o.band).size for o in sections):
            sections.append(s)
    if not sections:
        raise SystemExit(f"could not close the cut at {z_print} mm")
    parts, _ = CUT.apply_cuts(V, Fm, sections, {"fid": np.arange(len(Fm))}, links=CUT.contact_links(mesh))
    keep = []
    for p in parts:
        pm = trimesh.Trimesh(p["V"], p["F"], process=False)
        above = pm.triangles_center[:, 2] > zc
        if pm.area_faces[above].sum() > 0.5 * pm.area_faces.sum():
            keep.append(p)
    open_parts = [p for p in keep if not p["caps"] and p["V"][:, 2].min() < zc]
    if open_parts:
        log(f"  note: {len(open_parts)} loose shell(s) cross the cut without a cap; kept open")

    # rebuild the triangle list: main part, then the other volumes (kept if above the cut)
    out_v, out_t, ranges = [], [], []
    for p in keep:
        off = sum(len(x) for x in out_v)
        out_v.append(p["V"])
        for (a, b, c), parent, src in zip(p["F"] + off, p["parent"], p["src"]):
            if src >= 0:                                    # untouched: exact paint and support marks
                attr = rest[lo + parent]
            elif parent >= 0:                               # split at the cut: parent's main color
                m = _SEG.search(rest[lo + parent])
                slot = base
                if m:
                    sh = decode(m.group(1).decode(), base)
                    slot = max(sh, key=sh.get)
                attr = b"" if slot == base else f' slic3rpe:mmu_segmentation="{mmu_code(slot)}"'.encode()
            else:                                           # cap
                attr = b""
            out_t.append((a, b, c, attr))
    ranges.append(len(out_t))
    kept_vols = [vols[0]]
    for v, kind in zip(vols[1:], kinds[1:]):
        a_, b_ = int(v.get("firstid")), int(v.get("lastid"))
        Fv = F[a_:b_ + 1]
        if V[np.unique(Fv)][:, 2].min() < zc:
            vname = next((m.get("value") for m in v.findall("metadata") if m.get("key") == "name"), kind)
            log(f"  dropped {kind} '{vname}' (it reaches below the cut)")
            obj.remove(v)
            continue
        used, inv = np.unique(Fv, return_inverse=True)
        off = sum(len(x) for x in out_v)
        out_v.append(V[used])
        for (a, b, c), r in zip(inv.reshape(-1, 3) + off, rest[a_:b_ + 1]):
            out_t.append((a, b, c, r))
        ranges.append(len(out_t))
        kept_vols.append(v)
    start = 0
    for v, end in zip(kept_vols, ranges):
        v.set("firstid", str(start))
        v.set("lastid", str(end - 1))
        start = end

    Vout = np.vstack(out_v)
    vx = "\n".join(f'     <vertex x="{x:.6g}" y="{y:.6g}" z="{z:.6g}"/>' for x, y, z in Vout)
    tx = "\n".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"' + r.decode() + "/>" for a, b, c, r in out_t)
    i0, i1 = model.index(b"<vertices>") + len(b"<vertices>"), model.index(b"</vertices>")
    j0, j1 = model.index(b"<triangles>") + len(b"<triangles>"), model.index(b"</triangles>")
    model = model[:i0] + b"\n" + vx.encode() + b"\n    " + model[i1:j0] + b"\n" + tx.encode() + b"\n    " + model[j1:]
    entries = dict(entries)
    entries["3D/3dmodel.model"] = model
    entries["Metadata/Slic3r_PE_model.config"] = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root)
    entries.pop("Metadata/thumbnail.png", None)

    rk = "Metadata/Prusa_Slicer_layer_config_ranges.xml"
    if rk in entries:                                       # height ranges move down with the model
        rr = ET.fromstring(entries[rk])
        top = (V[np.unique(Fm)][:, 2].max() - zc) * sz
        for o in rr.findall("object"):
            for r in list(o.findall("range")):
                lo_r = max(float(r.get("min_z")) - z_print, 0.0)
                hi_r = min(float(r.get("max_z")) - z_print, top)
                if hi_r <= lo_r + 1e-4:
                    o.remove(r)
                    continue
                r.set("min_z", f"{lo_r:g}")
                r.set("max_z", f"{hi_r:g}")
        entries[rk] = b'<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(rr)
    n_split = sum(1 for p in keep for s in p["src"] if s == -2)
    log(f"  kept {len(out_t):,} triangles above {z_print:g} mm ({n_split:,} split at the cut, "
        f"{sum(len(s.rings) for s in sections)} cap loop(s)); {(Vout[:, 2].max() - zc) * sz:.1f} mm tall")
    return entries
