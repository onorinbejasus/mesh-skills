#!/usr/bin/env python3
"""Meshy -> multi-tool color pipeline (CORE One+ INDX 8T, Prusa XL 5T, ...).

Takes a textured model (GLB/OBJ, e.g. from Meshy), maps its colors onto the
filaments currently loaded in the chosen printer (--printer indx|xl-025, see config/printers/), and produces a PrusaSlicer
project for a human to review. It never uploads to or starts a printer.

    .venv/bin/python indx_pipeline.py prepare model.glb --height 120
    .venv/bin/python indx_pipeline.py prepare model.glb --height 120 --max-colors 5 --open
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
import yaml

from indx import colorize as C
from indx import details as D
from indx import visibility as V
from indx import segment as G
from indx import check as K
from indx import userpaint as UP
from indx import labeling as LB
from indx import outline as OL
from indx.threemf import mmu_code
from indx import prusa_profiles as P
from indx.threemf import write_painted_3mf

ROOT = Path(__file__).resolve().parent
PRUSASLICER = Path("/Applications/Original Prusa Drivers/PrusaSlicer.app/Contents/MacOS/PrusaSlicer")
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")


def load_inventory(path: Path) -> tuple[dict, list[C.Slot]]:
    data = yaml.safe_load(path.read_text())
    slots = [C.Slot(int(k), v["name"], v["color"], v["preset"])
             for k, v in sorted(data["slots"].items(), key=lambda kv: int(kv[0])) if v.get("loaded", True)]
    return data, slots


def printer_config(inv: dict, print_preset: str | None = None) -> dict[str, str]:
    """Flat PrusaSlicer config for a printer inventory (config/printers/NAME.yaml): printer, print and
    per-slot filament presets, real spool colors, the physical printer and the user's overrides."""
    pr = inv["printer"]
    all_slots = {int(k): v for k, v in inv["slots"].items()}
    n_tools = len(P.resolve("printer", pr["preset"])["nozzle_diameter"].split(","))
    fallback = next(iter(all_slots.values()))["preset"]
    presets = [all_slots.get(i, {}).get("preset", fallback) for i in range(1, n_tools + 1)]
    colours = [all_slots.get(i, {}).get("color", "#808080") for i in range(1, n_tools + 1)]
    if max(all_slots) > n_tools:
        raise SystemExit(f"inventory has slot {max(all_slots)} but {pr['preset']} has {n_tools} tools")
    cfg = P.build_config(pr["preset"], print_preset or pr["print_preset"], presets, colours)
    if cfg.get("wipe_tower") == "1":
        # Tool-changer profiles (XL) purge into a wipe tower whose default spot overlaps a model
        # centered on the bed; PrusaSlicer's conflict check then segfaults. Park it in a free corner.
        cfg["wipe_tower_x"] = "20"
        cfg["wipe_tower_y"] = "20"
    for k, v in (pr.get("config_overrides") or {}).items():
        cfg[k] = str(v)                       # per-printer settings the user chose (e.g. wipe tower off)
    if pr.get("physical_printer"):
        # PrusaSlicer selects this physical printer when it opens the project (it never uploads by itself)
        cfg["physical_printer_settings_id"] = pr["physical_printer"]
    return cfg


def parse_layer_ranges(specs) -> list[tuple[float, float, float]]:
    """'93:120=0.08' -> (93.0, 120.0, 0.08): print z 93..120 mm with 0.08 mm layers."""
    out = []
    for spec in specs or []:
        zz, h = spec.split("=")
        lo, hi = (float(x) for x in zz.split(":"))
        if not (0 <= lo < hi) or not 0.03 <= float(h) <= 0.4:
            raise SystemExit(f"bad --layer-range {spec!r} (want ZMIN:ZMAX=HEIGHT, e.g. 93:120=0.08)")
        out.append((lo, hi, float(h)))
    return out


def _bed_size(cfg: dict[str, str], default: tuple[float, float] = (250.0, 210.0)) -> tuple[float, float]:
    raw = cfg.get("bed_shape")
    if not raw:
        return default
    pts = [tuple(map(float, p.split("x"))) for p in raw.split(",")]
    return max(p[0] for p in pts), max(p[1] for p in pts)


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower() or "model"


def lab_to_hex(lab: np.ndarray) -> str:
    L, a, b = lab
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array([0.95047, 1.0, 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    rgb = C.linear_to_srgb(m @ xyz)
    return "#" + "".join(f"{int(round(c * 255)):02X}" for c in rgb)


def suggest_missing(face_rgb: np.ndarray, res: C.ColorResult, threshold: float = 20.0) -> list[dict]:
    """Colors the model wants but no loaded filament covers well."""
    lab = C.linear_to_lab(np.clip(face_rgb, 0, 1))
    pal = np.stack([s.lab for s in res.used])
    de = C.delta_e_2000(lab[:, None, :], pal[None, :, :]).min(1)
    area = res.mesh.area_faces
    bad = de > threshold
    share = area[bad].sum() / area.sum()
    if share < 0.03:
        return []
    from scipy.cluster.vq import kmeans2
    k = min(3, int(bad.sum()))
    cent, lbl = kmeans2(lab[bad], k, seed=1, minit="++")
    out = []
    for i in range(k):
        sel = lbl == i
        s = area[bad][sel].sum() / area.sum()
        if s >= 0.02:
            out.append({"hex": lab_to_hex(cent[i]), "surface_share": round(float(s), 3)})
    return sorted(out, key=lambda d: -d["surface_share"])


def render_preview(mesh: trimesh.Trimesh, face_hex: np.ndarray, out_png: Path, focus: str | None = None) -> Path | None:
    if not BLENDER.exists():
        return None
    m = mesh.copy()
    m.unmerge_vertices()  # one color per face, no blending across borders
    uniq_hex, inv = np.unique(face_hex, return_inverse=True)
    lut = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] + [255] for h in uniq_hex], np.uint8)
    cols = lut[inv]
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.repeat(cols, 3, axis=0))
    # Back to glTF Y-up for the importer.
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    glb = out_png.with_suffix(".glb")
    m.export(glb)
    r = subprocess.run([str(BLENDER), "-b", "-P", str(ROOT / "indx/blender_preview.py"), "--", str(glb), str(out_png)]
                       + ([focus] if focus else []),
                       capture_output=True, text=True, timeout=600)
    glb.unlink(missing_ok=True)
    for p in out_png.parent.glob(out_png.stem + "_*.png"):
        p.unlink()
    if r.returncode or not out_png.exists():
        print("  preview render failed:\n" + r.stdout[-1500:] + r.stderr[-1500:], file=sys.stderr)
        return None
    return out_png


def slice_stats(gcode: Path) -> dict:
    """Parse PrusaSlicer summary comments by reading only head + tail bytes (avoids loading 200+ MB G-code)."""
    stats = {}
    head_bytes, tail_bytes = 65_536, 524_288
    size = gcode.stat().st_size
    with gcode.open("rb") as f:
        head = f.read(min(size, head_bytes)).decode("utf-8", errors="ignore")
        if size > head_bytes:
            f.seek(max(0, size - tail_bytes))
            tail = f.read().decode("utf-8", errors="ignore")
        else:
            tail = ""
    for line in tail.splitlines()[-2000:] + head.splitlines()[:400]:
        if line.startswith("; filament used [g] ="):
            stats["grams_per_slot"] = [float(x) for x in line.split("=")[1].split(",")]
        elif line.startswith("; total toolchanges ="):
            stats["toolchanges"] = int(line.split("=")[1])
        elif line.startswith("; estimated printing time (normal mode) ="):
            stats["print_time"] = line.split("=")[1].strip()
        elif line.startswith("; total filament used [g] ="):
            stats["total_grams"] = float(line.split("=")[1])
    return stats


def cmd_prepare(a: argparse.Namespace) -> int:
    t0 = time.time()
    if a.printer:
        a.inventory = str(ROOT / "config/printers" / f"{a.printer}.yaml")
    inv, slots = load_inventory(Path(a.inventory))
    if a.slots:
        allowed = {int(s) for s in a.slots.split(",")}
        slots = [s for s in slots if s.slot in allowed]
    pr = inv["printer"]
    name = a.name or slug(Path(a.model).stem)
    out = Path(a.out or ROOT / "jobs" / f"{time.strftime('%Y%m%d-%H%M')}-{name}")
    for target in out.glob("*.3mf") if out.exists() else []:
        # never overwrite a project the user may have repainted and saved (or the job state it was made from)
        prev = json.loads((out / "report.json").read_text()).get("project_sha256") if (out / "report.json").exists() else None
        if prev != hashlib.sha256(target.read_bytes()).hexdigest():
            raise SystemExit(f"{target} was changed after this pipeline wrote it (your saved paint?). "
                             f"Not touching {out}. Run keep-paint on it, then prepare into a new --out folder.")
    out.mkdir(parents=True, exist_ok=True)

    pdata = yaml.safe_load(Path(a.parts).read_text()) if a.parts else None
    features = OL.parse_features((pdata or {}).get("features"), lambda r: D.resolve_slot(r, slots))
    print(f"[1/5] Loading {a.model} at {a.height} mm tall")
    mesh, face_rgb, info = C.load_model(a.model, a.height, y_up=not a.z_up, max_edge_mm=a.max_edge)
    if features:
        # eyes and mouths are drawn as curves: refine around them first, or they come out as staircases
        mesh, parent = OL.refine_near(mesh, np.array([f.center for f in features]))
        face_rgb = face_rgb[parent]
        info["faces_before_feature_refine"], info["faces"] = info["faces"], len(mesh.faces)
    print(f"      {info['faces']:,} faces (from {info['source_faces']:,}, {info['subdivision_levels']} subdivision levels),"
          f" size {' x '.join(map(str, info['size_mm']))} mm")

    print(f"[2/5] Matching colors to {len(slots)} loaded filaments (max {a.max_colors})")
    res = C.assign_colors(mesh, face_rgb, slots, max_colors=a.max_colors, smooth_iters=a.smooth,
                          min_island_mm2=a.min_island, regions=a.regions)
    total_area = sum(res.area_by_slot.values())
    for s in res.used:
        print(f"      T{s.slot} {s.name:<14} {s.color}  {100 * res.area_by_slot[s.slot] / total_area:5.1f}% of surface")
    print(f"      mean color error dE={res.mean_delta_e:.1f}")
    missing = suggest_missing(face_rgb, res)
    tex_slot = res.face_slot.copy()      # the texture's own match, before rules that can erase teeth or eye whites

    # Cavities (mouth pouches, ear canals) are invisible to the cameras Meshy textures from,
    # so their texture is a guess. Measure how enclosed every face is, then give each
    # enclosed patch one consistent filament instead of per-triangle noise (color that runs in from
    # the open surface stays: contact gaps between an arm and a shirt have the right texture).
    open_frac, enclosed_log, edit_log = None, [], []
    D.CONTEXT.update(true_lab=res.true_lab, slots=slots)
    if a.enclosed > 0:
        open_frac = V.openness(mesh, verbose=True)
        res.face_slot, enclosed_log = V.unify_enclosed(mesh, res.face_slot, open_frac, threshold=a.enclosed)
        for e in enclosed_log[:6]:
            print(f"      enclosed patch at {e['center_mm']} ({e['area_mm2']} mm²) -> T{e['slot']},"
                  f" changed {e['changed_mm2']} mm²")
    if a.edits:
        edits = D.load_edits(Path(a.edits))
        print(f"      applying {len(edits)} detail edits from {a.edits}")
        res.face_slot, edit_log = D.apply_edits(mesh, res.face_slot, res.true_lab, slots, edits, open_frac)
        for e in edit_log:
            print(f"        {e['name']:<24} selected {e['selected_mm2']:7.1f} mm²  changed {e['changed_mm2']:7.1f} mm²")
    ovs = [UP.load_overrides(Path(f), mesh.vertices, mesh.faces) for f in (a.overrides or [])]
    parts_log, part_masks = [], {}
    if a.parts:
        patches = None
        if "segment" in pdata:
            patches = G.segment(mesh, res.true_lab, open_frac, G.SegmentSpec.from_dict(pdata["segment"]))
        res.face_slot, parts_log, part_masks = G.apply_parts(mesh, res.face_slot, patches, pdata.get("parts") or {},
                                                 lambda r: D.resolve_slot(r, slots), open_frac,
                                                 pdata.get("signature"), D.select)
        print(f"      applying {len(parts_log)} named parts from {a.parts}")
        for e in parts_log:
            print(f"        {e['name']:<24} {e['mm2']:7.1f} mm²  changed {e['changed_faces']:,} faces")
    labeling_log = []
    has_rough = any(ov["as_seeds"] for ov in ovs)
    label_specs = list((pdata or {}).get("labeling") or [])
    if has_rough and not label_specs:
        # No labeling spec (a new model without a parts file): tidy the strokes between the colors they
        # use and the colors they paint over. Everything outside the strokes stays as it is (tidy mode).
        under = set()
        for ov in ovs:
            if ov["as_seeds"]:
                under.update(int(x) for x in np.unique(res.face_slot[ov["faces"]]))
                under.update(int(x) for x in np.unique(ov["slot"]))
        label_specs = [{"name": "your strokes", "labels": sorted(under), "region": {}}]
        print(f"      no labeling spec: tidying your strokes between slots {sorted(under)}")
    if label_specs:
        # seeded whole-surface labeling (indx/labeling.py); the user's strokes are seeds
        # Map each seeded face to its latest slot so overlapping override files never conflict.
        seed_slot = np.full(len(res.face_slot), -1, int)
        for ov in ovs:
            if ov["as_seeds"]:
                # rough strokes: paint them, then seed only their interior so the solver tidies the rims
                res.face_slot[ov["faces"]] = ov["slot"]
                stroke = np.zeros(len(res.face_slot), bool)
                stroke[ov["faces"]] = True
                rim = G._dilate(mesh, ~stroke, 2) & stroke
                # small stroke pieces (< 1 mm²) are precise corrections: keep them whole, tidy only large fills
                from scipy.sparse.csgraph import connected_components as _cc
                from scipy import sparse as _sp
                adj_ = mesh.face_adjacency
                same_ = stroke[adj_[:, 0]] & stroke[adj_[:, 1]] & (res.face_slot[adj_[:, 0]] == res.face_slot[adj_[:, 1]])
                g_ = _sp.coo_matrix((np.ones(same_.sum()), (adj_[same_, 0], adj_[same_, 1])),
                                    shape=(len(stroke), len(stroke)))
                _, comp_ = _cc(g_, directed=False)
                carea_ = np.bincount(comp_[stroke], weights=mesh.area_faces[stroke], minlength=comp_.max() + 1)
                rim &= carea_[comp_] >= 1.0
                # Clear earlier seeds on faces covered by this rough stroke, then set interior seeds.
                seed_slot[stroke] = -1
                interior = stroke & ~rim
                seed_slot[interior] = res.face_slot[interior]
            else:
                seed_slot[ov["faces"]] = ov["slot"]
        stroke_seeds = {int(s_): np.where(seed_slot == s_)[0] for s_ in np.unique(seed_slot[seed_slot >= 0])}
        rough_faces = np.concatenate([ov["faces"] for ov in ovs if ov["as_seeds"]]) if has_rough else None
        for k, spec_d in enumerate(label_specs):
            if not has_rough and not spec_d.get("seeds"):
                print(f"      labeling '{spec_d.get('name', k + 1)}' skipped: no rough strokes or seeds yet "
                      "(the solver needs intent input; see keep-paint --as-seeds)")
                continue
            spec = LB.LabelingSpec.from_dict(spec_d)
            seeds_k = {kk: vv.copy() for kk, vv in stroke_seeds.items()}
            # parts named in lock_parts are deliberate decisions: their results seed the solver
            for pname in spec_d.get("lock_parts") or []:
                pm = part_masks[pname]
                to_slot = D.resolve_slot(pdata["parts"][pname]["to"], slots).slot
                fl = np.where(pm & (res.face_slot == to_slot))[0]
                seeds_k[to_slot] = np.concatenate([seeds_k.get(to_slot, np.array([], int)), fl])
            res.face_slot, linfo = LB.run_labeling(mesh, res.face_slot, res.true_lab, spec, D.select,
                                                   lambda r: D.resolve_slot(r, slots), seeds_k, open_frac,
                                                   focus_faces=rough_faces)
            against = linfo.pop("against_texture_faces")
            linfo["name"] = spec_d.get("name", f"labeling {k + 1}")
            linfo["against_texture_mm2"] = round(float(mesh.area_faces[against].sum()), 2)
            labeling_log.append(linfo)
            part_masks[f"labeling:{linfo['name']}"] = np.zeros(len(res.face_slot), bool)
            if spec_d.get("region"):
                part_masks[f"labeling:{linfo['name']}"][D.select(mesh, spec.region, open_frac)] = True
            else:   # default spec: audit around the strokes, not the whole model
                rm = np.zeros(len(res.face_slot), bool)
                rm[rough_faces] = True
                part_masks[f"labeling:{linfo['name']}"] = G._dilate(mesh, rm, 6)
            print(f"      labeling '{linfo['name']}': {linfo['faces']:,} faces, {linfo['explicit_seeds']:,} stroke/point/locked seeds, "
                  f"{linfo['auto_seeds']:,} confident seeds, changed {linfo['changed']:,}; "
                  f"{linfo['against_texture_mm2']} mm² painted against the texture (review these)")
    protect = np.zeros(len(res.face_slot), bool)
    for ov in ovs:
        if ov["source"] != "ai":
            protect[ov["faces"]] = True
    nozzle = float(P.resolve("printer", pr["preset"])["nozzle_diameter"].split(",")[0])
    slot_l = {s.slot: float(s.lab[0]) for s in slots}
    region_log = None
    if getattr(a, "clean_regions", False):
        from indx import regionpaint as RP
        region_fixed = protect.copy()
        for pname, pm in part_masks.items():
            if not pname.startswith("labeling:"):
                region_fixed |= pm
        lines_all = RP.sculpt_lines(mesh)
        spec_rp = RP.RegionSpec(min_width_mm=nozzle)
        res.face_slot, b_info = RP.merge_shading_blotches(mesh, res.face_slot, slot_l, spec=spec_rp,
                                                          fixed=region_fixed, lines=lines_all)
        res.face_slot, c_info = RP.clean_regions(mesh, res.face_slot, slot_l, spec=spec_rp,
                                                 fixed=region_fixed, lines=lines_all)
        res.face_slot, t_info = RP.remove_thin(mesh, res.face_slot, slot_l, spec=spec_rp, fixed=region_fixed)
        region_log = {"blotches": b_info, "clean": c_info, "thin": t_info}
        print(f"      region cleanup: {b_info['blotches_merged']} blotches ({b_info['blotch_mm2']} mm²), "
              f"graph cut {c_info['changed_mm2']} mm², thin {t_info['repainted_mm2']} mm²")
    feature_log, feature_rec, fmasks = {}, {}, {}
    if features:
        # eyes and mouths from the sculpt (indx/outline.py); the user's strokes stay as they are
        centers = np.array([f.center for f in features])
        res.face_slot, fmasks, feature_log = OL.paint_features(mesh, res.face_slot, tex_slot, OL.lines_near(mesh, centers),
                                                               features, fixed=protect)
        feature_rec = OL.feature_record(mesh, res.face_slot, fmasks)
        for fname in fmasks:
            print(f"      feature {fname:<20} {feature_log[fname]}")
        np.savez_compressed(out / "features.npz", names=np.array(list(feature_rec)),
                            **{f"f{i}_faces": r["faces"] for i, r in enumerate(feature_rec.values())},
                            **{f"f{i}_slots": r["slots"] for i, r in enumerate(feature_rec.values())})
    # specks smaller than the nozzle can draw: merge them (user strokes and painted features are protected)
    speck_mm2 = max(0.04, 0.6 * nozzle ** 2)
    merge_protect = protect.copy()
    for fm in fmasks.values():
        merge_protect |= fm
    res.face_slot, n_specks, speck_area = C.merge_unprintable(mesh, res.face_slot, speck_mm2, merge_protect)
    print(f"      merged {n_specks:,} unprintable specks (< {speck_mm2:.2f} mm², {speck_area:.1f} mm² total)")
    prune_layers_log = None
    if getattr(a, "prune_layers", False):
        from indx import regionpaint as RP
        lh = float(P.resolve("print", a.print_preset or pr["print_preset"]).get("layer_height", 0.2))
        layer_fixed = merge_protect.copy()
        for pname, pm in part_masks.items():
            if not pname.startswith("labeling:"):
                layer_fixed |= pm
        res.face_slot, prune_layers_log = RP.merge_layer_savers(mesh, res.face_slot, slot_l, layer_height=lh,
                                                                fixed=layer_fixed)
        print(f"      layer savers: merged {prune_layers_log['merged']} pieces ({prune_layers_log['merged_mm2']} mm², "
              f"{prune_layers_log['solo_layers_saved']} solo layers saved)")
    face_codes, override_info = {}, None
    exact = [(f, ov) for f, ov in zip(a.overrides or [], ovs) if not ov["as_seeds"]]
    if exact:
        res.face_slot = res.face_slot.copy()
        for f, ov in exact:
            res.face_slot[ov["faces"]] = ov["slot"]
            face_codes.update({int(i): str(cd) for i, cd in zip(ov["faces"], ov["codes"])})
        override_info = {"files": [str(Path(f).resolve()) for f, _ in exact], "faces": len(face_codes)}
        print(f"      keeping {len(face_codes):,} hand-painted faces from {', '.join(f for f, _ in exact)}")
    rough_files = [str(Path(f).resolve()) for f, ov in zip(a.overrides or [], ovs) if ov["as_seeds"]]
    if rough_files:
        override_info = dict(override_info or {"files": [], "faces": 0}, stroke_files=rough_files)
    # recount after every stage that changes labels
    area = mesh.area_faces
    by_slot = {s.slot: s for s in slots}
    res.area_by_slot = {int(k): float(area[res.face_slot == k].sum()) for k in np.unique(res.face_slot)}
    res.used = [by_slot[k] for k in sorted(res.area_by_slot, key=lambda k: -res.area_by_slot[k])]
    pal = {s.slot: s.lab for s in slots}
    de = C.delta_e_2000(res.true_lab, np.stack([pal[k] for k in res.face_slot]))
    res.mean_delta_e = float((de * area).sum() / area.sum())
    total_area = sum(res.area_by_slot.values())
    D.save_state(out, mesh, res.face_slot, res.true_lab, slots, open_frac)

    # generic checks (specks, slivers, jagged edges) always run; a parts file adds written expectations.
    # the user's intent is authoritative: exact paint and rough strokes are excluded from the checks
    # (anything the solver adds beyond the strokes is still checked)
    hand = set(face_codes)
    for ov in ovs:
        if ov["as_seeds"] and ov["source"] != "ai":     # AI suggestions are checked like rules
            hand.update(ov["faces"][res.face_slot[ov["faces"]] == ov["slot"]].tolist())
    check_result = run_job_checks(out, mesh, res.face_slot, res.true_lab, open_frac, slots, pdata or {}, part_masks,
                                  nozzle, np.array(sorted(hand), int), feature_rec)

    base = max(res.area_by_slot, key=res.area_by_slot.get) if a.base is None else a.base

    print("[3/5] Building PrusaSlicer config from your presets")
    cfg = printer_config(inv, a.print_preset)
    set_keys = set()
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in cfg:
            raise SystemExit(f"--set {kv!r}: {k!r} is not a PrusaSlicer setting in this profile")
        cfg[k] = v
        set_keys.add(k)
    bx, by = _bed_size(cfg)
    if cfg.get("wipe_tower") == "1":
        # Park the wipe tower in a free corner even when turned on via --set (default overlaps center -> CLI segfault).
        if "wipe_tower_x" not in set_keys:
            cfg["wipe_tower_x"] = "20"
        if "wipe_tower_y" not in set_keys:
            cfg["wipe_tower_y"] = "20"
        sx, sy = info["size_mm"][0], info["size_mm"][1]
        if bx / 2 - sx / 2 < 100 and by / 2 - sy / 2 < 100:
            print("      note: model is large; check the wipe tower position in PrusaSlicer")
    P.write_ini(cfg, out / "config.ini")
    P.write_ini({**cfg, "binary_gcode": "0"}, out / "config_stats.ini")
    center = (bx / 2, by / 2)
    smooth_info = None
    if getattr(a, "smooth_edges", False):
        # ragged texture edges -> smooth sub-triangle edges; hand paint and sculpted eyes/mouths stay as they are
        from indx import edge_smooth as ES
        codes = np.array(["" if int(s) == int(base) else mmu_code(int(s)) for s in res.face_slot], dtype=object)
        for i, cd in face_codes.items():
            codes[i] = cd
        held = np.zeros(len(codes), bool)
        held[sorted(hand)] = True
        for r in feature_rec.values():
            held[r["faces"]] = True
        new_codes, smooth_info = ES.smooth_edges(mesh, codes, base, protect=held, hold_detail=False)
        changed = np.flatnonzero(new_codes != codes)
        face_codes = {**face_codes, **{int(i): str(new_codes[i]) for i in changed}}
        print(f"      edge smoothing: {smooth_info['changed_faces']:,} faces in {smooth_info['seconds']} s "
              f"({smooth_info['split_faces']:,} split at sub-triangle detail)")
    # One project file: geometry + per-triangle filament paint + printer/filament config.
    project = write_painted_3mf(out / f"{name}.3mf", mesh.vertices, mesh.faces, res.face_slot,
                                name=name, base_extruder=base, bed_center=center, config=cfg,
                                face_codes=face_codes, place_rot_deg=getattr(a, 'place_rot', 0.0) or 0.0,
                                layer_ranges=parse_layer_ranges(getattr(a, "layer_range", None)))

    warnings = []
    sx, sy, sz = info["size_mm"]
    if getattr(a, "place_rot", 0.0):
        _t = np.radians(a.place_rot)
        _r = mesh.vertices[:, :2] @ np.array([[np.cos(_t), np.sin(_t)], [-np.sin(_t), np.cos(_t)]])
        sx, sy = (float(x) for x in np.ptp(_r, axis=0))
    if sx > bx or sy > by or sz > float(cfg["max_print_height"]):
        warnings.append(f"Model {sx}x{sy}x{sz} mm exceeds the printer volume {bx}x{by}x{cfg['max_print_height']} mm")
    if missing:
        warnings.append("Some surface colors have no close filament: "
                        + ", ".join(f"{m['hex']} ({100 * m['surface_share']:.0f}%)" for m in missing))
    from scipy.sparse.csgraph import connected_components as _cc2
    from scipy import sparse as _sp2
    _adj = mesh.face_adjacency
    _nb, _body = _cc2(_sp2.coo_matrix((np.ones(len(_adj)), (_adj[:, 0], _adj[:, 1])),
                                      shape=(len(mesh.faces),) * 2), directed=False)
    _ba = np.bincount(_body, weights=mesh.area_faces)
    if (_ba < 1.0).sum() > 20:
        warnings.append(f"Mesh has {(_ba < 1.0).sum():,} loose fragments under 1 mm² ({_ba[_ba < 1.0].sum():.1f} mm² total); "
                        "they are too small to print and PrusaSlicer usually drops them")
    if not mesh.is_watertight:
        warnings.append("Mesh is not watertight; PrusaSlicer will try to repair it. Check the preview for gaps.")

    stats, layer_tools_rep = {}, None
    if not a.no_slice:
        print("[4/5] Slicing for review stats (nothing is sent to the printer)")
        gcode = out / f"{name}_stats.gcode"
        r = subprocess.run([str(PRUSASLICER), "--load", str(out / "config_stats.ini"), "--export-gcode",
                            "--output", str(gcode), str(project)], capture_output=True, text=True)
        if r.returncode == 0 and gcode.exists():
            stats = slice_stats(gcode)
            from indx import engrave as EG
            layer_tools_rep = EG.layer_tool_report(gcode)
            if not a.keep_gcode:
                gcode.unlink()
        else:
            warnings.append("Stats slice failed: " + (r.stderr or r.stdout)[-400:])

    print("[5/5] Rendering preview")
    hex_by_slot = {s.slot: s.color for s in slots}
    preview = render_preview(mesh, np.array([hex_by_slot[s] for s in res.face_slot]), out / "preview.png")

    gps = stats.get("grams_per_slot") or []
    report = {
        "model": str(Path(a.model).resolve()), "height_mm": a.height, "mesh": info,
        "printer": pr["preset"], "print_preset": a.print_preset or pr["print_preset"], "nozzle_mm": nozzle,
        "slots_used": [{"slot": s.slot, "name": s.name, "color": s.color, "preset": s.preset,
                        "surface_share": round(res.area_by_slot[s.slot] / total_area, 3),
                        "grams": gps[s.slot - 1] if s.slot - 1 < len(gps) else None} for s in res.used],
        "infill_slot": base, "mean_delta_e": round(res.mean_delta_e, 2),
        "suggested_filaments": missing, "slice": stats, "layer_tools": layer_tools_rep, "warnings": warnings,
        "files": {"project_3mf": str(project),
                  "preview": str(preview) if preview else None, "config": str(out / "config.ini")},
        "edits": {"file": str(Path(a.edits).resolve()) if a.edits else None, "log": edit_log},
        "enclosed_patches": enclosed_log,
        "parts": {"file": str(Path(a.parts).resolve()) if a.parts else None, "log": parts_log},
        "features": feature_log,
        "region_cleanup": region_log,
        "layer_savers": prune_layers_log,
        "checks": check_result,
        "overrides": override_info,
        "labeling": labeling_log,
        "unprintable_specks_merged": {"pieces": n_specks, "mm2": round(speck_area, 2), "below_mm2": round(speck_mm2, 3)},
        "rerun": rerun_command(a),
        "project_sha256": hashlib.sha256(project.read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "REVIEW.md").write_text(review_md(name, report, pr.get("physical_printer", "")))
    from indx.review_html import build_dashboard
    build_dashboard(out, printer=a.printer or pr.get("physical_printer"), layer_report=layer_tools_rep)

    print(f"\nDone in {report['elapsed_s']} s -> {out}")
    if stats:
        print(f"  {stats.get('print_time')} | {stats.get('total_grams')} g | {stats.get('toolchanges')} tool changes")
    for w in warnings:
        print(f"  WARNING: {w}")
    if a.open:
        subprocess.run(["open", "-a", str(PRUSASLICER.parents[2]), str(project)])
        print("  Opened in PrusaSlicer for review.")
    return 0


def run_job_checks(job: Path, mesh, labels, true_lab, openness, slots, pdata: dict, part_masks: dict,
                   nozzle_mm: float = 0.4, hand_painted: np.ndarray | None = None,
                   feature_record: dict | None = None) -> dict:
    """Second pass: measure the result against the parts file's checks plus generic rules."""
    resolve = lambda r: D.resolve_slot(r, slots)
    parts = pdata.get("parts") or {}
    part_slots = {n: resolve(p["to"]).slot for n, p in parts.items() if "to" in p}
    audit = np.zeros(len(labels), bool)
    for msk in part_masks.values():
        audit |= msk
    shape_checks = bool(audit.any())   # box-edge and jag checks only mean something where rules painted
    if not audit.any():
        audit[:] = True                # no parts or labeling regions: audit the whole surface for specks/slivers
    names = {s.slot: s.name for s in slots}
    # slivers narrower than the nozzle can't print; specks scale with the nozzle's footprint
    vio = K.run_checks(mesh, labels, true_lab, openness, part_masks, pdata.get("checks") or [], audit,
                       resolve, D.select, names, part_slots,
                       min_island_mm2=max(0.04, 0.6 * nozzle_mm ** 2), sliver_mm=nozzle_mm,
                       hand_painted=hand_painted, shape_checks=shape_checks)
    if feature_record:     # what painted eyes and mouths had right after painting: later stages must not undo it
        vio += K.feature_regressions(mesh, labels, feature_record, names, hand_painted)
    keep_mask = np.ones(len(labels), bool)
    if hand_painted is not None and len(hand_painted):
        keep_mask[hand_painted] = False
        print(f"[check] {len(hand_painted):,} hand-painted faces excluded (your edits are authoritative)")
    checked_faces = int((audit & keep_mask).sum())
    sheet = None
    if vio:
        state = {"mesh": mesh, "true_lab": true_lab, "openness": openness, "slots": slots, "face_slot": labels}
        sheet = D.render_violations(state, labels, K.ordered(vio), job / "inspect" / "check_violations.png")
    summary = K.summarize(vio, checked_faces=checked_faces)
    print(f"[check] {summary}")
    for v in K.ordered(vio)[:12]:
        tag = "FAIL" if K.is_failure(v) else "warn"
        print(f"        {tag} {v.kind:<13} {v.check[:44]:<44} at {[round(x, 1) for x in v.center_mm]}  {v.detail}")
    if sheet:
        print(f"        close-ups: {sheet}")
    return {"summary": summary, "passed": not any(K.is_failure(v) for v in vio),
            "checked_faces": checked_faces,
            "excluded_hand_faces": int((~keep_mask).sum()),
            "violations": [dict(v.to_dict(), severity="fail" if K.is_failure(v) else "warn") for v in K.ordered(vio)],
            "sheet": str(sheet) if sheet else None}


def cmd_check(a: argparse.Namespace) -> int:
    job = Path(a.job)
    state = D.load_state(job)
    D.CONTEXT.update(true_lab=state["true_lab"], slots=state["slots"])
    report = json.loads((job / "report.json").read_text())
    pfile = a.parts or (report.get("parts") or {}).get("file")
    pdata = yaml.safe_load(Path(pfile).read_text()) if pfile else {}
    if not pfile:
        print("no parts file for this job: running the generic checks only")
    patches = None
    if "segment" in pdata:
        patches = G.segment(state["mesh"], state["true_lab"], state["openness"], G.SegmentSpec.from_dict(pdata["segment"]))
    _, _, masks = G.apply_parts(state["mesh"], state["face_slot"], patches, pdata.get("parts") or {},
                                lambda r: D.resolve_slot(r, state["slots"]), state["openness"], None, D.select)
    hand = None
    ofiles = (report.get("overrides") or {}).get("files") or []
    sfiles = (report.get("overrides") or {}).get("stroke_files") or []
    parts_h = [UP.load_overrides(Path(f), state["mesh"].vertices, state["mesh"].faces)["faces"]
               for f in ofiles if Path(f).exists()]
    rough_faces_list = []
    for f in sfiles:
        if Path(f).exists():
            so = UP.load_overrides(Path(f), state["mesh"].vertices, state["mesh"].faces)
            rough_faces_list.append(so["faces"])
            if so["source"] == "ai":
                continue
            parts_h.append(so["faces"][state["face_slot"][so["faces"]] == so["slot"]])
    # Reconstruct labeling:* audit masks so `check` runs the same shape checks as `prepare`.
    rough_faces = np.concatenate(rough_faces_list) if rough_faces_list else None
    label_specs = list(pdata.get("labeling") or [])
    if rough_faces is not None and not label_specs:
        label_specs = [{"name": "your strokes", "region": {}}]
    for k, spec_d in enumerate(label_specs):
        if rough_faces is None and not spec_d.get("seeds"):
            continue
        lname = spec_d.get("name", f"labeling {k + 1}")
        if spec_d.get("region"):
            masks[f"labeling:{lname}"] = D.select(state["mesh"], spec_d["region"], state["openness"])
        elif rough_faces is not None:
            rm = np.zeros(len(state["face_slot"]), bool)
            rm[rough_faces] = True
            masks[f"labeling:{lname}"] = G._dilate(state["mesh"], rm, 6)
    if parts_h:
        hand = np.concatenate(parts_h)
    frec = None
    if (job / "features.npz").exists():
        fz = np.load(job / "features.npz")
        frec = {str(nm): {"faces": fz[f"f{i}_faces"], "slots": fz[f"f{i}_slots"]} for i, nm in enumerate(fz["names"])}
    res = run_job_checks(job, state["mesh"], state["face_slot"], state["true_lab"], state["openness"],
                         state["slots"], pdata, masks, float(report.get("nozzle_mm") or 0.4), hand, frec)
    return 0 if res["passed"] else 1


def cmd_keep_paint(a: argparse.Namespace) -> int:
    """Turn hand painting saved in a PrusaSlicer project into an overrides file for this job's mesh."""
    job = Path(a.job)
    state = D.load_state(job)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    project = Path(a.project)
    # keep a copy of the user's save: it is the source of truth for this paint
    backup = ROOT / "manual" / f"{job.name}_{project.stem}_{time.strftime('%Y-%m-%d_%H%M%S')}.3mf"
    backup.parent.mkdir(exist_ok=True)
    backup.write_bytes(project.read_bytes())
    print(f"backed up your project -> {backup}")
    # paint the job already carried verbatim (earlier exact overrides) is not new
    report = json.loads((job / "report.json").read_text())
    job_codes: dict[int, str] = {}
    for f in (report.get("overrides") or {}).get("files") or []:
        if Path(f).exists():
            ov = UP.load_overrides(Path(f), state["mesh"].vertices, state["mesh"].faces)
            job_codes.update({int(i): str(c) for i, c in zip(ov["faces"], ov["codes"])})
    info = UP.extract_overrides(project, state["mesh"].vertices, state["mesh"].faces, state["face_slot"],
                                out, mmu_code, as_seeds=a.as_seeds, job_codes=job_codes)
    # Warn if a filament preset in the user's save drifted from the job's config (accidental slot swap).
    if (job / "config.ini").exists():
        try:
            drifts = UP.check_slot_presets(UP.read_project_config(project), UP.read_project_config(job / "config.ini"))
            for d in drifts:
                summary = ", ".join(f"{k}: {o} -> {n}" for k, (o, n) in d["changes"].items())
                print(f"WARNING: slot {d['slot']} filament settings changed in your save ({summary})")
        except Exception:
            pass
    kind = "rough strokes (the solver tidies them)" if a.as_seeds else "exact hand paint"
    print(f"kept {info['faces']:,} new faces as {kind} ({info['split_faces']:,} with sub-triangle detail) -> {out}")
    print("re-run prepare into a NEW job folder (e.g. -v2), keeping earlier override files and adding this one:")
    print(f"  {report.get('rerun', 'prepare ...')} --overrides \"{out.resolve()}\" --out {job}-v2")
    return 0


def rerun_command(a: argparse.Namespace) -> str:
    """The exact prepare command for this job, so detail edits can be re-applied."""
    parts = [".venv/bin/python indx_pipeline.py prepare", f'"{Path(a.model).resolve()}"', f"--height {a.height:g}"]
    for flag, val, default in [("--max-colors", a.max_colors, 8), ("--slots", a.slots, None),
                               ("--max-edge", a.max_edge, 0.8), ("--smooth", a.smooth, 2),
                               ("--min-island", a.min_island, 4.0), ("--regions", a.regions, 16),
                               ("--base", a.base, None), ("--print-preset", a.print_preset, None),
                               ("--enclosed", a.enclosed, 0.15), ("--name", a.name, None),
                               ("--parts", a.parts and str(Path(a.parts).resolve()), None),
                               ("--edits", a.edits and str(Path(a.edits).resolve()), None)]:
        if val is not None and val != default:
            parts.append(f'{flag} "{val}"' if isinstance(val, str) else f"{flag} {val:g}")
    for f in a.overrides or []:
        parts.append(f'--overrides "{Path(f).resolve()}"')
    if a.z_up:
        parts.append("--z-up")
    if getattr(a, "clean_regions", False):
        parts.append("--clean-regions")
    if getattr(a, "prune_layers", False):
        parts.append("--prune-layers")
    if getattr(a, "smooth_edges", False):
        parts.append("--smooth-edges")
    if getattr(a, "place_rot", 0.0):
        parts.append(f"--place-rot {a.place_rot:g}")
    for r in getattr(a, "layer_range", None) or []:
        parts.append(f"--layer-range {r}")
    for kv in getattr(a, "set", None) or []:
        parts.append(f'--set "{kv}"')
    if a.printer:
        parts.append(f"--printer {a.printer}")
    elif a.inventory != str(ROOT / "config/filaments.yaml"):
        parts.append(f'--inventory "{Path(a.inventory).resolve()}"')
    return " ".join(parts)


def cmd_inspect(a: argparse.Namespace) -> int:
    job = Path(a.job)
    state = D.load_state(job)
    center = [float(v) for v in a.center.split(",")] if a.center else None
    size = a.size or float(state["mesh"].bounds[1][2]) * 0.22
    where = a.center.replace(",", "_") if a.center else "head"
    cut = f"_cut{a.section.replace('>', 'gt').replace('<', 'lt')}" if a.section else ""
    a.panels = a.panels or ("painted" if a.angles else "texture,painted")
    if a.angles:
        tag = a.label or f"orbit_{where}_{size:g}{cut}_{a.panels.split(',')[0]}"
        out = D.render_angles(state, job / "inspect" / f"{tag}.png", center=center, size=size,
                              panel=a.panels.split(",")[0], section=a.section)
        print(out)
        print("3x3 orbit around the center: rows = elevation +35/0/-35 deg, columns = azimuth -55/0/+55 deg")
        return 0
    tag = a.label or f"{a.view}_{where}_{size:g}{cut}"
    out = D.render_closeup(state, job / "inspect" / f"{tag}.png", view=a.view, center=center, size=size,
                           panels=tuple(a.panels.split(",")), section=a.section)
    print(out)
    print(f"each panel is {size:g} mm wide = 900 px ({900 / size:.1f} px per mm); grid labels are model mm")
    return 0


def cmd_segment(a: argparse.Namespace) -> int:
    job = Path(a.job)
    state = D.load_state(job)
    spec = G.SegmentSpec(center=[float(v) for v in a.center.split(",")], radius=a.radius, k=a.k, a0=a.a0,
                         min_area=a.min_area)
    patches = G.segment(state["mesh"], state["true_lab"], state["openness"], spec)
    tag = a.label or "segment"
    names = {s.slot: s.name for s in state["slots"]}
    rows = G.patch_table(state["mesh"], patches, state["true_lab"], state["openness"], state["face_slot"], names)
    out_dir = job / "inspect"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"patches_{tag}.json").write_text(json.dumps({"segment": spec.to_dict(), "signature": G.signature(patches),
                                                             "patches": rows}, indent=1))
    size = a.size or spec.radius * 2
    png = D.render_patches(state, patches, out_dir / f"patches_{tag}.png", center=spec.center, size=size,
                           section=a.section, label_min_mm2=a.label_min)
    print(png)
    print(f"{len(rows)} patches ({sum(r['area_mm2'] >= a.label_min for r in rows)} labeled, >= {a.label_min} mm²)")
    print("id   mm²    texture   now                         center (x,y,z)        normal             open")
    for r in sorted(rows, key=lambda r: -r["area_mm2"]):
        if r["area_mm2"] >= a.label_min:
            print(f"{r['id']:>3} {r['area_mm2']:>6} {r['texture']:>9}  {r['now']:<27} {str(r['center_mm']):<21} {str(r['normal']):<18} {r['openness']}")
    print("\nparts file header (keep it identical so patch ids stay stable):")
    print("segment: " + json.dumps(spec.to_dict()))
    print(f"signature: {G.signature(patches)}")
    return 0


def cmd_cut(a: argparse.Namespace) -> int:
    """Split a painted job into parts that print with fewer, less visible supports (indx/cut.py)."""
    from indx import cut as CT
    job = Path(a.job)
    out = Path(a.out) if a.out else job.parent / f"{job.name}-cut"
    if out.resolve() == job.resolve():
        raise SystemExit("--out must be a new folder; the job folder (and any paint you saved in it) is left alone")
    for target in out.glob("*.3mf") if out.exists() else []:
        prev = json.loads((out / "cut.json").read_text()) if (out / "cut.json").exists() else {}
        known = {prev.get("project_sha256"), *prev.get("plate_sha256", {}).values()}
        if hashlib.sha256(target.read_bytes()).hexdigest() not in known:
            raise SystemExit(f"{target} was changed after this pipeline wrote it. Not touching {out}; use a new --out.")
    w = CT.Weights(overhang_deg=a.overhang, seam=a.seam_weight, part=a.part_cost)
    detach = [[float(v) for v in d.split(",")] for d in (a.detach or [])]
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None
    config = printer_config(load_inventory(ROOT / "config/printers" / f"{a.printer}.yaml")[0]) if a.printer else None
    remap = {int(x.split("=")[0]): int(x.split("=")[1]) for x in split(a.remap)} if a.remap else None
    r = CT.cut_job(job, out, project=Path(a.project) if a.project else None, detach=detach, find=split(a.find),
                   config=config, remap=remap,
                   avoid=split(a.avoid), max_parts=a.max_parts, w=w, pin_d=a.pin, pin_depth=a.pin_depth,
                   pins=not a.no_pins, free_main=a.free_main, use=Path(a.use) if a.use else None)
    rd = r.pop("_render")
    fine, slot, fsecs, objects, offs = rd["fine"], rd["slot"], rd["fsecs"], rd["objects"], rd["offs"]
    hex_of = _slot_hex(rd["config"])
    if not a.no_render:
        print("[5/6] Rendering seams and print layout")
        # seams on the assembled model
        col = np.array([hex_of(int(s)) for s in slot], dtype=object)
        from scipy.spatial import cKDTree
        pts = np.vstack([p for fs in fsecs for _, p in fs.rings]) if fsecs else np.zeros((0, 3))
        if len(pts):
            dense = []
            for fs in fsecs:
                for _, ring in fs.rings:
                    nxt = np.roll(ring, -1, 0)
                    for t in np.linspace(0, 1, 6, endpoint=False):
                        dense.append(ring + (nxt - ring) * t)
            near = cKDTree(np.vstack(dense)).query(fine.triangles_center, distance_upper_bound=0.6)[0] < 0.6
            col[near] = "#FF00D0"
            c0 = fsecs[0].center
            az = float(np.degrees(np.arctan2(c0[0], -c0[1])))
            focus = f"{c0[0]},{c0[1]},{c0[2]},0.3,{az:.0f}"
        else:
            focus = None
        render_preview(fine, col, out / "seams.png", focus=focus)
        # parts as laid out for printing, support-needing faces in red
        Vs, Fs, cs, n0 = [], [], [], 0
        for ob, o in zip(objects, offs):
            Vs.append(ob["Vr"] + [o[0], o[1], 0])
            Fs.append(ob["F"] + n0)
            n0 += len(ob["Vr"])
            m_ = trimesh.Trimesh(ob["Vr"], ob["F"], process=False)
            ov = (m_.face_normals[:, 2] < -np.cos(np.radians(a.overhang))) & (m_.triangles_center[:, 2] > 0.4)
            cs.append(np.where(ov, "#E0261B", np.array([hex_of(int(s)) for s in ob["slot"]], dtype=object)))
        lay = trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=False)
        big = 1 + int(np.argmax([np.ptp(ob["Vr"][:, 2]) for ob in objects[1:]])) if len(objects) > 1 else 0
        bc = objects[big]["Vr"].mean(0) + [offs[big][0], offs[big][1], 0]
        render_preview(lay, np.concatenate(cs), out / "parts.png", focus=f"{bc[0]},{bc[1]},{bc[2]},0.35,0")
        ov0 = (fine.face_normals[:, 2] < -np.cos(np.radians(a.overhang))) & (fine.triangles_center[:, 2] > 0.4)
        render_preview(fine, np.where(ov0, "#E0261B", np.array([hex_of(int(s)) for s in slot], dtype=object)),
                       out / "before.png", focus=focus)
    if not a.no_slice:
        print("[6/6] Slicing before and after with automatic organic supports (stats only, nothing is sent)")
        conf = dict(rd["config"])             # the config the parts were written with (--printer: current presets)
        conf.update({"support_material": "1", "support_material_auto": "1", "support_material_style": "organic",
                     "binary_gcode": "0"})
        P.write_ini(conf, out / "config_supports.ini")
        procs = {}
        jobs_ = [("before", Path(r["project"])), ("after", Path(r["out_3mf"]))]
        jobs_ += [(f"plate_{k}", Path(v)) for k, v in r.get("plates", {}).items()]
        for tag, proj in jobs_:
            g = out / f"_{tag}.gcode"
            procs[tag] = (g, subprocess.Popen([str(PRUSASLICER), "--load", str(out / "config_supports.ini"),
                                               "--export-gcode", "--output", str(g), str(proj)],
                                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        for tag, (g, pr_) in procs.items():
            log_ = pr_.communicate()[0]
            if pr_.returncode == 0 and g.exists():
                r.setdefault(tag, {})["slice"] = slice_stats(g)
                g.unlink()
            else:
                r["warnings"].append(f"{tag} slice failed: {log_[-300:]}")
    (out / "cut.json").write_text(json.dumps(r, indent=2))
    (out / "CUT.md").write_text(cut_md(r))
    from indx.review_html import build_dashboard
    build_dashboard(out, out / "CUT.html", printer=a.printer or r.get("physical_printer"))
    print(f"\nDone in {r['elapsed_s']} s -> {out}")
    for c in r["cuts"]:
        print(f"  cut at {c['center']}: seam {c['seam_mm']} mm ({c['seam_visible_mm']} visible), "
              f"section {c['cross_section_mm2']} mm², pin: {c['pin']}")
    b, af = r["before"], r["after"]
    print(f"  support scars {b['support_scars']} -> {af['support_scars']}, trapped supports {b['trapped_mm2']} -> "
          f"{af['trapped_mm2']} mm², support {b['support_cm3']} -> {af['support_cm3']} cm³ (estimate)")
    if "slice" in b and "slice" in af:
        print(f"  sliced with supports: {b['slice'].get('print_time')} / {b['slice'].get('total_grams')} g -> "
              f"{af['slice'].get('print_time')} / {af['slice'].get('total_grams')} g")
    if "slice" in r.get("plate_main", {}) and "slice" in r.get("plate_parts", {}):
        a_, b_ = r["plate_main"]["slice"], r["plate_parts"]["slice"]
        print(f"  as two plates: main {a_.get('print_time')} / {a_.get('total_grams')} g / {a_.get('toolchanges')} changes"
              f" + parts {b_.get('print_time')} / {b_.get('total_grams')} g / {b_.get('toolchanges')} changes")
    for wn in r["warnings"]:
        print(f"  WARNING: {wn}")
    return 0


def _slot_hex(conf: dict) -> callable:
    """Filament colors from a config (extruder_colour per tool)."""
    cols = [c.strip('"') for c in conf.get("extruder_colour", conf.get("filament_colour", "")).split(";")]
    return lambda s: cols[s - 1] if 0 < s <= len(cols) and cols[s - 1].startswith("#") else "#808080"


def cut_md(r: dict) -> str:
    b, af = r["before"], r["after"]
    sl = ""
    fmt = lambda x: f"{x.get('print_time')}, {x.get('total_grams')} g, {x.get('toolchanges')} tool changes"
    if "slice" in b and "slice" in af:
        sl = f"| Sliced with organic supports, all parts on one plate | {fmt(b['slice'])} | {fmt(af['slice'])} |\n"
    if "slice" in r.get("plate_main", {}) and "slice" in r.get("plate_parts", {}):
        sl += (f"| ... as two plates: main | | {fmt(r['plate_main']['slice'])} |\n"
               f"| ... as two plates: detached parts | | {fmt(r['plate_parts']['slice'])} |\n")
    cuts = "\n".join(f"| {i + 1} | {c['center']} | {c['seam_mm']} | {c['seam_visible_mm']} | {c['cross_section_mm2']} | "
                      f"{100 * c['along_color_edge']:.0f}% | {c['pin']} |" for i, c in enumerate(r["cuts"])) or "| - | no cuts | | | | | |"
    parts = "\n".join(f"| {p['name']} | {' x '.join(map(str, p['size_mm']))} | {p['print_up']} | {p['cuts'] or '-'} | "
                       f"{p['support_scars']} | {p['trapped_mm2']} | {p['support_cm3']} |" for p in r["parts"])
    sug = "\n".join(f"| {s['gain']} | {s['piece_center']} | {s['piece_mm2']} | {s['seam_visible_mm']} | "
                     f"{[c['center'] for c in s['cuts']]} |" for s in r.get("suggestions", [])[:8])
    warn = "\n".join(f"- {x}" for x in r["warnings"]) or "- none"
    return f"""# Cut plan: {Path(r['out_3mf']).name}

Made from `{r['project']}`. Open `{Path(r['out_3mf']).name}` in PrusaSlicer: each part is its own object, already
turned to its print orientation, with its paint. The same parts are also split into two plates
(`*-plate1-main.3mf`, `*-plate2-parts.3mf`): a part printed beside the main body adds tool changes on every
layer they share, so two plates are usually faster (compare below). Each detached part prints its inside in its
own main filament. Pin holes are **negative volumes** (move, resize or delete them
in the object list). They're sized for a {r['pin_diameter_mm']} mm pin; a piece of 1.75 mm filament fits.

![seams](seams.png)
Magenta = where the seams are on the assembled figure. The 4th panel is a close-up of the first cut.

![parts](parts.png)
Parts as laid out on the bed. Red = surfaces steeper than the overhang limit that need support.

![before](before.png)
The uncut model upright, for comparison.

| | Before (one piece, upright) | After |
|---|---|---|
| Support scars (mm², weighted by visibility) | {b['support_scars']} | {af['support_scars']} |
| Trapped supports (mm², boxed in by the model) | {b['trapped_mm2']} | {af['trapped_mm2']} |
| Support volume (cm³, estimate) | {b['support_cm3']} | {af['support_cm3']} |
{sl}
## Cuts
| # | Center (mm) | Seam (mm) | Visible seam (mm) | Cross-section (mm²) | Along a color edge | Pin |
|---|---|---|---|---|---|---|
{cuts}

## Parts
| Part | Size (mm) | Print "up" (model axes) | Cuts | Support scars | Trapped | Support cm³ |
|---|---|---|---|---|---|---|
{parts}

## Other pieces that could come off (best first)
| Gain | Piece center | Piece mm² | Visible seam mm | Cut(s) at |
|---|---|---|---|---|
{sug}

## Warnings
{warn}

## Before you print (human checklist)
- [ ] Seams in acceptable places (seams.png, then orbit in PrusaSlicer)
- [ ] Each part's orientation and supports look right; add paint-on supports or enforcers where needed
- [ ] Pin holes line up on both sides of each cut (same position in model space)
- [ ] Slice, inspect, then print yourself. Glue with CA or plastic cement; sand the seam lightly
"""


def cmd_propose(a: argparse.Namespace) -> int:
    """Ask the segmentation model on gojo to find named features; write them as reviewable strokes."""
    from indx import propose as PR
    job = Path(a.job)
    finds = {}
    for item in a.find.split(","):
        prompt, _, slot = item.partition("=")
        if not slot:
            raise SystemExit(f"--find needs prompt=slot pairs, e.g. 'eyebrows=yellow'; got {item!r}")
        finds[prompt.strip()] = slot.strip()
    center = [float(v) for v in a.center.split(",")] if a.center else None
    r = PR.propose(job, finds, center=center, size=a.size, min_views=a.min_views, min_share=a.min_share,
                   box_threshold=a.box_threshold, text_threshold=a.text_threshold,
                   out=Path(a.out) if a.out else None, device=a.device, max_cover=a.max_cover)
    for p, v in r["summary"].items():
        print(f"  {p:<16} -> T{v['slot']}: {v['mm2']} mm² found ({v['changes_mm2']} mm² would change), "
              f"detected in {v['views_with_detection']} views, {v['views_dropped_as_whole_figure']} dropped as whole-figure")
    print(f"review: {r['review']}  (masks per view: {r['sheets']})")
    print(f"if it looks right: prepare ... --overrides {r['overrides']} --out NEW_JOB")
    return 0


def review_md(name: str, r: dict, physical: str) -> str:
    rows = "\n".join(f"| T{s['slot']} | {s['name']} | `{s['color']}` | {100 * s['surface_share']:.1f}% | "
                     f"{s['grams'] if s['grams'] is not None else '?'} |" for s in r["slots_used"])
    sl = r["slice"]
    warn = "\n".join(f"- {w}" for w in r["warnings"]) or "- none"
    ck = r.get("checks")
    if ck:
        lines = "\n".join(f"- {'**FAIL**' if v.get('severity') == 'fail' else 'warn'} {v['kind']} ({v['check']}) at {v['center_mm']}: {v['detail']}" for v in ck["violations"][:15])
        checks_md = f"\n## Automatic checks: {ck['summary']}\n" + (lines + "\n" if lines else "") + \
                    (f"\n![violations](inspect/check_violations.png)\n" if ck.get("sheet") else "")
    else:
        checks_md = ""
    return f"""# Review: {name}

![preview](preview.png)

**Printer:** {r.get('printer', '?')} · **Print profile:** {r.get('print_preset', '?')} · **Nozzle:** {r.get('nozzle_mm', '?')} mm

**Size:** {' x '.join(map(str, r['mesh']['size_mm']))} mm · **Faces:** {r['mesh']['faces']:,} ·
**Est. time:** {sl.get('print_time', '?')} · **Filament:** {sl.get('total_grams', '?')} g ·
**Tool changes:** {sl.get('toolchanges', '?')} · **Mean color error (dE):** {r['mean_delta_e']}

| Tool | Filament | Color | Surface | Grams |
|---|---|---|---|---|
{rows}

Infill and interior use **T{r['infill_slot']}**.

## Warnings
{warn}
{checks_md}
## Before you print (human checklist)
- [ ] Open `{Path(r['files']['project_3mf']).name}` in PrusaSlicer and check the paint in the 3D view
- [ ] Filaments loaded on the printer match the table above
- [ ] Orientation and supports look right (supports are off unless you turn them on)
- [ ] Slice, inspect the preview, then send to **{physical or 'your printer'}** yourself
"""


def _find_job_3mf(src: Path) -> Path:
    """Resolve a job directory (or .3mf path) to its project .3mf file."""
    if not src.is_dir():
        return src
    rpt = src / "report.json"
    if rpt.exists():
        try:
            p = (json.loads(rpt.read_text()).get("files") or {}).get("project_3mf")
            if p and Path(p).exists():
                return Path(p)
        except Exception:
            pass
    named = src / f"{src.name}.3mf"
    if named.exists():
        return named
    found = sorted(src.glob("*.3mf"))
    return found[0] if found else named


def cmd_settings(a: argparse.Namespace) -> int:
    """Copy a job's project (or a saved .3mf) with different print settings. Paint, geometry and placement
    are copied byte for byte, so hand paint is kept; only the embedded config and height ranges change."""
    import zipfile
    src = _find_job_3mf(Path(a.source))
    if not src.exists():
        raise SystemExit(f"no project at {src}")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new folder")
    with zipfile.ZipFile(src) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    cfg = {}
    for line in entries.get("Metadata/Slic3r_PE.config", b"").decode().splitlines():
        if line.startswith("; ") and " = " in line:
            k, v = line[2:].split(" = ", 1)
            cfg[k.strip()] = v
    if not cfg:
        raise SystemExit(f"{src} has no embedded PrusaSlicer config")
    changed = {}
    if getattr(a, "restore_slots", None):
        ref_path = Path(a.from_config) if getattr(a, "from_config", None) else (
            Path(a.source) / "config.ini" if Path(a.source).is_dir() else None
        )
        if ref_path is None or not ref_path.exists():
            raise SystemExit("--restore-slots requires --from-config (an .ini, .3mf, or job folder)")
        if ref_path.is_dir():
            ref_path = ref_path / "config.ini" if (ref_path / "config.ini").exists() else _find_job_3mf(ref_path)
        slots_to_restore = [int(x) for x in a.restore_slots.split(",") if x.strip()]
        cfg, restored = UP.restore_slot_settings(cfg, UP.read_project_config(ref_path), slots_to_restore)
        changed.update(restored)
    for kv in a.set or []:
        k, v = (x.strip() for x in kv.split("=", 1))
        if k not in cfg:
            raise SystemExit(f"--set {kv!r}: {k!r} is not a setting in this project")
        changed[k] = (cfg[k], v)
        cfg[k] = v
    ranges = parse_layer_ranges(a.layer_range)
    rkey = "Metadata/Prusa_Slicer_layer_config_ranges.xml"
    if ranges and rkey in entries:
        # the project already has height ranges (maybe the user's own, with other settings in them):
        # a range with the same bounds (±0.5 mm) only gets its layer height changed; others are added
        import xml.etree.ElementTree as ET
        root = ET.fromstring(entries[rkey])
        obj = root.find("object")
        if obj is None:
            obj = ET.SubElement(root, "object", id="1")
        for lo, hi, h in ranges:
            hit = next((r for r in obj.findall("range") if abs(float(r.get("min_z")) - lo) <= 0.5
                        and abs(float(r.get("max_z")) - hi) <= 0.5), None)
            if hit is None:
                hit = ET.SubElement(obj, "range", min_z=f"{lo:g}", max_z=f"{hi:g}")
                ET.SubElement(hit, "option", opt_key="extruder").text = "0"
            opt = next((o for o in hit.findall("option") if o.get("opt_key") == "layer_height"), None)
            if opt is None:
                opt = ET.SubElement(hit, "option", opt_key="layer_height")
            opt.text = f"{h:g}"
        entries[rkey] = b'<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root)
    elif ranges:
        from indx.threemf import layer_ranges_xml
        entries[rkey] = layer_ranges_xml(ranges).encode()
    if a.keep_above:
        from indx.trim import keep_above
        entries = keep_above(entries, a.keep_above)
    entries["Metadata/Slic3r_PE.config"] = P.config_text(cfg).encode()
    # PrusaSlicer 3.0 reads a 2.x project's config only when Application names a PrusaSlicer version exactly
    m = entries["3D/3dmodel.model"]
    entries["3D/3dmodel.model"] = re.sub(rb'(<metadata name="Application">)[^<]*(</metadata>)',
                                         rb"\1PrusaSlicer-2.9.7\2", m[:4000], count=1) + m[4000:]
    out.mkdir(parents=True)
    project = out / f"{out.name}.3mf"
    with zipfile.ZipFile(project, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in entries.items():
            z.writestr(n, b)
    P.write_ini(cfg, out / "config.ini")
    P.write_ini({**cfg, "binary_gcode": "0"}, out / "config_stats.ini")
    stats, layer_tools_rep = {}, None
    if not a.no_slice:
        print("Slicing for stats (nothing is sent to the printer)")
        gcode = out / f"{out.name}_stats.gcode"
        r = subprocess.run([str(PRUSASLICER), "--load", str(out / "config_stats.ini"), "--export-gcode",
                            "--output", str(gcode), str(project)], capture_output=True, text=True)
        if r.returncode or not gcode.exists():
            raise SystemExit("slice failed: " + (r.stderr or r.stdout)[-600:])
        stats = slice_stats(gcode)
        from indx import engrave as EG
        layer_tools_rep = EG.layer_tool_report(gcode)
        gcode.unlink()
    sha = hashlib.sha256(project.read_bytes()).hexdigest()
    report = {"source": str(src.resolve()), "set": {k: {"was": o, "now": n} for k, (o, n) in changed.items()},
              "layer_ranges": ranges, "keep_above_mm": a.keep_above, "slice": stats, "layer_tools": layer_tools_rep,
              "files": {"project_3mf": str(project)},
              "project_sha256": sha, "sha256": sha}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    from indx.review_html import build_dashboard
    build_dashboard(out, layer_report=layer_tools_rep)
    for k, (o, n) in changed.items():
        print(f"  {k}: {o} -> {n}")
    for lo, hi, h in ranges:
        print(f"  layers {h:g} mm from z {lo:g} to {hi:g}")
    print(f"  time {stats.get('print_time')}, {stats.get('total_grams')} g, {stats.get('toolchanges')} tool changes")
    print(f"  {project}")
    return 0


def _slice_to_ascii(src: Path, out_gcode: Path) -> None:
    """Slice a .3mf (or job folder) into ASCII G-code using PrusaSlicer 2.9 CLI."""
    src_3mf = _find_job_3mf(src) if src.is_dir() else src
    ini = out_gcode.with_suffix(".ini")
    ini.write_text("binary_gcode = 0\n")
    r = subprocess.run([str(PRUSASLICER), "--export-gcode", str(src_3mf), "--load", str(ini),
                        "--output", str(out_gcode)], capture_output=True, text=True)
    if r.returncode or not out_gcode.exists():
        raise SystemExit("slice failed: " + (r.stderr or r.stdout)[-600:])


def _3mf_bed_and_colors(src: Path) -> tuple[tuple[float, float], dict[int, str], float]:
    """Read (bed_origin_xy, {slot: hex}, layer_height) from a 3MF if available."""
    import zipfile
    src_3mf = _find_job_3mf(src) if src.is_dir() else src
    if src_3mf.suffix.lower() != ".3mf" or not src_3mf.exists():
        return (0.0, 0.0), {}, 0.2
    with zipfile.ZipFile(src_3mf) as z:
        model = z.read("3D/3dmodel.model").decode("utf-8", errors="ignore")
        cfg_txt = z.read("Metadata/Slic3r_PE.config").decode("utf-8", errors="ignore") if "Metadata/Slic3r_PE.config" in z.namelist() else ""
    m = re.search(r'<item[^>]*transform="([^"]+)"', model)
    origin = (0.0, 0.0)
    if m:
        vals = [float(x) for x in m.group(1).split()]
        if len(vals) >= 12:
            origin = (vals[9], vals[10])
    cfg = {}
    for line in cfg_txt.splitlines():
        if line.startswith("; ") and " = " in line:
            k, v = line[2:].split(" = ", 1)
            cfg[k.strip()] = v.strip()
    cols_raw = cfg.get("extruder_colour") or cfg.get("filament_colour") or ""
    colors = {i + 1: c.strip('"') for i, c in enumerate(cols_raw.split(";")) if c.strip('"').startswith("#")}
    lh = float(cfg.get("layer_height") or 0.2)
    return origin, colors, lh


def cmd_layer_tools(a: argparse.Namespace) -> int:
    """Report per-layer tool visits, cheap visits (< --min-mm extruded), and 10 mm Z-band averages."""
    import tempfile
    from indx import engrave as EG
    src = Path(a.source)
    with tempfile.TemporaryDirectory() as td:
        if src.suffix.lower() == ".gcode":
            g = src
        else:
            g = Path(td) / "sliced.gcode"
            _slice_to_ascii(src, g)
        rep = EG.layer_tool_report(g, min_mm=a.min_mm)
    print(f"layers {rep['layers']}, swaps {rep['swaps']}, tool visits under {rep['min_mm']:g} mm: {rep['cheap_visits']}")
    for t, info in rep["cheap_by_tool"].items():
        print(f"  T{t}: {info['count']} cheap layers, z {info['z_min']}-{info['z_max']}")
    print("mean tools per layer by 10 mm band:", rep["mean_tools_by_10mm_band"])
    return 0


def cmd_gcode_face(a: argparse.Namespace) -> int:
    """Render frontmost External perimeter extrusions from G-code or 3MFs to inspect sliced lettering/details."""
    import tempfile
    from indx import engrave as EG
    x0, x1 = (float(v) for v in a.x.split(","))
    z0, z1 = (float(v) for v in a.z.split(","))
    bed = tuple(float(v) for v in a.origin.split(",")) if a.origin else None
    colors: dict[int, str] = {}
    lh = a.layer_height
    with tempfile.TemporaryDirectory() as td:
        gpaths = []
        for idx, raw in enumerate(a.sources):
            p = Path(raw)
            if p.suffix.lower() == ".gcode":
                gpaths.append(p)
            else:
                b, cols, p_lh = _3mf_bed_and_colors(p)
                if bed is None:
                    bed = b
                if not colors and cols:
                    colors = cols
                if lh is None:
                    lh = p_lh
                gp = Path(td) / f"{idx:02d}_{p.stem}.gcode"
                _slice_to_ascii(p, gp)
                gpaths.append(gp)
        out = EG.render_gcode_face(gpaths, Path(a.out), (x0, x1), (z0, z1), a.y_max,
                                   bed_origin=bed or (0.0, 0.0), slot_colors=colors or None,
                                   scale_px_mm=a.scale, layer_height=lh or 0.2)
    print(out)
    return 0


def _region_help() -> str:
    return ("box=X0,X1,Y0,Y1,Z0,Z1 (inf allowed), sphere=X,Y,Z,R, below=Z, above=Z or mask=FILE.npy "
            "(bool per face, or face indices); '&' intersects")


def _slot_l(paint, printer: str | None) -> dict[int, float]:
    """L* per slot from a printer inventory (name in config/printers/ or a .yaml path), else the project's colors."""
    from indx import paintfile as PF
    inv = None
    if printer:
        inv = Path(printer) if printer.endswith(".yaml") else ROOT / "config/printers" / f"{printer}.yaml"
    return PF.lightness(PF.slot_colors(paint, inv))


def cmd_layer_saver(a: argparse.Namespace) -> int:
    """`prepare --prune-layers` for any painted 3MF: merge small pieces that alone put their color on layers."""
    from indx import paintfile as PF
    from indx import regionpaint as RP
    paint = PF.load(_find_job_3mf(Path(a.source)))
    lh = a.layer_height or float(paint.config.get("layer_height") or 0.2)
    lab, info = RP.merge_layer_savers(paint.mesh, paint.labels, _slot_l(paint, a.printer), layer_height=lh,
                                      max_mm2=a.max_mm2, min_solo_layers=a.min_layers, min_delta_l=a.contrast,
                                      fixed=PF.regions_mask(paint.mesh, a.exempt))
    for r in info["pieces"]:
        print(f"  T{r['slot']} {r['area_mm2']:5.1f} mm² at {r['center_mm']} alone on {r['solo_layers']} layers -> T{r['to']}")
    print(f"layer savers: {info['merged']} pieces ({info['merged_mm2']} mm²), {info['solo_layers_saved']} solo layers "
          f"at {lh:g} mm")
    n = PF.write(paint, Path(a.out), PF.relabeled_codes(paint, lab))
    print(f"wrote {a.out} ({n:,} triangles repainted)")
    return 0


def cmd_fold_edges(a: argparse.Namespace) -> int:
    """Move garment edges onto the sculpted folds: tiled weak-texture clean_regions with holds."""
    from indx import paintfile as PF
    from indx import regionpaint as RP
    paint = PF.load(_find_job_3mf(Path(a.source)))
    mesh = paint.mesh
    keep_edges = tuple(int(s) for s in a.keep_edges.split(",")) if a.keep_edges else ()
    slots = ([int(s) for s in a.slots.split(",")] if a.slots
             else [int(s) for s in np.unique(paint.labels) if int(s) not in keep_edges])
    backdrop = PF.region_mask(mesh, a.backdrop) if a.backdrop else None
    hold = RP.fold_holds(mesh, paint.labels, PF.regions_mask(mesh, a.hold), keep_edges, a.min_piece, backdrop,
                         backdrop_reach_mm=a.backdrop_reach)
    print(f"holding {mesh.area_faces[hold].sum():.0f} of {mesh.area_faces.sum():.0f} mm²; slots {slots}", flush=True)
    origin = None
    if a.origin:
        origin = tuple(float(v) for v in a.origin.split(","))
        if len(origin) != 2:
            raise SystemExit("--origin takes X,Z")
    lab, info = RP.clean_regions_tiled(mesh, paint.labels, _slot_l(paint, a.printer), slots, hold,
                                       RP.RegionSpec(band_mm=a.band, w_data=a.w_data), a.tile, a.step, origin,
                                       log=lambda m: print("  " + m, flush=True))
    print(f"fold edges: {info['tiles']} tiles, changed {info['changed_mm2']} mm²")
    for (o, n_), mm2 in list(info["by_pair"].items())[:10]:
        print(f"  T{o}->T{n_}: {mm2} mm²")
    n = PF.write(paint, Path(a.out), PF.relabeled_codes(paint, lab))
    print(f"wrote {a.out} ({n:,} triangles repainted)")
    return 0


def _written_codes(src: Path):
    """What a save was painted on, as (explicit codes, labels, Paint or None): a 3MF, or a prepare job folder
    (its labels plus the exact hand paint its overrides carried)."""
    from indx import paintfile as PF
    if src.is_dir() and (src / "report.json").exists():
        state = D.load_state(src)
        codes = np.array([mmu_code(int(s)) for s in state["face_slot"]], dtype=object)
        report = json.loads((src / "report.json").read_text())
        for f in (report.get("overrides") or {}).get("files") or []:
            ov = UP.load_overrides(Path(f), state["mesh"].vertices, state["mesh"].faces)
            for i, cd in zip(ov["faces"], ov["codes"]):
                codes[int(i)] = str(cd)                       # keep-paint stores explicit codes
        return codes, np.asarray(state["face_slot"]), None
    paint = PF.load(_find_job_3mf(src))
    return paint.normalized(), paint.labels, paint


def cmd_merge_save(a: argparse.Namespace) -> int:
    """Diff a user's save against what it was painted on, drop named accidents, merge onto a newer version.

    1. hand paint = faces whose saved code differs from what was written (earlier hand paint included);
    2. `--drop` regions discard accidents (one-color fills without brush detail are listed as candidates);
    3. the kept strokes go on top, and within `--zone` mm of them the save's base wins over automatic fixes
       made since (`userpaint.merge_hand_zone`). Nothing else changes."""
    from indx import paintfile as PF
    saved_path = Path(a.saved)
    saved = PF.load(saved_path)
    backup = ROOT / "manual" / f"{saved_path.stem}_{time.strftime('%Y-%m-%d_%H%M%S')}.3mf"
    backup.parent.mkdir(exist_ok=True)
    backup.write_bytes(saved_path.read_bytes())
    print(f"backed up the save -> {backup}")
    written, written_labels, written_paint = _written_codes(Path(a.written))
    snorm = saved.normalized()
    if len(snorm) != len(written):
        raise SystemExit(f"the save has {len(snorm)} triangles, --written {len(written)}: different mesh")
    mesh = saved.mesh
    hand = snorm != written
    print(f"the save differs from what was written on {hand.sum():,} faces ({mesh.area_faces[hand].sum():.1f} mm²)")
    for r in UP.suspect_fills(mesh, hand, snorm, saved.labels, written_labels, a.fill_mm2):
        print(f"  possible accidental fill: {r['mm2']} mm² -> T{r['to']} (from {r['from']}) at {r['center_mm']}, "
              f"z {r['z_range'][0]}-{r['z_range'][1]}, no brush detail")
    onto = PF.load(_find_job_3mf(Path(a.onto))) if a.onto else written_paint
    if onto is None and a.out:
        raise SystemExit("--out needs --onto (a 3MF to write into) when --written is a job folder")
    if onto is not None and len(onto.codes) != len(snorm):
        raise SystemExit(f"--onto has {len(onto.codes)} triangles, the save {len(snorm)}: different mesh")
    before = onto.normalized() if onto is not None else written
    merged, keep, info = UP.merge_save(mesh, before, snorm, written, PF.regions_mask(mesh, a.drop), a.zone)
    print(f"kept {info['hand_faces']:,} hand-painted faces ({info['hand_mm2']} mm², {info['hand_split_faces']:,} with "
          f"brush detail); dropped {info['dropped_faces']:,} ({info['dropped_mm2']} mm²)")
    if a.hand_out:
        if Path(a.hand_out).exists():
            raise SystemExit(f"{a.hand_out} exists: pick a new overrides file (it may hold earlier hand paint)")
        idx = np.flatnonzero(keep)
        np.savez_compressed(a.hand_out, faces=idx.astype(np.int32), slot=saved.labels[idx].astype(np.int16),
                            codes=np.array([str(c) for c in snorm[idx]]),
                            fingerprint=UP.mesh_fingerprint(saved.vertices, saved.faces), as_seeds=np.array(False))
        print(f"hand paint -> {a.hand_out} (overrides format: prepare --overrides)")
    if onto is None or not a.out:
        return 0
    print(f"within {a.zone:g} mm of the strokes, {info['zone_faces_reverted']:,} faces ({info['zone_mm2_reverted']} mm²) "
          f"went back to what the save was painted against; changed elsewhere: {info['changed_outside_zone_and_strokes']}")
    solid = mmu_code(onto.base)
    codes = onto.codes.copy()
    for i in np.flatnonzero(merged != before):
        codes[i] = "" if merged[i] == solid else merged[i]
    n = PF.write(onto, Path(a.out), codes)
    print(f"wrote {a.out} ({n:,} triangles repainted)")
    return 0


# which way engraved text faces -> (depth axis, +1 if deeper engraving increases that coordinate)
_TEXT_VIEWS = {"front": (1, 1.0), "back": (1, -1.0), "left": (0, 1.0), "right": (0, -1.0), "top": (2, -1.0)}


def cmd_engraved_text(a: argparse.Namespace) -> int:
    """Paint engraved lettering inside --box from the sculpt's depth (`engrave.paint_engraved_text`)."""
    from indx import engrave as EG
    from indx import paintfile as PF
    paint = PF.load(_find_job_3mf(Path(a.source)))
    box = [float(v) for v in a.box.split(",")]
    if len(box) != 6:
        raise SystemExit("--box takes X0,X1,Y0,Y1,Z0,Z1")
    region = PF.region_mask(paint.mesh, "box=" + a.box)
    axis, inward = _TEXT_VIEWS[a.view]
    ua, va = [ax for ax in (0, 1, 2) if ax != axis]
    extent = (box[2 * ua], box[2 * ua + 1], box[2 * va], box[2 * va + 1])
    if not np.all(np.isfinite(extent)):
        raise SystemExit("--box must be finite along the text's two in-plane axes")
    faces, slots, codes, info = EG.paint_engraved_text(
        paint.mesh, region, a.background, a.letters, depth_axis=axis, inward_sign=inward, edge_mm=a.edge,
        core_mm=a.core, hole_mm2=a.hole, top_cutoff=a.drop_above, sub_depth=a.depth, extent=extent,
        base_slot=paint.base)
    A = paint.mesh.area_faces[faces]
    was = A[paint.labels[faces] == a.letters].sum()
    print(f"letters: {info['letter_pieces']} of {info['total_depth_pieces']} deep pieces, {info['letter_area_mm2']} mm²; "
          f"{info['faces']:,} faces, {info['split_faces']:,} split; T{a.letters} {info['text_area_mm2']} mm² "
          f"(was {was:.1f}); changed {A[slots != paint.labels[faces]].sum():.1f} mm²")
    if a.codes_out:
        np.savez_compressed(a.codes_out, faces=faces, slot=slots, codes=codes)
    new = paint.codes.copy()
    new[faces] = codes
    n = PF.write(paint, Path(a.out), new)
    print(f"wrote {a.out} ({n:,} triangles repainted)")
    return 0


def cmd_dashboard(a: argparse.Namespace) -> int:
    """Build an interactive offline HTML print & spool-swap dashboard (`REVIEW.html` / `CUT.html`)."""
    import tempfile
    from indx import engrave as EG
    from indx.review_html import build_dashboard

    job = Path(a.job)
    if not job.is_dir():
        raise SystemExit(f"expected a job folder, got {job}")

    compare_pair = None
    if a.compare:
        b_p, a_p = Path(a.compare[0]), Path(a.compare[1])
        compare_pair = (b_p, a_p, b_p.stem, a_p.stem)
    elif a.compare_job:
        old = Path(a.compare_job)
        for cand in ("preview.png", "audit_6views.png", "audit_macro.png"):
            if (old / cand).exists() and (job / cand).exists():
                compare_pair = (old / cand, job / cand, old.name, job.name)
                break

    layer_rep = None
    if a.gcode:
        layer_rep = EG.layer_tool_report(Path(a.gcode), min_mm=a.min_mm)
    elif a.slice_layers:
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "layers.gcode"
            _slice_to_ascii(job, g)
            layer_rep = EG.layer_tool_report(g, min_mm=a.min_mm)

    out = build_dashboard(
        job,
        out_path=Path(a.out) if a.out else None,
        printer=a.printer,
        compare_pair=compare_pair,
        layer_report=layer_rep,
        embed_images=a.embed_images,
    )
    print(out)
    if a.open:
        subprocess.run(["open", str(out)])
    return 0


def cmd_scan_sheet(a: argparse.Namespace) -> int:
    """Generate a printable 1:1 calibration scan mat (.pdf or .png) for photo-to-CAD reverse engineering."""
    from indx.scan_measure import generate_scan_sheet
    out = generate_scan_sheet(Path(a.out), page=a.page, dpi=a.dpi)
    print(f"wrote {out} ({a.page.upper()}, {a.dpi} DPI — print at 100% Actual Size, NO Fit-to-Page)")
    return 0


def cmd_scan_measure(a: argparse.Namespace) -> int:
    """Rectify a photo taken on the calibration scan mat and extract true-mm part dimensions & SVG profile."""
    from indx.scan_measure import measure_scan_photo
    out_dir = Path(a.out) if a.out else (ROOT / "jobs" / "_scans" / Path(a.photo).stem)
    rep = measure_scan_photo(
        Path(a.photo),
        out_dir,
        page=a.page,
        px_per_mm=a.px_per_mm,
        scale_check_mm=a.scale_check,
        simplify_mm=a.simplify,
        min_area_mm2=a.min_area,
    )
    print(f"rectified -> {rep['files']['rectified_png']}")
    print(f"overlay   -> {rep['files']['overlay_png']}")
    print(f"profile   -> {rep['files']['profile_svg']}")
    for p in rep["parts"]:
        circ = f" (circle Ø{p['circle_fit']['diameter_mm']} mm)" if p["circle_fit"]["is_circular"] else ""
        print(f"  Part {p['id']}: {p['width_mm']} x {p['height_mm']} mm, area {p['area_mm2']} mm²{circ}, "
              f"{len(p['holes'])} hole(s)")
        for hi, h in enumerate(p["holes"], 1):
            hc = f"Ø{h['circle_fit']['diameter_mm']} mm" if h["circle_fit"]["is_circular"] else f"{h['width_mm']}x{h['height_mm']} mm"
            print(f"    hole {hi}: {hc} at center {h['circle_fit']['center_mm']} mm")
    return 0


def _parse_spheres(specs: list[str] | None) -> list[tuple[float, float, float, float]]:
    out = []
    for sp in specs or []:
        vals = [float(x) for x in sp.split(",")]
        if len(vals) != 4:
            raise SystemExit(f"bad --protect {sp!r} (want x,y,z,radius)")
        out.append((vals[0], vals[1], vals[2], vals[3]))
    return out


def cmd_sculpt_panels(a: argparse.Namespace) -> int:
    """Segment a sculpted mesh (3MF, job folder, or mesh file) into groove-bounded panel IDs (.npy)."""
    from indx import sculpt as SC
    from indx.threemf import read_project
    src = _find_job_3mf(Path(a.source))
    if src.suffix.lower() == ".3mf":
        pr = read_project(src)
        mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    else:
        loaded = trimesh.load(str(src), force="mesh")
        mesh = loaded if isinstance(loaded, trimesh.Trimesh) else loaded.dump(concatenate=True)
    face_mask = None
    if a.shell is not None:
        sh = SC.shell_labels(mesh)
        face_mask = sh == a.shell
        if not face_mask.any():
            raise SystemExit(f"shell {a.shell} not found (available: 0..{int(sh.max())})")
    reg = SC.sculpt_regions(mesh, groove_deg=a.groove_deg, crease_deg=a.crease_deg,
                            dilate=a.dilate, face_mask=face_mask)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, reg)
    ok = reg >= 0
    n_panels = int(len(np.unique(reg[ok]))) if ok.any() else 0
    groove_pct = 100.0 * float((reg == -2).sum()) / max(int((reg != -1).sum()), 1)
    print(f"wrote {out}: {n_panels:,} panels, {groove_pct:.1f}% groove faces ({len(reg):,} total faces)")
    return 0


def cmd_clean_paint(a: argparse.Namespace) -> int:
    """Clean sub-triangle paint on a saved 3MF (optional groove-region fill + sub-triangle despeckle),
    patching only changed triangles so printer config and untouched hand paint stay byte-for-byte intact."""
    from indx import sculpt as SC
    from indx.threemf import read_project
    src = _find_job_3mf(Path(a.source))
    out = Path(a.out)
    if out.resolve() == src.resolve():
        raise SystemExit("--out must be a new .3mf path (never overwrite your saved project)")
    pr = read_project(src)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    orig = pr["codes"]
    codes = orig.copy()
    base = pr["base"]
    face_mask = None
    if a.shell is not None:
        sh = SC.shell_labels(mesh)
        face_mask = sh == a.shell
        if not face_mask.any():
            raise SystemExit(f"shell {a.shell} not found (available: 0..{int(sh.max())})")
    prot = _parse_spheres(a.protect)
    keep_slots = tuple(int(x) for x in a.keep_slots.split(",") if x.strip()) if a.keep_slots else ()
    if a.regions:
        reg = np.load(a.regions)
        if len(reg) != len(mesh.faces):
            raise SystemExit(f"regions {a.regions} has {len(reg)} faces, project has {len(mesh.faces)}")
        codes, finfo = SC.fill_sculpt_regions(
            mesh, codes, base, reg, min_share=a.fill_share, max_minor_mm2=a.fill_minor,
            keep_slots=keep_slots, protect_spheres=prot,
            symmetry_x=None if a.no_symmetry else a.mirror_x,
        )
        print(f"region fill: {finfo['filled_regions']} regions filled "
              f"({finfo.get('skipped_symmetric', 0)} symmetric skipped), "
              f"{finfo['changed_mm2']} mm² on {finfo['changed_faces']:,} triangles")
    if a.despeck > 0 or a.min_width > 0:
        codes, dinfo = SC.despeckle_subpaint(
            mesh, codes, base, min_mm2=a.despeck, min_width_mm=a.min_width,
            face_mask=face_mask, protect_spheres=prot,
        )
        print(f"despeckle: {dinfo['rounds']} round(s), {dinfo['changed_mm2']} mm² on {dinfo['changed_faces']:,} triangles")
    n_patched = SC.patch_3mf_paint(src, out, codes, orig_codes=orig)
    print(f"wrote {out} ({n_patched:,} triangles updated)")
    return 0


def cmd_audit(a: argparse.Namespace) -> int:
    """Enlarged macro seam & hidden-bleed audit: finds off-valley bleeds, frayed borders,
    and stray micro-islands across all angles (including undersides & tops) and renders
    zoomed-in macro close-ups + a 6-direction overview."""
    from indx import audit as AU

    src_arg = Path(a.source)
    src = _find_job_3mf(src_arg)
    out_dir = Path(a.out) if a.out else (src_arg / "audit" if src_arg.is_dir() else src.parent / f"audit-{src.stem}")
    rep = AU.audit_3mf(
        src, out_dir,
        top_k=a.top, contrast=a.contrast, res=a.res, valley_min_deg=a.valley_min_deg,
    )
    s = rep["summary"]
    print(f"audited {src} ({s['n_faces']:,} faces, height {s['height_mm']} mm): "
          f"{s['flagged_mm2']} mm² flagged ({s['off_valley_mm2']} off-valley, "
          f"{s.get('split_panel_mm2', 0.0)} split-panel, "
          f"{s['frayed_mm2']} frayed, {s['micro_island_mm2']} micro-islands, "
          f"{s.get('sub_dust_faces', 0):,} sub-tri dust faces ({s.get('sub_dust_mm2', 0.0)} mm²); "
          f"{s.get('total_components', '?')} color components) -> "
          f"{s['reported_hotspots']} hotspot(s)")
    for h in rep["hotspots"]:
        sp = f"T{h['slot_pair'][0]}<->T{h['slot_pair'][1]}" if h['slot_pair'][0] != h['slot_pair'][1] else f"T{h['slot_pair'][0]}"
        print(f"  #{h['rank']:2d} [{h['view_label']:9s}] {sp:7s} {h['area_mm2']:5.2f} mm² "
              f"({h['kind']}) @ {h['center_mm']}")
    if rep["audit_macro"]:
        print(f"macro sheet : {rep['audit_macro']}")
    print(f"6-view map  : {rep['audit_6views']}")
    if rep.get("audit_cutaways"):
        print(f"cutaways    : {rep['audit_cutaways']}")
    return 0


def cmd_qa(a: argparse.Namespace) -> int:
    """3-stage Paint-QA Gate: Stage 1 hotspots + Stage 2 depth-peeled occlusion, contact-zone
    and AO cavity mining + Stage 3 occluder-culled macro sheets & two-tier Gemini VLM judge."""
    from indx import audit_vlm as AV

    src_arg = Path(a.source)
    src = _find_job_3mf(src_arg)
    if not src.exists():
        raise SystemExit(f"no project .3mf found at {src}")
    out_dir = Path(a.out) if a.out else (src_arg / "qa" if src_arg.is_dir() else src.parent / f"qa-{src.stem}")

    # Load optional job metadata (slot names, declared sculpted features, hand-painted exemptions)
    slot_names: dict[int, str] | None = None
    feature_faces: dict[str, np.ndarray] | None = None
    hand_painted: np.ndarray | None = None
    job_dir = src_arg if src_arg.is_dir() else src.parent
    rpt_path = job_dir / "report.json"
    if rpt_path.exists():
        try:
            rj = json.loads(rpt_path.read_text())
            if rj.get("slots_used"):
                slot_names = {int(s["slot"]): str(s["name"]) for s in rj["slots_used"] if "slot" in s}
            ofiles = (rj.get("overrides") or {}).get("files") or []
            if ofiles:
                pr_tmp = T3.read_project(src)
                parts_h = [
                    UP.load_overrides(Path(f), pr_tmp["vertices"], pr_tmp["faces"])["faces"]
                    for f in ofiles if Path(f).exists()
                ]
                if parts_h:
                    hand_painted = np.unique(np.concatenate(parts_h))
        except Exception:
            pass
    f_npz = job_dir / "features.npz"
    if f_npz.exists():
        try:
            fz = np.load(f_npz)
            feature_faces = {str(nm): fz[f"f{i}_faces"] for i, nm in enumerate(fz["names"])}
        except Exception:
            pass

    if a.verify:
        tile_list = [t.strip() for t in a.verify.split(",") if t.strip()]
        vpath = AV.render_verify_tiles_offline(src, out_dir, tile_list, slot_names=slot_names)
        print(f"wrote offline Paint+Clay verification strips ({', '.join(tile_list)}): {vpath}")
        return 0

    rep = AV.qa_3mf(
        src,
        out_dir,
        slot_names=slot_names,
        feature_faces=feature_faces,
        hand_painted=hand_painted,
        max_tiles=a.max_tiles,
        peel_res=a.peel_res,
        no_vlm=a.no_vlm,
        worker_model=a.worker_model,
        boss_model=a.boss_model,
        max_escalate=a.max_escalate,
    )

    t = rep["timing_s"]
    s2 = rep["stage2_stats"]
    vlm = rep["vlm"]
    status = rep["verdict"]
    print(
        f"QA [{status}] {src} ({rep['mesh']['n_faces']:,} faces, {rep['mesh']['height_mm']} mm) "
        f"in {t['total']:.1f}s (S1={t['stage1']:.1f}s S2={t['stage2']:.1f}s ren={t['render']:.1f}s vlm={t['vlm']:.1f}s)"
    )
    print(
        f"  mined: {s2['occluded_pockets']['reported']} occluded pocket(s) "
        f"({s2['occluded_pockets']['occluded_mm2']} mm² hidden), "
        f"{s2['contact_zones']['reported']} contact zone(s), "
        f"{s2['ao_cavities']['reported']} AO cavity(ies) -> {s2['selected_tiles']} macro tile(s)"
    )
    if vlm.get("enabled"):
        confirmed = vlm.get("confirmed_defects") or []
        fps = vlm.get("false_positives") or []
        print(
            f"  VLM ({vlm['worker_model']} -> {vlm['boss_model']}): "
            f"{len(vlm.get('tier1_suspects') or [])} suspect(s) -> "
            f"{len(confirmed)} CONFIRMED defect(s), {len(fps)} false positive(s) fired "
            f"| cost ${vlm.get('cost_usd', 0.0):.4f}"
        )
        for d in confirmed:
            loc = d.get("center_mm", "exterior")
            print(f"    [DEFECT {d.get('severity', '?').upper():6s}] {d.get('tile_id'):3s} @ {loc}: {d.get('what_is_wrong')}")
            if d.get("suggested_fix"):
                print(f"      -> fix: {d['suggested_fix']}")
    else:
        print(f"  VLM: skipped ({vlm.get('skipped_reason', 'disabled')})")
        print(f"  {AV.NO_JUDGE_NOTE}")

    print(f"  exterior 8-view : {rep['files']['exterior_8views']}")
    if rep["files"].get("macro_sheet"):
        print(f"  macro sheet     : {rep['files']['macro_sheet']}")
    if rep["files"].get("verify_sheet"):
        print(f"  verify sheet    : {rep['files']['verify_sheet']}")
    print(f"  report          : {rep['files']['qa_report_md']}")
    return 1 if rep["verdict"] == "FAIL" else 0


def cmd_paint_zoom(a: argparse.Namespace) -> int:
    """Create a temporary enlarged copy of a painted 3MF (default 2.5x) for easy inspection
    and finer brush control in PrusaSlicer without touching the printable 3MF."""
    from indx import audit as AU

    src_arg = Path(a.source)
    src = _find_job_3mf(src_arg)
    out = Path(a.out) if a.out else src.with_name(f"{src.stem}-paintzoom-{int(round(a.scale * 100))}pct.3mf")
    info = AU.make_paint_zoom_3mf(src, out, scale=a.scale, contrast=a.contrast)
    print(f"wrote {info['out']} ({info['scale']}x enlarged"
          f"{', high-contrast audit palette' if info['contrast'] else ''})")
    print(f"paint in PrusaSlicer, save, then copy your paint back with:\n"
          f"  .venv/bin/python indx_pipeline.py transfer-paint {out} {src} --out <NEW.3mf>")
    return 0


def cmd_transfer_paint(a: argparse.Namespace) -> int:
    """Transfer exact mmu_segmentation paint (including all sub-triangle detail) from an
    enlarged paint-zoom 3MF back onto a target printable 3MF without changing scale,
    orientation, negative volumes, print settings, or M601 pauses."""
    from indx import audit as AU

    painted = _find_job_3mf(Path(a.painted))
    target = _find_job_3mf(Path(a.target))
    out = Path(a.out)
    info = AU.transfer_paint_3mf(painted, target, out)
    print(f"transferred paint from {painted.name} -> {out} "
          f"({info['updated_faces']:,} triangles updated, {info['sub_triangle_faces']:,} sub-triangle faces)")
    return 0


def cmd_snap_seams(a: argparse.Namespace) -> int:
    """Snap part seams onto exact concave valley floors (PyMaxflow min-cut) and optionally
    polish smooth color boundaries at sub-triangle resolution (PrusaSlicer TriangleSelector splits)."""
    from indx import sculpt as SC
    from indx import seams as SM
    from indx.threemf import read_project

    src_arg = Path(a.source)
    src = _find_job_3mf(src_arg)
    out = Path(a.out)
    if out.resolve() == src.resolve():
        raise SystemExit("--out must be a new .3mf path (never overwrite your saved project)")

    pr = read_project(src)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    orig = pr["codes"]
    base = pr["base"]

    face_mask = None
    if a.shell is not None:
        sh = SC.shell_labels(mesh)
        face_mask = sh == a.shell
        if not face_mask.any():
            raise SystemExit(f"shell {a.shell} not found (available: 0..{int(sh.max())})")

    true_lab = None
    state_path = Path(a.state) if a.state else (src_arg / "state.npz" if src_arg.is_dir() else src.parent / "state.npz")
    if state_path.is_dir():
        state_path = state_path / "state.npz"
    if state_path.exists():
        z = np.load(state_path)
        if "true_lab" in z and len(z["true_lab"]) == len(mesh.faces):
            true_lab = z["true_lab"].astype(float)
            print(f"loaded texture Lab cues from {state_path}")

    prot = _parse_spheres(a.protect)
    keep_slots = tuple(int(x) for x in a.keep_slots.split(",") if x.strip()) if a.keep_slots else ()
    spec = SM.SeamSnapSpec(
        band_mm=a.band,
        valley_deg=a.valley_deg,
        valley_min_deg=a.valley_min_deg,
        w_keep_valley=a.w_keep,
        min_island_mm2=a.min_island,
    )
    codes, info = SM.clean_seams_codes(
        mesh, orig, base, spec=spec, true_lab=true_lab,
        subpaint_depth=a.subpaint, subpaint_smooth_iters=a.subpaint_iters,
        subpaint_crease_deg=a.subpaint_crease,
        protect_spheres=prot, keep_slots=keep_slots, face_mask=face_mask,
        preserve_existing_subpaint=not a.no_preserve_subpaint,
    )
    si, bi = info["snap"], info["subpaint"]
    print(f"valley snap: {si['changed_faces']:,} faces ({si['changed_mm2']} mm²) across "
          f"{si.get('components_solved', 0)} seam band(s)")
    if a.subpaint > 0:
        print(f"sub-triangle polish (depth={bi['depth']}): {bi['split_faces']:,} / {bi['candidate_faces']:,} "
              f"smooth border triangles split")
    n_patched = SC.patch_3mf_paint(src, out, codes, orig_codes=orig)
    print(f"wrote {out} ({n_patched:,} triangles updated)")
    return 0


def cmd_smooth_edges(a: argparse.Namespace) -> int:
    """Smooth ragged color edges of any painted 3MF at sub-triangle detail (indx/edge_smooth.py)."""
    from indx import edge_smooth as ES
    from indx import sculpt as SC
    from indx.threemf import read_project
    src = _find_job_3mf(Path(a.source))
    out = Path(a.out)
    if out.resolve() == src.resolve():
        raise SystemExit("--out must be a new .3mf path (never overwrite your saved project)")
    pr = read_project(src)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    protect = np.zeros(len(mesh.faces), bool)
    c = mesh.triangles_center
    for x, y, z, r in _parse_spheres(a.protect):
        protect |= np.linalg.norm(c - np.array([x, y, z]), axis=1) < r
    codes, info = ES.smooth_edges(mesh, pr["codes"], pr["base"], smooth_mm=a.smooth, band_mm=a.band,
                                  thin_mm=a.thin, long_mm=a.long, min_piece_mm2=a.min_piece,
                                  protect=protect, hold_detail=not a.free_detail, zone_mm=a.zone)
    print(f"edge smoothing: {info['changed_faces']:,} faces changed in a {info['band_faces']:,}-face band "
          f"({info['split_faces']:,} split, {info.get('held_faces', 0):,} held) in {info['seconds']} s")
    n = SC.patch_3mf_paint(src, out, codes, orig_codes=pr["codes"])
    print(f"wrote {out} ({n:,} triangles updated)")
    return 0


def cmd_mirror_paint(a: argparse.Namespace) -> int:
    """Mirror sub-triangle brush paint from one side of a symmetric 3MF onto the other side."""
    from indx import sculpt as SC
    from indx.threemf import read_project
    src = _find_job_3mf(Path(a.source))
    out = Path(a.out)
    if out.resolve() == src.resolve():
        raise SystemExit("--out must be a new .3mf path (never overwrite your saved project)")
    pr = read_project(src)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    orig = pr["codes"]
    skip = {int(x) for x in a.skip_shells.split(",") if x.strip()} if a.skip_shells else set()
    codes, info = SC.mirror_subpaint(mesh, orig, pr["base"], source_side=a.source_side,
                                     mirror_x=a.mirror_x, skip_shells=skip)
    n_patched = SC.patch_3mf_paint(src, out, codes, orig_codes=orig)
    print(f"mirrored from {a.source_side} across x={a.mirror_x:g}: {n_patched:,} triangles updated "
          f"(gap median {info['mirror_gap_median_mm']} mm, p99 {info['mirror_gap_p99_mm']} mm) -> {out}")
    return 0


def cmd_add_supports(a: argparse.Namespace) -> int:
    """Add modeled breakaway support struts directly into a 3MF as editable ModelPart sub-volumes."""
    from indx import supports as SUP
    src = _find_job_3mf(Path(a.source))
    if not src.exists():
        raise SystemExit(f"no project at {src}")
    out_arg = Path(a.out)
    if out_arg.suffix.lower() == ".3mf":
        out_3mf = out_arg
        out_dir = out_arg.parent
        tag = out_arg.stem
    else:
        out_dir = out_arg
        out_dir.mkdir(parents=True, exist_ok=True)
        out_3mf = out_dir / f"{src.stem}-supports.3mf"
        tag = out_3mf.stem
    if out_3mf.resolve() == src.resolve():
        raise SystemExit("--out must be a new .3mf path (never overwrite your saved project)")

    at_pts = []
    for sp in a.at or []:
        vals = [float(x) for x in sp.split(",")]
        if len(vals) != 3:
            raise SystemExit(f"bad --at {sp!r} (want X,Y,Z)")
        at_pts.append(vals)
    explicit = []
    for sp in a.strut or []:
        if ":" not in sp:
            raise SystemExit(f"bad --strut {sp!r} (want X1,Y1,Z1:X2,Y2,Z2)")
        p0_s, p1_s = sp.split(":", 1)
        p0, p1 = [float(x) for x in p0_s.split(",")], [float(x) for x in p1_s.split(",")]
        if len(p0) != 3 or len(p1) != 3:
            raise SystemExit(f"bad --strut {sp!r} (want X1,Y1,Z1:X2,Y2,Z2)")
        explicit.append((p0, p1))

    is_fdm = a.style == "fdm"
    allow_m2m = bool(a.allow_on_model) and not bool(a.bed_only)
    if not is_fdm and not a.bed_only:
        allow_m2m = True
    spec = SUP.SupportSpec(
        style=a.style,
        contact=a.contact,
        z_gap=a.z_gap,
        pad_diameter=a.pad,
        wall_thickness=a.wall,
        rib_span=a.span,
        foot_diameter=a.foot if a.foot is not None else (10.0 if is_fdm else 7.0),
        use_fins=not a.no_fins,
        use_braces=not a.no_braces,
        tip_diameter=a.tip,
        tip_embed=a.embed,
        shaft_diameter=a.shaft,
        islands_only=a.islands_only,
        island_min_prominence=a.min_prominence,
        max_angle_deg=a.max_angle if a.max_angle is not None else (25.0 if is_fdm else 42.0),
        overhang_deg=a.overhang,
        spacing_mm=a.spacing,
        min_island_mm2=a.min_island,
        min_height_mm=a.min_height if a.min_height is not None else (12.0 if a.islands_only else 8.0),
        allow_on_model=allow_m2m,
        max_struts=a.max_struts,
    )
    res = SUP.add_supports_to_3mf(
        src, out_3mf, spec=spec, at_points=at_pts, explicit_struts=explicit, auto=a.auto, slot=a.slot,
    )
    bed_mesh = res.pop("bed_mesh")
    strut_meshes = res.pop("strut_meshes_bed")
    if res["count"] == 0:
        print("No overhangs needed modeled supports under the current thresholds.")
        return 0

    preview = None
    if not a.no_render and strut_meshes:
        ov = (bed_mesh.face_normals[:, 2] < -np.cos(np.radians(a.overhang))) & (bed_mesh.triangles_center[:, 2] > 0.5)
        model_cols = np.where(ov, "#D96B52", "#B8B8B8")
        Vs = [bed_mesh.vertices] + [m.vertices for m in strut_meshes]
        Fs = [bed_mesh.faces]
        off = len(bed_mesh.vertices)
        for m in strut_meshes:
            Fs.append(m.faces + off)
            off += len(m.vertices)
        # Color fins emerald, pillars bright teal-green, trusses cyan-blue so each FDM part reads clearly
        n_fin = res.get("fin_count", 0)
        n_pil = res.get("pillar_count", 0)
        col_chunks = [model_cols]
        for idx_m, m in enumerate(strut_meshes):
            if idx_m < n_fin:
                c_hex = "#16B877"
            elif idx_m < n_fin + n_pil:
                c_hex = "#22D39A"
            else:
                c_hex = "#28A9E0"
            col_chunks.append(np.full(len(m.faces), c_hex, dtype=object))
        combo = trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=False)
        first_item = (res.get("fins") or res.get("struts"))[0]
        t0 = first_item["tip_mm"]
        az = float(np.degrees(np.arctan2(t0[0], -t0[1]))) if (t0[0] or t0[1]) else 0.0
        focus = f"{t0[0]},{t0[1]},{t0[2]},0.35,{az:.0f}"
        preview = render_preview(combo, np.concatenate(col_chunks), out_dir / f"{tag}_supports.png", focus=focus)
        res["preview"] = str(preview) if preview else None

    (out_dir / f"{tag}_supports.json").write_text(json.dumps(res, indent=2))
    by_kind: dict[str, int] = {}
    for fn in res.get("fins", []):
        by_kind["fdm-fin"] = by_kind.get("fdm-fin", 0) + 1
    for st in res.get("struts", []):
        by_kind[st["kind"]] = by_kind.get(st["kind"], 0) + 1
    for _ in res.get("trusses", []):
        by_kind["fdm-truss"] = by_kind.get("fdm-truss", 0) + 1
    kind_str = ", ".join(f"{n} {k}" for k, n in sorted(by_kind.items()))
    gap_note = f", contact={res['contact']}" + (f" (z-gap {res['z_gap_mm']} mm)" if res["style"] == "fdm" else "")
    ext_label = "matched to paint" if res.get("match_color") else f"T{res['extruder']}"
    print(f"added {res['count']} modeled support volume(s) [{res['style']}{gap_note}] "
          f"({kind_str}, {ext_label}) -> {out_3mf}")
    if "overhang_coverage_pct" in res:
        print(f"overhang coverage: {res['overhang_coverage_pct']}%")
        for ui in res.get("uncovered_islands", []):
            print(f"  warn: uncovered overhang island ({ui['area_mm2']} mm², {ui['covered_pct']}% covered) "
                  f"at {ui['center_mm']} z={ui['z_range_mm']}")
    for fn in res.get("fins", []):
        print(f"  fin #{fn['index']:>2} T{fn.get('extruder', '?')} arc={fn['arc_length_mm']} mm  z={fn['length_mm']} mm  mid={fn['tip_mm']}")
    for st in res.get("struts", []):
        print(f"  #{st['index']:>2} T{st.get('extruder', '?')} {st['kind']:<15} tip={st['tip_mm']} -> base={st['base_mm']} "
              f"({st['length_mm']} mm, lean {st['max_lean_deg']}°)")
    for tr in res.get("trusses", []):
        print(f"  truss #{tr['index']:>2} T{tr.get('extruder', '?')} pillars {tr['pillars'][0]}-{tr['pillars'][1]} "
              f"(dist {tr['distance_mm']} mm, {tr['n_diagonals']} diag, bed_tie={tr['has_bed_tie']})")
    if preview:
        print(f"preview: {preview}")
    return 0


def cmd_halftone(a: argparse.Namespace) -> int:
    """Create a cyclic-tool PrusaSlicer 3MF and halftone-modulated multi-color G-code (Reiner 2014
    + RGB->CMYKW / N-spool optical mixing) for Prusa XL 5T or CORE One+ INDX 8T.
    Never uploads G-code or starts any printer — open the output .gcode in PrusaSlicer G-code Viewer."""
    from indx import halftone as HT

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    inv_path = ROOT / "config" / "printers" / f"{a.printer}.yaml"
    if not inv_path.exists():
        raise SystemExit(f"printer inventory not found: {inv_path}")
    inv, loaded_slots = load_inventory(inv_path)
    cfg = printer_config(inv)
    bw, bd = _bed_size(cfg)
    bed_center = (bw / 2.0, bd / 2.0)

    is_xl025 = a.printer.startswith("xl")
    lh = a.layer_height if a.layer_height is not None else (0.08 if is_xl025 else 0.12)
    flh = a.first_layer_height if a.first_layer_height is not None else max(lh, 0.12)

    # Resolve active tool slots & spool colors
    if a.slots:
        wanted = [int(x) for x in a.slots.split(",") if x.strip()]
        slot_by_id = {s.slot: s for s in loaded_slots}
        active_slots = [slot_by_id[i] for i in wanted if i in slot_by_id]
    else:
        active_slots = loaded_slots
    slot_ids = [s.slot for s in active_slots]
    if a.colors:
        palette_hex = [c.strip() for c in a.colors.split(",") if c.strip()]
        if len(palette_hex) != len(slot_ids):
            slot_ids = list(range(1, len(palette_hex) + 1))
    else:
        palette_hex = [s.color for s in active_slots]

    # Update filament display colours in 3MF config so PrusaSlicer G-code Viewer renders true colors
    if "extruder_colour" in cfg:
        ex_cols = cfg["extruder_colour"].split(";")
        for sid, hx in zip(slot_ids, palette_hex):
            if 1 <= sid <= len(ex_cols):
                ex_cols[sid - 1] = hx
        cfg["extruder_colour"] = ";".join(ex_cols)

    # Configure PrusaSlicer for clean ASCII per-layer cyclic halftone slicing
    cfg["binary_gcode"] = "0"
    cfg["layer_height"] = f"{lh:g}"
    cfg["first_layer_height"] = f"{flh:g}"
    cfg["wipe_tower"] = "0"
    cfg["external_perimeters_first"] = "0"
    if "enable_arc_fitting" in cfg:
        cfg["enable_arc_fitting"] = "disabled"
    if "arc_fitting" in cfg:
        cfg["arc_fitting"] = "disabled"
    if a.vase or a.vase_shape:
        # Hollow open-top vase with multi-perimeter wall so inner perimeters prime each tool cleanly
        cfg["fill_density"] = "0%"
        cfg["top_solid_layers"] = "0"
        cfg["bottom_solid_layers"] = str(max(6, int(round(1.0 / max(lh, 0.05)))))
        cfg["perimeters"] = str(a.perimeters)
        if "ensure_vertical_shell_thickness" in cfg:
            cfg["ensure_vertical_shell_thickness"] = "disabled"
        cfg["seam_position"] = "rear"

    # Build or load mesh
    face_rgb_srgb = None
    if a.vase_shape:
        a.vase = True
        mesh = HT.make_vase_mesh(shape=a.vase_shape, height_mm=a.height or 160.0,
                                 diameter_mm=a.vase_diameter)
        name = f"halftone-{a.vase_shape}-{a.printer}"
        has_mesh_tex = False
    elif a.swatch or not a.model:
        mesh = HT.make_swatch_mesh(diameter_mm=a.swatch_diameter, height_mm=a.height or 30.0)
        name = f"halftone-swatch-{a.printer}"
        has_mesh_tex = False
    else:
        src = Path(a.model)
        if not src.exists():
            raise SystemExit(f"model not found: {src}")
        if a.image:
            # 2D image mapping: load raw geometry directly without unnecessary texture subdivision
            loaded = trimesh.load(str(src), force="mesh")
            mesh = loaded if isinstance(loaded, trimesh.Trimesh) else loaded.dump(concatenate=True)
            if not a.z_up:
                mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            if a.height:
                mesh.apply_scale(a.height / max(float(mesh.extents[2]), 1e-6))
            lo, hi = mesh.bounds
            mesh.apply_translation([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
            has_mesh_tex = False
        else:
            mesh, face_rgb_lin, _ = C.load_model(str(src), height_mm=a.height or 80.0, y_up=not a.z_up, max_edge_mm=None)
            face_rgb_srgb = HT.linear_to_srgb(face_rgb_lin)
            has_mesh_tex = True
        name = f"{slug(src.stem)}-halftone-{a.printer}"

    # Resolve image / texture sampler
    image_path = Path(a.image) if a.image else None
    if image_path is None and not has_mesh_tex:
        image_path = HT.make_test_gradient_image(out_dir / "calibration_chart.png")

    z_max = float(mesh.bounds[1, 2] - mesh.bounds[0, 2])
    spec = HT.HalftoneSpec(
        mode=a.mode,
        screen=a.screen,
        step_mm=a.step,
        pitch_mm=a.pitch if a.pitch is not None else (1.25 if is_xl025 else 1.8),
        columns=a.columns,
        max_cell_colors=a.max_cell_colors,
        recess_mm=a.recess if a.recess is not None else (0.42 if is_xl025 else 0.58),
        protrude_mm=a.protrude,
        softness=a.softness,
        proud_flow=a.proud_flow,
        recess_flow=a.recess_flow,
        skip_first_mm=max(flh + 0.02, 0.22),
    )
    sep = HT.PaletteSeparator(palette_hex, mode=spec.mode, max_colors=spec.max_cell_colors)

    # Write cyclic-layer 3MF (PrusaSlicer native custom_gcode_per_print_z.xml)
    base_3mf = out_dir / f"{name}_base.3mf"
    cyclic_3mf = out_dir / f"{name}_cyclic.3mf"
    face_slots = np.full(len(mesh.faces), slot_ids[0], dtype=np.int32)
    write_painted_3mf(base_3mf, mesh.vertices, mesh.faces, face_slots, name=name,
                      base_extruder=slot_ids[0], bed_center=bed_center, config=cfg)
    HT.inject_cyclic_toolchanges_into_3mf(base_3mf, cyclic_3mf, z_max=z_max,
                                          layer_height=lh, first_layer_height=flh,
                                          slots=slot_ids, colors=palette_hex)
    base_3mf.unlink(missing_ok=True)

    # Render optical gamut & halftone simulation preview when using a 2D image
    prev_info = {}
    if image_path is not None:
        ext_r = max(float(mesh.extents[0]), float(mesh.extents[1])) * 0.5
        prev_info = HT.render_halftone_preview(
            image_path, sep, spec, out_dir / f"{name}_preview.png",
            circumference_mm=(2.0 * np.pi * ext_r) / max(a.repeat, 0.1), height_mm=z_max, layer_height=lh,
            contrast=a.contrast, saturation=a.saturation, sharpen=a.sharpen, repeat=a.repeat,
            gamma=a.gamma, white_balance=a.white_balance, smooth=a.smooth, z_pad_frac=a.z_pad,
            frame_back=a.frame_back, frame_arc_deg=a.frame_arc,
        )

    raw_gcode = out_dir / f"{name}_raw.gcode"
    out_gcode = out_dir / f"{name}.gcode"
    proc_info = {}
    stats = {}
    if not a.no_slice:
        print(f"Slicing cyclic-layer 3MF with PrusaSlicer ({a.printer}, {lh:g} mm layers, {len(slot_ids)} tools; nothing is sent to the printer)...")
        r = subprocess.run([str(PRUSASLICER), "--export-gcode", "--output", str(raw_gcode), str(cyclic_3mf)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not raw_gcode.exists():
            raise SystemExit("PrusaSlicer slice failed: " + (r.stderr or r.stdout)[-600:])

        ext = HT.scan_gcode_extents(raw_gcode.read_text(errors="ignore").splitlines())
        if image_path is not None:
            sampler = HT.ImageSampler(
                image_path, mapping=a.mapping,
                center_xy=(ext["cx"], ext["cy"]),
                z_range=(ext["z_min"], ext["z_max"]),
                x_range=(ext["x_min"], ext["x_max"]),
                rot_deg=a.rot, repeat_u=a.repeat,
                contrast=a.contrast, saturation=a.saturation,
                sharpen=a.sharpen, z_pad_frac=a.z_pad,
                gamma=a.gamma, white_balance=a.white_balance,
                smooth=a.smooth, frame_back=a.frame_back,
                frame_arc_deg=a.frame_arc,
                circumference_mm=float(ext.get("ref_circ_mm", 0.0)),
            )
        else:
            sampler = HT.MeshTextureSampler(mesh, face_rgb_srgb, bed_center=(ext["cx"], ext["cy"]))

        proc_info = HT.process_gcode(raw_gcode, out_gcode, sampler=sampler, separator=sep, spec=spec)
        stats = slice_stats(out_gcode)
        if not a.keep_raw:
            raw_gcode.unlink(missing_ok=True)

    post_cmd = (
        f"{sys.executable} {ROOT / 'tools' / 'halftone_postprocess.py'} "
        f"--image {image_path or 'IMAGE.png'} --printer {a.printer} --mapping {a.mapping} "
        f"--mode {spec.mode} --screen {spec.screen} --pitch {spec.pitch_mm:g} --recess {spec.recess_mm:g}"
    )
    report = {
        "printer": a.printer,
        "layer_height_mm": lh,
        "slots": slot_ids,
        "palette_hex": palette_hex,
        "cyclic_3mf": str(cyclic_3mf.resolve()),
        "halftone_gcode": str(out_gcode.resolve()) if out_gcode.exists() else None,
        "preview": prev_info.get("preview"),
        "gamut_rmse_rgb": prev_info.get("gamut_rmse_rgb"),
        "process": proc_info,
        "slice": stats,
        "prusaslicer_post_process_cmd": post_cmd,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"cyclic 3MF:     {cyclic_3mf}")
    if out_gcode.exists():
        print(f"halftone gcode: {out_gcode} ({proc_info.get('loops_modulated', 0)} loops, "
              f"{proc_info.get('segments_generated', 0):,} segments, tools={proc_info.get('tools_modulated')})")
        print(f"slice stats:    time {stats.get('print_time')}, {stats.get('total_grams')} g, "
              f"{stats.get('toolchanges')} tool changes")
    if prev_info:
        print(f"preview:        {prev_info['preview']} (gamut RMSE {prev_info['gamut_rmse_rgb']}/255)")
    print(f"PrusaSlicer GUI post-process hook:\n  {post_cmd}")
    return 0


def cmd_remove_bg(a) -> int:
    from indx import bgremove as BG
    results = BG.remove_background(
        a.images,
        out=a.out,
        bg=a.bg,
        crop=a.crop,
        pad=a.pad,
        square=a.square,
        threshold=a.threshold,
        save_mask=a.save_mask,
        image_size=a.image_size,
        max_send_side=a.max_send_side,
        batch_size=a.batch_size,
        host=a.host,
        device=a.device,
    )
    for r in results:
        ow, oh = r["original_size"]
        w, h = r["size"]
        extra = f", mask: {r['mask_output']}" if r["mask_output"] else ""
        print(f"{Path(r['input']).name} -> {r['output']} "
              f"({ow}x{oh} -> {w}x{h}, fg {r['fg_coverage_pct']}%, bg={r['background']}, "
              f"{r['elapsed_s']}s on {r['device']}{extra})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="map a textured model onto the filaments loaded in a printer")
    p.add_argument("model")
    p.add_argument("--height", type=float, required=True, help="final height in mm")
    p.add_argument("--max-colors", type=int, default=8)
    p.add_argument("--slots", help="only use these slots, e.g. 1,3,5")
    p.add_argument("--max-edge", type=float, default=0.8, help="subdivide until 90%% of edges are below this (mm)")
    p.add_argument("--smooth", type=int, default=2, help="majority-smoothing passes")
    p.add_argument("--min-island", type=float, default=4.0, help="merge color patches smaller than this (mm^2)")
    p.add_argument("--regions", type=int, default=16, help="color regions to map as units (0 = per triangle)")
    p.add_argument("--base", type=int, help="slot for infill/interior (default: most-used color)")
    p.add_argument("--print-preset", help="override the print profile")
    p.add_argument("--place-rot", type=float, default=0.0,
                   help="turn the object about Z on the bed (degrees; paint coordinates unchanged)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="PrusaSlicer setting for this job only, on top of the printer profile "
                        "(e.g. idle_temperature=170); repeatable")
    p.add_argument("--layer-range", action="append",
                   help="ZMIN:ZMAX=HEIGHT, e.g. 93:120=0.08 for finer layers on a head (repeatable; mm on the bed)")
    p.add_argument("--z-up", action="store_true", help="input is already Z-up (STL/OBJ from CAD)")
    p.add_argument("--printer", help="printer inventory in config/printers/ (indx, xl-025); overrides --inventory")
    p.add_argument("--inventory", default=str(ROOT / "config/filaments.yaml"))
    p.add_argument("--name")
    p.add_argument("--out")
    p.add_argument("--no-slice", action="store_true")
    p.add_argument("--keep-gcode", action="store_true")
    p.add_argument("--open", action="store_true", help="open the project in PrusaSlicer when done")
    p.add_argument("--edits", help="YAML of targeted paint edits (see indx/details.py)")
    p.add_argument("--parts", help="YAML naming segmentation patches and their filaments (see indx/segment.py)")
    p.add_argument("--overrides", action="append",
                   help="hand paint from PrusaSlicer (made by `keep-paint`); repeatable. Exact paint is applied last; "
                        "--as-seeds strokes seed the labeling solver")
    p.add_argument("--enclosed", type=float, default=0.15,
                   help="openness below which a patch counts as an enclosed cavity and gets one filament (0 = off)")
    p.add_argument("--clean-regions", action="store_true",
                   help="run crease-aware region cleanup (blotch merge, graph cut, sub-nozzle thin removal) before features")
    p.add_argument("--prune-layers", action="store_true",
                   help="merge small low-contrast pieces (<= 30 mm²) that uniquely add a color to >= 3 print layers")
    p.add_argument("--smooth-edges", action="store_true",
                   help="smooth ragged color edges at sub-triangle detail (indx/edge_smooth.py); keeps hand paint, "
                        "eyes/mouths, small pieces and long thin strokes")

    q = sub.add_parser("inspect", help="close-up renders: texture / painted / x-ray, with a mm grid")
    q.add_argument("job", help="job folder from prepare")
    q.add_argument("--view", default="front", choices=list(D.VIEWS))
    q.add_argument("--panels", help="any of texture,painted,xray (xray = enclosure map). "
                   "Default: texture,painted for close-ups, painted for --angles")
    q.add_argument("--section", help="cut the model and keep one side, e.g. 'y>-9' (look inside a mouth from the front)")
    q.add_argument("--angles", action="store_true", help="3x3 orbit sheet around the center (first panel type only)")
    q.add_argument("--center", help="x,y,z in model mm (default: head of a figurine)")
    q.add_argument("--size", type=float, help="width of the close-up in mm (default: 22%% of height)")
    q.add_argument("--label", help="output file name (without .png)")
    g = sub.add_parser("segment", help="split a region into patches along texture/shape edges and number them")
    g.add_argument("job")
    g.add_argument("--center", required=True, help="x,y,z of the region (use --center=... if x is negative)")
    g.add_argument("--radius", type=float, required=True, help="region radius in mm")
    g.add_argument("--k", type=float, default=1.5, help="higher = fewer, bigger patches")
    g.add_argument("--a0", type=float, default=0.5, help="area floor (mm²) in the merge rule")
    g.add_argument("--min-area", type=float, default=0.15, help="merge patches smaller than this (mm²)")
    g.add_argument("--label-min", type=float, default=0.3, help="only number patches at least this big (mm²)")
    g.add_argument("--size", type=float, help="render width in mm (default 2 x radius)")
    g.add_argument("--section", help="cut the model for the render, e.g. 'y>-9'")
    g.add_argument("--label")
    pp = sub.add_parser("propose", help="find named features with the AI model on gojo; write reviewable strokes")
    pp.add_argument("job")
    pp.add_argument("--find", required=True, help="prompt=slot pairs, e.g. 'eyebrows=yellow,sideburns=yellow'")
    pp.add_argument("--center", help="x,y,z of the area to render (default: head of a figurine)")
    pp.add_argument("--size", type=float, help="render width in mm (default 22%% of height)")
    pp.add_argument("--min-views", type=int, default=2, help="a face must be found in at least this many views")
    pp.add_argument("--min-share", type=float, default=0.5, help="...and in this share of the views that see it")
    pp.add_argument("--box-threshold", type=float, default=0.3)
    pp.add_argument("--text-threshold", type=float, default=0.25)
    pp.add_argument("--device", help="force a device on gojo: xpu, xpu:N or cpu")
    pp.add_argument("--max-cover", type=float, default=0.2,
                    help="drop a view's mask covering more than this share of the figure (a non-detection)")
    pp.add_argument("--out", help="overrides file (default overrides/JOB-ai.npz)")
    ct = sub.add_parser("cut", help="split a job into parts that print better, with seams where they show least")
    ct.add_argument("job")
    ct.add_argument("--project", help="a saved project to cut instead of the job's 3MF (keeps your hand paint)")
    ct.add_argument("--detach", action="append", help="x,y,z of a piece to take off (repeatable; use --detach=...)")
    ct.add_argument("--find", help="AI on gojo: pieces to take off, e.g. 'arm' (each found region becomes a target)")
    ct.add_argument("--avoid", help="AI on gojo: regions seams must not cross, e.g. 'face,hand'")
    ct.add_argument("--max-parts", type=int, default=5)
    ct.add_argument("--seam-weight", type=float, default=5.0, help="cost per mm of fully visible seam")
    ct.add_argument("--part-cost", type=float, default=150.0, help="cost of each extra part")
    ct.add_argument("--overhang", type=float, default=45.0, help="support needed below this slope (deg from horizontal)")
    ct.add_argument("--pin", type=float, default=2.0, help="pin hole diameter in mm (2.0 fits 1.75 filament)")
    ct.add_argument("--pin-depth", type=float, default=6.0, help="max hole depth per side in mm")
    ct.add_argument("--no-pins", action="store_true")
    ct.add_argument("--free-main", action="store_true", help="let the main part rotate too (default: stays upright)")
    ct.add_argument("--use", help="cut.json from an earlier run (or hand-edited): make exactly these cuts")
    ct.add_argument("--printer", help="write the parts with this printer's current presets and slots "
                    "(config/printers/NAME.yaml) instead of the settings embedded in the job")
    ct.add_argument("--remap", help="move paint to other slots, e.g. '1=3,2=4,3=1,4=2' (old=new), when spools "
                    "were swapped since the job was painted")
    ct.add_argument("--out", help="output folder (default JOB-cut)")
    ct.add_argument("--no-render", action="store_true")
    ct.add_argument("--no-slice", action="store_true")
    k = sub.add_parser("check", help="second pass: verify a job against its parts-file checks and generic rules")
    k.add_argument("job")
    k.add_argument("--parts", help="parts file (default: the one the job was prepared with)")
    kp = sub.add_parser("keep-paint", help="keep hand painting from a saved PrusaSlicer project as overrides")
    kp.add_argument("job", help="the job the project was made from")
    kp.add_argument("project", help="the saved .3mf with your painting")
    kp.add_argument("--out", required=True, help="overrides file to write, e.g. overrides/roar-200mm.npz")
    kp.add_argument("--as-seeds", action="store_true",
                    help="rough strokes: use them as labeling seeds (rims tidied by the solver) instead of exact paint")
    st = sub.add_parser("settings", help="copy a job (or saved .3mf) with other print settings; paint unchanged")
    st.add_argument("source", help="job folder or saved .3mf")
    st.add_argument("--out", required=True, help="new job folder")
    st.add_argument("--set", action="append", metavar="KEY=VALUE", help="PrusaSlicer setting; repeatable")
    st.add_argument("--restore-slots", help="comma-separated 1-based slots whose filament preset settings to restore (e.g. '7')")
    st.add_argument("--from-config", help="reference .ini, .3mf, or job folder for --restore-slots")
    st.add_argument("--layer-range", action="append", help="ZMIN:ZMAX=HEIGHT (repeatable)")
    st.add_argument("--keep-above", type=float, help="print only above this height (mm on the bed): a test of the top")
    st.add_argument("--no-slice", action="store_true")

    sp = sub.add_parser("sculpt-panels", help="segment a sculpted mesh into groove-bounded panels (.npy)")
    sp.add_argument("source", help="job folder, .3mf, or mesh file")
    sp.add_argument("--out", required=True, help="output .npy path")
    sp.add_argument("--groove-deg", type=float, default=12.0, help="concave dihedral sum threshold (deg)")
    sp.add_argument("--crease-deg", type=float, default=30.0, help="sharp convex crease threshold (deg)")
    sp.add_argument("--dilate", type=int, default=7, help="rings to close small gaps in groove outlines")
    sp.add_argument("--shell", type=int, help="restrict to one shell id (0 = largest shell)")

    cp = sub.add_parser("clean-paint", help="fill sculpted outlines and/or despeckle sub-triangle paint on a 3MF")
    cp.add_argument("source", help="saved .3mf or job folder")
    cp.add_argument("--out", required=True, help="new .3mf path")
    cp.add_argument("--regions", help="groove panels .npy from sculpt-panels (enables outline filling)")
    cp.add_argument("--fill-share", type=float, default=0.8, help="min majority color share to fill a region")
    cp.add_argument("--fill-minor", type=float, default=5.0, help="max minor color area (mm²) to fill")
    cp.add_argument("--despeck", type=float, default=0.5, help="merge sub-triangle specks smaller than this (mm²; 0 = off)")
    cp.add_argument("--min-width", type=float, default=0.0, help="also merge slivers thinner than this (mm)")
    cp.add_argument("--keep-slots", help="comma-separated slot numbers to never overwrite (e.g. '1' for black pupils)")
    cp.add_argument("--protect", action="append", metavar="X,Y,Z,R", help="sphere to leave untouched (repeatable)")
    cp.add_argument("--mirror-x", type=float, default=0.0, help="symmetry plane x for symmetric-detail check")
    cp.add_argument("--no-symmetry", action="store_true", help="disable symmetric-detail skip check")
    cp.add_argument("--shell", type=int, help="restrict despeckling to one shell id (0 = largest)")

    se = sub.add_parser("smooth-edges", help="smooth ragged color edges at sub-triangle detail (writes a new 3MF)")
    se.add_argument("source", help="job folder or painted .3mf")
    se.add_argument("--out", required=True, help="new .3mf to write")
    se.add_argument("--smooth", type=float, default=0.35, help="smoothing length in mm (default 0.35)")
    se.add_argument("--band", type=float, default=1.0, help="faces within this many mm of an edge may change (default 1.0)")
    se.add_argument("--thin", type=float, default=0.4,
                    help="strokes and gaps under 2x this width (mm) that are --long or longer are held (default 0.4)")
    se.add_argument("--long", type=float, default=1.5, help="see --thin (default 1.5 mm)")
    se.add_argument("--min-piece", type=float, default=4.0, help="pieces under this many mm² are held (default 4)")
    se.add_argument("--protect", action="append", default=[], help="X,Y,Z,R sphere to leave as it is (repeatable)")
    se.add_argument("--zone", type=float, default=1.0,
                    help="also hold faces within this many mm of brush paint and --protect (default 1.0)")
    se.add_argument("--free-detail", action="store_true",
                    help="also smooth faces that already carry sub-triangle paint (by default they are hand paint and held)")
    ss = sub.add_parser("snap-seams", help="snap part seams into concave valley floors and/or sub-triangle smooth borders")
    ss.add_argument("source", help="saved .3mf or job folder")
    ss.add_argument("--out", required=True, help="new .3mf path")
    ss.add_argument("--band", type=float, default=0.75, help="free seam band half-width in mm (default 0.75)")
    ss.add_argument("--valley-deg", type=float, default=8.0, help="concave dihedral scale in deg (default 8.0)")
    ss.add_argument("--valley-min-deg", type=float, default=12.0, help="min concave angle to activate valley snapping (default 12.0)")
    ss.add_argument("--w-keep", type=float, default=0.45, help="keep-current unary anchor near valleys (default 0.45)")
    ss.add_argument("--min-island", type=float, default=0.15, help="post-snap tiny speck cleanup in mm² (0 = off, default 0.15)")
    ss.add_argument("--subpaint", type=int, choices=[0, 1, 2, 3], default=3,
                    help="sub-triangle split depth on border triangles (default 3 = 64 leaves; 2 = 16; 0 = off)")
    ss.add_argument("--subpaint-iters", type=int, default=5, help="smoothing passes for sub-triangle border field (default 5)")
    ss.add_argument("--subpaint-crease", type=float, default=35.0, help="crease angle (deg) kept crisp during subpaint (default 35.0)")
    ss.add_argument("--state", help="optional job folder or state.npz providing texture Lab edge cues")
    ss.add_argument("--keep-slots", help="comma-separated slot numbers to hard-anchor (never eroded)")
    ss.add_argument("--protect", action="append", metavar="X,Y,Z,R", help="sphere to leave untouched (repeatable)")
    ss.add_argument("--shell", type=int, help="restrict to one shell id (0 = largest)")
    ss.add_argument("--no-preserve-subpaint", action="store_true",
                    help="allow valley snapping on faces that already carry sub-triangle brush strokes")

    au = sub.add_parser("audit", help="enlarged macro paint audit: find hidden off-valley bleeds & frayed seams across all angles")
    au.add_argument("source", help="saved .3mf or job folder")
    au.add_argument("--out", help="output directory for audit_macro.png, audit_6views.png and audit_report.json")
    au.add_argument("--top", type=int, default=12, help="max zoomed-in hotspots to render (default 12)")
    au.add_argument("--contrast", action="store_true", help="render with vivid high-contrast audit colors")
    au.add_argument("--res", type=int, default=420, help="per-panel resolution in px (default 420)")
    au.add_argument("--valley-min-deg", type=float, default=26.0, help="concave crease threshold in deg (default 26)")

    qa = sub.add_parser("qa", help="3-stage Paint-QA Gate: depth-peel occlusion + contact-zone + AO mining + Gemini VLM triage")
    qa.add_argument("source", help="saved .3mf or job folder")
    qa.add_argument("--out", help="output directory (default: <job>/qa or <3mf_dir>/qa-<stem>)")
    qa.add_argument("--max-tiles", type=int, default=16, help="max macro tiles in 4x4 QA sheet (default 16)")
    qa.add_argument("--peel-res", type=int, default=180, help="multi-hit depth-peeling ray grid resolution (default 180)")
    qa.add_argument("--no-vlm", action="store_true", help="skip Gemini VLM calls (run Stages 1+2 + render QA sheets offline)")
    qa.add_argument("--verify", help="render offline Wide|Paint|Clay 3-panel strips for comma-separated tiles (e.g. M2,M6,M7 or all)")
    qa.add_argument("--worker-model", default="gemini-3.5-flash-lite", help="Tier-1 screener model or alias (default gemini-3.5-flash-lite)")
    qa.add_argument("--boss-model", default="gemini-4-hydrogen", help="Tier-2 Boss judge model or alias (default gemini-4-hydrogen)")
    qa.add_argument("--max-escalate", type=int, default=8, help="max suspect tiles escalated to Boss judge (default 8)")

    pz = sub.add_parser("paint-zoom", help="export an enlarged (e.g. 2.5x) painting copy of a 3MF for easier inspection/painting in PrusaSlicer")
    pz.add_argument("source", help="saved .3mf or job folder")
    pz.add_argument("--scale", type=float, default=2.5, help="scale multiplier for enlarged painting copy (default 2.5)")
    pz.add_argument("--contrast", action="store_true", help="swap display palette to high-contrast audit colors while painting")
    pz.add_argument("--out", help="new .3mf path (default: <stem>-paintzoom-<N>pct.3mf)")

    tp = sub.add_parser("transfer-paint", help="copy exact paint (incl. sub-triangle detail) from an enlarged paint-zoom save back to a printable 3MF")
    tp.add_argument("painted", help="saved .3mf containing the new paint (any scale or rotation)")
    tp.add_argument("target", help="target printable .3mf whose scale, pins, settings & pauses stay intact")
    tp.add_argument("--out", required=True, help="new .3mf path")

    mp = sub.add_parser("mirror-paint", help="mirror sub-triangle paint across x on a symmetric 3MF")
    mp.add_argument("source", help="saved .3mf or job folder")
    mp.add_argument("--out", required=True, help="new .3mf path")
    mp.add_argument("--from", dest="source_side", choices=["left", "right"], default="left",
                    help="painted side to copy from ('left' = x < mirror-x)")
    mp.add_argument("--mirror-x", type=float, default=0.0, help="symmetry plane x (mm)")
    mp.add_argument("--skip-shells", help="comma-separated shell ids to leave unmirrored (e.g. asymmetric tail)")

    asup = sub.add_parser("add-supports", help="add FDM modeled breakaway supports into a 3MF as editable sub-parts")
    asup.add_argument("source", help="job folder or saved .3mf")
    asup.add_argument("--out", required=True, help="new .3mf path or output directory")
    asup.add_argument("--style", choices=["fdm", "pin"], default="fdm",
                      help="fdm = ribbed pillars, contour fins & X-trusses (default); pin = legacy tapered round pins")
    asup.add_argument("--contact", choices=["gap", "clip-tab", "dissimilar"], default="gap",
                      help="FDM top contact: gap (1-layer air gap, default), clip-tab (thin breakaway tooth), dissimilar (0-gap PETG)")
    asup.add_argument("--z-gap", type=float, default=None,
                      help="explicit FDM Z air gap in mm (default: 3MF layer_height for gap, 0.0 for dissimilar)")
    asup.add_argument("--auto", action="store_true", help="auto-detect overhang ridges (fins) and hanging tips (pillars)")
    asup.add_argument("--islands-only", action="store_true",
                      help="only support true mid-air starting islands (2D layer-birth detection; leave sloping overhangs to PrusaSlicer auto-supports)")
    asup.add_argument("--min-prominence", type=float, default=1.2,
                      help="min free-floating height (mm) for --islands-only detection")
    asup.add_argument("--at", action="append", metavar="X,Y,Z",
                      help="add a routed support under this overhang point (centered print mm; repeatable)")
    asup.add_argument("--strut", action="append", metavar="X1,Y1,Z1:X2,Y2,Z2",
                      help="explicit start-to-end support beam / brace (repeatable)")
    asup.add_argument("--spacing", type=float, default=12.0, help="min spacing between auto tips (mm)")
    asup.add_argument("--overhang", type=float, default=45.0, help="overhang angle threshold from horizontal (deg)")
    asup.add_argument("--pad", type=float, default=4.0, help="FDM flat top landing pad diameter (mm)")
    asup.add_argument("--wall", type=float, default=1.6, help="FDM rib/fin wall thickness (mm; 1.6 = 4 perimeters on 0.4 nozzle)")
    asup.add_argument("--span", type=float, default=6.0, help="FDM +-ribbed pillar arm-to-arm width (mm)")
    asup.add_argument("--foot", type=float, default=None, help="flared bed pad diameter (mm; default 10 fdm, 7 pin)")
    asup.add_argument("--max-angle", type=float, default=None, help="max dogleg lean from vertical (deg; default 25 fdm, 42 pin)")
    asup.add_argument("--no-fins", action="store_true", help="disable auto contour-following breakaway fins (pillars only)")
    asup.add_argument("--no-braces", action="store_true", help="disable X-truss cross-bracing between tall pillars")
    asup.add_argument("--tip", type=float, default=0.7, help="pin-mode breakaway contact tip diameter (mm)")
    asup.add_argument("--shaft", type=float, default=2.8, help="pin-mode main shaft diameter (mm)")
    asup.add_argument("--embed", type=float, default=0.15,
                      help="pin/clip-tab embed into model in mm (>0 bond to clip off; <0 air gap)")
    asup.add_argument("--min-island", type=float, default=6.0, help="min overhang island area for auto mode (mm²)")
    asup.add_argument("--min-height", type=float, default=None,
                      help="ignore overhangs lower than this above bed (mm; default 12 for --islands-only, 8 otherwise)")
    asup.add_argument("--max-struts", type=int, default=16, help="max number of auto bed pillars")
    asup.add_argument("--allow-on-model", action="store_true",
                      help="opt in to seated model-to-model pillars (default in FDM mode is bed-grounded only)")
    asup.add_argument("--bed-only", action="store_true", help="disallow model-to-model supports (default for FDM)")
    asup.add_argument("--slot", type=int, default=None,
                      help="filament slot for supports (default: auto-match each support to the painted color it touches; "
                           "0 = object base extruder; 1..N = force dedicated/breakaway spool)")
    asup.add_argument("--no-render", action="store_true", help="skip preview render")

    ht = sub.add_parser("halftone", help="multi-color FDM halftone texture processor (Reiner 2014 + CMYKW/N-spool mixing)")
    ht.add_argument("model", nargs="?", help="3D model (.glb/.obj/.stl); omit with --swatch to build a calibration cylinder")
    ht.add_argument("--out", required=True, help="output job directory")
    ht.add_argument("--printer", default="xl-025", help="printer inventory in config/printers/ (xl-025, indx)")
    ht.add_argument("--swatch", action="store_true", help="generate a fast calibration cylinder/vase test swatch")
    ht.add_argument("--swatch-diameter", type=float, default=36.0, help="calibration swatch diameter (mm)")
    ht.add_argument("--vase-shape", choices=["bottle", "cylinder", "tumbler"], default=None,
                    help="generate a smooth halftone-optimized vase silhouette (implies --vase)")
    ht.add_argument("--vase-diameter", type=float, default=None, help="override max outer diameter for --vase-shape (mm)")
    ht.add_argument("--height", type=float, default=None, help="model/swatch height in mm (default 30 swatch, 160 vase-shape, 80 model)")
    ht.add_argument("--z-up", action="store_true", help="input model is already Z-up")
    ht.add_argument("--vase", action="store_true",
                    help="hollow open-top vase settings (0%% infill, 0 top layers, multi-perimeter wall for tool priming)")
    ht.add_argument("--perimeters", type=int, default=4, help="perimeter count when --vase is enabled (default 4 for deep recess)")
    ht.add_argument("--image", help="2D PNG/JPG image to map onto the surface (default: model UV texture, or built-in test chart)")
    ht.add_argument("--mapping", choices=["cylinder", "planar"], default="cylinder", help="2D image projection mode")
    ht.add_argument("--rot", type=float, default=0.0, help="cylindrical wrap rotation (deg)")
    ht.add_argument("--repeat", type=float, default=1.0, help="horizontal image repeat count")
    ht.add_argument("--contrast", type=float, default=1.0, help="image contrast multiplier for FDM (try 1.10 for portraits)")
    ht.add_argument("--saturation", type=float, default=1.0, help="image saturation multiplier for FDM (try 1.05 for portraits)")
    ht.add_argument("--sharpen", type=float, default=0.0, help="unsharp-mask strength (try 0.8 for portraits)")
    ht.add_argument("--gamma", type=float, default=1.0, help="FDM dot-gain midtone lift (< 1.0 brightens shadows; try 0.68 for photos)")
    ht.add_argument("--white-balance", action="store_true", help="neutralize cool/warm highlight tint so whites print pure white")
    ht.add_argument("--smooth", type=float, default=0.0, help="edge-preserving painterly smoothing (try 1.0 for indoor photos)")
    ht.add_argument("--frame-back", default=None, help="pad single-wrap image onto solid back (#RRGGBB or 'auto') so front stays 1:1")
    ht.add_argument("--frame-arc", type=float, default=0.0, help="front image arc in degrees for --frame-back (0 = auto 1:1 aspect ratio)")
    ht.add_argument("--z-pad", type=float, default=0.0, help="vertical margin fraction at bottom & top rim (e.g. 0.06)")
    ht.add_argument("--slots", help="comma-separated slots to cycle (default: all loaded slots in printer yaml)")
    ht.add_argument("--colors", help="explicit comma-separated hex palette in tool order (e.g. CMYKW or RYGKW)")
    ht.add_argument("--mode", choices=["palette", "cmykw"], default="palette",
                    help="palette = optical linear-RGB simplex mixing for any N spools; cmykw = analytic CMYKW")
    ht.add_argument("--max-cell-colors", type=int, default=4,
                    help="max spools mixed per pixel/cell (4 = grain-minimized 3D tetrahedron [default]; 0 = all)")
    ht.add_argument("--screen", choices=["weave", "wave", "amplitude", "ign", "dither"], default="weave",
                    help="halftone screen (weave = column-locked non-overlapping knit [default]; wave; amplitude; ign; dither)")
    ht.add_argument("--layer-height", type=float, default=None, help="layer height in mm (default 0.08 xl-025, 0.12 indx)")
    ht.add_argument("--first-layer-height", type=float, default=None, help="first layer height in mm (default max(lh, 0.12))")
    ht.add_argument("--pitch", type=float, default=None, help="halftone cell/wave pitch in mm (default 1.25 xl, 1.8 indx)")
    ht.add_argument("--columns", type=int, default=0, help="fixed angular column count for --screen weave (0 = auto from circumference/pitch)")
    ht.add_argument("--recess", type=float, default=None, help="inward recess depth in mm (default 0.42 xl, 0.58 indx)")
    ht.add_argument("--protrude", type=float, default=0.08, help="outward protrusion in mm when color is ON")
    ht.add_argument("--softness", type=float, default=0.16, help="transition shoulder softness (0.16 silky weave; 0 = crisp step)")
    ht.add_argument("--proud-flow", type=float, default=1.06, help="flow multiplier on proud outer ridges (default 1.06)")
    ht.add_argument("--recess-flow", type=float, default=0.78, help="flow multiplier on buried inner moves (default 0.78)")
    ht.add_argument("--step", type=float, default=0.30, help="external perimeter subdivision step in mm")
    ht.add_argument("--no-slice", action="store_true", help="only write cyclic 3MF + preview; skip PrusaSlicer CLI")
    ht.add_argument("--keep-raw", action="store_true", help="keep the unmodulated raw .gcode alongside the halftone .gcode")

    rb = sub.add_parser("remove-bg", help="remove image background(s) with BEN3 on gojo (for Meshy, textures, general prep)")
    rb.add_argument("images", nargs="+", help="one or more PNG/JPG/WEBP images")
    rb.add_argument("--out", help="output file path (single image) or directory (batch); default: <stem>_nobg.png")
    rb.add_argument("--bg", default=None,
                    help="solid background color (e.g. 'white', 'black', '#1A1A1A'); omit for transparent RGBA PNG")
    rb.add_argument("--crop", action="store_true", help="crop tightly around the foreground subject")
    rb.add_argument("--pad", type=float, default=0.05, help="margin around foreground when --crop is set (default 0.05)")
    rb.add_argument("--square", action="store_true", help="pad output to a 1:1 square canvas (great for Meshy image-to-3D)")
    rb.add_argument("--threshold", type=float, default=None,
                    help="binarize alpha at 0..1 (default: keep BEN3 smooth 8-bit matte)")
    rb.add_argument("--save-mask", action="store_true", help="also write <stem>_mask.png (8-bit alpha matte)")
    rb.add_argument("--image-size", type=int, default=1024, help="BEN3 inference size (default 1024)")
    rb.add_argument("--max-send-side", type=int, default=1536,
                    help="downscale larger copies sent to gojo; final output still uses full original resolution")
    rb.add_argument("--batch-size", type=int, default=4, help="BEN3 GPU batch size on gojo (default 4)")
    rb.add_argument("--host", default="gojo", help="SSH host running serve.py (default gojo)")
    rb.add_argument("--device", default=None, help="override device on gojo (e.g. xpu:0, cpu)")

    lt = sub.add_parser("layer-tools", help="report per-layer tool visits, cheap visits and 10 mm band averages")
    lt.add_argument("source", help=".gcode, .3mf, or job folder")
    lt.add_argument("--min-mm", type=float, default=20.0, help="flag tool visits extruding under this many mm (default 20)")

    gf = sub.add_parser("gcode-face", help="render sliced frontmost External perimeters to verify lettering/details")
    gf.add_argument("sources", nargs="+", help="one or more .gcode, .3mf, or job folders (stacked vertically)")
    gf.add_argument("--out", required=True, help="output PNG path")
    gf.add_argument("--x", required=True, help="x0,x1 range in model mm (e.g. -25,26)")
    gf.add_argument("--z", required=True, help="z0,z1 range in model mm (e.g. 0.3,9.6)")
    gf.add_argument("--y-max", type=float, default=-10.0, help="only draw extrusions in front of this model Y (mm)")
    gf.add_argument("--origin", help="cx,cy bed origin in mm (auto-read from .3mf build transform when omitted)")
    gf.add_argument("--scale", type=int, default=40, help="pixels per mm (default 40)")
    gf.add_argument("--layer-height", type=float, default=None, help="layer height in mm (auto-read from .3mf)")

    ls = sub.add_parser("layer-saver", help="prepare --prune-layers for any painted 3MF: merge pieces alone on layers")
    ls.add_argument("source", help="job folder or .3mf")
    ls.add_argument("--out", required=True, help="new .3mf")
    ls.add_argument("--max-mm2", type=float, default=30.0)
    ls.add_argument("--min-layers", type=int, default=3, help="merge when alone on at least this many layers")
    ls.add_argument("--contrast", type=float, default=40.0, help="keep pieces this much darker/lighter (L*) than "
                    "their surroundings: brows, drawn lines")
    ls.add_argument("--layer-height", type=float, help="default: the project's layer_height")
    ls.add_argument("--exempt", action="append", metavar="REGION",
                    help="never merge here (eyes, mouths, lettering, hand paint): " + _region_help() + "; repeatable")
    ls.add_argument("--printer", help="spool colors from config/printers/NAME.yaml or a .yaml path (default: the project's)")
    fe = sub.add_parser("fold-edges", help="move garment edges onto the sculpted folds (tiled weak-texture cleanup)")
    fe.add_argument("source", help="job folder or .3mf")
    fe.add_argument("--out", required=True, help="new .3mf")
    fe.add_argument("--slots", help="slots whose edges may move (default: all but --keep-edges)")
    fe.add_argument("--keep-edges", help="slots whose edges never move, e.g. skin: '3'")
    fe.add_argument("--hold", action="append", metavar="REGION", help="faces that never change (features, base, "
                    "logos, lettering): " + _region_help() + "; repeatable")
    fe.add_argument("--backdrop", metavar="REGION", help="a painted backdrop: its pattern stays except within "
                    "--backdrop-reach of the figure")
    fe.add_argument("--backdrop-reach", type=float, default=3.0)
    fe.add_argument("--min-piece", type=float, default=40.0, help="pieces under this (mm²) stay")
    fe.add_argument("--w-data", type=float, default=0.3, help="texture weight (6 = only smooth where it is)")
    fe.add_argument("--band", type=float, default=3.0, help="mm from an edge that may change")
    fe.add_argument("--tile", type=float, default=30.0)
    fe.add_argument("--step", type=float, default=28.0)
    fe.add_argument("--origin", help="X,Z of the first tile (default: model min - 6 mm)")
    fe.add_argument("--printer", help="spool colors from config/printers/NAME.yaml or a .yaml path (default: the project's)")
    ms = sub.add_parser("merge-save", help="merge a user's saved paint into a newer version (diff, drop, 2 mm zone)")
    ms.add_argument("saved", help="the user's saved .3mf (backed up to manual/, never changed)")
    ms.add_argument("--written", required=True, help="what the save was painted on: that 3MF as written, or a "
                    "prepare job folder")
    ms.add_argument("--onto", help="newer version to merge into (default: --written)")
    ms.add_argument("--drop", action="append", metavar="REGION", help="hand paint to discard (an accidental fill): "
                    + _region_help() + "; repeatable")
    ms.add_argument("--zone", type=float, default=2.0, help="mm around kept strokes where the save's view wins (0 = off)")
    ms.add_argument("--fill-mm2", type=float, default=20.0, help="list one-color fills without brush detail over this")
    ms.add_argument("--out", help="new .3mf")
    ms.add_argument("--hand-out", help="also write the kept hand paint as an overrides .npz (prepare --overrides)")
    et = sub.add_parser("engraved-text", help="paint engraved lettering from the sculpt's depth (16 pieces per face)")
    et.add_argument("source", help="job folder or .3mf")
    et.add_argument("--out", required=True, help="new .3mf")
    et.add_argument("--box", required=True, help="X0,X1,Y0,Y1,Z0,Z1 around the text area (inf allowed off-plane)")
    et.add_argument("--letters", type=int, required=True, help="slot of the letters")
    et.add_argument("--background", type=int, required=True, help="slot around them")
    et.add_argument("--view", default="front", choices=list(_TEXT_VIEWS), help="which way the text faces")
    et.add_argument("--edge", type=float, default=-0.5, help="letter edge depth (mm; about half the engraving)")
    et.add_argument("--core", type=float, default=-0.7, help="a letter piece must reach this depth")
    et.add_argument("--hole", type=float, default=0.1, help="fill holes in the letters under this (mm²)")
    et.add_argument("--drop-above", type=float, help="drop pieces reaching above this (in-plane up coordinate): a "
                    "rounded top edge reads as deep")
    et.add_argument("--depth", type=int, default=2, choices=[1, 2, 3], help="sub-triangle split depth (2 = 16 pieces)")
    et.add_argument("--codes-out", help="also write (faces, slot, codes) .npz")

    db = sub.add_parser("dashboard", help="build an interactive offline HTML print & spool-swap dashboard")
    db.add_argument("job", help="job folder (prepare, settings, cut, or stage job)")
    db.add_argument("--out", help="output HTML path (default JOB/REVIEW.html or JOB/CUT.html)")
    db.add_argument("--printer", help="printer YAML name in config/printers/ to diff spools against (e.g. indx, xl-025)")
    db.add_argument("--compare-job", help="previous job folder to pair into an interactive before/after slider")
    db.add_argument("--compare", nargs=2, metavar=("BEFORE_PNG", "AFTER_PNG"),
                    help="explicit before/after PNG pair for the interactive comparison slider")
    db.add_argument("--gcode", help="ASCII .gcode file to include a 10 mm Z-band tool-change chart")
    db.add_argument("--slice-layers", action="store_true", help="slice the job to compute the 10 mm Z-band chart")
    db.add_argument("--min-mm", type=float, default=20.0, help="cheap visit threshold in mm (default 20)")
    db.add_argument("--embed-images", action="store_true",
                    help="inline images as base64 data URIs for a single portable HTML file (AirDrop/iPad friendly)")
    db.add_argument("--open", action="store_true", help="open the generated HTML dashboard in the default browser")

    sh = sub.add_parser("scan-sheet", help="generate a printable 1:1 calibration scan mat (.pdf or .png) for photo-to-CAD")
    sh.add_argument("--out", default="calibration_scan_mat_letter.pdf", help="output .pdf or .png path")
    sh.add_argument("--page", choices=["letter", "a4"], default="letter", help="paper size (default letter)")
    sh.add_argument("--dpi", type=int, default=300, help="print resolution in DPI (default 300)")

    sm = sub.add_parser("scan-measure", help="rectify a photo on the calibration scan mat and extract mm contours/holes/SVG")
    sm.add_argument("photo", help="phone photo (.jpg/.png) of the object placed on the printed calibration mat")
    sm.add_argument("--out", help="output directory (default jobs/_scans/<photo-stem>)")
    sm.add_argument("--page", choices=["letter", "a4"], default="letter", help="mat page size printed (default letter)")
    sm.add_argument("--scale-check", type=float, default=100.0,
                    help="caliper measurement of the printed 100.0 mm check bar (corrects printer scaling drift)")
    sm.add_argument("--px-per-mm", type=float, default=10.0, help="orthophoto resolution in px/mm (default 10)")
    sm.add_argument("--simplify", type=float, default=0.25, help="polygon simplification tolerance in mm (default 0.25)")
    sm.add_argument("--min-area", type=float, default=20.0, help="ignore dust/blobs smaller than this (mm², default 20)")

    a = ap.parse_args()
    return {"settings": cmd_settings, "prepare": cmd_prepare, "inspect": cmd_inspect, "segment": cmd_segment,
            "check": cmd_check, "keep-paint": cmd_keep_paint, "propose": cmd_propose, "cut": cmd_cut,
            "sculpt-panels": cmd_sculpt_panels, "clean-paint": cmd_clean_paint,
            "snap-seams": cmd_snap_seams,
            "smooth-edges": cmd_smooth_edges,
            "audit": cmd_audit, "qa": cmd_qa, "paint-zoom": cmd_paint_zoom, "transfer-paint": cmd_transfer_paint,
            "mirror-paint": cmd_mirror_paint, "add-supports": cmd_add_supports,
            "halftone": cmd_halftone, "remove-bg": cmd_remove_bg,
            "layer-tools": cmd_layer_tools, "gcode-face": cmd_gcode_face,
            "layer-saver": cmd_layer_saver, "fold-edges": cmd_fold_edges, "merge-save": cmd_merge_save,
            "engraved-text": cmd_engraved_text,
            "dashboard": cmd_dashboard, "scan-sheet": cmd_scan_sheet,
            "scan-measure": cmd_scan_measure}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
