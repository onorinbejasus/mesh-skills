"""Read hand painting back out of a PrusaSlicer project, so the pipeline keeps it instead of overwriting it.

When the user repaints in PrusaSlicer and saves, the 3MF holds the per-triangle `slic3rpe:mmu_segmentation`
codes (TriangleSelector::serialize, hex, nibble-reversed). This decodes them, compares with the job's
own paint, and stores only the faces the user changed as an override file. `prepare --overrides FILE`
re-applies those faces last, after edits and parts, as long as the mesh is identical (same model,
--height and --max-edge); a fingerprint guards that.
"""
from __future__ import annotations

import functools
import json
import re
import zipfile
from pathlib import Path

import numpy as np


def _bits(code: str) -> list[int]:
    out = []
    for ch in reversed(code):
        v = int(ch, 16)
        out += [v & 1, (v >> 1) & 1, (v >> 2) & 1, (v >> 3) & 1]
    return out


# Exact area fractions of serialized children (TriangleSelector stores children last-to-first):
# split 1 (2-way): 1/2, 1/2; split 2 (3-way): creation order is (1/4, 1/4, 1/2) -> reversed (1/2, 1/4, 1/4);
# split 3 (4-way): 1/4 each.
_SPLIT_WEIGHTS = {
    1: (0.5, 0.5),
    2: (0.5, 0.25, 0.25),
    3: (0.25, 0.25, 0.25, 0.25),
}


@functools.lru_cache(maxsize=4096)
def _decode_cached(code: str, base: int) -> tuple[tuple[int, float], ...]:
    if not code:
        return ((base, 1.0),)
    bits = _bits(code)
    pos = 0
    shares: dict[int, float] = {}

    def take(n: int) -> int:
        nonlocal pos
        v = 0
        for k in range(n):
            v |= bits[pos + k] << k
        pos += n
        return v

    def rec(weight: float) -> None:
        split = take(2)
        if split:
            take(2)                         # special side
            for frac in _SPLIT_WEIGHTS[split]:
                rec(weight * frac)
        else:
            state = take(2)
            if state == 3:
                state = 3 + take(4)
            ext = state if state else base
            shares[ext] = shares.get(ext, 0.0) + weight

    rec(1.0)
    return tuple(shares.items())


def decode(code: str, base: int) -> dict[int, float]:
    """Area share per extruder for one painted triangle. State 0 = the object's base extruder."""
    return dict(_decode_cached(code, base))


_TRI = re.compile(rb'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"([^/]*)/>')
_VTX = re.compile(rb'<vertex x="([-\d.eE+]+)" y="([-\d.eE+]+)" z="([-\d.eE+]+)"\s*/>')
_SEG = re.compile(rb'mmu_segmentation="([0-9A-Fa-f]+)"')


def saved_base_extruder(z: zipfile.ZipFile) -> int:
    """Default filament of a saved single-object project. PrusaSlicer 2.x keeps it in
    Metadata/Slic3r_PE_model.config, 3.0 in Metadata/PrusaSlicer3_project.json (object_settings)."""
    names = z.namelist()
    e = 0
    if "Metadata/Slic3r_PE_model.config" in names:
        txt = z.read("Metadata/Slic3r_PE_model.config").decode()
        m = re.search(r'<metadata[^>]*type="object"[^>]*key="extruder"[^>]*value="(\d+)"', txt)
        if not m:
            m = re.search(r'key="extruder" value="(\d+)"', txt)
        e = int(m.group(1)) if m else 0
        if e == 0:
            mv = re.search(r'<metadata[^>]*type="volume"[^>]*key="extruder"[^>]*value="([1-9]\d*)"', txt)
            if mv:
                e = int(mv.group(1))
    elif "Metadata/PrusaSlicer3_project.json" in names:
        objs = json.loads(z.read("Metadata/PrusaSlicer3_project.json")).get("objects") or [{}]
        e = int((objs[0].get("object_settings") or {}).get("extruder") or 0)
        if e == 0:
            for vol in objs[0].get("volumes") or []:
                ve = int((vol.get("settings") or {}).get("extruder") or 0)
                if ve > 0:
                    e = ve
                    break
    return e if e > 0 else 1


def read_project_paint(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (vertices, faces, dominant extruder per face, dominant share per face)."""
    with zipfile.ZipFile(path) as z:
        model = z.read("3D/3dmodel.model")
        base = saved_base_extruder(z)
    if model.count(b"<mesh>") != 1:
        raise ValueError(f"{path} holds {model.count(b'<mesh>')} meshes; expected a single-object project")
    verts = np.array([[float(a), float(b), float(c)] for a, b, c in _VTX.findall(model)])
    faces, dom, share = [], [], []
    for v1, v2, v3, rest in _TRI.findall(model):
        faces.append((int(v1), int(v2), int(v3)))
        s = _SEG.search(rest)
        if s:
            sh = decode(s.group(1).decode(), base)
            k = max(sh, key=sh.get)
            dom.append(k)
            share.append(sh[k])
        else:
            dom.append(base)
            share.append(1.0)
    return verts, np.array(faces), np.array(dom), np.array(share)


def mesh_fingerprint(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Face count plus 2000 evenly spaced face centroids (centered). Compared with a tolerance, so
    float32/float64 differences between a saved job and a fresh run don't matter."""
    c = vertices[faces].mean(1)
    c = c - c.mean(0)
    idx = np.linspace(0, len(faces) - 1, 2000).astype(int)
    return np.concatenate([[len(faces)], c[idx].ravel()]).astype(np.float64)


def same_mesh(fp_a: np.ndarray, fp_b: np.ndarray, tol: float = 0.01) -> bool:
    return len(fp_a) == len(fp_b) and fp_a[0] == fp_b[0] and np.abs(fp_a[1:] - fp_b[1:]).max() < tol


# ---------- re-encoding (so codes stay valid if the object's base extruder differs) ----------

def _parse(bits: list[int]):
    pos = 0

    def take(n):
        nonlocal pos
        v = 0
        for k in range(n):
            v |= bits[pos + k] << k
        pos += n
        return v

    def rec():
        split = take(2)
        if split:
            special = take(2)
            return ("split", split, special, [rec() for _ in range(split + 1)])
        state = take(2)
        if state == 3:
            state = 3 + take(4)
        return ("leaf", state)
    return rec()


def _serialize(node, out: list[int], base: int) -> None:
    def put(v, n):
        out.extend((v >> k) & 1 for k in range(n))
    if node[0] == "split":
        _, split, special, kids = node
        put(split, 2)
        put(special, 2)
        for k in kids:
            _serialize(k, out, base)
    else:
        state = node[1] or base          # make "object default" explicit
        put(0, 2)
        if state < 3:
            put(state, 2)
        else:
            put(3, 2)
            put(state - 3, 4)


def remap_code(code: str, base: int, mapping: dict[int, int]) -> str:
    """Move a paint code to other extruders (e.g. after spools were swapped between slots), keeping
    sub-triangle brush detail. '' (unpainted: object default) stays ''; remap the base separately."""
    if not code:
        return ""

    def mapped(node):
        if node[0] == "split":
            return (*node[:3], [mapped(k) for k in node[3]])
        s = node[1] or base
        return ("leaf", mapping.get(s, s))
    out: list[int] = []
    _serialize(mapped(_parse(_bits(code))), out, base)
    while len(out) % 4:
        out.append(0)
    hexs = "".join(f"{sum(out[i + k] << k for k in range(4)):X}" for i in range(0, len(out), 4))
    return hexs[::-1]


@functools.lru_cache(maxsize=4096)
def explicit_code(code: str, base: int) -> str:
    """Rewrite a paint code so state 0 (object default) becomes the explicit extruder `base`."""
    if not code:
        return ""
    out: list[int] = []
    _serialize(_parse(_bits(code)), out, base)
    while len(out) % 4:
        out.append(0)
    hexs = "".join(f"{sum(out[i + k] << k for k in range(4)):X}" for i in range(0, len(out), 4))
    return hexs[::-1]


def extract_overrides(project: Path, job_vertices: np.ndarray, job_faces: np.ndarray, job_slots: np.ndarray,
                      out_path: Path, mmu_code, as_seeds: bool = False,
                      job_codes: dict[int, str] | None = None) -> dict:
    """Store every face whose saved paint differs from the job's paint: index, dominant slot, raw code.
    job_codes: the exact codes the job wrote for earlier hand paint (so that paint isn't extracted twice)."""
    job_codes = job_codes or {}
    with zipfile.ZipFile(project) as z:
        model = z.read("3D/3dmodel.model")
        base = saved_base_extruder(z)
    if model.count(b"<mesh>") != 1:
        raise ValueError(f"{project} holds {model.count(b'<mesh>')} meshes; keep-paint expects a single-object project")
    verts = np.array([[float(a), float(b), float(c)] for a, b, c in _VTX.findall(model)])
    tris = _TRI.findall(model)
    if len(tris) != len(job_faces):
        raise ValueError(f"project has {len(tris)} triangles, job has {len(job_faces)}: different mesh")
    faces = np.array([(int(a), int(b), int(c)) for a, b, c, _ in tris])
    cu = verts[faces].mean(1); cu -= cu.mean(0)
    cj = job_vertices[job_faces].mean(1); cj -= cj.mean(0)
    # Normalize uniform scaling (e.g. if the user enlarged the model via `paint-zoom` or in PrusaSlicer
    # to make tiny seams easier to inspect and paint) before checking alignment / Z-rotation.
    nu = float(np.linalg.norm(cu))
    nj = float(np.linalg.norm(cj))
    if nu > 1e-6 and nj > 1e-6 and abs(nu / nj - 1.0) > 1e-3:
        cu = cu * (nj / nu)
    if np.abs(cu - cj).max() > 0.01:
        # PrusaSlicer bakes an object's Z rotation (e.g. from `--place-rot`) into the vertices when it
        # saves. Same triangles in the same order, turned: find the proper 2D rotation and compare again.
        H = cj[:, :2].T @ cu[:, :2]
        U, _, Wt = np.linalg.svd(H)
        d = 1.0 if np.linalg.det(Wt.T @ U.T) >= 0 else -1.0
        R2 = Wt.T @ np.diag([1.0, d]) @ U.T
        cj = np.c_[cj[:, :2] @ R2.T, cj[:, 2]]
    if np.abs(cu - cj).max() > 0.05:
        raise ValueError("project triangles don't line up with the job's mesh (different model/height/max-edge)")
    idx, slot, codes = [], [], []
    for i, (_, _, _, rest) in enumerate(tris):
        s = _SEG.search(rest)
        user = explicit_code(s.group(1).decode(), base) if s else mmu_code(base)
        mine = job_codes.get(i) or mmu_code(int(job_slots[i]))
        if user != mine:
            sh = decode(user, base)
            idx.append(i)
            slot.append(max(sh, key=sh.get))
            codes.append(user)
    np.savez_compressed(out_path, faces=np.array(idx, np.int32), slot=np.array(slot, np.int16),
                        codes=np.array(codes), fingerprint=mesh_fingerprint(job_vertices, job_faces),
                        as_seeds=np.array(as_seeds))
    return {"faces": len(idx), "split_faces": int(sum(len(c) > 2 for c in codes))}


def load_overrides(path: Path, vertices: np.ndarray, faces: np.ndarray) -> dict:
    z = np.load(path)
    if not same_mesh(z["fingerprint"], mesh_fingerprint(vertices, faces)):
        raise ValueError(f"overrides {path} were made for a different mesh; "
                         "the same model, --height and --max-edge are required")
    # source "ai" = suggestions from `propose`: tidied like strokes, but checked like rules (not the user's paint)
    return {"faces": z["faces"], "slot": z["slot"], "codes": z["codes"],
            "as_seeds": bool(z["as_seeds"]) if "as_seeds" in z else False,
            "source": str(z["source"]) if "source" in z else "user"}


# ---------- merging a user's save onto a newer job & checking saved slot presets ----------

def merge_hand_zone(mesh, new_labels: np.ndarray, base_labels: np.ndarray,
                    hand_faces: np.ndarray, radius_mm: float = 2.0) -> tuple[np.ndarray, dict]:
    """Within `radius_mm` of kept hand-painted faces, revert `new_labels` back to `base_labels`.

    When automatic fixes ran after the job the user painted on, copying only the faces the user touched
    leaves the newer automatic fixes right beside their strokes (creating gaps or blobs). Giving the
    user's base save priority in a small halo around their strokes keeps the seam clean.
    """
    from scipy.spatial import cKDTree
    out = np.asarray(new_labels).copy()
    hf = np.asarray(hand_faces, dtype=np.int64)
    if len(hf) == 0:
        return out, {"zone_faces": 0, "reverted_faces": 0, "reverted_mm2": 0.0}
    c = mesh.triangles_center
    near = cKDTree(c[hf]).query(c, distance_upper_bound=radius_mm)[0] < radius_mm
    back = near & (out != base_labels)
    out[back] = base_labels[back]
    return out, {
        "zone_faces": int(near.sum()),
        "reverted_faces": int(back.sum()),
        "reverted_mm2": round(float(mesh.area_faces[back].sum()), 2),
    }


def merge_save(mesh, onto: np.ndarray, saved: np.ndarray, written: np.ndarray, drop: np.ndarray | None = None,
               zone_mm: float = 2.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Merge a user's save into a newer version of the job it was painted on. All three code arrays are
    explicit codes (`explicit_code`, the object default made explicit), so equal codes mean equal paint.

    hand paint = faces where `saved` differs from `written` (what the save was painted on, earlier hand
    paint included); faces in `drop` (accidental fills) are discarded; the kept strokes go onto `onto`,
    and within `zone_mm` of them `merge_hand_zone` puts back what the strokes were painted against.
    Returns (merged codes, kept-stroke mask, info). Faces outside the strokes and zone keep `onto`."""
    hand = np.asarray(saved) != np.asarray(written)
    dropped = hand & drop if drop is not None else np.zeros(len(hand), bool)
    keep = hand & ~dropped
    merged = np.asarray(onto).copy()
    merged[keep] = saved[keep]
    painted_on = np.where(keep, saved, written)
    merged, zinfo = merge_hand_zone(mesh, merged, painted_on, np.flatnonzero(keep), radius_mm=zone_mm)
    A = mesh.area_faces
    changed = merged != np.asarray(onto)
    info = {"hand_faces": int(keep.sum()), "hand_mm2": round(float(A[keep].sum()), 1),
            "hand_split_faces": int(sum(len(s) > 2 for s in saved[keep])),
            "dropped_faces": int(dropped.sum()), "dropped_mm2": round(float(A[dropped].sum()), 1),
            "zone_faces_reverted": zinfo["reverted_faces"], "zone_mm2_reverted": zinfo["reverted_mm2"],
            "changed_outside_zone_and_strokes": int((changed & ~keep).sum()) - zinfo["reverted_faces"]}
    return merged, keep, info


def suspect_fills(mesh, hand: np.ndarray, saved_codes: np.ndarray, saved_labels: np.ndarray,
                  written_labels: np.ndarray, min_mm2: float = 20.0) -> list[dict]:
    """Connected areas of hand paint (`hand` faces) over `min_mm2` painted one color with no brush detail:
    possible accidental bucket fills (Bosnia v6: the mountain tops filled green). Only lists them; the
    caller decides what to drop. `saved_codes` are explicit codes (solid = 1-2 hex digits)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    a, b = mesh.face_adjacency.T
    same = hand[a] & hand[b] & (saved_labels[a] == saved_labels[b])
    n = len(hand)
    _, comp = connected_components(sparse.coo_matrix((np.ones(int(same.sum())), (a[same], b[same])), shape=(n, n)),
                                   directed=False)
    A, c = mesh.area_faces, mesh.triangles_center
    out = []
    idx = np.flatnonzero(hand)
    for k in np.unique(comp[idx]):
        f = idx[comp[idx] == k]
        area = float(A[f].sum())
        if area < min_mm2 or any(len(s) > 2 for s in saved_codes[f]):
            continue
        frm = {int(s): round(float(A[f][written_labels[f] == s].sum()), 1) for s in np.unique(written_labels[f])}
        out.append({"to": int(saved_labels[f[0]]), "mm2": round(area, 1), "from": frm,
                    "center_mm": ((c[f] * A[f, None]).sum(0) / area).round(1).tolist(),
                    "z_range": [round(float(c[f, 2].min()), 1), round(float(c[f, 2].max()), 1)]})
    return sorted(out, key=lambda r: -r["mm2"])


def _split_per_slot(val: str) -> tuple[list[str], str]:
    """Split a PrusaSlicer per-slot value (quoted ';'-list or plain ';'/',' list) and return (items, sep)."""
    v = val.strip()
    if v.startswith('"'):
        return re.findall(r'"(?:[^"\\]|\\.)*"', v), ";"
    if ";" in v:
        return v.split(";"), ";"
    if "," in v:
        return v.split(","), ","
    return [v], ","


def read_project_config(path: Path) -> dict[str, str]:
    """Read key=value settings from a PrusaSlicer .3mf (`Metadata/Slic3r_PE.config`) or .ini file."""
    p = Path(path)
    if p.suffix.lower() == ".3mf":
        with zipfile.ZipFile(p) as z:
            text = z.read("Metadata/Slic3r_PE.config").decode("utf-8", errors="ignore")
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")
    cfg: dict[str, str] = {}
    for line in text.splitlines():
        s = line[2:] if line.startswith("; ") else line
        if not s or s.startswith("#") or s.startswith(";") or " = " not in s:
            continue
        k, v = s.split(" = ", 1)
        cfg[k.strip()] = v.strip()
    return cfg


_SLOT_CHECK_KEYS = (
    "filament_settings_id",
    "filament_colour",
    "temperature",
    "first_layer_temperature",
    "bed_temperature",
    "retract_length",
)


def _norm_preset_id(val: str) -> str:
    """Strip PrusaSlicer's 'project.3mf (Preset Name)' wrapper around an unchanged embedded preset."""
    m = re.match(r'^.+\.3mf \((.+)\)$', val)
    return m.group(1) if m else val


def check_slot_presets(saved_cfg: dict[str, str], ref_cfg: dict[str, str],
                       check_keys: tuple[str, ...] = _SLOT_CHECK_KEYS) -> list[dict]:
    """Compare per-slot filament settings in `saved_cfg` against `ref_cfg`.

    Returns one dict per slot whose filament preset or key thermal/retract parameters drifted,
    catching accidental slot swaps in a PrusaSlicer save before slicing or printing.
    """
    if "filament_colour" not in ref_cfg or "filament_colour" not in saved_cfg:
        return []
    n = len(_split_per_slot(ref_cfg["filament_colour"])[0])
    diffs: dict[int, dict[str, tuple[str, str]]] = {}
    for key in check_keys:
        if key not in ref_cfg or key not in saved_cfg:
            continue
        a, _ = _split_per_slot(ref_cfg[key])
        b, _ = _split_per_slot(saved_cfg[key])
        if len(a) != n or len(b) != n:
            continue
        for i in range(n):
            av, bv = a[i].strip('"'), b[i].strip('"')
            if key == "filament_settings_id":
                av, bv = _norm_preset_id(av), _norm_preset_id(bv)
            if av != bv:
                diffs.setdefault(i + 1, {})[key] = (av, bv)
    return [{"slot": sl, "changes": ch} for sl, ch in sorted(diffs.items())]


def restore_slot_settings(saved_cfg: dict[str, str], ref_cfg: dict[str, str],
                          slots: list[int]) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Restore every per-slot vector key for 1-based `slots` from `ref_cfg` into a copy of `saved_cfg`.

    Preserves deliberate print/support/layer-height/brim/seam edits while reverting accidentally
    swapped filament presets (temperatures, retraction, color, preset id, etc.).
    """
    out = dict(saved_cfg)
    changed: dict[str, tuple[str, str]] = {}
    if not slots or "filament_colour" not in saved_cfg or "filament_colour" not in ref_cfg:
        return out, changed
    n = len(_split_per_slot(saved_cfg["filament_colour"])[0])
    idx_list = [s - 1 for s in slots if 1 <= s <= n]
    if not idx_list:
        return out, changed
    for k, v in saved_cfg.items():
        if k not in ref_cfg or v == ref_cfg[k]:
            continue
        a, _ = _split_per_slot(ref_cfg[k])
        b, sep = _split_per_slot(v)
        if len(a) != n or len(b) != n:
            continue
        updated = False
        for i in idx_list:
            if a[i].strip('"') != b[i].strip('"'):
                b[i] = a[i]
                updated = True
        if updated:
            nv = sep.join(b)
            changed[k] = (v, nv)
            out[k] = nv
    return out, changed
