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
