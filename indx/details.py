"""Targeted paint edits and inspection renders for small painted details.

Coordinates are model millimeters, as written into the 3MF before placement on the bed:
  x = left/right (centered on 0), y = depth (centered on 0; the model's front faces -y),
  z = height above the bed.
Inspection renders draw a mm grid in these coordinates, so a region read off an image can be
pasted straight into an edits file.

Edits file (YAML), applied in order after automatic matching:
  edits:
    - name: mouth cavity
      region: {sphere: {center: [0, -7.5, 177.5], radius: 5}, enclosed: 0.15}
      except: [white]
      to: red
    - name: eyebrows
      region: {view: front, rect: [-11, 189, -1.5, 191.8]}
      reclassify: {slots: [yellow, skin], bias: {yellow: 18}}
      smooth: 1

Region keys (all given keys must match):
  sphere: {center, radius} | box: {min, max}
  view + rect/polygon: 2D shape in that view's grid coordinates (front/back: x,z; left/right: y,z;
      top/bottom: x,y). Defaults to faces facing the camera (min_facing 0.15).
      depth: [min, max] world range along the view axis. Needed when min_facing is relaxed,
      because a drawn shape selects straight through the model.
  labels: {file, ids}   -> faces whose entry in a per-face .npy label array is one of ids
                           (e.g. panels split along the mesh's own grooves; same face order required)
  toward: {point, min}  -> faces whose normal points at `point` (e.g. a cavity's middle)
  normal: {dir, min}    -> faces whose normal is within a cone of `dir` ([0,0,1] = facing up)
  outside: {region}  -> exclude another region (e.g. the mouth)
  thin: MM     -> only faces on geometry thinner than MM (shape diameter: hair locks, strands)
  thick: MM    -> only faces on geometry at least MM thick (skull, cheeks: real skin surface)
  closer: {to, than, by, below, smooth} -> faces whose texture is closer to slot `to` than to `than`
                                   by >= by (and < below); e.g. pale hair {to: yellow, than: skin, by: -12}.
                                   smooth: N averages the margin over neighbors first (clean edges)
  enclosed: T  -> only faces with openness < T (cavity interiors; see visibility.py)
  open: T      -> only faces with openness >= T
Filters: only: [slots] (faces currently on these), except: [slots] (never touch these).
Operations: to: slot | reclassify: {slots, bias} | smooth: n
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy import sparse

from . import colorize as C

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")

# view -> (direction from target to camera, screen-up vector). Screen-right = up x dir.
VIEWS = {
    "front": ((0, -1, 0), (0, 0, 1)),
    "back": ((0, 1, 0), (0, 0, 1)),
    "left": ((-1, 0, 0), (0, 0, 1)),
    "right": ((1, 0, 0), (0, 0, 1)),
    "top": ((0, 0, 1), (0, 1, 0)),
    "bottom": ((0, 0, -1), (0, -1, 0)),
}


def view_axes(view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d, up = (np.array(v, float) for v in VIEWS[view])
    return d, np.cross(up, d), up


def _font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
    except OSError:
        return ImageFont.load_default()


# ---------- job state ----------

def save_state(job: Path, mesh: trimesh.Trimesh, face_slot: np.ndarray, true_lab: np.ndarray,
               slots: list[C.Slot], openness: np.ndarray | None = None) -> Path:
    path = job / "state.npz"
    extra = {} if openness is None else {"openness": openness.astype(np.float32)}
    np.savez_compressed(path, vertices=mesh.vertices.astype(np.float32), faces=mesh.faces.astype(np.int32),
                        face_slot=face_slot.astype(np.int16), true_lab=true_lab.astype(np.float32),
                        slots=json.dumps([{"slot": s.slot, "name": s.name, "color": s.color, "preset": s.preset}
                                          for s in slots]), **extra)
    return path


def load_state(job: Path) -> dict:
    z = np.load(job / "state.npz")
    slots = [C.Slot(**d) for d in json.loads(str(z["slots"]))]
    mesh = trimesh.Trimesh(z["vertices"].astype(float), z["faces"], process=False)
    return {"mesh": mesh, "face_slot": z["face_slot"].astype(int), "true_lab": z["true_lab"].astype(float),
            "slots": slots, "openness": z["openness"].astype(float) if "openness" in z else None}


# ---------- slot lookup ----------

def resolve_slot(ref, slots: list[C.Slot]) -> C.Slot:
    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        for s in slots:
            if s.slot == int(ref):
                return s
    else:
        q = str(ref).strip().lower()
        exact = [s for s in slots if s.name.strip().lower() == q]
        if len(exact) == 1:
            return exact[0]
        hits = [s for s in slots if q in s.name.lower()]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"slot {ref!r} is ambiguous: {[s.name for s in hits]}")
    raise ValueError(f"no loaded slot matches {ref!r}; loaded: {[f'{s.slot}:{s.name}' for s in slots]}")


# ---------- region selection ----------

def _points_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorized over points."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        cond = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cond & (x < xc)
    return inside


# Texture colors and slots for the `closer:` selector; set by the pipeline before parts/edits/checks run.
CONTEXT: dict = {}


def select(mesh: trimesh.Trimesh, region: dict, openness: np.ndarray | None = None) -> np.ndarray:
    c = mesh.triangles_center
    mask = np.ones(len(c), bool)
    if "sphere" in region:
        sp = region["sphere"]
        mask &= np.linalg.norm(c - np.asarray(sp["center"], float), axis=1) <= float(sp["radius"])
    if "box" in region:
        lo, hi = np.asarray(region["box"]["min"], float), np.asarray(region["box"]["max"], float)
        mask &= np.all((c >= lo) & (c <= hi), axis=1)
    if "labels" in region:
        # per-face label array (e.g. panels bounded by the mesh's own grooves); needs the same face order
        lb = region["labels"]
        lpath = ROOT / lb["file"] if not Path(lb["file"]).is_absolute() else Path(lb["file"])
        lkey = (str(lpath.resolve()), lpath.stat().st_mtime_ns)
        lcache = CONTEXT.setdefault("_labels_cache", {})
        arr = lcache.get(lkey)
        if arr is None:
            arr = np.load(lpath)
            lcache[lkey] = arr
        if len(arr) != len(c):
            raise ValueError(f"labels file {lb['file']} has {len(arr)} faces, mesh has {len(c)}")
        mask &= np.isin(arr, [int(i) for i in lb["ids"]])
    if "polygon" in region or "rect" in region:
        d, right, up = view_axes(region.get("view", "front"))
        ha, va = int(np.argmax(np.abs(right))), int(np.argmax(np.abs(up)))
        pts2 = np.stack([c[:, ha], c[:, va]], 1)
        if "rect" in region:
            a0, b0, a1, b1 = map(float, region["rect"])
            poly = np.array([[a0, b0], [a1, b0], [a1, b1], [a0, b1]])
        else:
            poly = np.asarray(region["polygon"], float)
        mask &= _points_in_polygon(pts2, poly)
        mask &= mesh.face_normals @ d > float(region.get("min_facing", 0.15))
        if "depth" in region:
            dv = c[:, int(np.argmax(np.abs(d)))]
            mask &= (dv >= min(region["depth"])) & (dv <= max(region["depth"]))
    if "toward" in region:
        # Faces whose normal points at a point (e.g. the middle of a mouth cavity). Inner walls,
        # floor and roof face the cavity's middle; outer lip surfaces face away from it.
        tw = region["toward"]
        v = np.asarray(tw["point"], float) - c
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        mask &= np.einsum("ij,ij->i", mesh.face_normals, v) > float(tw.get("min", 0.3))
    if "normal" in region:
        # Faces whose normal is within a cone of a direction, e.g. {dir: [0, 0, 1], min: 0.5} = facing up.
        nd = np.asarray(region["normal"]["dir"], float)
        mask &= mesh.face_normals @ (nd / np.linalg.norm(nd)) > float(region["normal"].get("min", 0.5))
    if "outside" in region:
        mask &= ~select(mesh, region["outside"], openness)
    if "thick" in region:
        mask &= shape_diameter(mesh, mask) >= float(region["thick"])
    if "thin" in region:
        # shape diameter: distance a ray travels inward from the face before leaving the model.
        # Hair locks, strands and ear rims are thin; skull, cheeks and forehead are thick.
        mask &= shape_diameter(mesh, mask) < float(region["thin"])
    if "closer" in region:
        # faces whose texture is closer to slot `to` than to slot `than` by at least `by` dE
        # (negative `by` also accepts faces slightly closer to `than`: pale hair over skin, faint brows)
        cl = region["closer"]
        lab, slots = CONTEXT.get("true_lab"), CONTEXT.get("slots")
        if lab is None or slots is None:
            raise ValueError("`closer:` needs texture colors; run through prepare/check")
        to, than = resolve_slot(cl["to"], slots), resolve_slot(cl["than"], slots)
        gap = np.linalg.norm(lab - than.lab, axis=1) - np.linalg.norm(lab - to.lab, axis=1)
        if cl.get("smooth"):
            # average the margin over the surrounding faces (inside the region selected so far) before
            # thresholding: one clean edge that follows the texture's shape instead of per-face noise
            gap = _smooth_field(mesh, gap, mask, int(cl["smooth"]))
        if "by" in cl:
            mask &= gap >= float(cl["by"])
        if "below" in cl:
            mask &= gap < float(cl["below"])
    if "enclosed" in region or "open" in region:
        if openness is None:
            raise ValueError("region uses enclosed/open but this job has no openness data; re-run prepare")
        if "enclosed" in region:
            mask &= openness < float(region["enclosed"])
        if "open" in region:
            mask &= openness >= float(region["open"])
    return mask


def _smooth_field(mesh: trimesh.Trimesh, field: np.ndarray, region: np.ndarray, iters: int) -> np.ndarray:
    e = mesh.face_adjacency
    e = e[region[e[:, 0]] & region[e[:, 1]]]
    n = len(field)
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                          shape=(n, n)).tocsr() + sparse.identity(n, format="csr")
    W = A @ sparse.diags(mesh.area_faces)
    deg = np.asarray(W.sum(1)).ravel()
    f = field.astype(float).copy()
    for _ in range(iters):
        f = np.where(region, (W @ f) / np.maximum(deg, 1e-12), f)
    return f


def shape_diameter(mesh: trimesh.Trimesh, where: np.ndarray | None = None) -> np.ndarray:
    """Per-face inward ray length (mm) via a 5-ray inward cone (median of hits), cached per mesh
    without leaking or colliding on reused id(). Robust to thin walls and grazing normals."""
    import weakref
    cache = CONTEXT.get("_sdf")
    if not isinstance(cache, weakref.WeakKeyDictionary):
        cache = weakref.WeakKeyDictionary()
        CONTEXT["_sdf"] = cache
    sdf = cache.get(mesh)
    if sdf is None or len(sdf) != len(mesh.faces):
        sdf = np.full(len(mesh.faces), np.inf)
        cache[mesh] = sdf
    todo = np.where((where if where is not None else np.ones(len(sdf), bool)) & np.isinf(sdf) & ~np.isnan(sdf))[0]
    if len(todo):
        c, n = mesh.triangles_center[todo], mesh.face_normals[todo]
        # Build per-face tangent basis (u, v) for a 15-deg inward cone around -n.
        ref = np.where((np.abs(n[:, 2]) < 0.9)[:, None], np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        u = np.cross(n, ref)
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        v = np.cross(n, u)
        ca, sa = float(np.cos(np.radians(15.0))), float(np.sin(np.radians(15.0)))
        cone_dirs = [
            -n,
            -ca * n + sa * u,
            -ca * n - sa * u,
            -ca * n + sa * v,
            -ca * n - sa * v,
        ]
        o = c - n * 1e-3
        hits = np.full((len(todo), len(cone_dirs)), np.nan)
        for k, d in enumerate(cone_dirs):
            loc, ri, _ = mesh.ray.intersects_location(o, d, multiple_hits=False)
            if len(ri):
                hits[ri, k] = np.linalg.norm(loc - o[ri], axis=1)
        has_hit = np.any(np.isfinite(hits), axis=1)
        out = np.full(len(todo), 1e6)
        if has_hit.any():
            out[has_hit] = np.nanmedian(hits[has_hit], axis=1)
        sdf[todo] = out
    return sdf


# ---------- edits ----------

def _smooth_masked(labels: np.ndarray, mesh: trimesh.Trimesh, mask: np.ndarray, iters: int,
                   exclude_colors: set[int] | None = None) -> np.ndarray:
    """Area-weighted majority smoothing on `mask`, optionally preventing `exclude_colors` from voting in."""
    adj = mesh.face_adjacency
    adj = adj[mask[adj[:, 0]] | mask[adj[:, 1]]]
    n = len(labels)
    A = sparse.coo_matrix((np.ones(len(adj) * 2), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                          shape=(n, n)).tocsr() + sparse.identity(n, format="csr")
    uniq, inv = np.unique(labels, return_inverse=True)
    w = mesh.area_faces.copy()
    if exclude_colors:
        w = np.where(np.isin(labels, list(exclude_colors)), 0.0, w)
    for _ in range(iters):
        onehot = sparse.csr_matrix((w, (np.arange(n), inv)), shape=(n, len(uniq)))
        votes = (A @ onehot).toarray()
        votes[np.arange(n), inv] += 0.5 * mesh.area_faces
        inv = np.where(mask, votes.argmax(1), inv)
    return uniq[inv]


def apply_edits(mesh: trimesh.Trimesh, face_slot: np.ndarray, true_lab: np.ndarray, slots: list[C.Slot],
                edits: list[dict], openness: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """Apply edits in order. Returns new per-face slot numbers and a log of what changed."""
    labels = face_slot.copy()
    area = mesh.area_faces
    log = []
    for e in edits:
        mask = select(mesh, e.get("region", {}), openness)
        if "only" in e:
            mask &= np.isin(labels, [resolve_slot(r, slots).slot for r in e["only"]])
        excl = {resolve_slot(r, slots).slot for r in e["except"]} if "except" in e else None
        if excl:
            mask &= ~np.isin(labels, list(excl))
        before = labels.copy()
        if "to" in e:
            labels[mask] = resolve_slot(e["to"], slots).slot
        if "reclassify" in e:
            rc = e["reclassify"]
            cands = [resolve_slot(r, slots) for r in rc["slots"]]
            bias = {resolve_slot(k, slots).slot: float(v) for k, v in (rc.get("bias") or {}).items()}
            pal = np.stack([s.lab for s in cands])
            d = np.linalg.norm(true_lab[mask][:, None] - pal[None], axis=2)
            d -= np.array([bias.get(s.slot, 0.0) for s in cands])[None]
            labels[mask] = np.array([s.slot for s in cands])[d.argmin(1)]
        if e.get("smooth"):
            labels = _smooth_masked(labels, mesh, mask, int(e["smooth"]), exclude_colors=excl)
        changed = labels != before
        log.append({"name": e.get("name", "edit"), "selected_faces": int(mask.sum()),
                    "selected_mm2": round(float(area[mask].sum()), 2),
                    "changed_faces": int(changed.sum()), "changed_mm2": round(float(area[changed].sum()), 2)})
    return labels, log


def load_edits(path: Path) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return data.get("edits", [])


# ---------- rendering ----------

def lab_to_srgb8(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (L + 16) / 116
    f = np.stack([fy + a / 500, fy, fy - b / 200], 1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array([0.95047, 1.0, 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    return (C.linear_to_srgb(xyz @ m.T) * 255).round().astype(np.uint8)


def openness_rgb8(o: np.ndarray) -> np.ndarray:
    """X-ray style map: enclosed = hot orange/red, open = cool grey-blue."""
    o = np.clip(o, 0, 1)[:, None]
    hot, mid, cool = np.array([230, 60, 20]), np.array([250, 190, 40]), np.array([175, 195, 220])
    lo = hot + (mid - hot) * np.clip(o / 0.3, 0, 1)
    hi = mid + (cool - mid) * np.clip((o - 0.3) / 0.7, 0, 1)
    return np.where(o < 0.3, lo, hi).round().astype(np.uint8)


def export_color_glb(mesh: trimesh.Trimesh, face_rgb8: np.ndarray, path: Path, mask: np.ndarray | None = None) -> Path:
    """Export faces in `mask` (all if None), one flat color per face, Y-up for glTF."""
    faces = mesh.faces if mask is None else mesh.faces[mask]
    cols = face_rgb8 if mask is None else face_rgb8[mask]
    m = trimesh.Trimesh(mesh.vertices[faces].reshape(-1, 3), np.arange(len(faces) * 3).reshape(-1, 3), process=False)
    rgba = np.concatenate([cols, np.full((len(cols), 1), 255, np.uint8)], 1)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.repeat(rgba, 3, axis=0))
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    m.export(path)
    return path


def _nice_step(size: float) -> float:
    for s in (0.5, 1, 2, 5, 10, 20, 50):
        if s >= size / 8:
            return s
    return 100.0


def _grid(img: Image.Image, view: str, center: np.ndarray, size: float) -> Image.Image:
    _, right, up = view_axes(view)
    res = img.size[0]
    ha, va = int(np.argmax(np.abs(right))), int(np.argmax(np.abs(up)))
    sh, sv = np.sign(right[ha]), np.sign(up[va])
    step = _nice_step(size)
    draw = ImageDraw.Draw(img, "RGBA")
    font = _font(18)
    for axis, sign, horiz in ((ha, sh, True), (va, sv, False)):
        cc = center[axis]
        for k in np.arange(np.ceil((cc - size / 2) / step), np.floor((cc + size / 2) / step) + 1):
            val = k * step
            p = res / 2 + sign * (val - cc) / size * res if horiz else res / 2 - sign * (val - cc) / size * res
            if horiz:
                draw.line([(p, 0), (p, res)], fill=(0, 140, 255, 90), width=1)
                draw.text((p + 3, res - 24), f"{'xyz'[axis]}{val:g}", fill=(0, 90, 200, 255), font=font)
            else:
                draw.line([(0, p), (res, p)], fill=(0, 140, 255, 90), width=1)
                draw.text((4, p + 2), f"{'xyz'[axis]}{val:g}", fill=(0, 90, 200, 255), font=font)
    return img


def _panel_colors(state: dict, panel: str, labels: np.ndarray) -> np.ndarray:
    if panel == "texture":
        return lab_to_srgb8(state["true_lab"])
    if panel == "painted":
        lut = np.zeros((max(s.slot for s in state["slots"]) + 1, 3), np.uint8)
        for s in state["slots"]:
            lut[s.slot] = [int(s.color[i:i + 2], 16) for i in (1, 3, 5)]
        return lut[labels]
    if panel == "xray":
        if state.get("openness") is None:
            raise ValueError("no openness data in this job; re-run prepare")
        return openness_rgb8(state["openness"])
    raise ValueError(f"unknown panel {panel!r} (texture, painted, xray)")


def _blender_render(glb: Path, shots: list[dict]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(shots, f)
        spec = f.name
    r = subprocess.run([str(BLENDER), "-b", "-P", str(ROOT / "indx/blender_closeup.py"), "--", str(glb), spec],
                       capture_output=True, text=True, timeout=900)
    Path(spec).unlink(missing_ok=True)
    missing = [s["out"] for s in shots if not Path(s["out"]).exists()]
    if r.returncode or missing:
        raise RuntimeError("render failed:\n" + r.stdout[-1500:] + r.stderr[-1500:])


def _subset(mesh: trimesh.Trimesh, center: np.ndarray, size: float, section: tuple[str, float] | None,
            view_dir: np.ndarray | None) -> np.ndarray:
    """Faces to export: within the close-up box sideways, minus anything cut by a section plane."""
    c = mesh.triangles_center
    keep = np.all(np.abs(c - center) <= size * 0.9, axis=1)
    if view_dir is not None:  # keep everything along the view axis so near surfaces still occlude
        a = int(np.argmax(np.abs(view_dir)))
        keep = np.all(np.abs(np.delete(c - center, a, axis=1)) <= size * 0.75, axis=1)
    if section:
        axis, value = section
        keep &= section_keep(c, axis, value)
    return keep


def section_keep(c: np.ndarray, axis: str, value: float) -> np.ndarray:
    """Section like 'y>-9': keep faces where the comparison holds."""
    i = "xyz".index(axis[0])
    return c[:, i] > value if axis[1] == ">" else c[:, i] < value


def parse_section(s: str | None) -> tuple[str, float] | None:
    if not s:
        return None
    for op in (">", "<"):
        if op in s:
            ax, val = s.split(op)
            return (ax.strip() + op, float(val))
    raise ValueError("section must look like 'y>-9' or 'z<178'")


def render_closeup(state: dict, out_png: Path, view: str = "front", center=None, size: float | None = None,
                   labels: np.ndarray | None = None, panels=("texture", "painted"), section: str | None = None,
                   res: int = 900) -> Path:
    """Panels side by side (texture | painted | xray) from one axis view, with a mm grid."""
    mesh = state["mesh"]
    h = mesh.bounds[1][2]
    center = np.array([0.0, 0.0, h * 0.90]) if center is None else np.asarray(center, float)
    size = size or h * 0.22
    labels = state["face_slot"] if labels is None else labels
    d, _, up = view_axes(view)
    keep = _subset(mesh, center, size, parse_section(section), d)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    with tempfile.TemporaryDirectory() as td:
        for p in panels:
            glb = export_color_glb(mesh, _panel_colors(state, p, labels), Path(td) / f"{p}.glb", keep)
            png = Path(td) / f"{p}.png"
            _blender_render(glb, [{"out": str(png), "center": center.tolist(), "dir": d.tolist(), "up": up.tolist(),
                                   "size": size, "res": res}])
            img = _grid(Image.open(png).convert("RGB"), view, center, size)
            title = p.upper() + (f"  (cut {section})" if section else "")
            if p == "xray":
                title += "  red=enclosed  grey=open"
            ImageDraw.Draw(img).text((8, 6), title, fill=(20, 20, 20), font=_font(22))
            tiles.append(img)
    sheet = Image.new("RGB", (res * len(tiles) + 10 * (len(tiles) - 1), res), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * (res + 10), 0))
    sheet.save(out_png)
    return out_png


def render_angles(state: dict, out_png: Path, center=None, size: float | None = None, labels: np.ndarray | None = None,
                  panel: str = "painted", section: str | None = None, res: int = 500) -> Path:
    """3x3 sheet orbiting a feature: azimuth -55/0/+55 deg x elevation +35/0/-35 deg (front = -y)."""
    mesh = state["mesh"]
    h = mesh.bounds[1][2]
    center = np.array([0.0, 0.0, h * 0.90]) if center is None else np.asarray(center, float)
    size = size or h * 0.22
    labels = state["face_slot"] if labels is None else labels
    keep = _subset(mesh, center, size * 1.6, parse_section(section), None)
    shots, tags = [], []
    with tempfile.TemporaryDirectory() as td:
        glb = export_color_glb(mesh, _panel_colors(state, panel, labels), Path(td) / "m.glb", keep)
        for el in (35, 0, -35):
            for az in (-55, 0, 55):
                a, e = np.radians(az), np.radians(el)
                d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
                out = Path(td) / f"a{az}_e{el}.png"
                shots.append({"out": str(out), "center": center.tolist(), "dir": d.tolist(), "up": [0, 0, 1],
                              "size": size, "res": res})
                tags.append(f"az {az:+d}  el {el:+d}")
        _blender_render(glb, shots)
        sheet = Image.new("RGB", (res * 3 + 20, res * 3 + 20), (255, 255, 255))
        for i, (s, t) in enumerate(zip(shots, tags)):
            img = Image.open(s["out"]).convert("RGB")
            ImageDraw.Draw(img).text((6, 4), t, fill=(30, 30, 30), font=_font(18))
            sheet.paste(img, ((i % 3) * (res + 10), (i // 3) * (res + 10)))
    title = f"{panel.upper()} orbit" + (f" (cut {section})" if section else "")
    ImageDraw.Draw(sheet).text((res + 16, res * 3 + 0), title, fill=(30, 30, 30), font=_font(16))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


# ---------- patch renders (for naming segmentation patches) ----------

def _patch_palette(n: int) -> np.ndarray:
    """Distinct, fairly light colors so black label text stays readable."""
    import colorsys
    cols = [colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.55 if i % 2 else 0.8, 0.95 if i % 3 else 0.8)
            for i in range(n + 1)]
    return (np.array(cols) * 255).astype(np.uint8)


def render_patches(state: dict, patches: np.ndarray, out_png: Path, center, size: float,
                   section: str | None = None, res: int = 700, label_min_mm2: float = 0.3) -> Path:
    """Sheet of views (front, above, below, both sides) with every visible patch numbered."""
    mesh = state["mesh"]
    center = np.asarray(center, float)
    pal = _patch_palette(int(patches.max()))
    cols = np.where((patches > 0)[:, None], pal[patches], np.array([215, 215, 215], np.uint8))
    keep = _subset(mesh, center, size * 1.6, parse_section(section), None)
    views = [("front", 0, 0), ("from above", 0, 40), ("from below", 0, -40), ("left side", -60, 5), ("right side", 60, 5)]
    shots = []
    for _, az, el in views:
        a, e = np.radians(az), np.radians(el)
        shots.append(np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]))
    c, n = mesh.triangles_center, mesh.face_normals
    tiles = []
    with tempfile.TemporaryDirectory() as td:
        glb = export_color_glb(mesh, cols, Path(td) / "p.glb", keep)
        specs = [{"out": str(Path(td) / f"v{i}.png"), "center": center.tolist(), "dir": d.tolist(), "up": [0, 0, 1],
                  "size": size, "res": res} for i, d in enumerate(shots)]
        _blender_render(glb, specs)
        sub = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=False)  # occluders = what is rendered
        pa = np.bincount(patches, weights=mesh.area_faces)
        keep_idx = np.flatnonzero(keep & (patches > 0))
        keep_idx = keep_idx[pa[patches[keep_idx]] >= label_min_mm2]
        font_lbl, font_ttl = _font(17), _font(20)
        for (title, _, _), d, s in zip(views, shots, specs):
            img = Image.open(s["out"]).convert("RGB")
            draw = ImageDraw.Draw(img)
            right = np.cross([0, 0, 1], d)
            right /= np.linalg.norm(right)
            up = np.cross(d, right)
            if len(keep_idx):
                front_m = keep_idx[(n[keep_idx] @ d) > 0.15]
                if len(front_m):
                    o = c[front_m] + n[front_m] * 0.01
                    vis = ~sub.ray.intersects_any(o, np.broadcast_to(d, o.shape).copy())
                    vm_all = front_m[vis]
                    if len(vm_all):
                        pids_v = patches[vm_all]
                        order = np.argsort(pids_v, kind="mergesort")
                        vm_s, pids_s = vm_all[order], pids_v[order]
                        u_pids, starts = np.unique(pids_s, return_index=True)
                        for pid, vm in zip(u_pids, np.split(vm_s, starts[1:])):
                            if len(vm) < 3:
                                continue
                            pc = c[vm].mean(0)
                            p = c[vm][np.argmin(np.linalg.norm(c[vm] - pc, axis=1))]
                            px = res / 2 + (p - center) @ right / size * res
                            py = res / 2 - (p - center) @ up / size * res
                            if 0 <= px < res and 0 <= py < res:
                                draw.text((px, py), str(int(pid)), fill=(0, 0, 0), font=font_lbl,
                                          anchor="mm", stroke_width=3, stroke_fill=(255, 255, 255))
            draw.text((8, 6), title, fill=(20, 20, 20), font=font_ttl)
            tiles.append(img)
    cols_n = 3
    rows_n = int(np.ceil(len(tiles) / cols_n))
    sheet = Image.new("RGB", (cols_n * res + (cols_n - 1) * 8, rows_n * res + (rows_n - 1) * 8), (255, 255, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols_n) * (res + 8), (k // cols_n) * (res + 8)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


# ---------- check-violation renders ----------

def render_violations(state: dict, labels: np.ndarray, violations: list, out_png: Path, size: float = 4.0,
                      res: int = 420, max_shots: int = 9) -> Path | None:
    """Close-up of each violation from the side its faces point to, offending faces in magenta."""
    if not violations:
        return None
    mesh = state["mesh"]
    cols = _panel_colors(state, "painted", labels).copy()
    for v in violations:
        cols[v.faces] = (255, 0, 200)
    shots_v = list(violations)[:max_shots]   # caller passes failures first
    c, n = mesh.triangles_center, mesh.face_normals
    keep = np.zeros(len(c), bool)
    for v in shots_v:
        keep |= np.all(np.abs(c - np.asarray(v.center_mm)) <= size * 1.5, axis=1)
    tiles = []
    with tempfile.TemporaryDirectory() as td:
        glb = export_color_glb(mesh, cols, Path(td) / "v.glb", keep)
        shots = []
        for k, v in enumerate(shots_v):
            d = (n[v.faces] * mesh.area_faces[v.faces, None]).sum(0)
            d = d / max(np.linalg.norm(d), 1e-9)
            d = 0.7 * d + 0.3 * np.array([0, -1, 0.3])      # lean toward a front-ish view for context
            d /= np.linalg.norm(d)
            up = [0, 1, 0] if abs(d[2]) > 0.9 else [0, 0, 1]
            shots.append({"out": str(Path(td) / f"s{k}.png"), "center": list(map(float, v.center_mm)),
                          "dir": d.tolist(), "up": up, "size": size, "res": res})
        _blender_render(glb, shots)
        for s, v in zip(shots, shots_v):
            img = Image.open(s["out"]).convert("RGB")
            dr = ImageDraw.Draw(img)
            dr.text((6, 4), f"{v.kind}: {v.check}"[:46], fill=(20, 20, 20), font=_font(14))
            dr.text((6, res - 22), f"at {[round(x, 1) for x in v.center_mm]}  {v.area_mm2:.2f}", fill=(20, 20, 20), font=_font(14))
            tiles.append(img)
    cols_n = min(3, len(tiles))
    rows_n = int(np.ceil(len(tiles) / cols_n))
    sheet = Image.new("RGB", (cols_n * res + (cols_n - 1) * 6, rows_n * res + (rows_n - 1) * 6), (255, 255, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols_n) * (res + 6), (k // cols_n) * (res + 6)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png
