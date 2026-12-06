"""AI-proposed strokes: find named features ("eyebrows", "sideburns") on renders, map them back to triangles.

1. Ray-cast orthographic renders of the textured mesh from many angles. Every pixel records the face it
   shows, so masks map back to triangles exactly (no camera-matching between two renderers).
2. Send the renders to the segmentation service on gojo (tools/gojo_seg/serve.py) through an SSH tunnel.
3. Each face collects votes: in how many views it was visible, and in how many of those its pixels were
   inside the feature's mask. Faces with enough agreement become proposals.
4. Proposals are written in the keep-paint overrides format with as_seeds=True, so `prepare --overrides`
   treats them like the user's rough strokes (tidied, checked). The user reviews them first.
"""
from __future__ import annotations

import base64
import io
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from indx import details as D
from indx import userpaint as UP

REMOTE_PY = r"C:\Users\tluci\miniforge3\envs\meshy-seg\python.exe"
REMOTE_DIR = r"C:\Users\tluci\meshy-seg"
HOST = "gojo"


# ---------- rendering with a face-id buffer ----------

def camera(az_deg: float, el_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """View direction d (camera -> model), right and up. az 0 = looking from the front (-y) toward +y."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    # camera position direction (from target toward camera)
    pos = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    d = -pos
    right = np.cross(d, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, d)
    return d, right, up


def render(mesh: trimesh.Trimesh, face_rgb8: np.ndarray, center, size: float, az: float, el: float,
           res: int = 768) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb uint8 HxWx3, face id HxW, -1 = background)."""
    d, right, up = camera(az, el)
    center = np.asarray(center, float)
    span = (np.arange(res) + 0.5) / res - 0.5
    xs, ys = np.meshgrid(span * size, -span * size)
    origins = center + xs[..., None] * right + ys[..., None] * up - d * (mesh.scale * 2)
    origins = origins.reshape(-1, 3)
    dirs = np.broadcast_to(d, origins.shape)
    inter = mesh.ray if hasattr(mesh, "ray") else None
    idx = inter.intersects_first(origins, dirs)
    fid = idx.reshape(res, res).astype(np.int32)
    img = np.full((res * res, 3), 245, np.uint8)
    hit = idx >= 0
    n = mesh.face_normals[idx[hit]]
    shade = 0.45 + 0.55 * np.clip(-(n @ d), 0, 1)
    img[hit] = np.clip(face_rgb8[idx[hit]] * shade[:, None], 0, 255).astype(np.uint8)
    return img.reshape(res, res, 3), fid


def default_views(head: bool) -> list[tuple[float, float]]:
    """Azimuth/elevation pairs: a ring at eye level plus rings above and below."""
    views = [(az, 0) for az in range(0, 360, 30)]
    views += [(az, 30) for az in range(0, 360, 45)]
    views += [(az, -25) for az in (-60, -30, 0, 30, 60)] if head else [(az, -30) for az in range(0, 360, 90)]
    return views


# ---------- service through an SSH tunnel ----------

def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Service:
    """Starts serve.py on gojo inside an SSH session that also forwards a local port to it."""

    def __init__(self, host: str = HOST, remote_port: int = 8765, device: str | None = None):
        self.host, self.remote_port, self.port, self.proc = host, remote_port, _free_port(), None
        self.device = device

    def _stop_remote(self) -> None:
        """Stop every serve.py on gojo. Windows' SSH server doesn't end a session's programs when it
        disconnects, so this runs on start (strays from interrupted runs) and on exit."""
        kill = ("Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
                "Where-Object { $_.CommandLine -match 'serve\\.py' } | "
                "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }")
        enc = base64.b64encode(kill.encode("utf-16-le")).decode()
        subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", self.host, f"powershell -NoProfile -EncodedCommand {enc}"],
                       capture_output=True, stdin=subprocess.DEVNULL, timeout=60)

    def __enter__(self) -> "Service":
        self._stop_remote()
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
               "-L", f"{self.port}:127.0.0.1:{self.remote_port}", self.host,
               f'cd "{REMOTE_DIR}" && "{REMOTE_PY}" serve.py --port {self.remote_port}'
               + (f" --device {self.device}" if self.device else "")]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
        self.log: list[str] = []

        def drain():                                  # keep the pipe empty so the service never blocks
            for line in self.proc.stdout:
                self.log.append(line.rstrip())
        import threading
        threading.Thread(target=drain, daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < 600:
            if self.proc.poll() is not None:
                time.sleep(0.5)
                raise RuntimeError("segmentation service exited:\n" + "\n".join(self.log[-30:]))
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    self.health = json.loads(r.read())
                    if self.health.get("cpu_fallback"):
                        print("WARNING: gojo fell back to CPU (XPU unavailable; check Intel Arc driver / gojo_status)")
                    return self
            except Exception:
                time.sleep(0.25)
        raise TimeoutError("segmentation service did not start in 10 minutes")

    def segment(self, images: list[np.ndarray], prompts: list[str], box_threshold: float,
                text_threshold: float, max_box: float = 1.0) -> list[dict]:
        def enc(a):
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, "PNG")
            return base64.b64encode(buf.getvalue()).decode()
        body = json.dumps({"images": [enc(a) for a in images], "prompts": prompts,
                           "box_threshold": box_threshold, "text_threshold": text_threshold,
                           "max_box": max_box}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/segment", body,
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                res = json.loads(r.read())["results"]
        except urllib.error.HTTPError as e:
            raise RuntimeError("segmentation service error:\n" + e.read().decode(errors="replace")[-3000:]) from None
        for img, per in zip(images, res):
            h, w = img.shape[:2]
            for p in per.values():
                if not p["mask"]:
                    p["mask"] = np.zeros((h, w), bool)
                else:
                    p["mask"] = np.array(Image.open(io.BytesIO(base64.b64decode(p["mask"])))) > 127
        return res

    def remove_bg(self, images: list[np.ndarray], image_size: int = 1024,
                  batch_size: int = 4) -> list[np.ndarray]:
        """Run BEN3 background removal on gojo. Returns uint8 (H, W) alpha masks (0..255)."""
        def enc(a: np.ndarray) -> str:
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, "PNG")
            return base64.b64encode(buf.getvalue()).decode()
        body = json.dumps({"images": [enc(a) for a in images],
                           "image_size": int(image_size),
                           "batch_size": int(batch_size)}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/remove-bg", body,
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                raw_masks = json.loads(r.read())["masks"]
        except urllib.error.HTTPError as e:
            raise RuntimeError("background removal service error:\n"
                               + e.read().decode(errors="replace")[-3000:]) from None
        return [np.array(Image.open(io.BytesIO(base64.b64decode(m))).convert("L"), dtype=np.uint8)
                for m in raw_masks]

    def __exit__(self, *exc) -> None:
        try:
            self._stop_remote()                      # frees the GPU memory on gojo
        except Exception as e:
            print(f"warning: could not stop the service on {self.host}: {e}")
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# ---------- voting ----------

def vote(n_faces: int, fids: list[np.ndarray], masks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per face: views where visible, views where mostly inside the mask."""
    seen = np.zeros(n_faces, np.int32)
    inside = np.zeros(n_faces, np.int32)
    for fid, m in zip(fids, masks):
        f = fid.ravel()
        ok = f >= 0
        px = np.bincount(f[ok], minlength=n_faces)
        pin = np.bincount(f[ok & m.ravel()], minlength=n_faces)
        vis = px > 0
        seen += vis
        inside += vis & (pin * 2 >= px)
    return seen, inside


def _fill_holes(mesh: trimesh.Trimesh, hit: np.ndarray, max_mm2: float) -> np.ndarray:
    """Add pieces of non-hit surface smaller than max_mm2 that are enclosed by hit faces."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    adj = mesh.face_adjacency
    out = ~hit
    e = adj[out[adj[:, 0]] & out[adj[:, 1]]]
    n = len(hit)
    _, comp = connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)),
                                   directed=False)
    area = np.bincount(comp[out], weights=mesh.area_faces[out], minlength=comp.max() + 1)
    # a hole's border is all hit faces: it touches hit faces, is small, and has no open mesh boundary
    touches = np.zeros(comp.max() + 1, bool)
    b = adj[hit[adj[:, 0]] != hit[adj[:, 1]]]
    for i, j in b:
        touches[comp[j] if out[j] else comp[i]] = True
    open_face = np.bincount(adj.ravel(), minlength=n) < 3
    touches_open = np.zeros(comp.max() + 1, bool)
    if (out & open_face).any():
        touches_open[comp[out & open_face]] = True
    fill = out & (area[comp] < max_mm2) & touches[comp] & ~touches_open[comp]
    return hit | fill


def propose(job: Path, finds: dict[str, str], center=None, size: float | None = None,
            min_views: int = 2, min_share: float = 0.5, box_threshold: float = 0.3, text_threshold: float = 0.25,
            res: int = 768, out: Path | None = None, host: str = HOST, device: str | None = None,
            views: list | None = None, max_cover: float = 0.2, max_hole_mm2: float = 1.0,
            max_box: float = 1.0) -> dict:
    """max_cover: a mask covering more than this share of the figure in a view is a non-detection (the
    detector labels the whole figure, or the hair, when the feature isn't visible) and is dropped."""
    """finds: {prompt: slot reference}. Writes overrides (as_seeds) + review images. Returns a summary."""
    state = D.load_state(job)
    mesh, slots = state["mesh"], state["slots"]
    rgb8 = D.lab_to_srgb8(state["true_lab"])
    h = mesh.bounds[1][2]
    head = center is None and size is None
    center = np.array([0.0, 0.0, h * 0.90]) if center is None else np.asarray(center, float)
    size = size or h * 0.22
    views = views or default_views(head)
    t = time.time()
    shots = [render(mesh, rgb8, center, size, az, el, res) for az, el in views]
    print(f"rendered {len(shots)} views ({res}px, {size:g} mm wide) in {time.time() - t:.0f}s")
    inspect = job / "inspect" / "propose"
    inspect.mkdir(parents=True, exist_ok=True)
    prompts = list(finds)
    # cache the model's masks: re-voting with other settings shouldn't need the GPU again
    import hashlib
    key = hashlib.sha1(json.dumps([views, res, round(float(size), 3), [round(float(v), 3) for v in center],
                                   box_threshold, text_threshold, mesh.faces.shape[0]]
                                  + ([max_box] if max_box < 1.0 else [])).encode()).hexdigest()[:10]
    results = [dict() for _ in shots]
    todo = []
    for p in prompts:
        cf = inspect / f"cache_{key}_{p.replace(' ', '_')}.npz"
        if cf.exists():
            z = np.load(cf)
            for i in range(len(shots)):
                results[i][p] = {"mask": z["masks"][i], "boxes": json.loads(str(z["boxes"]))[i]}
        else:
            todo.append(p)
    if todo:
        with Service(host, device=device) as svc:
            print(f"service: {svc.health}")
            t = time.time()
            got = svc.segment([s[0] for s in shots], todo, box_threshold, text_threshold, max_box)
            print(f"segmented {len(shots)} views x {len(todo)} prompts in {time.time() - t:.0f}s")
        for p in todo:
            for i in range(len(shots)):
                results[i][p] = got[i][p]
            np.savez_compressed(inspect / f"cache_{key}_{p.replace(' ', '_')}.npz",
                                masks=np.stack([got[i][p]["mask"] for i in range(len(shots))]),
                                boxes=json.dumps([got[i][p]["boxes"] for i in range(len(shots))]))
    else:
        print("using cached masks (no GPU work)")

    labels = state["face_slot"].copy()
    faces_all, slots_all, summary = [], [], {}
    for p in prompts:
        slot = D.resolve_slot(finds[p], slots).slot
        masks = []
        for r, (_, fid) in zip(results, shots):
            m = r[p]["mask"]
            fig = (fid >= 0).sum()
            masks.append(m if (m & (fid >= 0)).sum() <= max_cover * fig else np.zeros_like(m))
        seen, inside = vote(len(mesh.faces), [s[1] for s in shots], masks)
        hit = (inside >= min_views) & (inside >= min_share * np.maximum(seen, 1))
        hit = _fill_holes(mesh, hit, max_hole_mm2)    # outlines have gaps; a feature doesn't
        new = hit & (labels != slot)
        np.save(inspect / f"hits_{p.replace(' ', '_')}.npy", np.where(hit)[0])
        summary[p] = {"slot": slot, "faces": int(hit.sum()), "mm2": round(float(mesh.area_faces[hit].sum()), 2),
                      "changes_mm2": round(float(mesh.area_faces[new].sum()), 2),
                      "views_with_detection": int(sum(m.any() for m in masks)),
                      "views_dropped_as_whole_figure": int(sum(r[p]["mask"].any() and not m.any()
                                                               for r, m in zip(results, masks)))}
        # store the whole found shape, not only the faces that change: the solver treats the shape as one
        # stroke (tidies its rim, fills its pinholes); fragments under 1 mm² would be kept as exact paint
        faces_all.append(np.where(hit)[0])
        slots_all.append(np.full(hit.sum(), slot))
        # contact sheet: each view with the mask outlined
        tiles = []
        for (img, _), m in zip(shots, masks):
            a = img.copy()
            a[m] = (0.5 * a[m] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
            tiles.append(Image.fromarray(a).resize((256, 256)))
        cols = 6
        sheet = Image.new("RGB", (cols * 256, -(-len(tiles) // cols) * 256), "white")
        for i, tl in enumerate(tiles):
            sheet.paste(tl, ((i % cols) * 256, (i // cols) * 256))
        sheet.save(inspect / f"masks_{p.replace(' ', '_')}.png")
    faces = np.concatenate(faces_all) if faces_all else np.array([], int)
    fslot = np.concatenate(slots_all) if slots_all else np.array([], int)
    # a face claimed by two prompts keeps the first
    faces, first = np.unique(faces, return_index=True)
    fslot = fslot[first]
    from indx.threemf import mmu_code
    out = out or job.parent.parent / "overrides" / f"{job.name}-ai.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, faces=faces.astype(np.int32), slot=fslot.astype(np.int16),
                        codes=np.array([mmu_code(int(s)) for s in fslot]),
                        fingerprint=UP.mesh_fingerprint(mesh.vertices, mesh.faces), as_seeds=np.array(True),
                        source=np.array("ai"))
    proposed = labels.copy()
    proposed[faces] = fslot
    review = D.render_angles({**state, "face_slot": proposed}, inspect / "proposed_orbit.png",
                             center=center, size=size)
    (inspect / "summary.json").write_text(json.dumps(summary, indent=1))
    return {"overrides": str(out), "summary": summary, "review": str(review), "sheets": str(inspect)}
