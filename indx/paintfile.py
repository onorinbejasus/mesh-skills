"""A painted single-object 3MF as per-face labels, and back.

The print-time commands (layer-saver, fold-edges, merge-save, engraved-text) read a project, change some
faces' paint and write a copy. Only changed triangles are rewritten (`sculpt.patch_3mf_paint`), so the
copy keeps every other byte: print settings, placement, painted supports, height ranges and the
sub-triangle detail of untouched faces. The source is never overwritten.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from . import colorize as C
from .threemf import mmu_code, read_project
from .userpaint import decode, explicit_code


@dataclass
class Paint:
    path: Path
    vertices: np.ndarray
    faces: np.ndarray
    codes: np.ndarray            # raw mmu_segmentation per face ('' = object default)
    base: int
    config: dict
    transform: np.ndarray | None
    labels: np.ndarray           # dominant slot per face
    _mesh: trimesh.Trimesh | None = field(default=None, repr=False)

    @property
    def mesh(self) -> trimesh.Trimesh:
        if self._mesh is None:
            self._mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
        return self._mesh

    def normalized(self) -> np.ndarray:
        """Codes with the object default made explicit: equal codes mean equal paint, whatever the base."""
        return normalize_codes(self.codes, self.base)


def dominant(codes: np.ndarray, base: int) -> np.ndarray:
    out = np.full(len(codes), base, np.int64)
    cache: dict[str, int] = {}
    for i, c in enumerate(codes):
        if c:
            d = cache.get(c)
            if d is None:
                sh = decode(c, base)
                d = cache[c] = max(sh, key=sh.get)
            out[i] = d
    return out


def normalize_codes(codes: np.ndarray, base: int) -> np.ndarray:
    solid = mmu_code(base)
    return np.array([explicit_code(c, base) if c else solid for c in codes], dtype=object)


def load(path: Path) -> Paint:
    p = read_project(Path(path))
    codes = np.asarray(p["codes"], dtype=object)
    return Paint(Path(path), p["vertices"], p["faces"], codes, int(p["base"]), p["config"], p["transform"],
                 dominant(codes, int(p["base"])))


def lightness(hex_colors: dict[int, str]) -> dict[int, float]:
    """slot -> CIE L* of the spool color (the contrast tests compare lightness)."""
    return {int(k): float(C.linear_to_lab(C.srgb_to_linear(C.hex_to_srgb(v))[None])[0][0])
            for k, v in hex_colors.items()}


def slot_colors(paint: Paint, printer_yaml: Path | None = None) -> dict[int, str]:
    """Spool colors per slot: from a printer inventory if given, else the project's filament_colour."""
    if printer_yaml is not None:
        import yaml
        inv = yaml.safe_load(Path(printer_yaml).read_text())
        return {int(k): v["color"] for k, v in inv["slots"].items()}
    raw = paint.config.get("filament_colour") or paint.config.get("extruder_colour") or ""
    return {i: h.strip() for i, h in enumerate(raw.split(";"), start=1) if len(h.strip()) == 7}


def relabeled_codes(paint: Paint, labels: np.ndarray) -> np.ndarray:
    """Codes for new labels: faces whose label changed become solid, the rest keep their exact code."""
    codes = paint.codes.copy()
    ch = np.flatnonzero(np.asarray(labels) != paint.labels)
    for i in ch:
        s = int(labels[i])
        codes[i] = "" if s == paint.base else mmu_code(s)
    return codes


def write(paint: Paint, out: Path, codes: np.ndarray) -> int:
    """Copy paint.path to `out` with these codes (only differing triangles are rewritten)."""
    from .sculpt import patch_3mf_paint
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists: write to a new file (a project the user saved is never overwritten)")
    return patch_3mf_paint(paint.path, out, codes, orig_codes=paint.codes)


def region_mask(mesh: trimesh.Trimesh, spec: str) -> np.ndarray:
    """A face selection from a CLI string:
       box=X0,X1,Y0,Y1,Z0,Z1   (inf / -inf allowed)      sphere=X,Y,Z,R
       below=Z / above=Z        (face centers)           mask=FILE.npy (bool per face, or face indices)
    Join several with '&' to intersect them, e.g. 'mask=wall.npy&above=75'."""
    c = mesh.triangles_center
    out = np.ones(len(c), bool)
    for part in spec.split("&"):
        kind, _, val = part.strip().partition("=")
        if kind == "mask":
            arr = np.load(val)
            m = np.zeros(len(c), bool)
            if arr.dtype == bool:
                if len(arr) != len(c):
                    raise SystemExit(f"{val} has {len(arr)} faces, the mesh {len(c)}")
                m = arr
            else:
                m[arr.astype(np.int64)] = True
            out &= m
            continue
        v = [float(x) for x in val.split(",")]
        if kind == "box" and len(v) == 6:
            out &= ((c[:, 0] > v[0]) & (c[:, 0] < v[1]) & (c[:, 1] > v[2]) & (c[:, 1] < v[3])
                    & (c[:, 2] > v[4]) & (c[:, 2] < v[5]))
        elif kind == "sphere" and len(v) == 4:
            out &= np.linalg.norm(c - v[:3], axis=1) < v[3]
        elif kind == "below" and len(v) == 1:
            out &= c[:, 2] < v[0]
        elif kind == "above" and len(v) == 1:
            out &= c[:, 2] > v[0]
        else:
            raise SystemExit(f"region '{part}': use box=X0,X1,Y0,Y1,Z0,Z1, sphere=X,Y,Z,R, below=Z, above=Z "
                             "or mask=FILE.npy")
    return out


def regions_mask(mesh: trimesh.Trimesh, specs: list[str] | None) -> np.ndarray:
    """Union of several region strings (none = no faces)."""
    m = np.zeros(len(mesh.faces), bool)
    for s in specs or []:
        m |= region_mask(mesh, s)
    return m
