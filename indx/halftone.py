"""Multi-color FDM halftone texture processor (Reiner et al. 2014 + RGB->CMYKW / N-spool mixing).

Turns any PrusaSlicer-sliced multi-tool G-code (from Prusa XL 5T 0.25 mm, CORE One+ INDX 8T,
or any multi-extruder printer) into continuous-tone halftone color prints without Grasshopper:

1. **Cyclic 1-tool-per-layer slicing:** Embeds PrusaSlicer's native
   `Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml` (`type="2"` tool changes) into a `.3mf`
   so PrusaSlicer itself generates 100% authentic XL/INDX tool changes, `M104.1` lookahead
   preheats, Pressure Advance (`M572`), Input Shaper, and inner-perimeter priming (zero wipe tower).
2. **RGB -> N-color separation:**
   - `mode="palette"` (default): solves optical spatial area-mixing weights (Murray-Davies linear
     reflectance simplex least-squares) for ANY 2..8 loaded spools (CMYKW, RYGKW, or your real
     printer inventory in `config/printers/*.yaml`) via a fast precomputed 17^3 RGB lookup table.
   - `mode="cmykw"`: analytic RGB -> Cyan, Magenta, Yellow, Black, White separation (IS&T
     Electronic Imaging).
3. **Geometric halftoning on `;TYPE:External perimeter`:** Subdivides outer perimeter moves into
   fine micro-segments (`~0.35-0.45 mm`), computes each contour's true outward normal, and nudges
   the active tool's extrusion slightly outward where wanted (`+protrude_mm`) and inward
   (`-recess_mm`) where hidden behind adjacent color layers, scaling `E` proportionally for exact
   mass conservation while leaving inner perimeters, infill, first layer, and tool changes verbatim.
"""
from __future__ import annotations

import math
import re
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


# ---------- color space & N-spool separation ----------

def hex_to_srgb(hex_color: str) -> np.ndarray:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"expected 6-digit hex color, got {hex_color!r}")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=float) / 255.0


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def _project_simplex_rows(V: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row of `V` (M, N) onto the probability simplex {w >= 0, sum(w) = 1}
    (Duchi et al., 2008)."""
    M, N = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, N + 1, dtype=float)[None, :]
    cond = U - cssv / ind > 0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(M), rho] / (rho + 1.0)
    return np.maximum(V - theta[:, None], 0.0)


def rgb_to_cmykw(srgb: np.ndarray) -> np.ndarray:
    """Analytic RGB -> (C, M, Y, K, W) filament area weights summing to 1.0.

    `srgb`: array of shape `(..., 3)` in `[0, 1]`. Returns `(..., 5)` in `[0, 1]`.
    """
    rgb = np.clip(np.asarray(srgb, dtype=float), 0.0, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    c0, m0, y0 = 1.0 - r, 1.0 - g, 1.0 - b
    k = np.minimum(np.minimum(c0, m0), y0)
    w = np.minimum(np.minimum(r, g), b)
    c = np.maximum(0.0, c0 - k)
    m = np.maximum(0.0, m0 - k)
    y = np.maximum(0.0, y0 - k)
    out = np.stack([c, m, y, k, w], axis=-1)
    s = np.sum(out, axis=-1, keepdims=True)
    return np.where(s > 1e-9, out / np.maximum(s, 1e-9), 1.0 / 5.0)


class PaletteSeparator:
    """Fast RGB -> N-filament optical area-mixing separator.

    Supports both:
    - `mode="palette"`: Murray-Davies linear-RGB simplex least-squares for ANY 2..8 loaded spools
      (CMYKW, RYGKW, Skin/Yellow/Navy/White/Red, etc.) backed by a precomputed 17^3 trilinear LUT.
    - `mode="cmykw"`: analytic IS&T CMYKW separation (requires 5 spools in C, M, Y, K, W order).
    """

    def __init__(self, palette_hex: list[str], mode: str = "palette",
                 lut_size: int = 17, grain_reg: float = 0.005, max_colors: int = 0):
        if len(palette_hex) < 2:
            raise ValueError("Halftone mixing requires at least 2 filament colors")
        self.palette_hex = list(palette_hex)
        self.n_colors = len(palette_hex)
        self.mode = mode.lower()
        self.max_colors = int(max_colors)
        if self.mode == "cmykw" and self.n_colors != 5:
            raise ValueError(f"mode='cmykw' requires exactly 5 colors (C,M,Y,K,W), got {self.n_colors}")
        self.palette_srgb = np.stack([hex_to_srgb(h) for h in palette_hex], axis=0)   # (N, 3)
        self.palette_lin = srgb_to_linear(self.palette_srgb)                          # (N, 3)
        self.lut_size = int(lut_size)
        self._lut: np.ndarray | None = None
        if self.mode != "cmykw":
            self._lut = self._build_lut(self.lut_size, grain_reg=grain_reg)

    @staticmethod
    def _solve_simplex_fista(T: np.ndarray, P: np.ndarray,
                             grain_cost: np.ndarray | None = None,
                             grain_reg: float = 0.005, iters: int = 140) -> np.ndarray:
        """Solve `min_{W>=0, sum W=1} 0.5*||W@P - T||^2 + grain_reg * sum(W * grain_cost)`.
        Penalizing perceptual & chromaticity distance (`grain_cost`) resolves multi-spool metamer
        ambiguity in favor of low-grain, opponent-hue-free mixes (e.g. zero Cyan in warm skin!)."""
        Pt = P.T
        L = float(np.linalg.norm(P @ Pt, ord=2)) + 1e-4
        step = 1.0 / max(L, 1e-6)
        M, K = len(T), len(P)
        W = np.full((M, K), 1.0 / K, dtype=float)
        Y = W.copy()
        t_nes = 1.0
        g_lin = (grain_reg * grain_cost) if (grain_cost is not None and grain_reg > 0.0) else 0.0
        for _ in range(iters):
            grad = (Y @ P - T) @ Pt + g_lin
            W_next = _project_simplex_rows(Y - step * grad)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
            Y = W_next + ((t_nes - 1.0) / t_next) * (W_next - W)
            W = W_next
            t_nes = t_next
        return W

    def _build_lut(self, n: int, grain_reg: float = 0.005) -> np.ndarray:
        import itertools
        g = np.linspace(0.0, 1.0, n)
        rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
        grid_srgb = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
        T = srgb_to_linear(grid_srgb)  # (M, 3)
        P = self.palette_lin           # (N, 3)
        M = len(T)

        # Perceptual grain cost of using spool i for target T:
        # sRGB squared distance + 3x chromaticity clash (strongly penalizes Cyan dots in warm skin!)
        d2 = np.sum((self.palette_srgb[None, :, :] - grid_srgb[:, None, :]) ** 2, axis=-1)
        P_chr = self.palette_srgb - self.palette_srgb.mean(axis=-1, keepdims=True)
        T_chr = grid_srgb - grid_srgb.mean(axis=-1, keepdims=True)
        c2 = np.sum((P_chr[None, :, :] - T_chr[:, None, :]) ** 2, axis=-1)
        grain_cost = d2 + 3.0 * c2

        if 0 < self.max_colors < self.n_colors:
            best_W = np.zeros((M, self.n_colors), dtype=float)
            best_obj = np.full(M, np.inf, dtype=float)
            for sub in itertools.combinations(range(self.n_colors), self.max_colors):
                idx = list(sub)
                P_sub = P[idx]
                gc_sub = grain_cost[:, idx]
                W_sub = self._solve_simplex_fista(T, P_sub, grain_cost=gc_sub, grain_reg=grain_reg, iters=70)
                obj = 0.5 * np.sum((W_sub @ P_sub - T) ** 2, axis=1) + grain_reg * np.sum(W_sub * gc_sub, axis=1)
                better = obj < best_obj
                if np.any(better):
                    best_obj[better] = obj[better]
                    best_W[better] = 0.0
                    for col_i, slot_i in enumerate(idx):
                        best_W[better, slot_i] = W_sub[better, col_i]
            return best_W.reshape(n, n, n, self.n_colors)

        W = self._solve_simplex_fista(T, P, grain_cost=grain_cost, grain_reg=grain_reg, iters=160)
        return W.reshape(n, n, n, self.n_colors)

    def weights(self, srgb: np.ndarray) -> np.ndarray:
        """Map sRGB `(..., 3)` in `[0, 1]` to filament area weights `(..., N)` summing to 1."""
        rgb = np.clip(np.asarray(srgb, dtype=float), 0.0, 1.0)
        if self.mode == "cmykw":
            return rgb_to_cmykw(rgb)
        assert self._lut is not None
        orig_shape = rgb.shape[:-1]
        flat = rgb.reshape(-1, 3)
        n = self.lut_size
        pos = flat * (n - 1)
        i0 = np.clip(np.floor(pos).astype(np.int64), 0, n - 2)
        f = pos - i0
        fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
        ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
        L = self._lut
        c000 = L[ix, iy, iz]
        c100 = L[ix + 1, iy, iz]
        c010 = L[ix, iy + 1, iz]
        c110 = L[ix + 1, iy + 1, iz]
        c001 = L[ix, iy, iz + 1]
        c101 = L[ix + 1, iy, iz + 1]
        c011 = L[ix, iy + 1, iz + 1]
        c111 = L[ix + 1, iy + 1, iz + 1]
        c00 = c000 * (1.0 - fx) + c100 * fx
        c10 = c010 * (1.0 - fx) + c110 * fx
        c01 = c001 * (1.0 - fx) + c101 * fx
        c11 = c011 * (1.0 - fx) + c111 * fx
        c0 = c00 * (1.0 - fy) + c10 * fy
        c1 = c01 * (1.0 - fy) + c11 * fy
        w = c0 * (1.0 - fz) + c1 * fz
        w = np.maximum(w, 0.0)
        if 0 < self.max_colors < self.n_colors:
            # Keep at most top-K spools per vertex even across LUT cell boundaries
            kth = np.partition(w, self.n_colors - self.max_colors, axis=-1)[:, self.n_colors - self.max_colors : self.n_colors - self.max_colors + 1]
            w = np.where(w >= kth, w, 0.0)
        s = np.sum(w, axis=-1, keepdims=True)
        w = np.where(s > 1e-9, w / np.maximum(s, 1e-9), 1.0 / self.n_colors)
        return w.reshape(*orig_shape, self.n_colors)

    def predict_srgb(self, weights: np.ndarray) -> np.ndarray:
        """Predicted optical sRGB color `(..., 3)` produced by filament area weights `(..., N)`."""
        lin = np.asarray(weights, dtype=float) @ self.palette_lin
        return linear_to_srgb(lin)


# ---------- image pre-conditioning & texture samplers ----------

def _guided_smooth_rgb(arr: np.ndarray, strength: float) -> np.ndarray:
    """Fast edge-preserving Guided Image Filter (He et al. 2013) in pure NumPy/SciPy.
    Smooths noisy skin pores/shadow grain into clean painterly tones while keeping eyes, glasses,
    and hard color boundaries crisp."""
    from scipy.ndimage import uniform_filter

    s = float(strength)
    if s <= 1e-3:
        return arr
    h, w = arr.shape[:2]
    r = max(2, int(round(min(h, w) * 0.012 * min(s, 2.5))))
    size = 2 * r + 1
    eps = 0.012 * s
    out = np.empty_like(arr)
    for c in range(3):
        I = arr[:, :, c]
        mean_I = uniform_filter(I, size=size, mode="reflect")
        mean_II = uniform_filter(I * I, size=size, mode="reflect")
        var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
        a = var_I / (var_I + eps)
        b = mean_I - a * mean_I
        mean_a = uniform_filter(a, size=size, mode="reflect")
        mean_b = uniform_filter(b, size=size, mode="reflect")
        out[:, :, c] = np.clip(mean_a * I + mean_b, 0.0, 1.0)
    return out


def prepare_halftone_image(image_path: Path,
                           contrast: float = 1.0, saturation: float = 1.0,
                           sharpen: float = 0.0, gamma: float = 1.0,
                           white_balance: bool = False, smooth: float = 0.0,
                           frame_back: str | None = None,
                           frame_arc_deg: float = 0.0,
                           circumference_mm: float = 0.0,
                           canvas_height_mm: float = 0.0) -> Image.Image:
    """Load and pre-condition a 2D image for FDM halftone printing:
    - `white_balance`: neutralize cool/warm lighting casts on highlights so whites print pure white.
    - `gamma` (< 1.0, e.g. 0.68): FDM dot-gain midtone lift compensating for recessed cavity shadows.
    - `smooth` (> 0, e.g. 1.0): edge-preserving guided filter to melt shadow noise into clean tones.
    - `contrast`, `saturation`, `sharpen`: tonal punch & crisp edges.
    - `frame_back`: pad image horizontally onto a 360-deg wrap canvas (`#RRGGBB` or `"auto"`) so
      single-wrap (`--repeat 1`) portraits keep true 1:1 proportions on the front while hiding the
      Z-seam in a solid single-color back.
    """
    from PIL import ImageEnhance, ImageFilter

    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=float) / 255.0

    if white_balance:
        lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        hi_thresh = float(np.percentile(lum, 98.0))
        hi_mask = lum >= max(hi_thresh, 0.55)
        if np.any(hi_mask):
            ref = arr[hi_mask].mean(axis=0)
            target = float(np.clip(np.max(ref), 0.75, 0.99))
            gains = np.clip(target / np.maximum(ref, 0.15), 0.80, 1.25)
            arr = np.clip(arr * gains[None, None, :], 0.0, 1.0)
        # Gently lift top 1.5% highlights so white hats/highlights print pure white (zero cyan tint)
        p99 = float(np.percentile(arr, 98.5))
        if 0.72 < p99 < 0.99:
            arr = np.clip(arr / p99, 0.0, 1.0)

    if abs(float(gamma) - 1.0) > 1e-3:
        arr = np.power(np.clip(arr, 0.0, 1.0), max(0.25, float(gamma)))

    if smooth > 1e-3:
        arr = _guided_smooth_rgb(arr, smooth)

    img = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    if abs(contrast - 1.0) > 1e-3:
        img = ImageEnhance.Contrast(img).enhance(float(contrast))
    if abs(saturation - 1.0) > 1e-3:
        img = ImageEnhance.Color(img).enhance(float(saturation))
    if sharpen > 1e-3:
        img = img.filter(ImageFilter.UnsharpMask(radius=2.0, percent=int(round(100 * sharpen)), threshold=2))

    if frame_back:
        a_img = np.asarray(img, dtype=float) / 255.0
        H, W = a_img.shape[:2]
        if frame_arc_deg > 1.0:
            front_frac = min(0.95, max(0.20, float(frame_arc_deg) / 360.0))
        elif circumference_mm > 1.0 and canvas_height_mm > 1.0:
            nat_w_mm = (W / max(H, 1)) * canvas_height_mm
            front_frac = min(0.82, max(0.28, nat_w_mm / circumference_mm))
        else:
            front_frac = 0.45

        if frame_back.strip().lower() == "auto":
            border = np.vstack([a_img[:, :max(2, W // 40), :].reshape(-1, 3),
                                a_img[:, -max(2, W // 40):, :].reshape(-1, 3)])
            bg_col = np.median(border, axis=0)
        else:
            bg_col = hex_to_srgb(frame_back)

        W_full = max(W, int(round(W / front_frac)))
        if W_full > W:
            canvas = np.broadcast_to(bg_col[None, None, :], (H, W_full, 3)).copy()
            x0 = (W_full - W) // 2
            # Smooth 5% cosine feather on left/right portrait edges into solid back
            fw = max(2, int(round(W * 0.05)))
            alpha = np.ones(W, dtype=float)
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fw)))
            alpha[:fw] = ramp
            alpha[-fw:] = ramp[::-1]
            canvas[:, x0:x0 + W, :] = (
                a_img * alpha[None, :, None] + bg_col[None, None, :] * (1.0 - alpha[None, :, None])
            )
            img = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).round().astype(np.uint8))

    return img


class ImageSampler:
    """Bilinear RGB sampler mapping 3D print coordinates `(x, y, z)` to a 2D image via
    cylindrical wrap (vases/cylinders) or planar projection (plaques/front-facing busts).

    Optional FDM photo pre-conditioning (`white_balance`, `gamma`, `smooth`, `contrast`,
    `saturation`, `sharpen`, `frame_back`) compensates for cavity darkening and framing.
    """

    def __init__(self, image_path: Path, mapping: str = "cylinder",
                 center_xy: tuple[float, float] = (0.0, 0.0),
                 z_range: tuple[float, float] = (0.0, 50.0),
                 x_range: tuple[float, float] = (-25.0, 25.0),
                 rot_deg: float = 0.0, repeat_u: float = 1.0,
                 contrast: float = 1.0, saturation: float = 1.0,
                 sharpen: float = 0.0, z_pad_frac: float = 0.0,
                 gamma: float = 1.0, white_balance: bool = False,
                 smooth: float = 0.0, frame_back: str | None = None,
                 frame_arc_deg: float = 0.0, circumference_mm: float = 0.0):
        z_lo, z_hi = float(z_range[0]), max(float(z_range[1]), float(z_range[0]) + 1e-3)
        pad_z = (z_hi - z_lo) * max(0.0, min(0.35, float(z_pad_frac)))
        self.z0, self.z1 = z_lo + pad_z, max(z_hi - pad_z, z_lo + pad_z + 1e-3)
        img = prepare_halftone_image(
            image_path,
            contrast=contrast, saturation=saturation, sharpen=sharpen,
            gamma=gamma, white_balance=white_balance, smooth=smooth,
            frame_back=frame_back, frame_arc_deg=frame_arc_deg,
            circumference_mm=circumference_mm, canvas_height_mm=(self.z1 - self.z0),
        )
        self.pil_image = img
        self.arr = np.asarray(img, dtype=float) / 255.0  # (H, W, 3)
        self.H, self.W = self.arr.shape[:2]
        self.mapping = mapping
        self.cx, self.cy = float(center_xy[0]), float(center_xy[1])
        self.x0, self.x1 = float(x_range[0]), max(float(x_range[1]), float(x_range[0]) + 1e-3)
        self.rot_frac = float(rot_deg) / 360.0
        self.repeat_u = float(repeat_u)

    def sample(self, pts_xyz: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts_xyz, dtype=float))
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        if self.mapping == "cylinder":
            ang = np.arctan2(y - self.cy, x - self.cx)  # [-pi, pi]
            u = ((ang / (2.0 * math.pi) + 0.5 + self.rot_frac) * self.repeat_u) % 1.0
        elif self.mapping == "planar":
            u = np.clip((x - self.x0) / (self.x1 - self.x0), 0.0, 1.0)
        else:
            raise ValueError(f"unknown mapping {self.mapping!r} (expected 'cylinder' or 'planar')")
        v = 1.0 - np.clip((z - self.z0) / (self.z1 - self.z0), 0.0, 1.0)
        return self._bilinear(u, v)

    def _bilinear(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        fx = np.clip(u, 0.0, 1.0) * (self.W - 1)
        fy = np.clip(v, 0.0, 1.0) * (self.H - 1)
        x0 = np.clip(np.floor(fx).astype(np.int64), 0, self.W - 2)
        y0 = np.clip(np.floor(fy).astype(np.int64), 0, self.H - 2)
        dx = (fx - x0)[:, None]
        dy = (fy - y0)[:, None]
        c00 = self.arr[y0, x0]
        c10 = self.arr[y0, x0 + 1]
        c01 = self.arr[y0 + 1, x0]
        c11 = self.arr[y0 + 1, x0 + 1]
        return (c00 * (1.0 - dx) + c10 * dx) * (1.0 - dy) + (c01 * (1.0 - dx) + c11 * dx) * dy


class MeshTextureSampler:
    """Sample exact UV texture colors from a textured 3D mesh (`.glb`/`.obj`) positioned in
    bed coordinates matching the sliced G-code."""

    def __init__(self, mesh: trimesh.Trimesh, face_rgb_srgb: np.ndarray,
                 bed_center: tuple[float, float] = (0.0, 0.0)):
        from scipy.spatial import cKDTree

        V = mesh.vertices.copy()
        lo, hi = V.min(0), V.max(0)
        V[:, 0] += bed_center[0] - (lo[0] + hi[0]) * 0.5
        V[:, 1] += bed_center[1] - (lo[1] + hi[1]) * 0.5
        V[:, 2] -= lo[2]
        m_bed = trimesh.Trimesh(V, mesh.faces, process=False)
        self.face_rgb = np.clip(np.asarray(face_rgb_srgb, dtype=float), 0.0, 1.0)
        self.tree = cKDTree(m_bed.triangles_center)

    def sample(self, pts_xyz: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts_xyz, dtype=float))
        _, idx = self.tree.query(pts, k=1)
        return self.face_rgb[idx]


# ---------- halftone screen & G-code perimeter modulator ----------

@dataclass
class HalftoneSpec:
    mode: str = "palette"            # "palette" (any N spools via linear-RGB simplex) or "cmykw" (analytic)
    screen: str = "weave"            # "weave" (column-locked knit [default]), "wave", "amplitude", "ign", "dither"
    step_mm: float = 0.30            # max micro-segment length along external perimeter (mm)
    pitch_mm: float = 1.25           # halftone column/wave pitch along perimeter (mm; ~1.25 XL 0.25, ~1.8 INDX 0.4)
    columns: int = 0                 # fixed angular column count for "weave" (0 = auto round(ref_circ / pitch_mm))
    max_cell_colors: int = 4         # max spools per cell (4 = exact 3D tetrahedron, 0 = unrestricted)
    protrude_mm: float = 0.08        # outward displacement when active color is ON (mm)
    recess_mm: float = 0.42          # inward displacement when active color is OFF (mm; clean, whisker-free)
    softness: float = 0.16           # smooth transition shoulder (0.16 crisp silky weave; 0 = hard step)
    proud_flow: float = 1.06         # mild extrusion boost on proud ridges to help seal vertical layer gaps
    recess_flow: float = 0.78        # reduced flow on buried moves so hidden filament stays tucked cleanly inside
    skip_first_mm: float = 0.22      # leave bottom layer(s) flat for rock-solid Cryo bed adhesion
    seam_taper_mm: float = 0.0       # 0 = seamless hidden-recess loop closure (no outer-wall zipper at Z-seam)
    min_loop_mm: float = 4.5         # don't modulate tiny holes/features smaller than this perimeter


_BAYER_4X4 = (np.array([
    [0,  8,  2, 10],
    [12, 4, 14,  6],
    [3, 11,  1,  9],
    [15, 7, 13,  5],
], dtype=float) + 0.5) / 16.0


def _ign_noise(x: np.ndarray, y: float | np.ndarray) -> np.ndarray:
    """Interleaved Gradient Noise (Jimenez 2014): aperiodic, Moiré-free blue-noise threshold in [0, 1)."""
    inner = (0.06711056 * x + 0.00583715 * y) % 1.0
    return (52.9829189 * inner) % 1.0


def _halftone_show_factor(w_all: np.ndarray, coord_s: np.ndarray,
                          tool_idx: int, n_tools: int, cycle_idx: int,
                          spec: HalftoneSpec) -> np.ndarray:
    """Compute per-vertex visibility factor `show` in `[0, 1]` (0 = recessed/hidden, 1 = proud/visible)
    for active tool `tool_idx` along perimeter coordinates `coord_s` (mm).

    `w_all`: shape `(K, N)` filament area weights summing to 1 (or 1D `(K,)` for legacy callers).
    """
    if w_all.ndim == 1:
        w = np.clip(w_all, 0.0, 1.0)
        cum_lo = np.zeros_like(w)
        cum_hi = w
    else:
        w_norm = np.clip(w_all, 0.0, 1.0)
        if spec.screen == "weave":
            # Drop sub-nozzle trace weights (< 2.5%) and renormalize so pure blacks/whites stay spotless
            w_clean = np.where(w_norm >= 0.025, w_norm, 0.0)
            ws = np.sum(w_clean, axis=1, keepdims=True)
            w_norm = np.where(ws > 1e-6, w_clean / np.maximum(ws, 1e-6), w_norm)
        w = w_norm[:, tool_idx]
        cum = np.cumsum(w_norm, axis=1)
        cum_hi = cum[:, tool_idx]
        cum_lo = cum_hi - w

    if spec.screen == "amplitude":
        return w

    if spec.screen == "weave":
        # Column-locked basket-weave checkerboard partition (zero circumference-stretch Moiré,
        # zero vertical pinstripes, exact partition of unity across all N tools, smooth C^1 bead shoulders):
        u_col = coord_s / max(spec.pitch_mm, 0.25) + 0.5 * (cycle_idx & 1)
        f = u_col % 1.0
        mid = 0.5 * (cum_lo + cum_hi)
        hw = 0.5 * w
        d = np.abs(((f - mid + 0.5) % 1.0) - 0.5)
        if spec.softness <= 1e-6:
            show = ((d <= hw) & (w > 0.0)).astype(float)
        else:
            edge = np.minimum(max(spec.softness * 0.75, 0.03), np.maximum(hw, 0.03))
            t = np.clip((hw - d) / edge + 0.5, 0.0, 1.0)
            show = t * t * (3.0 - 2.0 * t)
        return np.where(w <= 0.0, 0.0, np.where(w >= 0.98, 1.0, show))

    if spec.screen == "ign":
        # Shared blue-noise threshold + cumulative interval partitioning across all N tools:
        # Exactly ONE color is proud in every (cell, cycle), giving 0 empty shadow gaps, 0 Moiré,
        # and exact Murray-Davies optical area fractions!
        u_cell = np.floor(coord_s / max(spec.pitch_mm, 0.25))
        t = _ign_noise(u_cell, float(cycle_idx))
        # Active tool owns [cum_lo, cum_hi); crisp binary indicator smoothed gently across 1 neighbor
        active = ((t >= cum_lo) & (t < cum_hi)).astype(float)
        # Handle boundary t == 1.0 or exact w == 1.0
        active = np.where(w <= 0.02, 0.0, np.where(w >= 0.98, 1.0, active))
        # Mild 3-tap smoothing on vertex transitions keeps G-code paths smooth & print-friendly
        if len(active) >= 3 and spec.softness > 0.02:
            a_pad = np.pad(active, 1, mode="edge")
            alpha = min(0.25, spec.softness * 1.5)
            active = (1.0 - 2.0 * alpha) * active + alpha * (a_pad[:-2] + a_pad[2:])
        return np.clip(active, 0.0, 1.0)

    if spec.screen == "dither":
        u_cell = np.floor(coord_s / max(spec.pitch_mm * 0.5, 0.2)).astype(np.int64) % 4
        v_cell = cycle_idx % 4
        t = _BAYER_4X4[v_cell, u_cell]
        active = ((t >= cum_lo) & (t < cum_hi)).astype(float)
        return np.where(w <= 0.02, 0.0, np.where(w >= 0.98, 1.0, active))

    # Reiner et al. (2014) phase-shifted sine-wave carrier interleaved across tools & cycles
    phase = 2.0 * math.pi * (tool_idx / max(n_tools, 1) + 0.37 * cycle_idx)
    carrier = 0.5 * (1.0 + np.sin(2.0 * math.pi * coord_s / max(spec.pitch_mm, 0.3) + phase))
    soft = max(spec.softness, 0.05)
    show = np.clip((w - carrier) / soft + 0.5, 0.0, 1.0)
    return np.where(w <= 0.02, 0.0, np.where(w >= 0.98, 1.0, show))


_RE_TOOL = re.compile(r"^T(\d+)\b")
_RE_Z_COMMENT = re.compile(r"^;Z:([-\d.]+)")
_RE_COORD = re.compile(r"([XYZEFS])([-\d.]+)")


def scan_gcode_extents(lines: list[str]) -> dict:
    """Scan `;TYPE:External perimeter` moves in ASCII G-code to find object XY center, X/Z bounds,
    tools used, and layer count."""
    xs, ys, zs = [], [], []
    in_ext = False
    cur_z = 0.0
    cur_tool = 0
    tools_seen: set[int] = set()
    layers = 0
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith(";LAYER_CHANGE"):
            layers += 1
        elif s.startswith(";Z:"):
            m = _RE_Z_COMMENT.match(s)
            if m:
                cur_z = float(m.group(1))
        elif s.startswith(";TYPE:"):
            in_ext = s == ";TYPE:External perimeter"
        elif s.startswith("T"):
            m = _RE_TOOL.match(s)
            if m:
                cur_tool = int(m.group(1))
        elif in_ext and (s.startswith("G1 ") or s.startswith("G0 ")):
            cmd = s.split(";", 1)[0]
            vals = {k: float(v) for k, v in _RE_COORD.findall(cmd)}
            if "Z" in vals:
                cur_z = vals["Z"]
            if "X" in vals and "Y" in vals and vals.get("E", 0.0) > 0:
                xs.append(vals["X"])
                ys.append(vals["Y"])
                zs.append(cur_z)
                tools_seen.add(cur_tool)
    if not xs:
        return {"cx": 0.0, "cy": 0.0, "x_min": -10.0, "x_max": 10.0,
                "z_min": 0.0, "z_max": 10.0, "ref_circ_mm": 0.0,
                "layers": layers, "tools": sorted(tools_seen)}
    xa, ya, za = np.asarray(xs), np.asarray(ys), np.asarray(zs)
    cx = float((xa.min() + xa.max()) * 0.5)
    cy = float((ya.min() + ya.max()) * 0.5)
    r_ref = float(np.percentile(np.hypot(xa - cx, ya - cy), 75))
    return {
        "cx": cx,
        "cy": cy,
        "x_min": float(xa.min()), "x_max": float(xa.max()),
        "y_min": float(ya.min()), "y_max": float(ya.max()),
        "z_min": float(za.min()), "z_max": float(za.max()),
        "ref_circ_mm": 2.0 * math.pi * r_ref,
        "layers": layers,
        "tools": sorted(tools_seen),
    }


def _modulate_loop(start_xy: tuple[float, float],
                   moves: list[tuple[float, float, float, float | None, str]],
                   z: float, tool_idx: int, n_tools: int, cycle_idx: int,
                   sampler, separator: PaletteSeparator,
                   spec: HalftoneSpec, abs_e: bool, e_start: float,
                   axis_xy: tuple[float, float] | None = None,
                   ref_circ_mm: float = 0.0,
                   inline_cmds: dict[int, list[str]] | None = None) -> tuple[list[str], float, int]:
    """Subdivide and radially modulate one contiguous `;TYPE:External perimeter` polyline.

    `moves`: list of `(x, y, dE, feedrate_or_None, original_line)`.
    `inline_cmds`: optional dict mapping original move index `k` (`0..len(moves)`) to non-motion
    commands (e.g. XL lookahead `M104.1`) that occurred mid-loop so they stay in exact sequence
    without splitting the closed contour.
    Returns `(new_gcode_lines, new_e_cursor, n_subdivided_segments)`.
    """
    inline = inline_cmds or {}
    pts = [start_xy] + [(m[0], m[1]) for m in moves]
    pts_arr = np.asarray(pts, dtype=float)
    seg_vecs = np.diff(pts_arr, axis=0)
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    total_len = float(seg_lens.sum())
    if total_len < spec.min_loop_mm or z <= spec.skip_first_mm or tool_idx >= n_tools:
        # Leave unchanged while preserving any inline non-motion commands in exact order
        e_cur = e_start + sum(m[2] for m in moves)
        raw_out: list[str] = list(inline.get(0, ()))
        for idx_m, m in enumerate(moves):
            raw_out.append(m[4])
            if (idx_m + 1) in inline:
                raw_out.extend(inline[idx_m + 1])
        return raw_out, e_cur, 0

    # Allow up to 2.0 mm seam gap (PrusaSlicer's seam_gap_distance + wipe clearance on closed perimeters)
    closed = float(np.hypot(pts_arr[0, 0] - pts_arr[-1, 0], pts_arr[0, 1] - pts_arr[-1, 1])) < 2.0
    # Determine outward-into-air winding sign:
    # For a closed CCW polygon (signed_area > 0), right-hand normal (+dy, -dx) points outward.
    centroid = pts_arr[:-1].mean(0) if closed and len(pts_arr) > 2 else pts_arr.mean(0)
    if closed and len(pts_arr) >= 4:
        x0, y0 = pts_arr[:-1, 0], pts_arr[:-1, 1]
        x1, y1 = pts_arr[1:, 0], pts_arr[1:, 1]
        signed_area = 0.5 * float(np.sum(x0 * y1 - x1 * y0))
        out_sign = 1.0 if signed_area >= 0.0 else -1.0
    else:
        # Open contour: pick normal side pointing away from centroid
        mid = pts_arr[len(pts_arr) // 2]
        dv = seg_vecs[len(seg_vecs) // 2]
        n_rh = np.array([dv[1], -dv[0]])
        out_sign = 1.0 if float(np.dot(n_rh, mid - centroid)) >= 0.0 else -1.0

    # Clamp max inward recess for tight curves/small loops so vertices never cross the loop center
    min_r = float(np.hypot(pts_arr[:, 0] - centroid[0], pts_arr[:, 1] - centroid[1]).min())
    max_recess = min(spec.recess_mm, max(0.05, min_r * 0.35))

    # Subdivide moves into <= spec.step_mm micro-segments
    sub_pts: list[tuple[float, float]] = [start_xy]
    sub_de: list[float] = []
    sub_orig_len: list[float] = []
    sub_f: list[float | None] = []
    sub_inline_after: dict[int, list[str]] = {}

    for i, (mx, my, dE, f_val, _) in enumerate(moves):
        L = float(seg_lens[i])
        n_sub = max(1, int(math.ceil(L / max(spec.step_mm, 0.15))))
        px0, py0 = pts_arr[i, 0], pts_arr[i, 1]
        for k in range(1, n_sub + 1):
            frac = k / n_sub
            sub_pts.append((px0 + (mx - px0) * frac, py0 + (my - py0) * frac))
            sub_de.append(dE / n_sub)
            sub_orig_len.append(L / n_sub)
            sub_f.append(f_val if k == 1 else None)
        if (i + 1) in inline:
            sub_inline_after[len(sub_de) - 1] = list(inline[i + 1])

    P = np.asarray(sub_pts, dtype=float)  # (K+1, 2)
    K = len(P) - 1
    dP = np.diff(P, axis=0)
    dL = np.hypot(dP[:, 0], dP[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(dL)])

    # Compute smooth vertex outward normals
    seg_n = np.zeros_like(dP)
    nz_m = dL > 1e-9
    seg_n[nz_m, 0] = out_sign * (dP[nz_m, 1] / dL[nz_m])
    seg_n[nz_m, 1] = out_sign * (-dP[nz_m, 0] / dL[nz_m])
    v_n = np.zeros_like(P)
    v_n[0] = seg_n[0]
    v_n[-1] = seg_n[-1]
    if K > 1:
        v_n[1:-1] = seg_n[:-1] + seg_n[1:]
        vn_len = np.hypot(v_n[:, 0], v_n[:, 1])
        ok = vn_len > 1e-6
        v_n[ok] /= vn_len[ok, None]
        v_n[~ok] = seg_n[np.minimum(np.flatnonzero(~ok), K - 1)]

    # Sample target RGB & active tool halftone weights at every subdivided vertex
    pts3 = np.column_stack([P[:, 0], P[:, 1], np.full(K + 1, z, dtype=float)])
    rgb = sampler.sample(pts3)                                    # (K+1, 3)
    w_all = separator.weights(rgb)                                # (K+1, N)
    # Horizontal coordinate along perimeter:
    # - "weave": fixed integer column count around the global Z-axis (zero circumference-stretch Moiré!)
    # - other screens: world-angle-locked arc length (prevents seam-drift shear)
    if closed and total_len > 10.0:
        ax_x, ax_y = axis_xy if axis_xy is not None else (float(centroid[0]), float(centroid[1]))
        ang = np.arctan2(P[:, 1] - ax_y, P[:, 0] - ax_x)
        if spec.screen == "weave":
            circ = ref_circ_mm if ref_circ_mm > 10.0 else total_len
            n_cols = spec.columns if spec.columns > 0 else max(24, int(round(circ / max(spec.pitch_mm, 0.3))))
            coord_s = ((ang / (2.0 * math.pi)) + 0.5) * (n_cols * max(spec.pitch_mm, 0.25))
        else:
            coord_s = ((ang / (2.0 * math.pi)) + 0.5) * total_len
    else:
        coord_s = arc
    show = _halftone_show_factor(w_all, coord_s, tool_idx, n_tools, cycle_idx, spec)

    # Radial offset along outward normal: [-max_recess, +protrude_mm]
    offset = -max_recess + (max_recess + spec.protrude_mm) * show

    # Seam closure:
    # - When seam_taper_mm == 0 (default): keep closed loops continuous across the Z-seam at their
    #   true halftone offset so hidden filaments stay buried at -recess_mm (no outer-wall zipper!).
    # - Optional legacy seam_taper_mm > 0 tapers displacement toward 0 at loop start/end.
    if spec.seam_taper_mm > 0.0 and total_len > 2.0 * spec.seam_taper_mm:
        taper_lo = np.clip(arc / spec.seam_taper_mm, 0.0, 1.0)
        taper_hi = np.clip((total_len - arc) / spec.seam_taper_mm, 0.0, 1.0)
        offset = offset * np.minimum(taper_lo, taper_hi)
    elif closed:
        seam_off = 0.5 * float(offset[0] + offset[-1])
        offset[0] = seam_off
        offset[-1] = seam_off

    P_new = P + v_n * offset[:, None]
    out_lines: list[str] = list(inline.get(0, ()))
    # Reposition to displaced loop start without extruding so buried Z-seams never poke onto the outer wall
    if float(np.hypot(P_new[0, 0] - P[0, 0], P_new[0, 1] - P[0, 1])) > 0.005:
        out_lines.append(f"G0 X{float(P_new[0, 0]):.3f} Y{float(P_new[0, 1]):.3f}\n")
    e_cur = e_start
    for j in range(K):
        x_to, y_to = float(P_new[j + 1, 0]), float(P_new[j + 1, 1])
        L_new = float(np.hypot(x_to - P_new[j, 0], y_to - P_new[j, 1]))
        L_orig = max(float(sub_orig_len[j]), 1e-9)
        show_mid = 0.5 * float(show[j] + show[j + 1])
        flow_mult = spec.recess_flow + (spec.proud_flow - spec.recess_flow) * show_mid
        dE_new = float(sub_de[j]) * (L_new / L_orig) * flow_mult
        if abs_e:
            e_cur += dE_new
            e_out = e_cur
        else:
            e_out = dE_new
            e_cur += dE_new
        f_str = f" F{sub_f[j]:g}" if sub_f[j] is not None else ""
        out_lines.append(f"G1 X{x_to:.3f} Y{y_to:.3f} E{e_out:.5f}{f_str}\n")
        if j in sub_inline_after:
            out_lines.extend(sub_inline_after[j])

    return out_lines, e_cur, K


def process_gcode(in_gcode: Path, out_gcode: Path,
                  sampler, separator: PaletteSeparator,
                  spec: HalftoneSpec | None = None) -> dict:
    """Modulate `;TYPE:External perimeter` moves in `in_gcode` -> `out_gcode` with multi-color
    FDM halftoning while keeping all other G-code (start/end, inner walls, infill, tool changes,
    `M104.1` preheats, PA, Input Shaper) byte-for-byte intact."""
    spec = spec or HalftoneSpec()
    raw_lines = in_gcode.read_text(errors="ignore").splitlines(keepends=True)
    ext_ref = scan_gcode_extents(raw_lines)
    axis_xy = (ext_ref["cx"], ext_ref["cy"])
    ref_circ_mm = float(ext_ref.get("ref_circ_mm", 0.0))

    out_lines: list[str] = []
    in_ext = False
    abs_e = False  # Prusa XL & INDX default to M83 relative extrusion
    cur_x = 0.0
    cur_y = 0.0
    cur_z = 0.0
    cur_e = 0.0
    cur_tool = 0
    layer_idx = -1
    n_tools = separator.n_colors

    loop_start_xy: tuple[float, float] | None = None
    loop_e_start = 0.0
    loop_moves: list[tuple[float, float, float, float | None, str]] = []
    loop_inline: dict[int, list[str]] = {}

    n_loops_mod = 0
    n_segs_out = 0
    tools_modulated: set[int] = set()

    def _flush_loop() -> None:
        nonlocal loop_start_xy, loop_moves, loop_inline, cur_e, n_loops_mod, n_segs_out
        if not loop_moves or loop_start_xy is None:
            loop_moves = []
            loop_inline = {}
            loop_start_xy = None
            return
        cycle_idx = max(0, layer_idx // max(n_tools, 1))
        new_lines, new_e, n_sub = _modulate_loop(
            loop_start_xy, loop_moves, cur_z, cur_tool, n_tools, cycle_idx,
            sampler, separator, spec, abs_e=abs_e, e_start=loop_e_start,
            axis_xy=axis_xy, ref_circ_mm=ref_circ_mm, inline_cmds=loop_inline,
        )
        out_lines.extend(new_lines)
        cur_e = new_e
        if n_sub > 0:
            n_loops_mod += 1
            n_segs_out += n_sub
            tools_modulated.add(cur_tool)
        loop_moves = []
        loop_inline = {}
        loop_start_xy = None

    for raw in raw_lines:
        s = raw.strip()
        if not s:
            _flush_loop()
            out_lines.append(raw)
            continue

        if s.startswith(";LAYER_CHANGE"):
            _flush_loop()
            layer_idx += 1
            out_lines.append(raw)
            continue
        if s.startswith(";Z:"):
            _flush_loop()
            m = _RE_Z_COMMENT.match(s)
            if m:
                cur_z = float(m.group(1))
            out_lines.append(raw)
            continue
        if s.startswith(";TYPE:"):
            _flush_loop()
            in_ext = s == ";TYPE:External perimeter"
            out_lines.append(raw)
            continue
        if s.startswith("M82"):
            _flush_loop()
            abs_e = True
            out_lines.append(raw)
            continue
        if s.startswith("M83"):
            _flush_loop()
            abs_e = False
            out_lines.append(raw)
            continue
        if s.startswith("G92"):
            _flush_loop()
            cmd = s.split(";", 1)[0]
            vals = {k: float(v) for k, v in _RE_COORD.findall(cmd)}
            if "E" in vals:
                cur_e = vals["E"]
            out_lines.append(raw)
            continue
        if s.startswith("T"):
            m = _RE_TOOL.match(s)
            if m:
                _flush_loop()
                cur_tool = int(m.group(1))
            out_lines.append(raw)
            continue

        if s.startswith("G1 ") or s.startswith("G0 "):
            cmd = s.split(";", 1)[0]
            vals = {k: float(v) for k, v in _RE_COORD.findall(cmd)}
            nx = vals.get("X", cur_x)
            ny = vals.get("Y", cur_y)
            nz = vals.get("Z", cur_z)
            has_xy = ("X" in vals or "Y" in vals) and (abs(nx - cur_x) > 1e-6 or abs(ny - cur_y) > 1e-6)
            has_e = "E" in vals
            dE = (vals["E"] - cur_e) if (has_e and abs_e) else (vals["E"] if has_e else 0.0)

            if in_ext and s.startswith("G1 ") and has_xy and dE > 1e-7 and abs(nz - cur_z) < 1e-6:
                if loop_start_xy is None:
                    loop_start_xy = (cur_x, cur_y)
                    loop_e_start = cur_e
                loop_moves.append((nx, ny, dE, vals.get("F"), raw))
                cur_x, cur_y, cur_z = nx, ny, nz
                cur_e = vals["E"] if abs_e else cur_e + dE
                continue
            elif in_ext and loop_moves and s.startswith("G1 ") and (not has_xy) and (not has_e) and ("F" in vals) and abs(nz - cur_z) < 1e-6:
                # Pure feedrate update mid-perimeter: keep inline without splitting the closed loop
                loop_inline.setdefault(len(loop_moves), []).append(raw)
                continue
            else:
                _flush_loop()
                cur_x, cur_y, cur_z = nx, ny, nz
                if has_e:
                    cur_e = vals["E"] if abs_e else cur_e + dE
                out_lines.append(raw)
                continue

        # Preserve ANY non-motion M-command mid-loop (M73 progress bar, M104.1 XL lookahead preheat,
        # M106/M107 fan, M204 accel, M486 object tag, M572 PA, etc.) inline so PrusaSlicer never
        # splits a closed external perimeter! (M82/M83 were already handled above.)
        if in_ext and loop_moves and s.startswith("M") and len(s) > 1 and s[1].isdigit():
            loop_inline.setdefault(len(loop_moves), []).append(raw)
            continue

        _flush_loop()
        out_lines.append(raw)

    _flush_loop()
    header = (
        f"; halftone_postprocess: mode={spec.mode} screen={spec.screen} "
        f"tools={n_tools} pitch={spec.pitch_mm}mm recess={spec.recess_mm}mm "
        f"loops={n_loops_mod} segs={n_segs_out}\n"
    )
    out_gcode.parent.mkdir(parents=True, exist_ok=True)
    out_gcode.write_text(header + "".join(out_lines))
    return {
        "in_gcode": str(in_gcode),
        "out_gcode": str(out_gcode),
        "layers": max(0, layer_idx + 1),
        "loops_modulated": n_loops_mod,
        "segments_generated": n_segs_out,
        "tools_modulated": sorted(tools_modulated),
        "spec": asdict(spec),
    }


# ---------- PrusaSlicer cyclic-layer 3MF helper ----------

def build_cyclic_toolchange_xml(z_max: float, layer_height: float, first_layer_height: float,
                                slots: list[int], colors: list[str] | None = None) -> str:
    """Build PrusaSlicer 2.9.7 `Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml` that cycles
    1-based extruders in `slots` once per layer so PrusaSlicer natively emits authentic XL / INDX
    tool changes and `M104.1` lookahead preheats."""
    n = len(slots)
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<custom_gcodes_per_print_z>",
        ' <mode value="MultiAsSingle"/>',
    ]
    z = first_layer_height + layer_height
    idx = 1
    while z <= z_max + layer_height * 0.5:
        slot_id = int(slots[idx % n])
        col = colors[idx % n] if (colors and idx % n < len(colors)) else ""
        lines.append(f' <code print_z="{z:.4f}" type="2" extruder="{slot_id}" color="{col}" extra=""/>')
        z += layer_height
        idx += 1
    lines.append("</custom_gcodes_per_print_z>")
    return "\n".join(lines)


def inject_cyclic_toolchanges_into_3mf(src_3mf: Path, out_3mf: Path,
                                       z_max: float, layer_height: float, first_layer_height: float,
                                       slots: list[int], colors: list[str] | None = None) -> None:
    """Copy `src_3mf` -> `out_3mf` and embed `Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml`."""
    cz_xml = build_cyclic_toolchange_xml(z_max, layer_height, first_layer_height, slots, colors).encode("utf-8")
    out_3mf.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src_3mf) as zin, zipfile.ZipFile(out_3mf, "w", zipfile.ZIP_DEFLATED) as zo:
        for it in zin.infolist():
            if it.filename == "Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml":
                continue
            zo.writestr(it, zin.read(it.filename), compress_type=zipfile.ZIP_DEFLATED)
        zo.writestr("Metadata/Prusa_Slicer_custom_gcode_per_print_z.xml", cz_xml, compress_type=zipfile.ZIP_DEFLATED)


# ---------- calibration swatch & visual simulation preview ----------

def make_swatch_mesh(diameter_mm: float = 36.0, height_mm: float = 30.0,
                     wall_mm: float = 2.4, sections: int = 96) -> trimesh.Trimesh:
    """Create a fast-printing hollow cylinder/vase test swatch (`z` in `[0, height_mm]`)
    with enough wall thickness for 2+ inner perimeters so each toolhead primes cleanly without a wipe tower."""
    r_out = diameter_mm * 0.5
    r_in = max(3.0, r_out - wall_mm)
    # Build watertight thick-walled hollow cup (open top, 1.0 mm solid floor)
    angs = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)
    floor_z = 1.0
    # 4 rings: outer bottom (0), outer top (1), inner top (2), inner bottom (3) + 2 center caps
    v_ob = np.column_stack([r_out * ca, r_out * sa, np.zeros(sections)])
    v_ot = np.column_stack([r_out * ca, r_out * sa, np.full(sections, height_mm)])
    v_it = np.column_stack([r_in * ca, r_in * sa, np.full(sections, height_mm)])
    v_ib = np.column_stack([r_in * ca, r_in * sa, np.full(sections, floor_z)])
    c_bot = np.array([[0.0, 0.0, 0.0]])
    c_in = np.array([[0.0, 0.0, floor_z]])
    verts = np.vstack([v_ob, v_ot, v_it, v_ib, c_bot, c_in])
    n = sections
    c_bot_id, c_in_id = 4 * n, 4 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        # Outer wall
        faces.append([i, j, n + j]); faces.append([i, n + j, n + i])
        # Top rim
        faces.append([n + i, n + j, 2 * n + j]); faces.append([n + i, 2 * n + j, 2 * n + i])
        # Inner wall
        faces.append([2 * n + i, 2 * n + j, 3 * n + j]); faces.append([2 * n + i, 3 * n + j, 3 * n + i])
        # Outer bottom cap
        faces.append([c_bot_id, j, i])
        # Inner floor cap
        faces.append([c_in_id, 3 * n + i, 3 * n + j])
    m = trimesh.Trimesh(verts, np.array(faces, dtype=np.int64), process=False)
    if m.volume < 0:
        m.invert()
    return m


# Halftone-friendly parametric vase silhouettes: (z_frac, r_frac) control points interpolated
# with monotone Pchip splines so walls stay smooth, gently sloped (<= 15 deg), and distortion-free.
VASE_PROFILES: dict[str, tuple[float, list[tuple[float, float]]]] = {
    # Tall Nordic bottle (inspired by the Reddit 5-color portrait vase): long near-vertical body + smooth neck
    "bottle": (0.42, [
        (0.00, 0.84), (0.04, 0.92), (0.14, 0.98), (0.42, 1.00),
        (0.68, 0.96), (0.80, 0.78), (0.90, 0.56), (1.00, 0.52),
    ]),
    # Modern gallery cylinder: subtle rounded foot, virtually vertical display canvas (zero distortion!)
    "cylinder": (0.48, [
        (0.00, 0.92), (0.04, 0.98), (0.15, 1.00), (0.55, 1.00),
        (0.88, 0.97), (1.00, 0.95),
    ]),
    # Soft Nordic tumbler / barrel vase: gently curved belly with wide open rim (no sharp hourglass neck)
    "tumbler": (0.60, [
        (0.00, 0.76), (0.08, 0.86), (0.28, 0.97), (0.52, 1.00),
        (0.78, 0.94), (0.92, 0.88), (1.00, 0.86),
    ]),
}


def make_vase_mesh(shape: str = "bottle", height_mm: float = 180.0,
                   diameter_mm: float | None = None,
                   sections: int = 160, z_steps: int = 140) -> trimesh.Trimesh:
    """Create a smooth, watertight, halftone-optimized solid vase mesh (`z` in `[0, height_mm]`)
    intended to be sliced with `--vase --perimeters 4` (0% infill, 0 top layers).

    `shape`: `"bottle"` (tall Nordic bottle), `"cylinder"` (gallery cylinder), or `"tumbler"` (soft barrel).
    """
    from scipy.interpolate import PchipInterpolator

    key = shape.lower().strip()
    if key not in VASE_PROFILES:
        raise ValueError(f"unknown vase shape {shape!r}; choose from {sorted(VASE_PROFILES)}")
    default_aspect, ctrl = VASE_PROFILES[key]
    max_r = (diameter_mm * 0.5) if diameter_mm is not None else (height_mm * default_aspect * 0.5)
    zf = np.array([p[0] for p in ctrl], dtype=float)
    rf = np.array([p[1] for p in ctrl], dtype=float)
    interp = PchipInterpolator(zf, rf)

    zs = np.linspace(0.0, height_mm, z_steps + 1)
    rs = np.clip(interp(zs / max(height_mm, 1e-6)), 0.15, 1.05) * max_r
    angs = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)

    rings = [np.column_stack([r * ca, r * sa, np.full(sections, z)]) for z, r in zip(zs, rs)]
    c_bot = np.array([[0.0, 0.0, 0.0]])
    c_top = np.array([[0.0, 0.0, height_mm]])
    verts = np.vstack(rings + [c_bot, c_top])

    n = sections
    n_rings = len(rings)
    c_bot_id = n_rings * n
    c_top_id = c_bot_id + 1
    faces = []
    for r_i in range(n_rings - 1):
        b0 = r_i * n
        b1 = (r_i + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    # Bottom and top caps (watertight solid; PrusaSlicer --vase strips top layers cleanly)
    top_off = (n_rings - 1) * n
    for i in range(n):
        j = (i + 1) % n
        faces.append([c_bot_id, j, i])
        faces.append([c_top_id, top_off + i, top_off + j])

    m = trimesh.Trimesh(verts, np.array(faces, dtype=np.int64), process=False)
    if m.volume < 0:
        m.invert()
    return m


def make_test_gradient_image(out_path: Path, width: int = 512, height: int = 256) -> Path:
    """Generate a rich color-calibration test chart (HSV rainbow + lightness ramp + skin/neutral bands)
    for testing 5-color halftone mixing on a calibration swatch."""
    u = np.linspace(0.0, 1.0, width)[None, :]
    v = np.linspace(0.0, 1.0, height)[:, None]
    # HSV rainbow across width; top bright pastel -> middle saturated -> bottom dark shade
    h6 = u * 6.0
    c_sat = np.clip(1.0 - np.abs((v - 0.5) * 2.0), 0.15, 1.0)
    val = np.clip(1.35 - v * 1.15, 0.08, 1.0)
    x = c_sat * (1.0 - np.abs((h6 % 2.0) - 1.0))
    z0 = np.zeros_like(x)
    r = np.select([h6 < 1, h6 < 2, h6 < 3, h6 < 4, h6 < 5], [c_sat, x, z0, z0, x], default=c_sat)
    g = np.select([h6 < 1, h6 < 2, h6 < 3, h6 < 4, h6 < 5], [x, c_sat, c_sat, x, z0], default=z0)
    b = np.select([h6 < 1, h6 < 2, h6 < 3, h6 < 4, h6 < 5], [z0, z0, x, c_sat, c_sat], default=x)
    m = np.clip(val - c_sat * 0.5, 0.0, 1.0)
    rgb = np.clip(np.stack([r + m, g + m, b + m], axis=-1), 0.0, 1.0)
    # Bottom 15% strip: pure grayscale ramp from black to white
    gray_rows = int(height * 0.15)
    rgb[-gray_rows:, :, :] = u[:, :, None]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out_path)
    return out_path


def render_halftone_preview(image_path: Path, separator: PaletteSeparator,
                            spec: HalftoneSpec, out_path: Path,
                            circumference_mm: float = 113.0, height_mm: float = 30.0,
                            layer_height: float = 0.08,
                            contrast: float = 1.0, saturation: float = 1.0,
                            sharpen: float = 0.0, repeat: float = 1.0,
                            gamma: float = 1.0, white_balance: bool = False,
                            smooth: float = 0.0, z_pad_frac: float = 0.0,
                            frame_back: str | None = None,
                            frame_arc_deg: float = 0.0) -> dict:
    """Render a 3-panel visual preview PNG:
    1. Pre-conditioned source image,
    2. Predicted optical gamut mix from your actual loaded spools,
    3. Simulated physical halftone surface showing the proud visible filament mosaic.
    Also returns mean color RMSE (sRGB 0..255) across the image."""
    canvas_h_mm = height_mm * max(0.3, 1.0 - 2.0 * max(0.0, min(0.35, float(z_pad_frac))))
    img = prepare_halftone_image(
        image_path,
        contrast=contrast, saturation=saturation, sharpen=sharpen,
        gamma=gamma, white_balance=white_balance, smooth=smooth,
        frame_back=frame_back, frame_arc_deg=frame_arc_deg,
        circumference_mm=circumference_mm * max(repeat, 0.1),
        canvas_height_mm=canvas_h_mm,
    )
    W = 540 if img.width > img.height * 1.4 else 400
    H = max(180, int(round(W * img.height / max(img.width, 1))))
    img_r = img.resize((W, H), Image.Resampling.BILINEAR)
    orig = np.asarray(img_r, dtype=float) / 255.0

    weights = separator.weights(orig)                # (H, W, N)
    pred = separator.predict_srgb(weights)           # (H, W, 3)

    n_tools = separator.n_colors
    n_layers = max(n_tools, int(round(height_mm / max(layer_height, 0.04))))
    n_cycles = max(24, n_layers // n_tools)
    sim_h = min(H, max(n_cycles, 120))
    w_sim = np.stack(
        [np.asarray(Image.fromarray((weights[:, :, c] * 255).astype(np.uint8)).resize((W, sim_h))) / 255.0
         for c in range(n_tools)],
        axis=-1,
    )  # (sim_h, W, N)
    ws = np.sum(w_sim, axis=-1, keepdims=True)
    w_sim = np.where(ws > 1e-6, w_sim / np.maximum(ws, 1e-6), 1.0 / n_tools)
    if spec.screen == "weave" and spec.columns > 0:
        arc_span = (spec.columns / max(repeat, 0.1)) * max(spec.pitch_mm, 0.25)
    else:
        arc_span = circumference_mm
    arc_s = np.linspace(0.0, arc_span, W)
    sim = np.zeros((sim_h, W, 3), dtype=float)
    for row in range(sim_h):
        cyc = int(round((sim_h - 1 - row) * n_cycles / max(sim_h, 1)))
        # Combine all N tools' proud visibility across this 5-layer cycle (reflecting real optical mosaic!)
        shows = np.stack([_halftone_show_factor(w_sim[row], arc_s, t_i, n_tools, cyc, spec)
                          for t_i in range(n_tools)], axis=-1)  # (W, N)
        s_sum = np.sum(shows, axis=-1, keepdims=True)
        # Proud filaments dominate optically (averaged in linear light reflectance, then encoded to sRGB)
        sim[row] = np.where(
            s_sum > 1e-4,
            linear_to_srgb((shows @ separator.palette_lin) / np.maximum(s_sum, 1e-4)),
            0.12,
        )
    sim_img = Image.fromarray((np.clip(sim, 0.0, 1.0) * 255).round().astype(np.uint8)).resize((W, H), Image.Resampling.NEAREST)

    pad = 8
    canvas = Image.new("RGB", (W * 3 + pad * 4, H + pad * 2), (24, 24, 24))
    canvas.paste(img_r, (pad, pad))
    canvas.paste(Image.fromarray((np.clip(pred, 0.0, 1.0) * 255).round().astype(np.uint8)), (W + pad * 2, pad))
    canvas.paste(sim_img, (W * 2 + pad * 3, pad))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

    rmse_255 = float(np.sqrt(np.mean(((orig - pred) * 255.0) ** 2)))
    return {"preview": str(out_path), "gamut_rmse_rgb": round(rmse_255, 1)}
