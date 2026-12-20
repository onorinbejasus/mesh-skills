"""Printable calibration scan mat and perspective-rectified photo metrology for CAD reverse engineering.

Workflow (inspired by cutting-mat / scan-sheet reverse engineering into parametric CAD):
1. `generate_scan_sheet(out_path, page="letter")` writes a 300 DPI true-scale PDF (or PNG) calibration mat
   with 4 concentric bullseye corner fiducials, an unambiguous TL->TR orientation dot, a subtle 5/10 mm grid,
   and a 100.0 mm caliper verification bar.
2. Print at 100% ("Actual Size"), place the real object inside the grid, and take a phone photo from above.
3. `measure_scan_photo(photo_path, out_dir)` locates the 4 bullseyes + orientation dot automatically (even
   under uneven indoor lighting, rotation, or perspective tilt), rectifies the photo into a true-scale
   millimeter orthophoto (`rectified.png`), segments the object silhouette and interior holes, fits circles
   to circular features/bores, and exports `scan_report.json`, `measured_overlay.png`, and a 1:1 mm
   `part_profile.svg` ready for Autodesk Fusion MCP parametric sketching.

Single source of truth: `SHEET_SPECS` defines the exact fiducial coordinates shared by generator and detector.
Pure Python using PIL + NumPy + SciPy + scikit-image (no OpenCV required).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.measure import approximate_polygon, find_contours, label, regionprops
from skimage.transform import ProjectiveTransform, warp


@dataclass(frozen=True)
class SheetSpec:
    name: str
    page_w_mm: float
    page_h_mm: float
    origin_x_mm: float   # TL bullseye X from left edge of page
    origin_y_mm: float   # TL bullseye Y from top edge of page
    span_x_mm: float     # TL -> TR exact distance in mm
    span_y_mm: float     # TL -> BL exact distance in mm
    orient_dx_mm: float = 15.0  # orientation dot offset from TL along +X (toward TR)
    outer_r_mm: float = 7.5
    mid_r_mm: float = 5.0
    inner_r_mm: float = 2.2
    quiet_r_mm: float = 10.5
    scale_bar_mm: float = 100.0


SHEET_SPECS: dict[str, SheetSpec] = {
    "letter": SheetSpec("letter", 215.9, 279.4, 28.0, 24.0, 160.0, 210.0),
    "a4": SheetSpec("a4", 210.0, 297.0, 25.0, 24.0, 160.0, 230.0),
}


def _load_font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, px)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_scan_sheet(out_path: Path, page: str = "letter", dpi: int = 300) -> Path:
    """Generate a printable 1:1 calibration scan mat (.pdf or .png) at exact `dpi`."""
    spec = SHEET_SPECS[page.lower()]
    px_per_mm = dpi / 25.4
    W = int(round(spec.page_w_mm * px_per_mm))
    H = int(round(spec.page_h_mm * px_per_mm))
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)

    to_px = lambda x_mm, y_mm: (x_mm * px_per_mm, y_mm * px_per_mm)
    ox, oy = spec.origin_x_mm, spec.origin_y_mm
    sx, sy = spec.span_x_mm, spec.span_y_mm

    # Subtle 5 mm / 10 mm reference grid strictly inside the quiet margin so corners stay pure white.
    g_pad = 12.0
    gx0, gx1 = ox + g_pad, ox + sx - g_pad
    gy0, gy1 = oy + g_pad, oy + sy - g_pad
    minor_w = max(1, int(round(0.12 * px_per_mm)))
    major_w = max(1, int(round(0.24 * px_per_mm)))

    for x in np.arange(0.0, sx + 0.01, 5.0):
        px_x = ox + x
        if gx0 <= px_x <= gx1:
            is_major = abs(x % 10.0) < 1e-6
            col = (182, 192, 206) if is_major else (222, 228, 236)
            dr.line([to_px(px_x, gy0), to_px(px_x, gy1)], fill=col, width=major_w if is_major else minor_w)
    for y in np.arange(0.0, sy + 0.01, 5.0):
        px_y = oy + y
        if gy0 <= px_y <= gy1:
            is_major = abs(y % 10.0) < 1e-6
            col = (182, 192, 206) if is_major else (222, 228, 236)
            dr.line([to_px(gx0, px_y), to_px(gx1, px_y)], fill=col, width=major_w if is_major else minor_w)

    # Center crosshair inside the grid for easy part alignment
    cx_mm, cy_mm = ox + sx / 2.0, oy + sy / 2.0
    dr.line([to_px(cx_mm - 5, cy_mm), to_px(cx_mm + 5, cy_mm)], fill=(140, 154, 174), width=major_w)
    dr.line([to_px(cx_mm, cy_mm - 5), to_px(cx_mm, cy_mm + 5)], fill=(140, 154, 174), width=major_w)

    # 4 concentric bullseye corner fiducials (black outer -> white middle -> black inner dot)
    corners_mm = [(ox, oy), (ox + sx, oy), (ox + sx, oy + sy), (ox, oy + sy)]
    for cx, cy in corners_mm:
        for r_mm, col in ((spec.outer_r_mm, (0, 0, 0)), (spec.mid_r_mm, (255, 255, 255)), (spec.inner_r_mm, (0, 0, 0))):
            r_px = r_mm * px_per_mm
            px, py = to_px(cx, cy)
            dr.ellipse([px - r_px, py - r_px, px + r_px, py + r_px], fill=col)

    # Orientation dot along TL -> TR edge so rotation/upside-down photos auto-orient cleanly
    odx, ody = to_px(ox + spec.orient_dx_mm, oy)
    or_px = spec.inner_r_mm * px_per_mm
    dr.ellipse([odx - or_px, ody - or_px, odx + or_px, ody + or_px], fill=(0, 0, 0))

    # Header & 100.0 mm caliper verification bar below the active scan area
    font_sm = _load_font(int(round(3.0 * px_per_mm)))
    font_md = _load_font(int(round(3.6 * px_per_mm)))
    title = f"CALIBRATION SCAN MAT ({spec.name.upper()} · {sx:g} x {sy:g} mm) — Print at 100% Actual Size (NO Fit-to-Page)"
    tw = dr.textlength(title, font=font_sm)
    dr.text(((W - tw) / 2.0, (oy - 13.0) * px_per_mm), title, fill=(30, 36, 46), font=font_sm)

    bar_y = oy + sy + 16.0
    bar_x0 = ox + (sx - spec.scale_bar_mm) / 2.0
    bar_x1 = bar_x0 + spec.scale_bar_mm
    bar_h = 3.2
    dr.rectangle([to_px(bar_x0, bar_y), to_px(bar_x1, bar_y + bar_h)], fill=(15, 20, 28))
    for tick_mm in range(0, int(spec.scale_bar_mm) + 1, 10):
        tx = bar_x0 + tick_mm
        th = 2.2 if tick_mm % 50 == 0 else 1.2
        dr.line([to_px(tx, bar_y - th), to_px(tx, bar_y)], fill=(15, 20, 28), width=major_w)
    caption = f"Caliper Scale Check: {spec.scale_bar_mm:.1f} mm  (pass --scale-check MEASURED_MM if printer drifted)"
    cw = dr.textlength(caption, font=font_md)
    dr.text(((W - cw) / 2.0, (bar_y + bar_h + 2.2) * px_per_mm), caption, fill=(30, 36, 46), font=font_md)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".pdf":
        im.save(out_path, "PDF", resolution=float(dpi))
    else:
        im.save(out_path, dpi=(dpi, dpi))
    return out_path


def detect_fiducials(img_rgb: np.ndarray, spec: SheetSpec) -> tuple[np.ndarray, dict]:
    """Detect the 4 bullseye fiducial centers in `(TL, TR, BR, BL)` pixel `(x, y)` order.

    Uses local illumination normalization so uneven indoor lighting and shadows do not break detection,
    finds nested black->white->black concentric bullseyes, orders them clockwise, and uses the TL->TR
    orientation dot to recover canonical orientation at any camera rotation.
    """
    arr = np.asarray(img_rgb, dtype=np.float32)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    H, W = gray.shape

    # Adaptive local threshold: dark where significantly below local blurred background.
    sigma = max(12.0, min(H, W) * 0.03)
    bg = ndi.gaussian_filter(gray, sigma=sigma)
    dark = (bg - gray) > max(18.0, 0.10 * float(np.percentile(bg, 90)))

    # Connected components of dark regions; bullseyes have a bright ring hole containing a dark inner dot.
    lbl = label(dark)
    props = regionprops(lbl)
    min_r = max(4.0, min(H, W) * 0.006)
    max_r = min(H, W) * 0.12

    candidates = []
    for p in props:
        r0, c0, r1, c1 = p.bbox
        bh, bw = r1 - r0, c1 - c0
        if bh < 2 * min_r or bw < 2 * min_r or bh > 2 * max_r or bw > 2 * max_r:
            continue
        aspect = max(bh, bw) / max(1.0, min(bh, bw))
        if aspect > 2.2:
            continue
        # Look inside the bounding box for the white ring and dark inner dot.
        sub_dark = (lbl[r0:r1, c0:c1] == p.label)
        filled = ndi.binary_fill_holes(sub_dark)
        holes = filled & ~sub_dark
        if not holes.any():
            continue
        # Inner dot = dark pixels strictly inside the filled outer ring that are NOT part of the outer ring itself.
        inner = dark[r0:r1, c0:c1] & holes
        if not inner.any():
            continue
        # Take the largest inner dark component (the bullseye dot).
        ilbl = label(inner)
        iprops = regionprops(ilbl)
        dot = max(iprops, key=lambda q: q.area)
        area_outer = float(filled.sum())
        area_hole = float(holes.sum())
        area_dot = float(dot.area)
        # Expected area ratios for r_outer=7.5, r_mid=5.0, r_inner=2.2:
        # hole/outer ~ (5.0/7.5)^2 = 0.44; dot/outer ~ (2.2/7.5)^2 = 0.086.
        r_hole = area_hole / max(area_outer, 1.0)
        r_dot = area_dot / max(area_outer, 1.0)
        if not (0.18 <= r_hole <= 0.72 and 0.025 <= r_dot <= 0.25):
            continue
        # Check concentricity between filled outer ring centroid and inner dot centroid.
        cy_out, cx_out = ndi.center_of_mass(filled)
        cy_dot, cx_dot = dot.centroid
        rad = np.sqrt(area_outer / np.pi)
        offset = float(np.hypot(cx_out - cx_dot, cy_out - cy_dot)) / max(rad, 1.0)
        if offset > 0.22:
            continue
        # Sub-pixel intensity-weighted centroid of the inner dot.
        dot_mask = ilbl == dot.label
        w_patch = np.maximum(0.0, bg[r0:r1, c0:c1] - gray[r0:r1, c0:c1]) * dot_mask
        ys, xs = np.nonzero(dot_mask)
        wt = w_patch[ys, xs]
        if wt.sum() > 0:
            sx_c = c0 + float((xs * wt).sum() / wt.sum())
            sy_c = r0 + float((ys * wt).sum() / wt.sum())
        else:
            sx_c, sy_c = c0 + float(cx_dot), r0 + float(cy_dot)
        score = (1.0 - offset) * (1.0 - abs(r_hole - 0.44)) * (1.0 - abs(r_dot - 0.086) * 2.0)
        candidates.append({"xy": np.array([sx_c, sy_c], float), "rad": rad, "score": score, "area": area_outer})

    if len(candidates) < 4:
        raise ValueError(f"found only {len(candidates)} bullseye corner fiducials (need 4); "
                         "ensure all 4 corners of the calibration mat are visible and in focus")

    # Pick the best 4 well-separated bullseyes (greedy by score, enforcing spacing > 4 * radius).
    candidates.sort(key=lambda d: -d["score"])
    picked = []
    for cand in candidates:
        if all(np.linalg.norm(cand["xy"] - p["xy"]) > 3.5 * max(cand["rad"], p["rad"]) for p in picked):
            picked.append(cand)
        if len(picked) == 4:
            break
    if len(picked) < 4:
        raise ValueError("could not find 4 well-separated bullseye corners")

    pts = np.array([p["xy"] for p in picked], dtype=np.float64)
    # Order clockwise in image coords (x right, y down => increasing atan2(y - cy, x - cx)).
    cen = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - cen[1], pts[:, 0] - cen[0])
    pts = pts[np.argsort(ang)]

    # Identify TL -> TR using the orientation dot at t = orient_dx_mm / span_x_mm along the directed edge.
    t_orient = spec.orient_dx_mm / spec.span_x_mm
    sample_r = max(2, int(round(np.mean([p["rad"] for p in picked]) * 0.25)))
    edge_darkness = []
    for i in range(4):
        p0, p1 = pts[i], pts[(i + 1) % 4]
        probe = p0 + t_orient * (p1 - p0)
        px_i, py_i = int(round(probe[0])), int(round(probe[1]))
        patch = (bg - gray)[max(0, py_i - sample_r):min(H, py_i + sample_r + 1),
                            max(0, px_i - sample_r):min(W, px_i + sample_r + 1)]
        edge_darkness.append(float(patch.max()) if patch.size else 0.0)

    tl_idx = int(np.argmax(edge_darkness))
    ordered = np.roll(pts, -tl_idx, axis=0)   # [TL, TR, BR, BL]
    info = {
        "corners_px": ordered.round(2).tolist(),
        "orient_edge_contrast": [round(v, 1) for v in edge_darkness],
        "tl_index": tl_idx,
    }
    return ordered, info


def _fit_circle(pts_mm: np.ndarray) -> dict:
    """Algebraic least-squares circle fit returning center_mm, diameter_mm, and radial RMS error."""
    x, y = pts_mm[:, 0], pts_mm[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0)))
    dists = np.hypot(x - cx, y - cy)
    rms = float(np.sqrt(np.mean((dists - r) ** 2)))
    return {
        "center_mm": [round(cx, 2), round(cy, 2)],
        "diameter_mm": round(2.0 * r, 2),
        "radius_mm": round(r, 2),
        "rms_err_mm": round(rms, 3),
        "is_circular": bool(r > 0.5 and rms / max(r, 1e-6) < 0.045),
    }


def extract_part_contours(
    rectified_rgb: np.ndarray,
    px_per_mm: float = 10.0,
    margin_mm: float = 13.0,
    simplify_mm: float = 0.25,
    min_area_mm2: float = 20.0,
) -> tuple[list[dict], np.ndarray]:
    """Segment foreground object(s) and interior holes from a rectified white-mat orthophoto.

    Combines luminance drop and chroma saturation against the local paper white point so colored,
    dark, and light-colored parts all separate cleanly from the subtle light-gray grid lines.
    Returns `(parts_list, foreground_mask)`.
    """
    arr = np.asarray(rectified_rgb, dtype=np.float32)
    H, W, _ = arr.shape
    pad = int(round(margin_mm * px_per_mm))
    roi = np.zeros((H, W), dtype=bool)
    roi[pad:max(pad + 1, H - pad), pad:max(pad + 1, W - pad)] = True

    # Paper reference color: bright neutral pixels inside ROI (high percentile of luminance).
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    sat = arr.max(axis=2) - arr.min(axis=2)
    paper_l = float(np.percentile(gray[roi], 90)) if roi.any() else 245.0
    # Grid lines are neutral gray (sat < 25) and light (gray > paper_l - 75, ~180 on 255 white),
    # and only 1-2 px wide: morphological opening removes them cleanly while keeping real parts!
    raw_fg = roi & (((paper_l - gray) > 42.0) | (sat > 28.0))
    open_r = max(2, int(round(0.5 * px_per_mm)))
    fg = ndi.binary_opening(raw_fg, iterations=1, structure=np.ones((2 * open_r + 1, 2 * open_r + 1)))
    fg = ndi.binary_closing(fg, iterations=1, structure=np.ones((3, 3)))

    # Label outer connected bodies (holes filled first so outer contour and holes pair cleanly).
    filled = ndi.binary_fill_holes(fg)
    lbl = label(filled)
    parts = []
    min_px = min_area_mm2 * (px_per_mm ** 2)

    for p in sorted(regionprops(lbl), key=lambda q: -q.area):
        if p.area < min_px:
            continue
        body_filled = (lbl == p.label)
        body_actual = body_filled & fg
        holes_mask = body_filled & ~body_actual

        contours = find_contours(body_filled.astype(float), 0.5)
        if not contours:
            continue
        outer_rc = max(contours, key=len)
        outer_xy_mm = np.column_stack([outer_rc[:, 1] / px_per_mm, outer_rc[:, 0] / px_per_mm])
        simp_mm = approximate_polygon(outer_xy_mm, tolerance=simplify_mm)
        x0, y0 = outer_xy_mm.min(axis=0)
        x1, y1 = outer_xy_mm.max(axis=0)
        cx_mm, cy_mm = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        # Shift polygon coordinates relative to part center (convenient for Fusion sketches centered at origin).
        outer_rel = (simp_mm - np.array([cx_mm, cy_mm])).round(2).tolist()
        outer_circle = _fit_circle(outer_xy_mm - np.array([cx_mm, cy_mm]))

        # Extract interior holes (bores, cutouts) >= 2 mm^2.
        holes = []
        hlbl = label(holes_mask)
        for hp in sorted(regionprops(hlbl), key=lambda q: -q.area):
            if hp.area < 2.0 * (px_per_mm ** 2):
                continue
            h_conts = find_contours((hlbl == hp.label).astype(float), 0.5)
            if not h_conts:
                continue
            h_rc = max(h_conts, key=len)
            h_xy = np.column_stack([h_rc[:, 1] / px_per_mm, h_rc[:, 0] / px_per_mm]) - np.array([cx_mm, cy_mm])
            h_simp = approximate_polygon(h_xy, tolerance=simplify_mm)
            h_fit = _fit_circle(h_xy)
            holes.append({
                "area_mm2": round(float(hp.area / (px_per_mm ** 2)), 2),
                "width_mm": round(float(np.ptp(h_xy[:, 0])), 2),
                "height_mm": round(float(np.ptp(h_xy[:, 1])), 2),
                "circle_fit": h_fit,
                "polygon_mm": h_simp.round(2).tolist(),
            })

        parts.append({
            "id": len(parts) + 1,
            "width_mm": round(float(x1 - x0), 2),
            "height_mm": round(float(y1 - y0), 2),
            "area_mm2": round(float(body_actual.sum() / (px_per_mm ** 2)), 2),
            "bbox_mm": [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)],
            "center_on_mat_mm": [round(float(cx_mm), 2), round(float(cy_mm), 2)],
            "circle_fit": outer_circle,
            "polygon_mm": outer_rel,
            "holes": holes,
        })
    return parts, fg


def _write_profile_svg(parts: list[dict], out_svg: Path) -> Path:
    """Write a 1:1 true-millimeter SVG of extracted part outer profiles & holes (importable into Fusion 360)."""
    if not parts:
        out_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="10mm" height="10mm" viewBox="0 0 10 10"></svg>')
        return out_svg
    p = parts[0]
    w = p["width_mm"] + 4.0
    h = p["height_mm"] + 4.0
    ox, oy = w / 2.0, h / 2.0
    paths = []
    for poly in [p["polygon_mm"]] + [hole["polygon_mm"] for hole in p["holes"]]:
        if len(poly) < 3:
            continue
        pts = " ".join(f"{x + ox:.2f},{y + oy:.2f}" for x, y in poly)
        paths.append(f'<polygon points="{pts}" fill="none" stroke="#000000" stroke-width="0.15"/>')
    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}mm" height="{h:.2f}mm" viewBox="0 0 {w:.2f} {h:.2f}">\n'
        + "\n".join(f"  {el}" for el in paths)
        + "\n</svg>\n"
    )
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg


def _write_overlay_png(rect_rgb: np.ndarray, parts: list[dict], px_per_mm: float, out_png: Path) -> Path:
    """Draw detected part outlines, holes, bounding boxes, and mm labels on the rectified orthophoto."""
    im = Image.fromarray(rect_rgb)
    dr = ImageDraw.Draw(im)
    font = _load_font(max(14, int(round(2.4 * px_per_mm))))
    for part in parts:
        cx, cy = part["center_on_mat_mm"]
        x0, y0, x1, y1 = part["bbox_mm"]
        dr.rectangle([x0 * px_per_mm, y0 * px_per_mm, x1 * px_per_mm, y1 * px_per_mm], outline=(0, 180, 255), width=2)
        poly_px = [((x + cx) * px_per_mm, (y + cy) * px_per_mm) for x, y in part["polygon_mm"]]
        if len(poly_px) >= 3:
            dr.line(poly_px + [poly_px[0]], fill=(255, 60, 60), width=3)
        for hole in part["holes"]:
            h_px = [((x + cx) * px_per_mm, (y + cy) * px_per_mm) for x, y in hole["polygon_mm"]]
            if len(h_px) >= 3:
                dr.line(h_px + [h_px[0]], fill=(40, 220, 120), width=3)
            cf = hole["circle_fit"]
            if cf["is_circular"]:
                hcx = (cf["center_mm"][0] + cx) * px_per_mm
                hcy = (cf["center_mm"][1] + cy) * px_per_mm
                dr.text((hcx + 4, hcy - 8), f"Ø{cf['diameter_mm']:.1f} mm", fill=(10, 140, 60), font=font)
        label_txt = f"Part {part['id']}: {part['width_mm']:.1f} x {part['height_mm']:.1f} mm"
        if part["circle_fit"]["is_circular"]:
            label_txt += f" (Ø{part['circle_fit']['diameter_mm']:.1f} mm)"
        dr.text((x0 * px_per_mm, max(4, y0 * px_per_mm - 24)), label_txt, fill=(220, 30, 30), font=font)
    im.save(out_png)
    return out_png


def measure_scan_photo(
    photo_path: Path,
    out_dir: Path,
    page: str = "letter",
    px_per_mm: float = 10.0,
    scale_check_mm: float = 100.0,
    simplify_mm: float = 0.25,
    min_area_mm2: float = 20.0,
) -> dict:
    """Rectify a photo taken on the calibration scan mat and extract true-mm part profiles."""
    spec = SHEET_SPECS[page.lower()]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(photo_path).convert("RGB")
    img_arr = np.asarray(img)
    src_pts, det_info = detect_fiducials(img_arr, spec)

    # Apply printer caliper scale correction if the printed 100 mm bar measured slightly off.
    scale_factor = float(scale_check_mm) / spec.scale_bar_mm
    eff_sx = spec.span_x_mm * scale_factor
    eff_sy = spec.span_y_mm * scale_factor

    out_w = int(round(eff_sx * px_per_mm))
    out_h = int(round(eff_sy * px_per_mm))
    dst_pts = np.array([
        [0.0, 0.0],
        [eff_sx * px_per_mm, 0.0],
        [eff_sx * px_per_mm, eff_sy * px_per_mm],
        [0.0, eff_sy * px_per_mm],
    ], dtype=np.float64)

    # ProjectiveTransform maps dst -> src for skimage.transform.warp.
    if hasattr(ProjectiveTransform, "from_estimate"):
        tform = ProjectiveTransform.from_estimate(dst_pts, src_pts)
    else:
        tform = ProjectiveTransform()
        if not tform.estimate(dst_pts, src_pts):
            raise ValueError("homography estimation failed from detected fiducial corners")
    warped = warp(img_arr, tform, output_shape=(out_h, out_w), preserve_range=True, mode="edge")
    rect_rgb = np.clip(np.round(warped), 0, 255).astype(np.uint8)

    rect_path = out_dir / "rectified.png"
    Image.fromarray(rect_rgb).save(rect_path)

    parts, _ = extract_part_contours(rect_rgb, px_per_mm=px_per_mm, simplify_mm=simplify_mm,
                                     min_area_mm2=min_area_mm2)
    overlay_path = _write_overlay_png(rect_rgb, parts, px_per_mm, out_dir / "measured_overlay.png")
    svg_path = _write_profile_svg(parts, out_dir / "part_profile.svg")

    report = {
        "source_photo": str(Path(photo_path).resolve()),
        "page": spec.name,
        "scale_check_mm": float(scale_check_mm),
        "effective_span_mm": [round(eff_sx, 2), round(eff_sy, 2)],
        "px_per_mm": float(px_per_mm),
        "fiducials": det_info,
        "parts": parts,
        "files": {
            "rectified_png": str(rect_path),
            "overlay_png": str(overlay_path),
            "profile_svg": str(svg_path),
        },
    }
    (out_dir / "scan_report.json").write_text(json.dumps(report, indent=2))
    return report
