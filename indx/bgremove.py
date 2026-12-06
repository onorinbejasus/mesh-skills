"""Image background removal utility backed by PramaLLC/BEN3 on gojo (Intel Arc Pro B60).

Designed for preparing reference images before Meshy image-to-3D / multi-image-to-3D,
cleaning portrait/subject images for halftone texture application, or general image prep.

Runs BEN3 on gojo over an SSH tunnel (indx/propose.py Service) so nothing stays loaded on
gojo between calls. Only the 8-bit alpha mask is sent back over the network; full-resolution
RGB compositing, cropping, square framing and mask export happen locally on the Mac.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageColor, ImageOps

from indx import propose as PR


def parse_bg_color(spec: str | None) -> tuple[int, int, int] | None:
    """Parse a color string ('white', 'black', '#RRGGBB', '255,255,255') into an RGB tuple."""
    if spec is None:
        return None
    s = spec.strip()
    if not s or s.lower() in ("none", "transparent", "alpha"):
        return None
    if "," in s and not s.lower().startswith("rgb("):
        parts = [int(p.strip()) for p in s.split(",")]
        if len(parts) != 3 or any(not 0 <= v <= 255 for v in parts):
            raise ValueError(f"bad background color {spec!r} (want #RRGGBB, color name, or R,G,B)")
        return (parts[0], parts[1], parts[2])
    rgb = ImageColor.getrgb(s)
    return (rgb[0], rgb[1], rgb[2])


def compose_cutout(
    image: Image.Image,
    alpha: np.ndarray,
    *,
    bg_color: tuple[int, int, int] | None = None,
    crop: bool = False,
    pad: float = 0.05,
    square: bool = False,
    threshold: float | None = None,
) -> tuple[Image.Image, Image.Image, dict]:
    """Apply an 8-bit alpha mask to an EXIF-normalized RGB PIL image.

    Returns (output_image, alpha_mask_image, info_dict).
    """
    rgb_im = image.convert("RGB")
    w0, h0 = rgb_im.size
    mask_im = Image.fromarray(np.asarray(alpha, dtype=np.uint8), mode="L")
    if mask_im.size != (w0, h0):
        mask_im = mask_im.resize((w0, h0), Image.Resampling.BILINEAR)

    mask_arr = np.asarray(mask_im, dtype=np.uint8)
    if threshold is not None:
        t = threshold * 255.0 if 0.0 <= threshold <= 1.0 else float(threshold)
        mask_arr = np.where(mask_arr >= t, 255, 0).astype(np.uint8)
        mask_im = Image.fromarray(mask_arr, mode="L")

    fg_pixels = mask_arr > 10
    fg_coverage = float((mask_arr > 127).mean() * 100.0)
    if fg_pixels.any():
        ys, xs = np.where(fg_pixels)
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    else:
        bx0, by0, bx1, by1 = 0, 0, w0, h0

    # Composite onto RGBA or solid background
    if bg_color is None:
        out_im = rgb_im.convert("RGBA")
        out_im.putalpha(mask_im)
        fill_val = (0, 0, 0, 0)
    else:
        rgb_f = np.asarray(rgb_im, dtype=np.float32)
        a_f = mask_arr.astype(np.float32)[..., None] / 255.0
        bg_f = np.asarray(bg_color, dtype=np.float32).reshape(1, 1, 3)
        comp = np.clip(np.round(rgb_f * a_f + bg_f * (1.0 - a_f)), 0, 255).astype(np.uint8)
        out_im = Image.fromarray(comp, mode="RGB")
        fill_val = bg_color

    # Optional tight crop around foreground with symmetric margin
    if crop and fg_pixels.any():
        bw, bh = bx1 - bx0, by1 - by0
        margin = max(0, int(round(max(bw, bh) * max(0.0, float(pad)))))
        cx0 = max(0, bx0 - margin)
        cy0 = max(0, by0 - margin)
        cx1 = min(w0, bx1 + margin)
        cy1 = min(h0, by1 + margin)
        out_im = out_im.crop((cx0, cy0, cx1, cy1))
        mask_im = mask_im.crop((cx0, cy0, cx1, cy1))
        # If padding extends outside original image bounds, preserve uniform margin around foreground
        pad_l = max(0, margin - bx0)
        pad_t = max(0, margin - by0)
        pad_r = max(0, (bx1 + margin) - w0)
        pad_b = max(0, (by1 + margin) - h0)
        if pad_l or pad_t or pad_r or pad_b:
            cw, ch = out_im.size
            nw, nh = cw + pad_l + pad_r, ch + pad_t + pad_b
            canvas = Image.new(out_im.mode, (nw, nh), fill_val)
            canvas.paste(out_im, (pad_l, pad_t))
            out_im = canvas
            mcanvas = Image.new("L", (nw, nh), 0)
            mcanvas.paste(mask_im, (pad_l, pad_t))
            mask_im = mcanvas

    # Optional 1:1 square canvas padding (ideal for Meshy image-to-3D & square textures)
    if square and out_im.width != out_im.height:
        side = max(out_im.width, out_im.height)
        ox = (side - out_im.width) // 2
        oy = (side - out_im.height) // 2
        canvas = Image.new(out_im.mode, (side, side), fill_val)
        canvas.paste(out_im, (ox, oy))
        out_im = canvas
        mcanvas = Image.new("L", (side, side), 0)
        mcanvas.paste(mask_im, (ox, oy))
        mask_im = mcanvas

    info = {
        "original_size": [w0, h0],
        "size": [out_im.width, out_im.height],
        "bbox": [bx0, by0, bx1, by1],
        "fg_coverage_pct": round(fg_coverage, 1),
    }
    return out_im, mask_im, info


def _resolve_outputs(sources: list[Path], out: Path | None, has_bg: bool) -> list[Path]:
    """Determine output file paths for single or batch image inputs."""
    ext = ".png"
    if out is None:
        return [s.with_name(f"{s.stem}_nobg{ext}") for s in sources]
    out = Path(out).expanduser()
    if len(sources) == 1 and out.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        if not has_bg and out.suffix.lower() in (".jpg", ".jpeg"):
            raise ValueError(f"cannot save transparent cutout as {out.suffix}; use .png/.webp or pass --bg")
        return [out]
    # Directory output (batch, or single image with a directory target)
    return [out / f"{s.stem}_nobg{ext}" for s in sources]


def remove_background(
    image_paths: str | Path | Sequence[str | Path],
    out: str | Path | None = None,
    *,
    bg: str | None = None,
    crop: bool = False,
    pad: float = 0.05,
    square: bool = False,
    threshold: float | None = None,
    save_mask: bool = False,
    image_size: int = 1024,
    max_send_side: int = 1536,
    batch_size: int = 4,
    host: str = PR.HOST,
    device: str | None = None,
) -> list[dict]:
    """Remove backgrounds from one or more images using BEN3 on gojo.

    Returns a list of result dicts (one per input image) with output path, mask path (if saved),
    dimensions, foreground coverage, bounding box, and timing.
    """
    if isinstance(image_paths, (str, Path)):
        sources = [Path(image_paths).expanduser().resolve()]
    else:
        sources = [Path(p).expanduser().resolve() for p in image_paths]
    if not sources:
        raise ValueError("no input images provided")
    for s in sources:
        if not s.exists():
            raise FileNotFoundError(f"image not found: {s}")

    bg_color = parse_bg_color(bg)
    out_paths = _resolve_outputs(sources, Path(out) if out is not None else None, bg_color is not None)

    originals: list[Image.Image] = []
    payload: list[np.ndarray] = []
    for s in sources:
        im = ImageOps.exif_transpose(Image.open(s)).convert("RGB")
        originals.append(im)
        send_im = im
        scale = min(1.0, max_send_side / max(im.size)) if max_send_side > 0 else 1.0
        if scale < 1.0:
            send_im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                                Image.Resampling.LANCZOS)
        payload.append(np.asarray(send_im, dtype=np.uint8))

    t0 = time.time()
    with PR.Service(host=host, device=device) as svc:
        masks = svc.remove_bg(payload, image_size=image_size, batch_size=batch_size)
        health = getattr(svc, "health", {})
    elapsed = time.time() - t0

    results: list[dict] = []
    for src, dst, orig_im, mask in zip(sources, out_paths, originals, masks):
        out_im, mask_im, info = compose_cutout(
            orig_im, mask,
            bg_color=bg_color, crop=crop, pad=pad, square=square, threshold=threshold,
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        out_im.save(dst)
        mask_path: str | None = None
        if save_mask:
            mp = dst.with_name(f"{dst.stem}_mask.png")
            mask_im.save(mp)
            mask_path = str(mp)
        results.append({
            "input": str(src),
            "output": str(dst),
            "mask_output": mask_path,
            "background": bg if bg_color is not None else "transparent",
            "device": health.get("device", "unknown"),
            "model": health.get("bg_remover", "PramaLLC/BEN3"),
            "elapsed_s": round(elapsed, 2),
            **info,
        })
    return results
