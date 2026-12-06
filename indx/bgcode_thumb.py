"""Render 3D preview thumbnails from a `.3mf` and inject them into Prusa `.bgcode`.

PrusaSlicer's headless CLI (`--export-gcode --binary-gcode`) produces authentic compressed
`.bgcode` files but cannot render OpenGL thumbnails. This module:
  1. Loads the `.3mf` geometry + filament colour and renders a shaded isometric 3D preview
     over a dark PrusaSlicer-style grid bed using numpy + Pillow (no GUI/Blender needed).
  2. Encodes both PNG (for PrusaLink Web UI) and QOI (for Prusa XL / CORE One LCD screens).
  3. Injects `libbgcode` Block Type 5 (Thumbnail) blocks with valid CRC32 checksums right
     after PrinterMetadata in the `.bgcode` file, and verifies every block to EOF.
"""
from __future__ import annotations

import io
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Standard Prusa XL / CORE One+ INDX thumbnail set (matches user printer .ini `thumbnails`).
PRUSA_THUMBNAILS: tuple[tuple[int, int, str], ...] = (
    (16, 16, "QOI"),
    (313, 173, "QOI"),
    (480, 240, "QOI"),
    (380, 285, "PNG"),
)

_FMT_CODE = {"PNG": 0, "JPG": 1, "QOI": 2}


# ---------- Pure-Python QOI Encoder (spec v1.0, exact RGB/RGBA) ----------

def encode_qoi(img: Image.Image) -> bytes:
    """Encode a PIL Image (RGB or RGBA) into standard QOI bytes (compatible with Prusa Buddy LCD)."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    raw = rgba.tobytes()
    out = bytearray()
    out.extend(struct.pack(">4sIIBB", b"qoif", w, h, 4, 0))

    index = [(0, 0, 0, 0)] * 64
    pr, pg, pb, pa = 0, 0, 0, 255
    run = 0
    n_px = w * h

    for i in range(0, n_px * 4, 4):
        r, g, b, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
        if r == pr and g == pg and b == pb and a == pa:
            run += 1
            if run == 62 or i == (n_px - 1) * 4:
                out.append(0xC0 | (run - 1))
                run = 0
        else:
            if run > 0:
                out.append(0xC0 | (run - 1))
                run = 0
            idx = (r * 3 + g * 5 + b * 7 + a * 11) & 63
            if index[idx] == (r, g, b, a):
                out.append(idx)
            else:
                index[idx] = (r, g, b, a)
                if a == pa:
                    vr = (r - pr + 128) % 256 - 128
                    vg = (g - pg + 128) % 256 - 128
                    vb = (b - pb + 128) % 256 - 128
                    vgr = vr - vg
                    vgb = vb - vg
                    if -2 <= vr <= 1 and -2 <= vg <= 1 and -2 <= vb <= 1:
                        out.append(0x40 | ((vr + 2) << 4) | ((vg + 2) << 2) | (vb + 2))
                    elif -32 <= vg <= 31 and -8 <= vgr <= 7 and -8 <= vgb <= 7:
                        out.append(0x80 | (vg + 32))
                        out.append(((vgr + 8) << 4) | (vgb + 8))
                    else:
                        out.extend((0xFE, r, g, b))
                else:
                    out.extend((0xFF, r, g, b, a))
            pr, pg, pb, pa = r, g, b, a

    out.extend(b"\x00\x00\x00\x00\x00\x00\x00\x01")
    return bytes(out)


# ---------- Fast 3MF Loader & Shaded Isometric Preview Renderer ----------

def _parse_hex_rgb(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.strip().lstrip("#")
    if len(h) == 6:
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            # Lift near-pure-black filaments so 3D shading stays crisp on PrusaLink's dark UI & LCD
            if max(r, g, b) < 85:
                return (98, 105, 118)
            return (r, g, b)
        except ValueError:
            pass
    return (235, 120, 45)


def load_3mf_meshes(threemf_path: Path) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]]:
    """Return list of `(verts_world, faces, rgb)` with each object colored by its extruder's filament_colour."""
    with zipfile.ZipFile(threemf_path) as z:
        names = set(z.namelist())
        model_xml = z.read("3D/3dmodel.model")
        cfg_txt = z.read("Metadata/Slic3r_PE.config").decode("utf-8", errors="ignore") if "Metadata/Slic3r_PE.config" in names else ""
        mcfg_txt = z.read("Metadata/Slic3r_PE_model.config").decode("utf-8", errors="ignore") if "Metadata/Slic3r_PE_model.config" in names else ""

    slot_rgbs: list[tuple[int, int, int]] = []
    m = re.search(r"^;\s*filament_colour\s*=\s*([^\n]+)", cfg_txt, re.MULTILINE)
    if m:
        slot_rgbs = [_parse_hex_rgb(tok) for tok in m.group(1).split(";") if tok.strip()]
    default_rgb = slot_rgbs[0] if slot_rgbs else (235, 120, 45)

    obj_extruder: dict[str, int] = {}
    if mcfg_txt:
        try:
            mroot = ET.fromstring(mcfg_txt)
            for o in mroot.findall("object"):
                oid = o.get("id", "")
                for md in o.findall("metadata"):
                    if md.get("type") == "object" and md.get("key") == "extruder":
                        try:
                            obj_extruder[oid] = int(md.get("value", "1"))
                        except ValueError:
                            pass
        except ET.ParseError:
            pass

    def _rgb_for_obj(oid: str) -> tuple[int, int, int]:
        ext = obj_extruder.get(oid, 1)
        if 1 <= ext <= len(slot_rgbs):
            return slot_rgbs[ext - 1]
        return default_rgb

    root = ET.fromstring(model_xml)
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    raw_objs: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = {}
    for obj in root.findall(".//m:resources/m:object", ns):
        oid = obj.get("id", "")
        mesh = obj.find("m:mesh", ns)
        if mesh is None:
            continue
        vs = [[float(v.get("x")), float(v.get("y")), float(v.get("z"))] for v in mesh.findall("m:vertices/m:vertex", ns)]
        fs = [[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))] for t in mesh.findall("m:triangles/m:triangle", ns)]
        if vs and fs:
            raw_objs[oid] = (np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int32), _rgb_for_obj(oid))

    placed: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = []
    for item in root.findall(".//m:build/m:item", ns):
        oid = item.get("objectid", "")
        if oid not in raw_objs:
            continue
        v, f, rgb = raw_objs[oid]
        tf_str = item.get("transform", "")
        if tf_str:
            vals = [float(x) for x in tf_str.split()]
            if len(vals) == 12:
                M = np.array([
                    [vals[0], vals[3], vals[6]],
                    [vals[1], vals[4], vals[7]],
                    [vals[2], vals[5], vals[8]],
                ], dtype=np.float64)
                t = np.array([vals[9], vals[10], vals[11]], dtype=np.float64)
                v = v @ M.T + t
        placed.append((v, f, rgb))
    if not placed:
        placed = list(raw_objs.values())
    return placed


def render_3mf_preview(
    threemf_path: Path,
    width: int = 480,
    height: int = 360,
    *,
    color_rgb: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Render a clean isometric shaded 3D preview of a `.3mf` over a subtle Prusa-style grid plate."""
    meshes = load_3mf_meshes(threemf_path)

    all_v = np.vstack([v for v, _, _ in meshes])
    vmin, vmax = all_v.min(axis=0), all_v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    span = np.maximum(vmax - vmin, 1.0)
    z_floor = float(vmin[2])

    # Isometric 3/4 front-right camera looking toward model center
    az = math.radians(-38.0)
    el = math.radians(28.0)
    cam_dir = np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])
    cam_dir /= np.linalg.norm(cam_dir)
    world_up = np.array([0.0, 0.0, 1.0])
    cam_right = np.cross(world_up, cam_dir)
    cam_right /= np.linalg.norm(cam_right)
    cam_up = np.cross(cam_dir, cam_right)

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - center
        u = rel @ cam_right
        v = rel @ cam_up
        d = rel @ cam_dir
        return u, v, d

    u_all, v_all, _ = project(all_v)
    pad = 1.24
    u_span = max(float(u_all.max() - u_all.min()), 1.0) * pad
    v_span = max(float(v_all.max() - v_all.min()), 1.0) * pad
    scale = min((width * 0.88) / u_span, (height * 0.86) / v_span)
    u_mid = 0.5 * (u_all.min() + u_all.max())
    v_mid = 0.5 * (v_all.min() + v_all.max())

    def to_px(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, v, d = project(pts)
        sx = (u - u_mid) * scale + width * 0.5
        sy = height * 0.5 - (v - v_mid) * scale
        return sx, sy, d

    # Dark studio background + subtle ground grid plate under the model
    img = Image.new("RGBA", (width, height), (34, 37, 42, 255))
    draw = ImageDraw.Draw(img)

    margin = max(span[0], span[1]) * 0.25 + 6.0
    gx0, gx1 = float(vmin[0] - margin), float(vmax[0] + margin)
    gy0, gy1 = float(vmin[1] - margin), float(vmax[1] + margin)
    bed_corners = np.array([[gx0, gy0, z_floor], [gx1, gy0, z_floor], [gx1, gy1, z_floor], [gx0, gy1, z_floor]])
    bx, by, _ = to_px(bed_corners)
    draw.polygon(list(zip(bx.tolist(), by.tolist())), fill=(48, 52, 58, 255), outline=(85, 92, 102, 255))

    step = 10.0 if max(gx1 - gx0, gy1 - gy0) < 140 else 25.0
    x_ticks = np.arange(math.ceil(gx0 / step) * step, gx1, step)
    y_ticks = np.arange(math.ceil(gy0 / step) * step, gy1, step)
    for gx in x_ticks:
        px, py, _ = to_px(np.array([[gx, gy0, z_floor], [gx, gy1, z_floor]]))
        draw.line([(px[0], py[0]), (px[1], py[1])], fill=(64, 69, 77, 255), width=1)
    for gy in y_ticks:
        px, py, _ = to_px(np.array([[gx0, gy, z_floor], [gx1, gy, z_floor]]))
        draw.line([(px[0], py[0]), (px[1], py[1])], fill=(64, 69, 77, 255), width=1)

    # Combine all triangles & rasterize with an exact per-pixel Z-buffer (zero sorting artifacts!)
    light1 = np.array([0.45, -0.60, 0.66])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.55, 0.30, 0.45])
    light2 /= np.linalg.norm(light2)

    fb = np.array(img, dtype=np.uint8)
    zbuf = np.full((height, width), -1e30, dtype=np.float32)

    for v, f, obj_rgb in meshes:
        base_rgb = np.asarray(color_rgb or obj_rgb, dtype=np.float32)
        p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
        valid = nlen[:, 0] > 1e-9
        p0, p1, p2, nrm, nlen = p0[valid], p1[valid], p2[valid], nrm[valid], nlen[valid]
        nrm /= nlen

        facing = (nrm @ cam_dir) > -0.02
        p0, p1, p2, nrm = p0[facing], p1[facing], p2[facing], nrm[facing]
        if len(p0) == 0:
            continue

        sx0, sy0, d0 = to_px(p0)
        sx1, sy1, d1 = to_px(p1)
        sx2, sy2, d2 = to_px(p2)

        diff1 = np.clip(nrm @ light1, 0.0, 1.0)
        diff2 = np.clip(nrm @ light2, 0.0, 1.0)
        shade = 0.34 + 0.68 * diff1 + 0.22 * diff2
        col = np.clip(base_rgb[None, :] * shade[:, None], 0, 255).astype(np.uint8)

        for k in range(len(p0)):
            x0, y0, z0 = sx0[k], sy0[k], d0[k]
            x1, y1, z1 = sx1[k], sy1[k], d1[k]
            x2, y2, z2 = sx2[k], sy2[k], d2[k]
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area) < 1e-3:
                continue
            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(width - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(height - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue
            xs = np.arange(minx, maxx + 1, dtype=np.float32) + 0.5
            ys = np.arange(miny, maxy + 1, dtype=np.float32) + 0.5
            px, py = np.meshgrid(xs, ys)
            inv_a = 1.0 / area
            w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * inv_a
            w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            zz = w0 * z0 + w1 * z1 + w2 * z2
            sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
            mask = inside & (zz > sub_z)
            if np.any(mask):
                sub_z[mask] = zz[mask]
                sub_fb = fb[miny:maxy + 1, minx:maxx + 1]
                sub_fb[mask, 0] = col[k, 0]
                sub_fb[mask, 1] = col[k, 1]
                sub_fb[mask, 2] = col[k, 2]
                sub_fb[mask, 3] = 255

    return Image.fromarray(fb, mode="RGBA")


def make_thumbnail_payloads(
    base_img: Image.Image,
    specs: tuple[tuple[int, int, str], ...] = PRUSA_THUMBNAILS,
) -> list[tuple[int, int, str, bytes]]:
    """Resize `base_img` with letterbox framing into each `(w, h, fmt)` and encode PNG/QOI bytes."""
    payloads: list[tuple[int, int, str, bytes]] = []
    bg_color = base_img.getpixel((0, 0))
    for tw, th, fmt in specs:
        canvas = Image.new("RGBA", (tw, th), bg_color)
        scale = min(tw / base_img.width, th / base_img.height)
        nw = max(1, int(round(base_img.width * scale)))
        nh = max(1, int(round(base_img.height * scale)))
        resized = base_img.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
        if fmt == "PNG":
            buf = io.BytesIO()
            canvas.save(buf, format="PNG", optimize=True)
            data = buf.getvalue()
        elif fmt == "QOI":
            data = encode_qoi(canvas)
        else:
            raise ValueError(f"Unsupported thumbnail format {fmt!r}")
        payloads.append((tw, th, fmt, data))
    return payloads


# ---------- libbgcode Thumbnail Block Injector & Verifier ----------

def _build_thumbnail_block(width: int, height: int, fmt: str, img_bytes: bytes, with_crc: bool = True) -> bytes:
    """Build one libbgcode Block Type 5 (Thumbnail) with optional CRC32 checksum."""
    hdr = struct.pack("<HHI", 5, 0, len(img_bytes))
    params = struct.pack("<HHH", _FMT_CODE[fmt], width, height)
    body = hdr + params + img_bytes
    if with_crc:
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack("<I", crc)
    return body


def verify_bgcode(bgcode_path: Path) -> dict[str, object]:
    """Parse every block in a `.bgcode` file and verify all CRC32 checksums to EOF."""
    data = bgcode_path.read_bytes()
    if len(data) < 10:
        raise ValueError("bgcode file too short")
    magic, ver, csum_type = struct.unpack_from("<4sIH", data, 0)
    if magic != b"GCDE":
        raise ValueError(f"Bad bgcode magic: {magic!r}")
    off = 10
    counts: dict[int, int] = {}
    thumbs: list[tuple[int, int, int, int]] = []
    while off < len(data):
        btype, comp, uncomp_sz = struct.unpack_from("<HHI", data, off)
        hdr_len = 8 if comp == 0 else 12
        comp_sz = struct.unpack_from("<I", data, off + 8)[0] if comp != 0 else uncomp_sz
        param_sz = 6 if btype == 5 else 2
        blk_end = off + hdr_len + param_sz + comp_sz
        if blk_end > len(data):
            raise ValueError(f"Truncated block type={btype} at offset {off}")
        if csum_type == 1:
            stored = struct.unpack_from("<I", data, blk_end)[0]
            calc = zlib.crc32(data[off:blk_end]) & 0xFFFFFFFF
            if stored != calc:
                raise ValueError(f"CRC32 mismatch on block type={btype} at offset {off}")
        if btype == 5:
            fmt, w, h = struct.unpack_from("<HHH", data, off + hdr_len)
            thumbs.append((fmt, w, h, comp_sz))
        counts[btype] = counts.get(btype, 0) + 1
        off = blk_end + (4 if csum_type == 1 else 0)
    if off != len(data):
        raise ValueError(f"Trailing bytes in bgcode: {len(data) - off}")
    return {"ok": True, "version": ver, "blocks": counts, "thumbnails": thumbs, "bytes": len(data)}


def inject_thumbnails_into_bgcode(
    bgcode_path: Path,
    threemf_path: Path,
    *,
    save_preview_png: Path | None = None,
    specs: tuple[tuple[int, int, str], ...] = PRUSA_THUMBNAILS,
) -> dict[str, object]:
    """Render 3D preview from `threemf_path`, inject PNG+QOI Thumbnail blocks into `bgcode_path`,
    and verify CRC32 integrity of the final `.bgcode`."""
    base_img = render_3mf_preview(threemf_path, width=480, height=360)
    if save_preview_png is not None:
        save_preview_png.parent.mkdir(parents=True, exist_ok=True)
        base_img.save(save_preview_png, format="PNG")

    payloads = make_thumbnail_payloads(base_img, specs=specs)
    data = bgcode_path.read_bytes()
    magic, ver, csum_type = struct.unpack_from("<4sIH", data, 0)
    if magic != b"GCDE":
        raise ValueError(f"{bgcode_path} is not a valid bgcode file")
    with_crc = csum_type == 1

    # Walk blocks, drop any existing type=5 blocks, and insert new Thumbnail blocks right after PrinterMetadata (type=3)
    out = bytearray(data[:10])
    off = 10
    inserted = False
    thumb_bytes = b"".join(_build_thumbnail_block(w, h, fmt, raw, with_crc=with_crc) for w, h, fmt, raw in payloads)

    while off < len(data):
        btype, comp, uncomp_sz = struct.unpack_from("<HHI", data, off)
        hdr_len = 8 if comp == 0 else 12
        comp_sz = struct.unpack_from("<I", data, off + 8)[0] if comp != 0 else uncomp_sz
        param_sz = 6 if btype == 5 else 2
        blk_end = off + hdr_len + param_sz + comp_sz + (4 if with_crc else 0)
        if btype != 5:
            out.extend(data[off:blk_end])
        if btype == 3 and not inserted:
            out.extend(thumb_bytes)
            inserted = True
        off = blk_end

    if not inserted:
        out.extend(thumb_bytes)

    bgcode_path.write_bytes(bytes(out))
    return verify_bgcode(bgcode_path)


def replace_gcode_in_bgcode(bgcode_path: Path, gcode_text: str, chunk_bytes: int = 32768) -> dict[str, object]:
    """Replace all GCode blocks (type=1) in an existing `.bgcode` with post-processed G-code.

    Uses `compression=0` (None) + `encoding=0` (raw ASCII) in 32 KB chunks with CRC32 checksums,
    which is 100% natively supported by all Prusa Buddy firmware versions (XL & CORE One) with
    zero decompression RAM overhead while keeping all PrusaSlicer metadata and PNG/QOI thumbnails.
    """
    data = bgcode_path.read_bytes()
    magic, ver, csum_type = struct.unpack_from("<4sIH", data, 0)
    if magic != b"GCDE":
        raise ValueError(f"{bgcode_path} is not a valid bgcode file")
    with_crc = csum_type == 1

    # Strip trailing PrusaSlicer config comment block (already stored in SlicerMetadata type=2)
    live_body = gcode_text.split("; prusaslicer_config = begin")[0]
    raw_bytes = live_body.encode("utf-8")

    out = bytearray(data[:10])
    off = 10
    while off < len(data):
        btype, comp, uncomp_sz = struct.unpack_from("<HHI", data, off)
        hdr_len = 8 if comp == 0 else 12
        comp_sz = struct.unpack_from("<I", data, off + 8)[0] if comp != 0 else uncomp_sz
        param_sz = 6 if btype == 5 else 2
        blk_end = off + hdr_len + param_sz + comp_sz + (4 if with_crc else 0)
        if btype != 1:
            out.extend(data[off:blk_end])
        off = blk_end

    # Append new type=1 (GCode) blocks split on clean newline boundaries
    pos = 0
    n = len(raw_bytes)
    while pos < n:
        end = min(n, pos + chunk_bytes)
        if end < n:
            nl = raw_bytes.rfind(b"\n", pos, end)
            if nl > pos:
                end = nl + 1
        chunk = raw_bytes[pos:end]
        pos = end
        hdr = struct.pack("<HHI", 1, 0, len(chunk))
        params = struct.pack("<H", 0)  # encoding=0 (raw ASCII)
        body = hdr + params + chunk
        out.extend(body)
        if with_crc:
            out.extend(struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF))

    bgcode_path.write_bytes(bytes(out))
    return verify_bgcode(bgcode_path)
