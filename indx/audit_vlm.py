"""Stage 3 Paint-QA Gate: Occluder-culled macro sheets, exterior 8-view sweep, and
two-tier Gemini VLM triage (Flash-Lite screen -> Boss Paint+Clay verification).

Entry point: `qa_3mf(src_3mf, out_dir, ...)` orchestrating:
  - Stage 1: Existing `indx.audit.find_paint_hotspots` (+ optional `indx.check` results)
  - Stage 2: `indx.semantic_audit.mine_qa_candidates` (depth-peeled occlusion, contact zones, AO cavities, face/features)
  - Stage 3: Renders `qa_exterior_8views.png` + `qa_macro_sheet.png` (with filament hex legend),
             screens every tile via Gemini Flash-Lite, and escalates flagged tiles as 3-panel
             (Wide Context | Occluder-Culled Macro Paint | Macro Clay 3D) triads to the Boss model.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import trimesh
from PIL import Image, ImageDraw

from . import audit as AU
from . import colorize as C
from . import details as D
from . import semantic_audit as SA
from . import threemf as T3

REPO_ROOT = Path(__file__).resolve().parent.parent
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

MODEL_ALIASES: dict[str, str] = {
    "2.5-flash-lite": "gemini-2.5-flash-lite",
    "3.1-flash-lite": "gemini-3.1-flash-lite",
    "3.5-flash-lite": "gemini-3.5-flash-lite",
    "3.8-flash": "gemini-3.8-flash",
    "4-hydrogen": "gemini-4-hydrogen",
}

# (input, cached_input, output) USD per 1M tokens
MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.01, 0.40),
    "gemini-3.1-flash-lite": (0.25, 0.025, 1.50),
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-4-hydrogen": (1.50, 0.15, 7.50),
}

NEEDS_REVIEW = "NEEDS REVIEW"
NO_JUDGE_NOTE = (
    "No judge ran, so this is not a pass. Look at qa_exterior_8views.png and qa_macro_sheet.png, "
    "render suspect tiles with `qa JOB --verify M2,M6`, and decide each one before handing the job off."
)


def resolve_model(name: str) -> str:
    return MODEL_ALIASES.get(name.strip(), name.strip())


def _load_api_key() -> str:
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                return v
    return ""


def _supports_thinking_level(model: str) -> bool:
    return any(model.startswith(p) for p in ("gemini-3.", "gemini-4"))


def _parse_json(text: str) -> Any:
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.S)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a : b + 1])
        raise


def _img_to_part(img: Image.Image, fmt: str = "JPEG", quality: int = 90) -> dict[str, Any]:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    return {"inlineData": {"mimeType": mime, "data": base64.b64encode(buf.getvalue()).decode("ascii")}}


def _slot_legend_info(
    conf: dict[str, str],
    dom: np.ndarray,
    base: int,
    slot_names: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    max_slot = max(int(dom.max()), base, 1)
    hexes = AU._slot_hexes_from_config(conf, max_slot)
    used = sorted(int(s) for s in np.unique(dom) if s > 0)
    out = []
    for s in used:
        hx = hexes[s - 1] if s - 1 < len(hexes) else "#888888"
        nm = (slot_names or {}).get(s, f"Slot {s}")
        out.append({"slot": s, "hex": hx, "name": nm})
    return out


def _prepend_legend_bar(sheet: Image.Image, legend: list[dict[str, Any]], header: str = "") -> Image.Image:
    bar_h = 42 if header else 32
    out = Image.new("RGB", (sheet.width, sheet.height + bar_h), (242, 242, 242))
    draw = ImageDraw.Draw(out)
    font = D._font(12)
    font_b = D._font(13)
    y0 = 4
    if header:
        draw.text((10, y0), header, fill=(20, 20, 20), font=font_b)
        y0 += 18
    x = 10
    draw.text((x, y0 + 2), "Palette:", fill=(40, 40, 40), font=font)
    x += 58
    for item in legend:
        hx = item["hex"].lstrip("#")
        rgb = tuple(int(hx[i : i + 2], 16) for i in (0, 2, 4)) if len(hx) == 6 else (128, 128, 128)
        draw.rectangle([(x, y0 + 2), (x + 14, y0 + 16)], fill=rgb, outline=(40, 40, 40), width=1)
        label = f"T{item['slot']} {item['name']} ({item['hex']})"
        draw.text((x + 18, y0 + 2), label, fill=(25, 25, 25), font=font)
        x += max(120, len(label) * 7 + 26)
        if x > sheet.width - 120:
            break
    out.paste(sheet, (0, bar_h))
    return out


def _draw_tile_badge(im: Image.Image, badge: str, bg_rgb=(25, 25, 25)) -> Image.Image:
    draw = ImageDraw.Draw(im)
    w = max(32, len(badge) * 8 + 12)
    draw.rectangle([(4, 28), (4 + w, 48)], fill=bg_rgb)
    draw.text((10, 31), badge, fill=(255, 255, 255), font=D._font(12))
    return im


def _render_hotspot_tile(
    mesh: trimesh.Trimesh,
    lut: np.ndarray,
    dom: np.ndarray,
    codes: np.ndarray,
    base: int,
    h: SA.QAHotspot,
    *,
    res: int = 420,
    clay: bool = False,
    badge: str = "",
    title_override: str | None = None,
) -> Image.Image:
    clip_mask = None
    front_only = False
    cam_dist = None
    if h.clip_front_dot is not None:
        clip_mask = SA.build_occluder_clip_mask(mesh, h.center, h.cam_dir, h.span_mm, h.clip_front_dot)
        front_only = True
    else:
        _, cam_dist = AU._pick_clear_cam(mesh, h.center, h.cam_dir)

    src_tag = {
        "occluded_pocket": "OCC-CULLED",
        "contact_zone": "CONTACT",
        "ao_cavity": "AO-CAVITY",
        "seam_hotspot": "SEAM",
        "sculpt_feature": "FEATURE",
    }.get(h.source, h.source.upper())
    pair_str = f"T{h.slot_pair[0]}<->T{h.slot_pair[1]}" if h.slot_pair[0] != h.slot_pair[1] else f"T{h.slot_pair[0]}"
    title = title_override or f"{badge} {src_tag} | {h.view_label} | {pair_str}"
    rad = max(1.8, min(h.span_mm * 0.28, float(np.sqrt(max(h.area_mm2, 1.0)) * 0.65)))
    if h.source == "sculpt_feature":
        rad = 0.0

    # Distinct slate-blue background on culled tiles so stripped occluder cutouts are never
    # mistaken for white filament (T2) by vision models
    bg = (0.76, 0.83, 0.90) if (clip_mask is not None and not clay) else (0.94, 0.94, 0.94)

    im = AU._render_sub_ortho(
        mesh,
        lut,
        dom,
        codes,
        base,
        h.center,
        h.span_mm,
        h.cam_dir,
        res=res,
        bg=bg,
        title=title,
        highlight_center=h.center if rad > 0 else None,
        highlight_radius_mm=rad,
        cam_dist=cam_dist,
        clip_mask=clip_mask,
        front_only=front_only,
        clay=clay,
    )
    if badge:
        _draw_tile_badge(im, badge, bg_rgb=(170, 20, 120) if h.clip_front_dot is not None else (25, 25, 25))
    return im


def build_qa_sheets(
    mesh: trimesh.Trimesh,
    lut: np.ndarray,
    dom: np.ndarray,
    codes: np.ndarray,
    base: int,
    legend: list[dict[str, Any]],
    hotspots: list[SA.QAHotspot],
    out_dir: Path,
    *,
    ext_res: int = 380,
    macro_res: int = 420,
) -> dict[str, Any]:
    """Render both `qa_exterior_8views.png` (360° exterior sweep) and `qa_macro_sheet.png`
    (up to 16 occluder-culled / contact / AO / feature macro tiles)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = mesh.bounds
    ctr_all = 0.5 * (lo + hi)
    span_all = float(np.max(hi - lo) * 1.12)

    ext_specs = [
        ("E1", "Front", np.array([0.0, -1.0, 0.06])),
        ("E2", "Front-Left 45", np.array([-0.707, -0.707, 0.06])),
        ("E3", "Left", np.array([-1.0, 0.0, 0.06])),
        ("E4", "Back", np.array([0.0, 1.0, 0.06])),
        ("E5", "Right", np.array([1.0, 0.0, 0.06])),
        ("E6", "Front-Right 45", np.array([0.707, -0.707, 0.06])),
        ("E7", "Top", np.array([0.0, -0.15, 1.0])),
        ("E8", "Bottom (Underside)", np.array([0.0, -0.15, -1.0])),
    ]
    ext_imgs = []
    ext_meta: dict[str, dict[str, Any]] = {}
    for tid, lbl, cdir in ext_specs:
        im = AU._render_sub_ortho(mesh, lut, dom, codes, base, ctr_all, span_all, cdir, res=ext_res, title=f"{tid} {lbl}")
        _draw_tile_badge(im, tid, bg_rgb=(20, 75, 140))
        ext_imgs.append(im)
        ext_meta[tid] = {"tile_id": tid, "label": lbl, "cam_dir": cdir.tolist()}

    ext_sheet = _prepend_legend_bar(
        AU._grid_sheet(ext_imgs, cols=4),
        legend,
        header="EXTERIOR 8-VIEW SWEEP (E1-E8) — Inspect full body for obvious bleeds or missed areas",
    )
    ext_path = out_dir / "qa_exterior_8views.png"
    ext_sheet.save(ext_path)

    macro_path: Path | None = None
    macro_sheet: Image.Image | None = None
    macro_meta: dict[str, SA.QAHotspot] = {}
    if hotspots:
        macro_imgs = []
        for i, h in enumerate(hotspots, 1):
            tid = f"M{i}"
            im = _render_hotspot_tile(mesh, lut, dom, codes, base, h, res=macro_res, clay=False, badge=tid)
            macro_imgs.append(im)
            macro_meta[tid] = h
        cols = min(4, len(macro_imgs))
        macro_sheet = _prepend_legend_bar(
            AU._grid_sheet(macro_imgs, cols=cols),
            legend,
            header="OCCLUDER-CULLED & CONTACT MACRO SHEET (M1-M16) — Pink badge = foreground prop stripped",
        )
        macro_path = out_dir / "qa_macro_sheet.png"
        macro_sheet.save(macro_path)

    return {
        "ext_path": ext_path,
        "ext_sheet": ext_sheet,
        "ext_meta": ext_meta,
        "macro_path": macro_path,
        "macro_sheet": macro_sheet,
        "macro_meta": macro_meta,
    }


def render_verify_triad(
    mesh: trimesh.Trimesh,
    lut: np.ndarray,
    dom: np.ndarray,
    codes: np.ndarray,
    base: int,
    tile_id: str,
    hotspot: SA.QAHotspot | None,
    ext_cam_dir: np.ndarray | None = None,
    *,
    res: int = 380,
) -> Image.Image:
    """Render a 3-panel verification strip for the Boss judge:
      [Wide Context with Pin] | [Macro Paint (occluder-culled if occluded)] | [Macro Clay 3D]
    """
    lo, hi = mesh.bounds
    ctr_all = 0.5 * (lo + hi)
    span_all = float(np.max(hi - lo) * 1.12)

    if hotspot is not None:
        wide_span = min(span_all, max(hotspot.span_mm * 2.6, float(hi[2] - lo[2]) * 0.55))
        p_wide = AU._render_sub_ortho(
            mesh,
            lut,
            dom,
            codes,
            base,
            hotspot.center,
            wide_span,
            hotspot.cam_dir,
            res=res,
            title=f"{tile_id} WIDE CONTEXT",
            highlight_center=hotspot.center,
            highlight_radius_mm=hotspot.span_mm * 0.45,
        )
        p_paint = _render_hotspot_tile(
            mesh, lut, dom, codes, base, hotspot, res=res, clay=False, badge=tile_id,
            title_override=f"{tile_id} MACRO PAINT" + (" (OCCLUDER CULLED)" if hotspot.clip_front_dot is not None else ""),
        )
        p_clay = _render_hotspot_tile(
            mesh, lut, dom, codes, base, hotspot, res=res, clay=True, badge=tile_id,
            title_override=f"{tile_id} MACRO CLAY 3D (NO PAINT)",
        )
        return AU._grid_sheet([p_wide, p_paint, p_clay], cols=3)

    # Exterior tile verification: [Exterior Paint] | [Exterior Clay 3D]
    cdir = ext_cam_dir if ext_cam_dir is not None else np.array([0.0, -1.0, 0.06])
    p_paint = AU._render_sub_ortho(
        mesh, lut, dom, codes, base, ctr_all, span_all, cdir, res=res, title=f"{tile_id} EXTERIOR PAINT"
    )
    p_clay = AU._render_sub_ortho(
        mesh, lut, dom, codes, base, ctr_all, span_all, cdir, res=res, title=f"{tile_id} EXTERIOR CLAY 3D", clay=True
    )
    _draw_tile_badge(p_paint, tile_id, bg_rgb=(20, 75, 140))
    _draw_tile_badge(p_clay, tile_id, bg_rgb=(20, 75, 140))
    return AU._grid_sheet([p_paint, p_clay], cols=2)


class _VLMClient:
    def __init__(self, api_key: str, timeout_s: float = 150.0):
        self.api_key = api_key
        self.client = httpx.AsyncClient(timeout=timeout_s)
        self.cost_usd = 0.0
        self.calls = 0
        self.tokens = {"input": 0, "cached": 0, "output": 0, "thoughts": 0}
        self.by_model: dict[str, dict[str, float]] = {}

    async def close(self) -> None:
        await self.client.aclose()

    def _record_usage(self, model: str, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        pt = int(usage.get("promptTokenCount", 0) or 0)
        ct = int(usage.get("cachedContentTokenCount", 0) or 0)
        ot = int(usage.get("candidatesTokenCount", 0) or 0)
        tt = int(usage.get("thoughtsTokenCount", 0) or 0)
        bin_t = max(0, pt - ct)
        p_in, p_c, p_out = MODEL_PRICING.get(model, (0.30, 0.03, 2.50))
        cost = (bin_t * p_in + ct * p_c + (ot + tt) * p_out) / 1_000_000.0
        self.cost_usd += cost
        self.calls += 1
        self.tokens["input"] += bin_t
        self.tokens["cached"] += ct
        self.tokens["output"] += ot
        self.tokens["thoughts"] += tt
        st = self.by_model.setdefault(model, {"calls": 0, "input": 0, "cached": 0, "output": 0, "thoughts": 0, "cost_usd": 0.0})
        st["calls"] += 1
        st["input"] += bin_t
        st["cached"] += ct
        st["output"] += ot
        st["thoughts"] += tt
        st["cost_usd"] += cost

    async def generate_json(
        self,
        model: str,
        parts: list[dict[str, Any]],
        system_instruction: str,
        *,
        max_output_tokens: int = 8192,
        temperature: float = 0.1,
        thinking_level: str | None = None,
    ) -> dict[str, Any]:
        url = f"{API_BASE}/models/{model}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        }
        if thinking_level and _supports_thinking_level(model):
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}

        body = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }

        last_err = ""
        for attempt in range(4):
            try:
                r = await self.client.post(url, params={"key": self.api_key}, json=body)
            except httpx.HTTPError as e:
                last_err = str(e)
                await asyncio.sleep(1.5 * (2**attempt))
                continue

            if r.status_code == 200:
                data = r.json()
                usage = data.get("usageMetadata", {})
                self._record_usage(model, usage)
                cands = data.get("candidates") or []
                if not cands:
                    raise RuntimeError(f"Empty candidates from {model}")
                finish = cands[0].get("finishReason", "")
                cparts = cands[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in cparts if not p.get("thought"))
                if finish == "MAX_TOKENS" and gen_cfg["maxOutputTokens"] < 32768:
                    gen_cfg["maxOutputTokens"] = min(32768, gen_cfg["maxOutputTokens"] * 2)
                    continue
                return _parse_json(text)

            last_err = f"HTTP {r.status_code}: {r.text[:260]}"
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(15.0, 1.5 * (2**attempt)))
                continue
            if r.status_code == 400 and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                continue
            raise RuntimeError(f"Gemini error ({model}): {last_err}")

        raise RuntimeError(f"Gemini failed ({model}): {last_err}")


TIER1_SYSTEM = """\
You are a strict multimodal Paint-QA screener for multicolor 3D-printed figurines (PrusaSlicer
3MF renders). You are inspecting a contact sheet of labeled tiles with the loaded filament color
palette shown at the top.

Flag a tile as "suspect" ONLY if you see an actual paint defect:
- Color bleed across anatomical/garment/prop boundaries (e.g., black shirt bleeding onto a peach
  forearm, green prop/stem bleeding onto peach fingers/knuckles, dark sleeve bleeding onto a green
  staff, hair bleeding onto skin).
- Large jagged blotches, ragged spillovers, or missed/unpainted patches inside tucked cavities.
- Miscolored, missing, or smudged sculpted details (eyes, brows, lips, logos, text).

Do NOT flag as suspect:
- Normal Lambertian lighting/shading gradients on curved surfaces.
- Clean, intentional transitions between body parts/garments/eyes/pupils.
- Tiny harmless 1-2 pixel rendering aliases.
- Note: Tiles with a pink badge have foreground occluders intentionally cut away so you can see
  hidden pockets behind them; light slate-blue background or clean cut edges of the stripped prop
  are empty space, NEVER white paint or defects.

Return ONLY valid JSON:
{
  "tiles": [
    {
      "tile_id": "M1",
      "status": "clean" | "suspect",
      "severity": "none" | "low" | "medium" | "high",
      "defect_type": "none" | "occluded_bleed" | "contact_bleed" | "missed_pocket" | "detail_error" | "frayed_seam",
      "reason": "1 concise sentence citing specific colors and body parts (empty if clean)"
    }
  ]
}
"""

TIER2_BOSS_SYSTEM = """\
You are the final Paint-QA Boss Judge for multicolor 3D-printed figurines.
A cheaper screener flagged the attached tiles as potential paint defects. For each flagged tile,
you are shown a verification strip comparing:
  - WIDE CONTEXT (where on the model this spot is)
  - MACRO PAINT (actual filament colors, with foreground occluders stripped on OCCLUDER CULLED views)
  - MACRO CLAY 3D (identical lighting & geometry with NO paint — neutral gray)

USE THE CLAY 3D PANEL TO BE 100% SURE:
- If a dark area appears in MACRO PAINT but the exact same spot is smooth/bright in MACRO CLAY 3D,
  it is REAL DARK PAINT (e.g., a black bleed on skin or a prop), NOT a shadow!
- If a color transition cuts jaggedly across a smooth cylinder/limb in MACRO CLAY 3D (like a
  forearm or fingers) instead of following a real sculpted seam, it is a CONFIRMED_DEFECT!
- If the color cleanly follows a real sculpted seam, eye, pupil, sleeve cuff, or collar shown in
  MACRO CLAY 3D, or is merely shading/cutaway clipping, reject it as FALSE_POSITIVE.

Return ONLY valid JSON:
{
  "overall_verdict": "PASS" | "FAIL",
  "summary": "2-sentence engineering verdict on paint readiness",
  "verdicts": [
    {
      "tile_id": "M1",
      "verdict": "CONFIRMED_DEFECT" | "FALSE_POSITIVE",
      "severity": "low" | "medium" | "high",
      "confidence": 0.95,
      "what_is_wrong": "Exact description citing filament colors and sculpted part (e.g., black shirt bleed across tan forearm)",
      "suggested_fix": "Concrete surgical paint fix (e.g., repaint tan forearm faces behind staff to T3 Peach, snap crease)"
    }
  ]
}
"""


async def _run_vlm_gate_async(
    mesh: trimesh.Trimesh,
    lut: np.ndarray,
    dom: np.ndarray,
    codes: np.ndarray,
    base: int,
    legend: list[dict[str, Any]],
    sheets: dict[str, Any],
    out_dir: Path,
    *,
    worker_model: str,
    boss_model: str,
    hand_painted: np.ndarray | None = None,
    max_escalate: int = 8,
) -> dict[str, Any]:
    api_key = _load_api_key()
    if not api_key:
        return {
            "enabled": False,
            "skipped_reason": "No GEMINI_API_KEY / GOOGLE_API_KEY in environment or .env",
            "tier1_suspects": [],
            "confirmed_defects": [],
            "false_positives": [],
            "cost_usd": 0.0,
        }

    client = _VLMClient(api_key)
    try:
        palette_txt = ", ".join(f"T{x['slot']} {x['name']} ({x['hex']})" for x in legend)
        t1_tasks = []

        # Tier 1a: Exterior 8-view sheet
        t1_tasks.append(
            client.generate_json(
                worker_model,
                [
                    {"text": f"Loaded filament palette: {palette_txt}\nInspect exterior tiles E1..E8 for obvious paint defects."},
                    _img_to_part(sheets["ext_sheet"], fmt="JPEG", quality=90),
                ],
                TIER1_SYSTEM,
                max_output_tokens=4096,
                thinking_level="low",
            )
        )

        # Tier 1b: Macro sheet (if any tiles)
        if sheets.get("macro_sheet") is not None:
            m_desc = "\n".join(
                f"- {tid}: {h.detail} (view={h.view_label}, culled={h.clip_front_dot is not None})"
                for tid, h in sheets["macro_meta"].items()
            )
            t1_tasks.append(
                client.generate_json(
                    worker_model,
                    [
                        {
                            "text": (
                                f"Loaded filament palette: {palette_txt}\n"
                                f"Macro tile metadata:\n{m_desc}\n"
                                "Inspect EVERY tile M1..M16 carefully for bleeds, blotches, or missed spots."
                            )
                        },
                        _img_to_part(sheets["macro_sheet"], fmt="JPEG", quality=92),
                    ],
                    TIER1_SYSTEM,
                    max_output_tokens=6144,
                    thinking_level="low",
                )
            )

        t1_results = await asyncio.gather(*t1_tasks)
        all_t1_tiles: list[dict[str, Any]] = []
        for res in t1_results:
            all_t1_tiles.extend(res.get("tiles") or [])

        # Filter out hand-painted exemptions (>= 80% of hotspot faces are user-painted)
        hand_set = np.zeros(len(dom), dtype=bool)
        if hand_painted is not None and len(hand_painted):
            hand_set[hand_painted] = True

        suspects: list[dict[str, Any]] = []
        exempted: list[str] = []
        sev_rank = {"high": 3, "medium": 2, "low": 1, "none": 0}
        for t in all_t1_tiles:
            if str(t.get("status", "")).lower() != "suspect":
                continue
            tid = str(t.get("tile_id", "")).strip()
            h = sheets["macro_meta"].get(tid)
            if h is not None and h.faces is not None and len(h.faces) and hand_set.any():
                if float(hand_set[h.faces].mean()) >= 0.80:
                    exempted.append(tid)
                    continue
            suspects.append(t)

        # Prioritize macro tiles + high severity for Boss verification
        suspects.sort(
            key=lambda x: (
                1 if str(x.get("tile_id", "")).startswith("M") else 0,
                sev_rank.get(str(x.get("severity", "low")).lower(), 1),
            ),
            reverse=True,
        )
        escalated = suspects[:max_escalate]

        if not escalated:
            return {
                "enabled": True,
                "worker_model": worker_model,
                "boss_model": boss_model,
                "overall_verdict": "PASS",
                "summary": "Tier 1 Flash-Lite screening found zero suspect tiles; Boss escalation skipped.",
                "tier1_tiles": all_t1_tiles,
                "tier1_suspects": [],
                "hand_painted_exempt": exempted,
                "confirmed_defects": [],
                "false_positives": [],
                "verify_sheet": None,
                "cost_usd": round(client.cost_usd, 6),
                "tokens": client.tokens,
                "by_model": client.by_model,
            }

        # Render 3-panel verification triads (Wide | Paint | Clay) for every escalated tile
        triads: list[Image.Image] = []
        triad_parts: list[dict[str, Any]] = [
            {
                "text": (
                    f"Loaded filament palette: {palette_txt}\n"
                    f"The Tier-1 screener flagged {len(escalated)} tile(s). "
                    "Inspect each verification strip (Wide Context | Macro Paint | Macro Clay 3D) "
                    "and deliver final CONFIRMED_DEFECT vs FALSE_POSITIVE verdicts."
                )
            }
        ]
        for s in escalated:
            tid = str(s["tile_id"])
            h = sheets["macro_meta"].get(tid)
            ext_info = sheets["ext_meta"].get(tid)
            ext_dir = np.array(ext_info["cam_dir"]) if ext_info else None
            triad = render_verify_triad(mesh, lut, dom, codes, base, tid, h, ext_cam_dir=ext_dir, res=380)
            triads.append(triad)
            meta_txt = (
                f"Tile {tid} | Tier-1 flag ({s.get('severity')}, {s.get('defect_type')}): {s.get('reason')}"
                + (f" | 3D center={h.to_dict()['center_mm']}, source={h.source}" if h else " | Exterior view")
            )
            triad_parts.append({"text": meta_txt})
            triad_parts.append(_img_to_part(triad, fmt="JPEG", quality=92))

        # Save stacked verification sheet for the user to inspect
        max_w = max(im.width for im in triads)
        tot_h = sum(im.height for im in triads)
        stacked = Image.new("RGB", (max_w, tot_h), (235, 235, 235))
        y = 0
        for im in triads:
            stacked.paste(im, (0, y))
            y += im.height
        verify_sheet = _prepend_legend_bar(
            stacked, legend, header="TIER-2 BOSS VERIFICATION STRIPS (Wide Context | Macro Paint | Macro Clay 3D)"
        )
        verify_path = out_dir / "qa_verify_sheet.png"
        verify_sheet.save(verify_path)

        boss_res = await client.generate_json(
            boss_model,
            triad_parts,
            TIER2_BOSS_SYSTEM,
            max_output_tokens=16384,
            temperature=0.1,
            thinking_level="medium",
        )

        confirmed: list[dict[str, Any]] = []
        false_pos: list[dict[str, Any]] = []
        for v in boss_res.get("verdicts") or []:
            tid = str(v.get("tile_id", "")).strip()
            h = sheets["macro_meta"].get(tid)
            entry = dict(v)
            if h is not None:
                entry["center_mm"] = h.to_dict()["center_mm"]
                entry["source"] = h.source
                entry["view_label"] = h.view_label
                entry["slot_pair"] = list(h.slot_pair)
            if str(v.get("verdict", "")).upper() == "CONFIRMED_DEFECT":
                confirmed.append(entry)
            else:
                false_pos.append(entry)

        return {
            "enabled": True,
            "worker_model": worker_model,
            "boss_model": boss_model,
            "overall_verdict": "FAIL" if confirmed else "PASS",
            "summary": boss_res.get("summary", ""),
            "tier1_tiles": all_t1_tiles,
            "tier1_suspects": suspects,
            "hand_painted_exempt": exempted,
            "confirmed_defects": confirmed,
            "false_positives": false_pos,
            "verify_sheet": str(verify_path),
            "cost_usd": round(client.cost_usd, 6),
            "tokens": client.tokens,
            "by_model": client.by_model,
        }
    finally:
        await client.close()


def _write_qa_markdown(report: dict[str, Any], out_path: Path) -> None:
    vlm = report.get("vlm") or {}
    confirmed = vlm.get("confirmed_defects") or []
    badge = report["verdict"]
    lines = [
        f"# Paint-QA Gate Report — **{badge}**",
        "",
        f"- **Source:** `{report['source']}`",
        f"- **Generated:** {report['generated_at']}",
        f"- **Mesh:** {report['mesh']['n_faces']:,} faces, height {report['mesh']['height_mm']} mm",
        f"- **Wall Time:** {report['timing_s']['total']:.1f}s "
        f"(Stage 1: {report['timing_s']['stage1']:.1f}s, Stage 2: {report['timing_s']['stage2']:.1f}s, "
        f"Render: {report['timing_s']['render']:.1f}s, VLM: {report['timing_s']['vlm']:.1f}s)",
    ]
    if vlm.get("enabled"):
        lines.append(
            f"- **VLM Gate:** `{vlm.get('worker_model')}` -> `{vlm.get('boss_model')}` | "
            f"**Cost:** `${vlm.get('cost_usd', 0.0):.4f}` | "
            f"Tier-1 suspects: {len(vlm.get('tier1_suspects') or [])} -> "
            f"Boss confirmed: **{len(confirmed)}**, false positives fired: {len(vlm.get('false_positives') or [])}"
        )
    else:
        lines.append(f"- **VLM Gate:** skipped ({vlm.get('skipped_reason', 'disabled')})")

    lines.extend(["", "## Summary", "", vlm.get("summary") or NO_JUDGE_NOTE, ""])

    if confirmed:
        lines.append("## Confirmed Paint Defects")
        lines.append("")
        lines.append("| Tile | Severity | Location (mm) | Source | What Is Wrong | Suggested Fix |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for d in confirmed:
            loc = d.get("center_mm", "exterior")
            lines.append(
                f"| `{d.get('tile_id')}` | **{d.get('severity', '?')}** | `{loc}` | "
                f"{d.get('source', 'exterior')} | {str(d.get('what_is_wrong', '')).replace('|', '/')} | "
                f"{str(d.get('suggested_fix', '')).replace('|', '/')} |"
            )
        lines.append("")

    if vlm.get("false_positives"):
        lines.append("## Fired False Positives (Boss Cleared)")
        lines.append("")
        for fp in vlm["false_positives"]:
            lines.append(f"- `{fp.get('tile_id')}`: {fp.get('what_is_wrong', '')}")
        lines.append("")

    lines.append("## Stage 2 Mined Macro Tiles")
    lines.append("")
    lines.append("| Tile | Source | View | Slots | Culled | Center (mm) | Detail |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for h in report["macro_tiles"]:
        sp = f"T{h['slot_pair'][0]}<->T{h['slot_pair'][1]}" if h["slot_pair"][0] != h["slot_pair"][1] else f"T{h['slot_pair'][0]}"
        lines.append(
            f"| `M{h['rank']}` | {h['source']} | {h['view_label']} | {sp} | "
            f"{'yes' if h['occluder_culled'] else 'no'} | `{h['center_mm']}` | {h['detail']} |"
        )
    lines.append("")
    lines.append("## Output Files")
    lines.append("")
    for k, v in report["files"].items():
        if v:
            lines.append(f"- **{k}:** `{v}`")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def qa_3mf(
    src_3mf: Path,
    out_dir: Path,
    *,
    slot_names: dict[int, str] | None = None,
    feature_faces: dict[str, np.ndarray] | None = None,
    hand_painted: np.ndarray | None = None,
    max_tiles: int = 16,
    peel_res: int = 180,
    no_vlm: bool = False,
    worker_model: str = "gemini-3.5-flash-lite",
    boss_model: str = "gemini-4-hydrogen",
    max_escalate: int = 8,
) -> dict[str, Any]:
    """Run the full 3-Stage Paint-QA Gate on a painted `.3mf` file."""
    t_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    pr = T3.read_project(src_3mf)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    codes = pr["codes"]
    base = pr["base"]
    dom = AU._dominant_slots(codes, base)
    max_slot = max(int(dom.max()), base, 1)

    hexes = AU._slot_hexes_from_config(pr["config"], max_slot)
    lut = np.zeros((max_slot + 1, 3), dtype=np.float32)
    for i, hx in enumerate(hexes, 1):
        lut[i] = C.hex_to_srgb(hx)
    legend = _slot_legend_info(pr["config"], dom, base, slot_names=slot_names)

    # Stage 1: Existing geometric hotspot scan
    t1 = time.monotonic()
    s1_hotspots, s1_summary = AU.find_paint_hotspots(mesh, codes, base, top_k=10)
    dt_s1 = time.monotonic() - t1

    # Stage 2: Depth-peeled occlusion, contact-zone, AO cavity, and sculpted feature mining
    t2 = time.monotonic()
    qa_hotspots, s2_stats = SA.mine_qa_candidates(
        mesh,
        codes,
        base,
        stage1_hotspots=s1_hotspots,
        feature_faces=feature_faces,
        max_tiles=max_tiles,
        peel_res=peel_res,
    )
    dt_s2 = time.monotonic() - t2

    # Stage 3a: Render exterior 8-view sweep + occluder-culled macro sheet
    tr = time.monotonic()
    sheets = build_qa_sheets(mesh, lut, dom, codes, base, legend, qa_hotspots, out_dir)
    dt_ren = time.monotonic() - tr

    # Stage 3b: Two-tier Gemini VLM gate
    tv = time.monotonic()
    if no_vlm:
        vlm_res = {
            "enabled": False,
            "skipped_reason": "--no-vlm requested",
            "tier1_suspects": [],
            "confirmed_defects": [],
            "false_positives": [],
            "cost_usd": 0.0,
        }
    else:
        vlm_res = asyncio.run(
            _run_vlm_gate_async(
                mesh,
                lut,
                dom,
                codes,
                base,
                legend,
                sheets,
                out_dir,
                worker_model=resolve_model(worker_model),
                boss_model=resolve_model(boss_model),
                hand_painted=hand_painted,
                max_escalate=max_escalate,
            )
        )
    dt_vlm = time.monotonic() - tv
    dt_tot = time.monotonic() - t_start

    confirmed = vlm_res.get("confirmed_defects") or []
    # Without a judge (--no-vlm, or no API key) nothing looked at the sheets: the run is not a pass.
    verdict = "FAIL" if confirmed else ("PASS" if vlm_res.get("enabled") else NEEDS_REVIEW)
    passed = None if verdict == NEEDS_REVIEW else verdict == "PASS"

    report = {
        "source": str(src_3mf),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "verdict": verdict,
        "passed": passed,
        "mesh": {
            "n_faces": int(len(mesh.faces)),
            "height_mm": round(float(mesh.bounds[1, 2] - mesh.bounds[0, 2]), 2),
        },
        "palette": legend,
        "timing_s": {
            "stage1": round(dt_s1, 2),
            "stage2": round(dt_s2, 2),
            "render": round(dt_ren, 2),
            "vlm": round(dt_vlm, 2),
            "total": round(dt_tot, 2),
        },
        "stage1_summary": s1_summary,
        "stage2_stats": s2_stats,
        "macro_tiles": [h.to_dict() for h in qa_hotspots],
        "vlm": vlm_res,
        "files": {
            "exterior_8views": str(sheets["ext_path"]),
            "macro_sheet": str(sheets["macro_path"]) if sheets["macro_path"] else None,
            "verify_sheet": vlm_res.get("verify_sheet"),
            "qa_report_json": str(out_dir / "qa_report.json"),
            "qa_report_md": str(out_dir / "QA_REPORT.md"),
        },
    }
    (out_dir / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_qa_markdown(report, out_dir / "QA_REPORT.md")
    return report


def render_verify_tiles_offline(
    src_3mf: Path,
    out_dir: Path,
    tile_ids: list[str],
    *,
    slot_names: dict[int, str] | None = None,
    res: int = 380,
) -> Path:
    """Render 3-panel (Wide Context | Macro Paint | Macro Clay 3D) verification strips
    completely offline ($0 API) for specific tiles (e.g. ['M2', 'M6', 'M7'] or ['all']).

    Reuses saved hotspot camera specs from `out_dir/qa_report.json` when available so
    Claude Code / Antigravity / any vision agent can double-check suspect tiles in ~1-2s.
    """
    rpt_path = out_dir / "qa_report.json"
    need_refresh = not rpt_path.exists()
    if not need_refresh:
        try:
            _prev = json.loads(rpt_path.read_text(encoding="utf-8"))
            if any(h.get("occluder_culled") and h.get("clip_front_dot") is None for h in (_prev.get("macro_tiles") or [])):
                need_refresh = True
        except Exception:
            need_refresh = True
    if need_refresh:
        qa_3mf(src_3mf, out_dir, slot_names=slot_names, no_vlm=True)

    rpt = json.loads(rpt_path.read_text(encoding="utf-8"))
    pr = T3.read_project(src_3mf)
    mesh = trimesh.Trimesh(pr["vertices"], pr["faces"], process=False)
    codes = pr["codes"]
    base = pr["base"]
    dom = AU._dominant_slots(codes, base)
    max_slot = max(int(dom.max()), base, 1)
    hexes = AU._slot_hexes_from_config(pr["config"], max_slot)
    lut = np.zeros((max_slot + 1, 3), dtype=np.float32)
    for i, hx in enumerate(hexes, 1):
        lut[i] = C.hex_to_srgb(hx)
    legend = rpt.get("palette") or _slot_legend_info(pr["config"], dom, base, slot_names=slot_names)

    macro_map: dict[str, SA.QAHotspot] = {}
    for h in rpt.get("macro_tiles") or []:
        tid = f"M{h['rank']}"
        macro_map[tid] = SA.QAHotspot(
            rank=int(h["rank"]),
            source=str(h["source"]),
            score=float(h["score"]),
            area_mm2=float(h["area_mm2"]),
            center=np.array(h["center_mm"], dtype=np.float64),
            normal=np.array(h["normal"], dtype=np.float64),
            cam_dir=np.array(h["cam_dir"], dtype=np.float64),
            span_mm=float(h["span_mm"]),
            view_label=str(h["view_label"]),
            slot_pair=(int(h["slot_pair"][0]), int(h["slot_pair"][1])),
            detail=str(h["detail"]),
            clip_front_dot=float(h["clip_front_dot"]) if h.get("clip_front_dot") is not None else None,
        )

    ext_dirs = {
        "E1": np.array([0.0, -1.0, 0.06]),
        "E2": np.array([-0.707, -0.707, 0.06]),
        "E3": np.array([-1.0, 0.0, 0.06]),
        "E4": np.array([0.0, 1.0, 0.06]),
        "E5": np.array([1.0, 0.0, 0.06]),
        "E6": np.array([0.707, -0.707, 0.06]),
        "E7": np.array([0.0, -0.15, 1.0]),
        "E8": np.array([0.0, -0.15, -1.0]),
    }

    want = [t.strip().upper() for t in tile_ids if t.strip()]
    if want == ["ALL"]:
        want = list(macro_map.keys())
    if not want:
        raise ValueError("No tile IDs provided to --verify")

    triads: list[Image.Image] = []
    matched: list[str] = []
    for tid in want:
        if tid in macro_map:
            triads.append(render_verify_triad(mesh, lut, dom, codes, base, tid, macro_map[tid], res=res))
            matched.append(tid)
        elif tid in ext_dirs:
            triads.append(render_verify_triad(mesh, lut, dom, codes, base, tid, None, ext_cam_dir=ext_dirs[tid], res=res))
            matched.append(tid)
    if not triads:
        raise ValueError(f"None of {want} matched available tiles ({list(macro_map.keys()) + list(ext_dirs.keys())})")

    max_w = max(im.width for im in triads)
    tot_h = sum(im.height for im in triads)
    stacked = Image.new("RGB", (max_w, tot_h), (235, 235, 235))
    y = 0
    for im in triads:
        stacked.paste(im, (0, y))
        y += im.height

    sheet = _prepend_legend_bar(
        stacked,
        legend,
        header=f"OFFLINE VERIFICATION STRIPS ({', '.join(matched)}) — Wide Context | Macro Paint | Macro Clay 3D",
    )
    out_path = out_dir / "qa_verify_sheet.png"
    sheet.save(out_path)
    return out_path

