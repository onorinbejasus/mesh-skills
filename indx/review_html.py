"""Interactive offline HTML dashboard (`REVIEW.html` / `CUT.html`) for print review and spool swaps.

Generates a single self-contained HTML page (no external CDNs) for any `prepare`, `settings`, `cut`,
or custom stage job folder:
- Live spool-swap diff comparing the job's embedded T1..TN layout against `config/printers/*.yaml`,
  with interactive checkboxes persisted in `localStorage` per job.
- Hero metrics strip (time, grams, tool changes, nozzle/layer height, check status).
- Interactive drag/touch before-and-after image comparison slider (comparing against a prior job or
  explicit image pair).
- Inline SVG 10 mm Z-band tool-change chart when G-code layer metrics are provided.
- Cut/multi-plate tables, check violations, settings diffs, sculpted-feature summary, and lightbox gallery.
"""
from __future__ import annotations

import base64
import html
import json
import os
import re
from pathlib import Path

import numpy as np
import yaml
from skimage.color import rgb2lab

from . import userpaint as UP

ROOT = Path(__file__).resolve().parent.parent


def _hex_to_rgb01(hx: str) -> tuple[float, float, float]:
    h = (hx or "").strip().strip('"').lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
        except ValueError:
            pass
    return (0.5, 0.5, 0.5)


def _hex_delta_e(hx_a: str, hx_b: str) -> float:
    """Quick CIE76 Lab distance between two #RRGGBB colors (sufficient for spool swap detection)."""
    a = rgb2lab(np.array([[list(_hex_to_rgb01(hx_a))]]))[0, 0]
    b = rgb2lab(np.array([[list(_hex_to_rgb01(hx_b))]]))[0, 0]
    return float(np.linalg.norm(a - b))


def _norm_hex(hx: str) -> str:
    h = (hx or "").strip().strip('"').upper()
    return h if re.match(r"^#[0-9A-F]{6}$", h) else "#888888"


def _find_printer_yaml(printer_hint: str | None, n_slots: int, root: Path = ROOT) -> tuple[str, dict] | tuple[None, None]:
    """Load the matching live printer inventory YAML (`config/printers/*.yaml`)."""
    pdir = root / "config" / "printers"
    if not pdir.exists():
        return None, None
    if printer_hint:
        p = Path(printer_hint)
        if not p.is_file():
            p = pdir / (printer_hint if printer_hint.endswith(".yaml") else f"{printer_hint}.yaml")
        if p.is_file():
            return p.stem, yaml.safe_load(p.read_text())
    # Auto-detect by preset name or slot count.
    candidates = sorted(pdir.glob("*.yaml"))
    hint_lo = (printer_hint or "").lower()
    for c in candidates:
        data = yaml.safe_load(c.read_text()) or {}
        p_info = data.get("printer") or {}
        preset = str(p_info.get("preset", "")).lower()
        phys = str(p_info.get("physical_printer", "")).lower()
        slots = data.get("slots") or {}
        if hint_lo and (hint_lo in preset or hint_lo == phys or hint_lo == c.stem.lower()):
            return c.stem, data
        if n_slots and len(slots) == n_slots:
            return c.stem, data
    return None, None


def _extract_job_slots(job_dir: Path, report: dict, cfg: dict[str, str]) -> list[dict]:
    """Build ordered per-slot specs [{slot, name, color, preset, grams, surface_share}] for a job."""
    by_slot: dict[int, dict] = {}
    gps = (report.get("slice") or {}).get("grams_per_slot") or []

    # 1. Start from embedded PrusaSlicer config (covers all slots including unused ones & settings/stage jobs).
    if "filament_colour" in cfg:
        cols, _ = UP._split_per_slot(cfg["filament_colour"])
        presets, _ = UP._split_per_slot(cfg.get("filament_settings_id", "")) if "filament_settings_id" in cfg else ([], ";")
        for i, col in enumerate(cols):
            sl = i + 1
            pr = UP._norm_preset_id(presets[i].strip('"')) if i < len(presets) else ""
            g = float(gps[i]) if i < len(gps) and gps[i] is not None else None
            by_slot[sl] = {
                "slot": sl,
                "name": pr or f"Tool {sl}",
                "color": _norm_hex(col),
                "preset": pr,
                "grams": g,
                "surface_share": None,
            }

    # 2. Enrich with report.json `slots_used` (gives human filament names & surface_share).
    for s in report.get("slots_used") or []:
        sl = int(s["slot"])
        cur = by_slot.get(sl, {"slot": sl})
        cur["name"] = s.get("name") or cur.get("name") or f"Tool {sl}"
        cur["color"] = _norm_hex(s.get("color") or cur.get("color") or "#888888")
        cur["preset"] = s.get("preset") or cur.get("preset") or ""
        if s.get("grams") is not None:
            cur["grams"] = float(s["grams"])
        elif sl - 1 < len(gps) and gps[sl - 1] is not None:
            cur["grams"] = float(gps[sl - 1])
        cur["surface_share"] = s.get("surface_share")
        by_slot[sl] = cur

    return [by_slot[k] for k in sorted(by_slot)]


def diff_spools(job_slots: list[dict], loaded_yaml: dict | None, delta_e_tol: float = 10.0) -> list[dict]:
    """Compare required job slots against the printer's currently loaded spools YAML.

    Each returned row carries status: 'READY', 'SWAP', 'UNUSED', or 'UNKNOWN' (when no printer YAML exists).
    """
    loaded_slots = (loaded_yaml or {}).get("slots") or {}
    rows = []
    for js in job_slots:
        sl = int(js["slot"])
        grams = js.get("grams")
        used = True if grams is None else (grams > 0.01)
        cur = loaded_slots.get(sl) or loaded_slots.get(str(sl))
        row = dict(js)
        row["used"] = used
        if not cur:
            row["loaded"] = None
            row["status"] = "UNUSED" if not used else "UNKNOWN"
            row["reason"] = "0 g used" if not used else "no loaded printer config"
            row["delta_e"] = None
            rows.append(row)
            continue

        cur_color = _norm_hex(cur.get("color", "#888888"))
        cur_name = str(cur.get("name", f"T{sl}"))
        cur_preset = str(cur.get("preset", ""))
        de = round(_hex_delta_e(js["color"], cur_color), 1)
        row["loaded"] = {"name": cur_name, "color": cur_color, "preset": cur_preset}
        row["delta_e"] = de

        if not used:
            row["status"] = "UNUSED"
            row["reason"] = "0 g in this print"
        else:
            color_match = de <= delta_e_tol
            preset_norm = UP._norm_preset_id(js.get("preset", ""))
            preset_match = (not preset_norm) or (not cur_preset) or (preset_norm == cur_preset)
            if color_match and preset_match:
                row["status"] = "READY"
                row["reason"] = f"matches loaded (ΔE {de:.1f})"
            elif not color_match:
                row["status"] = "SWAP"
                row["reason"] = f"different color (ΔE {de:.1f})"
            else:
                row["status"] = "SWAP"
                row["reason"] = f"preset differs ({cur_preset} → {preset_norm})"
        rows.append(row)
    return rows


def _img_src(img_path: Path, out_html: Path, embed: bool) -> str:
    if embed:
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return f"data:{mime};base64,{b64}"
    try:
        return os.path.relpath(img_path.resolve(), out_html.resolve().parent).replace(os.sep, "/")
    except ValueError:
        return img_path.as_uri()


def _discover_images(job_dir: Path) -> list[tuple[str, Path]]:
    """Collect PNG/JPG renders inside `job_dir` (and `inspect/`) in a useful display order."""
    priority = [
        "preview.png", "seams.png", "parts.png", "before.png",
        "audit_macro.png", "audit_6views.png",
    ]
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for name in priority:
        p = job_dir / name
        if p.exists():
            found.append((p.stem.replace("_", " "), p))
            seen.add(p.resolve())
    for p in sorted(job_dir.glob("*.png")):
        if p.resolve() not in seen:
            found.append((p.stem.replace("_", " "), p))
            seen.add(p.resolve())
    inspect_dir = job_dir / "inspect"
    if inspect_dir.is_dir():
        for p in sorted(inspect_dir.glob("*.png")):
            if p.resolve() not in seen:
                found.append((f"inspect / {p.stem.replace('_', ' ')}", p))
                seen.add(p.resolve())
    return found


def _svg_layer_chart(layer_report: dict) -> str:
    """Render an inline SVG bar chart for mean tools per layer by 10 mm Z band."""
    bands = layer_report.get("mean_tools_by_10mm_band") or {}
    if not bands:
        return ""
    items = sorted((int(k), float(v)) for k, v in bands.items())
    max_v = max(max(v for _, v in items), 1.0)
    bar_w, gap, pad_l, pad_r, pad_t, pad_b = 34, 8, 36, 14, 18, 34
    chart_h = 130
    svg_w = max(320, pad_l + pad_r + len(items) * (bar_w + gap))
    svg_h = pad_t + chart_h + pad_b

    parts = [f'<svg class="band-chart" viewBox="0 0 {svg_w} {svg_h}" width="100%" height="{svg_h}">']
    # Horizontal grid lines
    y_max_tick = max(2, int(np.ceil(max_v)))
    for tick in range(0, y_max_tick + 1, max(1, y_max_tick // 4)):
        y = pad_t + chart_h * (1.0 - tick / y_max_tick)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{svg_w - pad_r}" y2="{y:.1f}" stroke="#2d3340" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#8b95a7" font-size="10">{tick}</text>')
    for idx, (z_band, mean_t) in enumerate(items):
        x = pad_l + idx * (bar_w + gap)
        h = chart_h * (mean_t / y_max_tick)
        y = pad_t + chart_h - h
        fill = "#ef6c57" if mean_t >= 5.0 else ("#e8b349" if mean_t >= 3.5 else "#4ea8de")
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" rx="4" fill="{fill}"/>')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{max(12, y - 4):.1f}" text-anchor="middle" fill="#e5e9f0" font-size="10">{mean_t:.1f}</text>')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{pad_t + chart_h + 15}" text-anchor="middle" fill="#8b95a7" font-size="10">{z_band}</text>')
    parts.append(f'<text x="{svg_w / 2:.1f}" y="{svg_h - 4}" text-anchor="middle" fill="#8b95a7" font-size="10">Height band (Z mm) — mean active tools/layer</text>')
    parts.append("</svg>")
    return "".join(parts)


def _e(text) -> str:
    return html.escape("" if text is None else str(text))


def _swatch_html(color: str) -> str:
    c = _norm_hex(color)
    return f'<span class="swatch" style="background:{c}" title="{c}"></span>'


def build_dashboard(
    job_dir: Path,
    out_path: Path | None = None,
    printer: str | None = None,
    compare_pair: tuple[Path, Path, str, str] | None = None,
    layer_report: dict | None = None,
    embed_images: bool = False,
    root: Path = ROOT,
) -> Path:
    """Build an interactive offline `REVIEW.html` (or `CUT.html`) dashboard for any job folder.

    Works for `prepare`, `settings`, `cut`, and custom multi-plate stage jobs.
    """
    job_dir = Path(job_dir)
    report_path = job_dir / "report.json"
    cut_path = job_dir / "cut.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    cut_data = json.loads(cut_path.read_text()) if cut_path.exists() else {}
    if layer_report is None:
        layer_report = report.get("layer_tools")
    is_cut = bool(cut_data) and not bool(report)

    if out_path is None:
        out_path = job_dir / ("CUT.html" if is_cut else "REVIEW.html")
    out_path = Path(out_path)

    # Read embedded config from config.ini or first .3mf in the job folder.
    cfg: dict[str, str] = {}
    threemfs = sorted(job_dir.glob("*.3mf"))
    if (job_dir / "config.ini").exists():
        cfg = UP.read_project_config(job_dir / "config.ini")
    elif threemfs:
        try:
            cfg = UP.read_project_config(threemfs[0])
        except Exception:
            cfg = {}

    # Also absorb custom stage slice_plate*.json if report.json has no slice stats.
    plate_slices: list[tuple[str, dict]] = []
    for sp in sorted(job_dir.glob("slice_*.json")):
        try:
            plate_slices.append((sp.stem.replace("slice_", ""), json.loads(sp.read_text())))
        except Exception:
            pass

    sl = report.get("slice") or {}
    if not sl and plate_slices:
        sl = plate_slices[0][1]

    job_slots = _extract_job_slots(job_dir, report, cfg)
    printer_name_hint = printer or report.get("printer") or cut_data.get("physical_printer") or cfg.get("printer_settings_id", "")
    printer_key, loaded_yaml = _find_printer_yaml(printer_name_hint, len(job_slots), root=root)
    spool_rows = diff_spools(job_slots, loaded_yaml)
    swaps_needed = [r for r in spool_rows if r["status"] == "SWAP"]

    phys_printer = (loaded_yaml or {}).get("printer", {}).get("physical_printer") or cut_data.get("physical_printer") or (printer_key or "Printer")
    printer_label = report.get("printer") or cfg.get("printer_settings_id") or (loaded_yaml or {}).get("printer", {}).get("preset") or phys_printer
    print_preset = report.get("print_preset") or cut_data.get("print_settings") or cfg.get("print_settings_id") or ""
    layer_h = cfg.get("layer_height") or ""
    nozzle = report.get("nozzle_mm") or (cfg.get("nozzle_diameter", "").split(",")[0] if cfg.get("nozzle_diameter") else "")
    size_mm = (report.get("mesh") or {}).get("size_mm")
    faces = (report.get("mesh") or {}).get("faces")

    # Hero cards
    cards = []
    if sl.get("print_time"):
        cards.append(("Est. Print Time", sl["print_time"], "accent"))
    if sl.get("total_grams") is not None:
        cards.append(("Total Filament", f"{sl['total_grams']} g", ""))
    if sl.get("toolchanges") is not None:
        cards.append(("Tool Changes", f"{sl['toolchanges']:,}", ""))
    if layer_h:
        cards.append(("Layer / Nozzle", f"{layer_h} mm / {nozzle or '?'} mm", ""))
    elif nozzle:
        cards.append(("Nozzle", f"{nozzle} mm", ""))
    if size_mm:
        cards.append(("Dimensions", " × ".join(str(x) for x in size_mm) + " mm", ""))
    if faces:
        cards.append(("Triangles", f"{faces:,}", ""))
    if report.get("mean_delta_e") is not None:
        cards.append(("Mean Color ΔE", str(report["mean_delta_e"]), ""))
    if is_cut and cut_data.get("before") and cut_data.get("after"):
        b_, a_ = cut_data["before"], cut_data["after"]
        cards.append(("Support Scars", f"{b_['support_scars']} → {a_['support_scars']}", "accent"))
        cards.append(("Support Vol.", f"{b_['support_cm3']} → {a_['support_cm3']} cm³", ""))

    checks = report.get("checks") or {}
    if checks:
        passed = bool(checks.get("passed"))
        cards.append(("Checks", checks.get("summary", "PASS" if passed else "FAIL"), "ok" if passed else "danger"))

    cards_html = "".join(
        f'<div class="card {cls}"><div class="label">{_e(lbl)}</div><div class="val">{_e(val)}</div></div>'
        for lbl, val, cls in cards
    )

    # Spool-swap banner & interactive table
    if spool_rows:
        if swaps_needed:
            swap_list = ", ".join(f"T{r['slot']}" for r in swaps_needed)
            banner_cls = "banner warn"
            banner_msg = f"<strong>{len(swaps_needed)} spool{'s' if len(swaps_needed) != 1 else ''} to swap</strong> on <strong>{_e(phys_printer)}</strong> before printing: <code>{swap_list}</code>"
        elif loaded_yaml:
            banner_cls = "banner ok"
            banner_msg = f"<strong>All required spools match</strong> what is currently loaded on <strong>{_e(phys_printer)}</strong> (<code>config/printers/{_e(printer_key)}.yaml</code>)."
        else:
            banner_cls = "banner neutral"
            banner_msg = "Showing embedded filament slots (no matching live <code>config/printers/*.yaml</code> found for diff)."

        s_trs = []
        for r in spool_rows:
            st = r["status"]
            st_cls = {"READY": "badge-ok", "SWAP": "badge-swap", "UNUSED": "badge-muted", "UNKNOWN": "badge-muted"}[st]
            grams_txt = f"{r['grams']:.2f} g" if r.get("grams") is not None else "—"
            share_txt = f"{100 * r['surface_share']:.1f}%" if r.get("surface_share") is not None else "—"
            if r.get("loaded"):
                ld = r["loaded"]
                loaded_cell = f'{_swatch_html(ld["color"])} <span>{_e(ld["name"])}</span><div class="sub">{_e(ld["preset"])}</div>'
            else:
                loaded_cell = '<span class="muted">—</span>'
            chk = (f'<input type="checkbox" class="swap-chk" data-key="swap-T{r["slot"]}" '
                   f'{"checked" if st in ("READY", "UNUSED") else ""}>')
            s_trs.append(
                f'<tr class="row-{st.lower()}">'
                f'<td class="center">{chk}</td>'
                f'<td><strong>T{r["slot"]}</strong></td>'
                f'<td>{_swatch_html(r["color"])} <strong>{_e(r["name"])}</strong><div class="sub">{_e(r.get("preset", ""))}</div></td>'
                f'<td>{loaded_cell}</td>'
                f'<td class="num">{grams_txt}</td>'
                f'<td class="num">{share_txt}</td>'
                f'<td><span class="badge {st_cls}">{st}</span><div class="sub">{_e(r["reason"])}</div></td>'
                f'</tr>'
            )
        spools_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Spool Layout &amp; Pre-Print Swap Checklist</h2>
            <span class="sub">Compared live against <code>config/printers/{_e(printer_key or '?')}.yaml</code></span>
          </div>
          <div class="{banner_cls}">{banner_msg}</div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Done</th><th>Slot</th><th>Required for Job</th><th>Currently Loaded</th><th class="num">Grams</th><th class="num">Surface</th><th>Status</th></tr></thead>
              <tbody>{"".join(s_trs)}</tbody>
            </table>
          </div>
        </section>"""
    else:
        spools_html = ""

    # Before / After slider section
    compare_html = ""
    if compare_pair:
        b_path, a_path, b_lbl, a_lbl = compare_pair
        if Path(b_path).exists() and Path(a_path).exists():
            b_src = _img_src(Path(b_path), out_path, embed_images)
            a_src = _img_src(Path(a_path), out_path, embed_images)
            compare_html = f"""
            <section class="panel">
              <div class="panel-head">
                <h2>Interactive Before / After Comparison</h2>
                <span class="sub">{_e(b_lbl)} vs. {_e(a_lbl)} — drag the handle or slide below</span>
              </div>
              <div class="ba-wrap" id="ba-wrap">
                <img src="{a_src}" alt="After" class="ba-img ba-after">
                <div class="ba-before-clip" id="ba-clip">
                  <img src="{b_src}" alt="Before" class="ba-img ba-before">
                </div>
                <div class="ba-divider" id="ba-div"><span>⇄</span></div>
                <div class="ba-tag ba-tag-l">{_e(b_lbl)}</div>
                <div class="ba-tag ba-tag-r">{_e(a_lbl)}</div>
              </div>
              <input type="range" min="0" max="100" value="50" class="ba-range" id="ba-range" aria-label="Before and after split">
            </section>"""

    # Layer tool-change chart section
    layer_html = ""
    if layer_report:
        svg = _svg_layer_chart(layer_report)
        cheap_rows = "".join(
            f"<tr><td><strong>T{t}</strong></td><td class='num'>{info['count']}</td><td>Z {info['z_min']} – {info['z_max']} mm</td></tr>"
            for t, info in (layer_report.get("cheap_by_tool") or {}).items()
        )
        cheap_tbl = (
            f"<table><thead><tr><th>Tool</th><th class='num'>Visits &lt; {layer_report.get('min_mm', 20):g} mm</th><th>Z Range</th></tr></thead><tbody>{cheap_rows}</tbody></table>"
            if cheap_rows else "<p class='muted'>No cheap tool visits detected.</p>"
        )
        layer_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Per-Layer Tool Changes</h2>
            <span class="sub">{layer_report.get('layers', 0)} layers · {layer_report.get('swaps', 0):,} swaps · {layer_report.get('cheap_visits', 0)} cheap visits</span>
          </div>
          {svg}
          <div class="table-wrap" style="margin-top:12px">{cheap_tbl}</div>
        </section>"""

    # Multi-plate / Cut details
    cut_html = ""
    if cut_data:
        cuts_rows = "".join(
            f"<tr><td>{i + 1}</td><td>{_e(c['center'])}</td><td class='num'>{c['seam_mm']} mm</td>"
            f"<td class='num'>{c['seam_visible_mm']} mm</td><td class='num'>{c['cross_section_mm2']} mm²</td>"
            f"<td class='num'>{100 * c['along_color_edge']:.0f}%</td><td>{_e(c['pin'])}</td></tr>"
            for i, c in enumerate(cut_data.get("cuts") or [])
        )
        parts_rows = "".join(
            f"<tr><td><strong>{_e(p['name'])}</strong></td><td>{' × '.join(map(str, p['size_mm']))} mm</td>"
            f"<td>{_e(p['print_up'])}</td><td class='num'>{p['support_scars']}</td>"
            f"<td class='num'>{p['trapped_mm2']} mm²</td><td class='num'>{p['support_cm3']} cm³</td></tr>"
            for p in cut_data.get("parts") or []
        )
        plates_note = ""
        if "slice" in cut_data.get("plate_main", {}) and "slice" in cut_data.get("plate_parts", {}):
            pm, pp = cut_data["plate_main"]["slice"], cut_data["plate_parts"]["slice"]
            plates_note = (
                f"<div class='banner neutral'><strong>Two-plate estimate:</strong> "
                f"Main {pm.get('print_time')} ({pm.get('total_grams')} g, {pm.get('toolchanges')} swaps) + "
                f"Parts {pp.get('print_time')} ({pp.get('total_grams')} g, {pp.get('toolchanges')} swaps)</div>"
            )
        cut_html = f"""
        <section class="panel">
          <div class="panel-head"><h2>Cut Plan &amp; Plate Layout</h2><span class="sub">Pin Ø{cut_data.get('pin_diameter_mm', 2.0)} mm</span></div>
          {plates_note}
          <h3>Cuts</h3>
          <div class="table-wrap"><table><thead><tr><th>#</th><th>Center</th><th class="num">Seam</th><th class="num">Visible</th><th class="num">Section</th><th class="num">On Edge</th><th>Pin</th></tr></thead><tbody>{cuts_rows}</tbody></table></div>
          <h3 style="margin-top:16px">Parts</h3>
          <div class="table-wrap"><table><thead><tr><th>Part</th><th>Size</th><th>Print Up</th><th class="num">Scars</th><th class="num">Trapped</th><th class="num">Support</th></tr></thead><tbody>{parts_rows}</tbody></table></div>
        </section>"""
    elif len(threemfs) > 1 or plate_slices:
        p_rows = "".join(
            f"<tr><td><strong>{_e(p.name)}</strong></td><td class='num'>{p.stat().st_size / 1e6:.1f} MB</td></tr>"
            for p in threemfs
        )
        cut_html = f"""
        <section class="panel">
          <div class="panel-head"><h2>Project Files ({len(threemfs)} plates)</h2></div>
          <div class="table-wrap"><table><thead><tr><th>3MF File</th><th class="num">Size</th></tr></thead><tbody>{p_rows}</tbody></table></div>
        </section>"""

    # Settings overrides / Warnings / Checks / Features
    extras = []
    if report.get("set"):
        st_rows = "".join(
            f"<tr><td><code>{_e(k)}</code></td><td class='sub'>{_e(v['was'][:80])}</td><td><code>{_e(v['now'][:80])}</code></td></tr>"
            for k, v in sorted(report["set"].items())
        )
        extras.append(f"""
        <section class="panel">
          <div class="panel-head"><h2>Settings Overrides ({len(report['set'])})</h2></div>
          <div class="table-wrap"><table><thead><tr><th>Key</th><th>Was</th><th>Now</th></tr></thead><tbody>{st_rows}</tbody></table></div>
        </section>""")

    warns = report.get("warnings") or cut_data.get("warnings") or []
    violations = (checks.get("violations") or [])[:25]
    if warns or violations:
        w_li = "".join(f"<li>{_e(w)}</li>" for w in warns)
        v_rows = "".join(
            f"<tr><td><span class='badge {'badge-swap' if v.get('severity') == 'fail' else 'badge-muted'}'>{_e(v.get('severity', 'warn')).upper()}</span></td>"
            f"<td>{_e(v.get('kind'))} ({_e(v.get('check'))})</td><td><code>{_e(v.get('center_mm'))}</code></td><td>{_e(v.get('detail'))}</td></tr>"
            for v in violations
        )
        extras.append(f"""
        <section class="panel">
          <div class="panel-head"><h2>Warnings &amp; Automatic Checks</h2><span class="sub">{_e(checks.get('summary', ''))}</span></div>
          {f'<ul class="warn-list">{w_li}</ul>' if w_li else ''}
          {f'<div class="table-wrap"><table><thead><tr><th>Level</th><th>Check</th><th>Location (mm)</th><th>Detail</th></tr></thead><tbody>{v_rows}</tbody></table></div>' if v_rows else ''}
        </section>""")

    feats = {k: v for k, v in (report.get("features") or {}).items() if isinstance(v, dict)}
    if feats:
        f_rows = "".join(
            f"<tr><td><strong>{_e(nm)}</strong></td><td class='sub'>{_e(', '.join(f'{k}={val}' for k, val in info.items()))}</td></tr>"
            for nm, info in feats.items()
        )
        extras.append(f"""
        <section class="panel">
          <div class="panel-head"><h2>Sculpted Features ({len(feats)})</h2></div>
          <div class="table-wrap"><table><thead><tr><th>Feature</th><th>Metrics</th></tr></thead><tbody>{f_rows}</tbody></table></div>
        </section>""")

    # Render gallery
    imgs = _discover_images(job_dir)
    if imgs:
        gal_items = "".join(
            f'<figure class="gal-card"><img src="{_img_src(p, out_path, embed_images)}" alt="{_e(lbl)}" loading="lazy" onclick="openLightbox(this.src, this.alt)"><figcaption>{_e(lbl)}</figcaption></figure>'
            for lbl, p in imgs
        )
        gallery_html = f"""
        <section class="panel">
          <div class="panel-head"><h2>Renders &amp; Inspection Views ({len(imgs)})</h2><span class="sub">Click any image to zoom</span></div>
          <div class="gallery">{gal_items}</div>
        </section>"""
    else:
        gallery_html = ""

    # Pre-print human checklist
    checklist_items = [
        ("chk-prusa", f"Open <code>{_e(threemfs[0].name if threemfs else job_dir.name + '.3mf')}</code> in PrusaSlicer and orbit painted seams"),
        ("chk-spools", f"Verify all required spools are loaded on <strong>{_e(phys_printer)}</strong>"),
        ("chk-supports", "Check orientation, brim, and organic/painted supports in sliced preview"),
        ("chk-bed", "Confirm 35 °C BiQu Cryo bed temperature in filament presets"),
    ]
    chk_html = "".join(
        f'<label class="chk-row"><input type="checkbox" class="swap-chk" data-key="{cid}"> <span>{txt}</span></label>'
        for cid, txt in checklist_items
    )

    job_key = re.sub(r"[^a-zA-Z0-9_-]", "_", job_dir.name)
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(job_dir.name)} — Print Dashboard</title>
<style>
:root {{
  --bg: #0f131a; --panel: #171c26; --panel-alt: #1d2330; --border: #2a3242;
  --text: #e6ebf5; --muted: #8b95a7; --accent: #5bb3f5;
  --ok-bg: #143225; --ok-fg: #5cd69a; --swap-bg: #3b1f1c; --swap-fg: #ff8577;
  --warn-bg: #352b16; --warn-fg: #f3c65f;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       background: var(--bg); color: var(--text); line-height: 1.45; }}
.wrap {{ max-width: 1180px; margin: 0 auto; padding: 20px 18px 60px; }}
header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 10px;
          border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px; }}
h1 {{ margin: 0; font-size: 1.45rem; letter-spacing: -0.01em; }}
h2 {{ margin: 0; font-size: 1.05rem; }}
h3 {{ margin: 8px 0; font-size: 0.92rem; color: var(--muted); }}
code {{ background: #222938; padding: 2px 6px; border-radius: 5px; font-size: 0.86em; }}
.meta {{ color: var(--muted); font-size: 0.88rem; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 18px; }}
.card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
.card .label {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
.card .val {{ font-size: 1.15rem; font-weight: 600; margin-top: 3px; }}
.card.accent {{ border-color: #35608a; }}
.card.ok {{ border-color: #266c4b; background: var(--ok-bg); }}
.card.ok .val {{ color: var(--ok-fg); }}
.card.danger {{ border-color: #7c302b; background: var(--swap-bg); }}
.card.danger .val {{ color: var(--swap-fg); }}
.panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
.panel-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 12px; }}
.sub, .muted {{ color: var(--muted); font-size: 0.82rem; }}
.banner {{ padding: 10px 14px; border-radius: 8px; margin-bottom: 12px; font-size: 0.92rem; }}
.banner.ok {{ background: var(--ok-bg); color: var(--ok-fg); border: 1px solid #266c4b; }}
.banner.warn {{ background: var(--warn-bg); color: var(--warn-fg); border: 1px solid #6b5322; }}
.banner.neutral {{ background: var(--panel-alt); color: var(--text); border: 1px solid var(--border); }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }}
th {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
td.center {{ text-align: center; width: 42px; }}
tr.row-swap {{ background: rgba(255, 133, 119, 0.06); }}
tr.row-unused {{ opacity: 0.55; }}
.swatch {{ display: inline-block; width: 14px; height: 14px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.28);
           vertical-align: -2px; margin-right: 5px; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em; }}
.badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
.badge-swap {{ background: var(--swap-bg); color: var(--swap-fg); }}
.badge-muted {{ background: #232a38; color: var(--muted); }}
.ba-wrap {{ position: relative; width: 100%; overflow: hidden; border-radius: 10px; border: 1px solid var(--border);
            user-select: none; touch-action: none; background: #0a0d12; cursor: ew-resize; }}
.ba-img {{ display: block; width: 100%; height: auto; pointer-events: none; }}
.ba-before-clip {{ position: absolute; inset: 0; overflow: hidden; clip-path: inset(0 50% 0 0); }}
.ba-divider {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 2px; background: #fff; box-shadow: 0 0 8px rgba(0,0,0,0.7); }}
.ba-divider span {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); background: #fff; color: #111;
                    border-radius: 999px; width: 30px; height: 30px; display: grid; place-items: center; font-weight: 700; font-size: 14px; }}
.ba-tag {{ position: absolute; top: 10px; padding: 3px 9px; border-radius: 6px; background: rgba(10,13,18,0.75);
           font-size: 0.78rem; font-weight: 600; backdrop-filter: blur(4px); }}
.ba-tag-l {{ left: 10px; }} .ba-tag-r {{ right: 10px; }}
.ba-range {{ width: 100%; margin-top: 10px; accent-color: var(--accent); }}
.gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }}
.gal-card {{ margin: 0; background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
.gal-card img {{ width: 100%; height: 210px; object-fit: contain; background: #0a0d12; display: block; cursor: zoom-in; }}
.gal-card figcaption {{ padding: 8px 10px; font-size: 0.82rem; color: var(--muted); text-transform: capitalize; }}
.chk-row {{ display: flex; align-items: center; gap: 10px; padding: 7px 0; cursor: pointer; font-size: 0.92rem; }}
.warn-list {{ margin: 0 0 10px 18px; color: var(--warn-fg); }}
.lb {{ position: fixed; inset: 0; background: rgba(6,8,12,0.92); display: none; flex-direction: column;
       align-items: center; justify-content: center; z-index: 999; padding: 20px; }}
.lb.open {{ display: flex; }}
.lb img {{ max-width: 96vw; max-height: 86vh; object-fit: contain; border-radius: 8px; }}
.lb-cap {{ margin-top: 10px; color: var(--muted); font-size: 0.9rem; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{_e(job_dir.name)}</h1>
      <div class="meta">{_e(printer_label)}{f' · {_e(print_preset)}' if print_preset else ''}</div>
    </div>
    <div class="meta">Offline Print Dashboard · Never auto-prints</div>
  </header>

  <div class="cards">{cards_html}</div>
  {spools_html}
  {compare_html}
  {layer_html}
  {cut_html}
  {"".join(extras)}
  {gallery_html}

  <section class="panel">
    <div class="panel-head"><h2>Before You Print (Human Checklist)</h2><span class="sub">Saved locally in browser</span></div>
    {chk_html}
  </section>
</div>

<div class="lb" id="lb" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" alt="">
  <div class="lb-cap" id="lb-cap"></div>
</div>

<script>
const PREFIX = "indx_dash_{job_key}_";
document.querySelectorAll(".swap-chk").forEach(el => {{
  const k = PREFIX + el.dataset.key;
  const saved = localStorage.getItem(k);
  if (saved !== null) el.checked = saved === "1";
  el.addEventListener("change", () => localStorage.setItem(k, el.checked ? "1" : "0"));
}});
function openLightbox(src, alt) {{
  document.getElementById("lb-img").src = src;
  document.getElementById("lb-cap").textContent = alt || "";
  document.getElementById("lb").classList.add("open");
}}
document.addEventListener("keydown", e => {{ if (e.key === "Escape") document.getElementById("lb").classList.remove("open"); }});
const wrap = document.getElementById("ba-wrap");
if (wrap) {{
  const clip = document.getElementById("ba-clip");
  const div = document.getElementById("ba-div");
  const rng = document.getElementById("ba-range");
  const setPct = p => {{
    const v = Math.max(0, Math.min(100, p));
    clip.style.clipPath = `inset(0 ${{100 - v}}% 0 0)`;
    div.style.left = `${{v}}%`;
    rng.value = v;
  }};
  rng.addEventListener("input", () => setPct(parseFloat(rng.value)));
  let drag = false;
  const move = e => {{
    const r = wrap.getBoundingClientRect();
    const cx = e.touches ? e.touches[0].clientX : e.clientX;
    setPct(((cx - r.left) / r.width) * 100);
  }};
  wrap.addEventListener("pointerdown", e => {{ drag = true; wrap.setPointerCapture(e.pointerId); move(e); }});
  wrap.addEventListener("pointermove", e => {{ if (drag) move(e); }});
  wrap.addEventListener("pointerup", () => {{ drag = false; }});
}}
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
