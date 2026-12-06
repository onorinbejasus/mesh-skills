"""Upload-only PrusaLink client for Prusa XL and CORE One+ INDX.

SAFETY INVARIANT:
  This module ONLY uploads sliced G-code to printer USB/memory card storage with
  `Print-After-Upload: ?0`. It has no start-print endpoint and can never start a print.
  Only invoke when the user explicitly gives the okay to upload.
"""
from __future__ import annotations

import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from indx import prusa_profiles as P

PHYSICAL_PRINTER_DIR = P.PRUSA_DIR / "physical_printer"
PRUSASLICER = Path("/Applications/Original Prusa Drivers/PrusaSlicer.app/Contents/MacOS/PrusaSlicer")


@dataclass(frozen=True)
class PhysicalPrinter:
    name: str
    host: str
    api_key: str
    host_type: str


def load_physical_printer(name: str) -> PhysicalPrinter:
    """Load PrusaLink host & API key from PrusaSlicer 2.9 physical_printer/*.ini."""
    ini = PHYSICAL_PRINTER_DIR / f"{name}.ini"
    if not ini.exists():
        raise FileNotFoundError(f"Physical printer config not found: {ini}")
    cfg = P._parse_ini(ini.read_text(encoding="utf-8"))
    host = cfg.get("print_host", "").strip()
    key = cfg.get("printhost_apikey", "").strip()
    htype = cfg.get("host_type", "").strip().lower()
    if not host:
        raise ValueError(f"Physical printer {name!r} has no print_host configured")
    if htype != "prusalink":
        raise ValueError(f"Physical printer {name!r} has host_type={htype!r}, expected 'prusalink'")
    if not key:
        raise ValueError(f"Physical printer {name!r} has no printhost_apikey configured")
    return PhysicalPrinter(name=name, host=host, api_key=key, host_type=htype)


def slice_3mf_to_gcode(
    threemf_path: Path,
    out_path: Path | None = None,
    *,
    binary: bool = True,
    embed_thumbnails: bool = True,
) -> Path:
    """Slice a `.3mf` locally with PrusaSlicer 2.9 CLI into `.bgcode` (default) or `.gcode`.

    When `binary=True` and `embed_thumbnails=True`, renders a shaded 3D isometric preview of
    the `.3mf` and injects PNG (PrusaLink Web UI) + QOI (XL / CORE One LCD) thumbnail blocks
    into the `.bgcode` with verified CRC32 checksums.
    """
    if not PRUSASLICER.exists():
        raise FileNotFoundError(f"PrusaSlicer 2.9 not found at {PRUSASLICER}")
    ext = ".bgcode" if binary else ".gcode"
    out_path = out_path or threemf_path.with_suffix(ext)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(PRUSASLICER), "--export-gcode"]
    if binary:
        cmd.append("--binary-gcode")
    cmd += ["--output", str(out_path), str(threemf_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(
            f"PrusaSlicer CLI failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
        )
    from indx import filament_cal_tests as FT
    if not binary:
        FT.apply_retract_postprocess_if_needed(out_path)
    else:
        # Check if this 3MF needs per-band G1 E retraction post-processing
        import zipfile
        needs_retract_pp = False
        with zipfile.ZipFile(threemf_path) as z:
            if "Metadata/Slic3r_PE.config" in z.namelist():
                if b"FILAMENT_CAL_RETRACT_SPEC" in z.read("Metadata/Slic3r_PE.config"):
                    needs_retract_pp = True
        if needs_retract_pp:
            import tempfile
            from indx import bgcode_thumb as BT
            with tempfile.TemporaryDirectory(prefix="filcal_pp_") as td:
                tmp_gc = Path(td) / "plain.gcode"
                p2 = subprocess.run(
                    [str(PRUSASLICER), "--export-gcode", "--output", str(tmp_gc), str(threemf_path)],
                    capture_output=True, text=True, timeout=300,
                )
                if p2.returncode != 0 or not tmp_gc.exists():
                    raise RuntimeError(f"Plain G-code slice failed for retract post-processing: {p2.stderr[-400:]}")
                FT.apply_retract_postprocess_if_needed(tmp_gc)
                BT.replace_gcode_in_bgcode(out_path, tmp_gc.read_text(encoding="utf-8", errors="ignore"))
        if embed_thumbnails:
            from indx import bgcode_thumb as BT
            preview_png = out_path.with_name(f"{out_path.stem}_preview.png")
            BT.inject_thumbnails_into_bgcode(out_path, threemf_path, save_preview_png=preview_png)
    return out_path


def upload_gcode(
    gcode_path: Path,
    physical_printer_name: str,
    *,
    remote_name: str | None = None,
    storage: str = "usb",
    overwrite: bool = True,
    timeout: int = 120,
) -> dict[str, object]:
    """Upload a `.gcode`/`.bgcode` file to PrusaLink storage WITHOUT starting the print.

    Hardcodes `Print-After-Upload: ?0` — never triggers printing.
    """
    if not gcode_path.exists():
        raise FileNotFoundError(f"G-code file not found: {gcode_path}")
    if gcode_path.suffix.lower() not in (".gcode", ".bgcode"):
        raise ValueError(f"Expected .gcode or .bgcode file, got {gcode_path.name}")

    pp = load_physical_printer(physical_printer_name)
    fname = remote_name or gcode_path.name
    # Strip leading slashes and URL-encode path segments safely
    clean_rel = "/".join(urllib.parse.quote(seg, safe="") for seg in fname.strip("/").split("/") if seg)
    base_url = pp.host if pp.host.startswith(("http://", "https://")) else f"http://{pp.host}"
    url = f"{base_url.rstrip('/')}/api/v1/files/{storage}/{clean_rel}"

    payload = gcode_path.read_bytes()
    headers = {
        "X-Api-Key": pp.api_key,
        "Content-Type": "application/octet-stream",
        "Content-Length": str(len(payload)),
        "Print-After-Upload": "?0",  # HARDCODED: upload to memory card ONLY, never start print
        "Overwrite": "?1" if overwrite else "?0",
    }
    req = urllib.request.Request(url, data=payload, headers=headers, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body = resp.read().decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"PrusaLink upload failed (HTTP {e.code}) to {pp.name} ({pp.host}): {err_body}") from e

    return {
        "ok": status in (200, 201, 204),
        "status": status,
        "printer": pp.name,
        "host": pp.host,
        "storage": storage,
        "remote_path": fname.strip("/"),
        "bytes": len(payload),
        "print_after_upload": False,
        "response": body.strip(),
    }
