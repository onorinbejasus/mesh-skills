"""MCP server: text-prompted segmentation on gojo (Intel Arc Pro B60), for Claude Code.

Tools
- gojo_status: is gojo reachable, which GPUs/driver, is a segmentation service running.
- segment_image: outline named things ("eyebrows", "teeth") in any image (a screenshot, a render, a photo).
- propose_features: run `propose` on a pipeline job (suggested strokes, review image).

Each segmentation call starts the service on gojo through an SSH tunnel and stops it afterwards
(indx/propose.py Service), so nothing stays running on gojo and the GPU is free between calls.
Runs over stdio: nothing may print to stdout except the protocol, so tool output goes to stderr.
"""
from __future__ import annotations

import contextlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image as PILImage, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP, Image  # noqa: E402

from indx import propose as PR  # noqa: E402

mcp = FastMCP("gojo-seg")
OUT = ROOT / "jobs" / "_segment"
COLORS = [(255, 0, 255), (0, 200, 255), (255, 140, 0), (60, 220, 60), (255, 40, 40), (140, 90, 255)]


def _ps(script: str, timeout: int = 60) -> str:
    """Run PowerShell on gojo and return its text output."""
    r = subprocess.run([str(ROOT / "tools" / "gojo.sh")], input=script, capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout + r.stderr).strip()


@mcp.tool()
def gojo_status() -> str:
    """Check gojo (the user's Windows PC with Intel Arc GPUs that runs the segmentation model): SSH reachability,
    GPUs with driver versions and status, and whether a segmentation service (serve.py) is running."""
    try:
        out = _ps("""
Get-CimInstance Win32_VideoController | ForEach-Object { "GPU: $($_.Name)  driver $($_.DriverVersion)  status $($_.Status)" }
"serve.py running: " + (Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'serve\.py' } | Measure-Object).Count
"free disk C: " + [math]::Round((Get-PSDrive C).Free/1GB) + " GB"
""")
    except subprocess.TimeoutExpired:
        return "gojo did not answer within 60 s (asleep, off, or off the Tailscale network?)"
    return out or "no output (is `ssh gojo` working?)"


def _overlay(img: np.ndarray, masks: dict[str, np.ndarray], boxes: dict[str, list]) -> PILImage.Image:
    a = img.astype(float)
    for k, (p, m) in enumerate(masks.items()):
        a[m] = 0.45 * a[m] + 0.55 * np.array(COLORS[k % len(COLORS)])
    im = PILImage.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for k, (p, bl) in enumerate(boxes.items()):
        for b in bl:
            d.rectangle(b[:4], outline=COLORS[k % len(COLORS)], width=2)
            d.text((b[0] + 3, b[1] + 2), f"{p} {b[4]:.2f}", fill=COLORS[k % len(COLORS)])
    return im


@mcp.tool()
def segment_image(image_path: str, prompts: list[str], box_threshold: float = 0.3,
                  text_threshold: float = 0.25, max_side: int = 1024) -> list:
    """Outline named things in an image with Grounding DINO + SAM 2 on gojo's GPU.

    image_path: a PNG/JPG on this Mac (screenshot, render, reference photo).
    prompts: short noun phrases, one per thing, e.g. ["eyebrows", "teeth", "lips"].
    Returns a text summary (per prompt: detections with scores and boxes, share of the image covered)
    and an overlay image with each prompt in its own color. The overlay is also saved under jobs/_segment/.
    A low score (< 0.35) or a box covering most of the subject usually means "not found".
    Takes ~15 s (starts the model on gojo, then stops it)."""
    src = Path(image_path).expanduser()
    im = PILImage.open(src).convert("RGB")
    scale = min(1.0, max_side / max(im.size))
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)))
    arr = np.array(im)
    t = time.time()
    with contextlib.redirect_stdout(sys.stderr), PR.Service() as svc:
        res = svc.segment([arr], prompts, box_threshold, text_threshold)[0]
    masks = {p: res[p]["mask"] for p in prompts}
    boxes = {p: res[p]["boxes"] for p in prompts}
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{src.stem}_{time.strftime('%Y%m%d-%H%M%S')}.png"
    _overlay(arr, masks, boxes).save(out)
    lines = [f"{src.name} ({arr.shape[1]}x{arr.shape[0]} px sent) in {time.time() - t:.0f}s on gojo; overlay: {out}"]
    for p in prompts:
        bl = boxes[p]
        cover = 100 * masks[p].mean()
        det = ", ".join(f"score {b[4]:.2f} box [{', '.join(f'{v:.0f}' for v in b[:4])}]" for b in bl) or "none"
        lines.append(f"- {p}: {len(bl)} detection(s), {cover:.1f}% of image; {det}")
    return ["\n".join(lines), Image(path=str(out))]


@mcp.tool()
def propose_features(job: str, find: str, center: list[float] | None = None, size: float | None = None,
                     min_share: float = 0.5, min_views: int = 2, max_cover: float = 0.2) -> list:
    """Run `propose` on a pipeline job: find named features on 24 renders, vote per triangle, and write
    suggested strokes (overrides/JOB-ai.npz, marked as AI, checked like rules).

    job: job folder, e.g. "jobs/roar-200mm-xl-v5".
    find: prompt=slot pairs, e.g. "eyebrows=yellow,eyes=white".
    center/size: area to render in model mm (default: a figurine's head).
    Returns the per-prompt summary and the proposed result as an orbit image. Show it to the user before
    passing the overrides file to prepare. Takes ~45 s."""
    jp = Path(job) if Path(job).is_absolute() else ROOT / job
    finds = {}
    for item in find.split(","):
        prompt, _, slot = item.partition("=")
        if not slot:
            return [f"find needs prompt=slot pairs, e.g. 'eyebrows=yellow'; got {item!r}"]
        finds[prompt.strip()] = slot.strip()
    with contextlib.redirect_stdout(sys.stderr):
        r = PR.propose(jp, finds, center=center, size=size, min_views=min_views, min_share=min_share,
                       max_cover=max_cover)
    lines = [f"overrides: {r['overrides']}", f"review images: {r['sheets']}"]
    for p, v in r["summary"].items():
        lines.append(f"- {p} -> T{v['slot']}: {v['mm2']} mm² found, {v['changes_mm2']} mm² would change; "
                     f"detected in {v['views_with_detection']} views, "
                     f"{v['views_dropped_as_whole_figure']} dropped as whole-figure")
    return ["\n".join(lines), Image(path=r["review"])]


if __name__ == "__main__":
    mcp.run()
