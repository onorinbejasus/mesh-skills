#!/usr/bin/env python3
"""Evolutionary multi-agent Gemini swarm for brainstorming & stress-testing paint-QA ideas.

Implements the "cheap parallel workers + ruthless verifier boss with mass layoffs" pattern
on the Google Gemini REST API (zero extra deps beyond httpx, which is already in .venv):

  - Workers (default: gemini-3.5-flash-lite, or gemini-2.5-flash-lite for ultra-low cost)
    fan out in parallel with distinct engineering lenses, grounded in this repo's existing
    `indx/audit.py` & `indx/check.py` plus optional failure screenshots (e.g., missed bleeds).
  - Boss (default: gemini-4-hydrogen, or gemini-3.8-flash) grades every proposal strictly on
    defect-catching power, novelty vs. existing repo code, concrete engineering detail, and
    false-positive/cost discipline—then insta-fires weak/generic/duplicate agents.
  - Across rounds, survivors receive the Boss's critique and the Graveyard of fired ideas,
    while fresh replacement hires try to dethrone them.
  - Uses explicit Gemini Context Caching for the shared repo context + images when supported
    (90% cheaper repeated input tokens), with automatic cleanup and transparent fallback.

Usage:
  export GEMINI_API_KEY="..."
  .venv/bin/python tools/swarm.py --images path/to/forearm_bleed.jpg
  .venv/bin/python tools/swarm.py --worker-model 2.5-flash-lite --boss-model 3.8-flash --workers 20 --rounds 3
  .venv/bin/python tools/swarm.py --dry-run --images path/to/forearm_bleed.jpg
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import json
import mimetypes
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Exact model aliases and USD pricing per 1M tokens: (input, cached_input, output)
MODEL_ALIASES: dict[str, str] = {
    "2.5-flash-lite": "gemini-2.5-flash-lite",
    "3.1-flash-lite": "gemini-3.1-flash-lite",
    "3.5-flash-lite": "gemini-3.5-flash-lite",
    "3.8-flash": "gemini-3.8-flash",
    "4-hydrogen": "gemini-4-hydrogen",
}

# (standard_input, cached_input, output) USD per 1M tokens
MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.01, 0.40),
    "gemini-3.1-flash-lite": (0.25, 0.025, 1.50),
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-4-hydrogen": (1.50, 0.15, 7.50),
}

DEFAULT_CONTEXT_FILES = [
    "AGENTS.md",
    "indx/audit.py",
    "indx/check.py",
    "indx/clean_seams.py",
]

DEFAULT_PROBLEM = """\
Design a reliable, automated paint-accuracy QA gate for multicolor 3D-printed figurine .3mf
files (PrusaSlicer mmu_segmentation with sub-triangle paint codes, 2-8 filament slots,
100k-2M triangles) that guarantees NO obvious or subtle paint defects slip past before the
model is handed back to the human user.

Concrete real-world failures we MUST catch 100% of the time:
1. Large color bleeds in partially occluded pockets (e.g., a big jagged black shirt bleed
   across a tan forearm tucked behind a held green staff/prop).
2. Contact-zone bleeds where two parts touch or grip each other (e.g., green staff paint
   bleeding onto beige fingers/knuckles, or black shirt bleeding onto the green staff edge).
3. Unpainted/missed pockets on undersides, backs, under chins/hair/collars, and between limbs.
4. Miscolored sculpted details (eyes, brows, lips, logos, text) or AI texture bleed that
   violates semantic/anatomical boundaries even when it is NOT near a sharp mesh valley.

Constraints & available local tools in this repo:
- Pure-Python Embreex ray-casting renderer (`indx.audit._render_sub_ortho`) already renders
  exact sub-triangle PrusaSlicer paint codes headlessly in milliseconds/seconds.
- Full 3MF mesh, per-face/sub-triangle mmu_segmentation codes, filament hex palette, and
  (usually) original Meshy GLB textures / concept images are available locally.
- PrusaSlicer CLI is available locally.
- Google Gemini API (Flash-Lite workers at $0.10-$0.30/1M input, stronger judge at
  $0.75-$1.50/1M input) is available for multimodal vision/reasoning checks if worth it.
- Target per-model QA cost: ideally under $0.05-$0.15 and runtime under ~30-60 seconds,
  with VERY LOW false-positive spam so the human trusts every alert.
"""

SPECIALIST_LENSES: list[tuple[str, str]] = [
    (
        "camera-coverage-geometer",
        "3D Visibility & Camera-Coverage Geometer: Focus on mathematical guarantees that 100% of "
        "mesh surface area (including occluded pockets behind props/limbs) is actually observed at "
        "sufficient pixels-per-mm² via greedy set-cover ray-casting, visibility matrices, or "
        "viewpoint optimization.",
    ),
    (
        "occluder-peeler",
        "Depth-Peeling & Occluder-Stripping Specialist: Focus on exposing hidden pockets (like a "
        "forearm behind a held staff, chest behind arms, torso under hair) using multi-layer depth "
        "peeling, temporary front-occluder culling, exploded-part rendering, or local cutaway spheres.",
    ),
    (
        "vlm-tile-auditor",
        "Multimodal Vision-Swarm Architect: Focus on how to feed zoomed renders + wide locator "
        "context + palette legends to cheap Gemini Flash-Lite vision workers, plus structured "
        "prompting, multi-view voting, and Pro-boss re-zoom verification to kill false positives.",
    ),
    (
        "source-glb-differ",
        "Source-Texture / Concept-Art Alignment Engineer: Focus on comparing the painted 3MF back "
        "against the original Meshy GLB vertex/UV colors or 2D concept renders in perceptual Lab "
        "space—and distinguishing real missed spots from intentional palette remapping or shadows.",
    ),
    (
        "false-color-hacker",
        "Visual-Signal & Contrast Enhancement Engineer: Focus on rendering tricks that make defects "
        "scream out to both vision models and humans: neon high-contrast palette swaps, unlit flat "
        "albedo vs. clay-normal pairs, single-slot isolation masks, and seam-overlay renders.",
    ),
    (
        "anatomy-part-auditor",
        "3D Semantic Part & Contact-Zone Auditor: Focus on automatically segmenting limbs, torso, "
        "head, hands, clothing, and held props (via SDF/diameter, geodesic necks, or 2D-to-3D "
        "foundation segmentation) to detect when one semantic part's color leaks onto another.",
    ),
    (
        "color-adjacency-graph",
        "Color-Topology & Graph-Anomaly Scientist: Focus on connected-component and slot-adjacency "
        "graphs (e.g., unexpected color-pair borders, non-monotonic region intrusions, silhouette "
        "smoothness vs. jagged fingers like a black blotch invading a tan cylinder).",
    ),
    (
        "crevice-and-seam-physicist",
        "Differential Geometry & Crease-Snapping Engineer: Focus on ambient occlusion, SDF/shape "
        "diameter, concave ridges, and smooth-surface bleed detection where a color boundary runs "
        "across a smooth cylinder (like a forearm) instead of anchoring on a geometric transition.",
    ),
    (
        "backprojection-verifier",
        "2D-to-3D Back-Projection & Multi-View Consensus Engineer: Focus on mapping 2D vision "
        "detections back onto exact 3D face IDs via Embreex ray-casting, clustering across views, "
        "and requiring geometric + multi-angle agreement before raising an alarm.",
    ),
    (
        "gcode-toolpath-verifier",
        "Sliced-G-Code & Printability QA Engineer: Focus on verifying the actual sliced outer-wall "
        "toolpaths from PrusaSlicer (stray single-layer tool switches, thin unprintable bleeds, "
        "floating color smudges on perimeters) rather than trusting the un-sliced mesh alone.",
    ),
    (
        "subtriangle-forensics",
        "Sub-Triangle & Quadtree Forensics Specialist: Focus on PrusaSlicer `mmu_segmentation` "
        "quadtree failure modes: color-transfer bleed halos, occluded-ray projection artifacts, "
        "sub-triangle islands, and partial-face leakage at contact creases.",
    ),
    (
        "shading-skeptic",
        "False-Positive Killer & Lighting Skeptic: Focus on eliminating VLM hallucinations caused "
        "by shadows, dark filaments (black-on-dark-green), shiny shading, or intentional patterns "
        "(stripes, pupils, tattoos) via calibrated synthetic views and deterministic cross-checks.",
    ),
    (
        "adversarial-red-teamer",
        "Adversarial Red-Teamer: Actively invent nasty, realistic defects (back-of-arm blotches, "
        "between-finger bleeds, under-chin misses, symmetrical mirror errors) that fool naive "
        "checkers, and propose a defense specifically engineered to beat those blind spots.",
    ),
    (
        "auto-fix-loop-architect",
        "Closed-Loop Detect-Repair-Verify Architect: Focus on turning verified QA detections into "
        "exact 3D face masks, surgical valley-snapped or neighborhood repaints, and automated "
        "regression re-checks so the pipeline fixes obvious bleeds before bothering the human.",
    ),
    (
        "human-gate-ergonomist",
        "Human-in-the-Loop Escalation & Evidence Designer: Focus on the final 10-second verification "
        "artifact (ranked worst-N closeups, clay/paint flip-cards, coverage heatmap, confidence "
        "triage) when the system is uncertain.",
    ),
    (
        "cost-latency-optimizer",
        "Hierarchical Cascade & Budget Engineer: Focus on cheap-to-expensive funnels (0ms mesh "
        "metrics -> fast Embreex contact sheets -> Flash-Lite triage -> Pro sniper zoom + context "
        "caching / Batch API) to hit >99% recall under $0.05/model and <30s wall time.",
    ),
]


@dataclass
class UsageTracker:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    by_model: dict[str, dict[str, float]] = field(default_factory=dict)

    def add(self, model: str, usage: dict[str, Any] | None) -> float:
        if not usage:
            return 0.0
        prompt_tok = int(usage.get("promptTokenCount", 0) or 0)
        cached_tok = int(usage.get("cachedContentTokenCount", 0) or 0)
        cand_tok = int(usage.get("candidatesTokenCount", 0) or 0)
        thought_tok = int(usage.get("thoughtsTokenCount", 0) or 0)
        billable_in = max(0, prompt_tok - cached_tok)
        billable_out = cand_tok + thought_tok

        p_in, p_cache, p_out = MODEL_PRICING.get(model, (0.30, 0.03, 2.50))
        call_cost = (
            billable_in * p_in
            + cached_tok * p_cache
            + billable_out * p_out
        ) / 1_000_000.0

        self.input_tokens += billable_in
        self.cached_tokens += cached_tok
        self.output_tokens += cand_tok
        self.thought_tokens += thought_tok
        self.cost_usd += call_cost
        self.calls += 1

        slot = self.by_model.setdefault(
            model,
            {"calls": 0, "input": 0, "cached": 0, "output": 0, "thoughts": 0, "cost_usd": 0.0},
        )
        slot["calls"] += 1
        slot["input"] += billable_in
        slot["cached"] += cached_tok
        slot["output"] += cand_tok
        slot["thoughts"] += thought_tok
        slot["cost_usd"] += call_cost
        return call_cost


def resolve_model(name: str) -> str:
    return MODEL_ALIASES.get(name.strip(), name.strip())


def load_api_key() -> str:
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    # Also check repo-root .env without overriding existing shell env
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


def summarize_python_file(path: Path, max_chars: int = 5000) -> str:
    """Compact structural digest of a Python file (module docstring, classes, function signatures & docstrings)."""
    src = path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src[:max_chars]

    lines: list[str] = [f"### FILE: {path.relative_to(REPO_ROOT)} ({len(src.splitlines())} lines)"]
    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        lines.append(mod_doc.strip()[:1400])

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            kw = [a.arg for a in node.args.kwonlyargs]
            sig = ", ".join(args + ([f"*, {', '.join(kw)}"] if kw else []))
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            first = f" — {doc[0]}" if doc else ""
            lines.append(f"- def {node.name}({sig}){first}")
        elif isinstance(node, ast.ClassDef):
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            first = f" — {doc[0]}" if doc else ""
            lines.append(f"- class {node.name}{first}")

    text = "\n".join(lines)
    return text[:max_chars]


def build_repo_context(rel_paths: list[str]) -> str:
    chunks: list[str] = []
    for rel in rel_paths:
        p = (REPO_ROOT / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
        if not p.is_file():
            continue
        if p.suffix == ".py":
            chunks.append(summarize_python_file(p))
        else:
            raw = p.read_text(encoding="utf-8", errors="ignore")
            label = p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p.name
            chunks.append(f"### FILE: {label}\n{raw[:6000]}")
    return "\n\n".join(chunks)


def encode_image_part(image_path: Path) -> dict[str, Any]:
    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {"inlineData": {"mimeType": mime, "data": data}}


def supports_thinking_level(model: str) -> bool:
    return any(model.startswith(p) for p in ("gemini-3.", "gemini-4"))


def strip_json_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.S)
    return m.group(1).strip() if m else s


def parse_json_lenient(text: str) -> Any:
    cleaned = strip_json_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: extract outermost JSON object
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


class GeminiClient:
    def __init__(self, api_key: str, concurrency: int = 12, timeout_s: float = 180.0):
        self.api_key = api_key
        self.sem = asyncio.Semaphore(concurrency)
        self.client = httpx.AsyncClient(timeout=timeout_s)
        self.usage = UsageTracker()

    async def close(self) -> None:
        await self.client.aclose()

    async def create_cache(
        self,
        model: str,
        system_instruction: str,
        shared_parts: list[dict[str, Any]],
        ttl_s: int = 900,
    ) -> str | None:
        """Create an explicit Gemini context cache for shared worker context + images.
        Returns cache resource name (e.g. 'cachedContents/...') or None if unsupported/too small.
        """
        url = f"{API_BASE}/cachedContents"
        body = {
            "model": f"models/{model}",
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": shared_parts}],
            "ttl": f"{ttl_s}s",
        }
        try:
            r = await self.client.post(url, params={"key": self.api_key}, json=body)
            if r.status_code == 200:
                return r.json().get("name")
            # Gracefully fall back (common if shared context is below model's cache token floor)
            err_msg = r.text[:240].replace("\n", " ")
            print(f"  [cache] explicit cache skipped for {model} ({r.status_code}: {err_msg})")
            return None
        except Exception as e:
            print(f"  [cache] explicit cache skipped for {model}: {e}")
            return None

    async def delete_cache(self, cache_name: str | None) -> None:
        if not cache_name:
            return
        try:
            await self.client.delete(f"{API_BASE}/{cache_name}", params={"key": self.api_key})
        except Exception:
            pass

    async def generate(
        self,
        model: str,
        user_parts: list[dict[str, Any]],
        *,
        system_instruction: str | None = None,
        cached_content: str | None = None,
        response_mime_type: str | None = None,
        temperature: float = 0.8,
        max_output_tokens: int = 2048,
        thinking_level: str | None = None,
        retries: int = 4,
    ) -> tuple[str, dict[str, Any]]:
        url = f"{API_BASE}/models/{model}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if response_mime_type:
            gen_cfg["responseMimeType"] = response_mime_type
        if thinking_level and supports_thinking_level(model):
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": user_parts}],
            "generationConfig": gen_cfg,
        }
        if cached_content:
            body["cachedContent"] = cached_content
        elif system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        last_err = ""
        for attempt in range(retries):
            async with self.sem:
                try:
                    r = await self.client.post(url, params={"key": self.api_key}, json=body)
                except httpx.HTTPError as e:
                    last_err = str(e)
                    await asyncio.sleep(1.5 * (2**attempt))
                    continue

            if r.status_code == 200:
                data = r.json()
                usage = data.get("usageMetadata", {})
                self.usage.add(model, usage)
                cands = data.get("candidates") or []
                if not cands:
                    raise RuntimeError(f"Empty candidates from {model}: {json.dumps(data)[:300]}")
                finish = cands[0].get("finishReason", "")
                parts = cands[0].get("content", {}).get("parts", [])
                # Exclude thought parts if any are returned
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                # On thinking models, maxOutputTokens includes thoughts + output; if truncated, bump and retry
                if finish == "MAX_TOKENS" and response_mime_type == "application/json" and gen_cfg["maxOutputTokens"] < 32768:
                    gen_cfg["maxOutputTokens"] = min(32768, gen_cfg["maxOutputTokens"] * 2)
                    print(
                        f"  [retry] {model} hit MAX_TOKENS (thoughts={usage.get('thoughtsTokenCount', 0)}, "
                        f"out={usage.get('candidatesTokenCount', 0)}); bumping maxOutputTokens -> {gen_cfg['maxOutputTokens']}"
                    )
                    continue
                return text, usage

            last_err = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(20.0, 1.5 * (2**attempt)))
                continue
            # If thinkingConfig caused a 400 on a model that doesn't accept it, drop and retry once
            if r.status_code == 400 and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                continue
            raise RuntimeError(f"Gemini error ({model}): {last_err}")

        raise RuntimeError(f"Gemini failed after {retries} retries ({model}): {last_err}")


WORKER_SYSTEM_PROMPT = """\
You are a ruthless, high-agency engineering specialist competing in a high-stakes agent swarm.

HARD RULES (READ CAREFULLY — YOUR JOB DEPENDS ON THIS):
1. A strict Boss auditor reviews every worker's submission every round and INSTA-FIRES the
   weakest ~65% of agents. Mass layoffs happen every round. Only the sharpest, most concrete,
   highest-signal ideas survive.
2. You WILL BE INSTA-FIRED if you:
   - Give generic advice ("use a VLM to inspect renders", "add more unit tests", "check seams").
   - Re-invent checks that ALREADY exist in the attached codebase digest (`indx/audit.py`,
     `indx/check.py`, `indx/clean_seams.py`) without identifying a real blind spot and beating it.
   - Hand-wave how your method catches the attached real failure example(s) (such as a jagged
     black bleed on a tan forearm partially occluded behind a held green staff, or green staff
     bleed on beige fingertips).
   - Ignore false positives, runtime, or API/compute cost.
3. Return ONLY valid JSON matching the requested schema. No markdown prose outside JSON.
"""

WORKER_JSON_INSTRUCTIONS = """\
Respond ONLY with a single JSON object with these exact keys:
{
  "title": "Crisp 4-8 word name of your mechanism",
  "core_insight": "1-2 sentences: what blind spot in existing indx/audit.py + indx/check.py this destroys",
  "algorithm": [
    "Step 1 with exact inputs, math/rendering/API calls, and concrete thresholds",
    "Step 2 ...",
    "Step 3 ..."
  ],
  "catches_example_how": "Concrete step-by-step trace of how this catches BOTH the occluded forearm black bleed AND the fingertip/staff contact bleed in the example",
  "false_positive_defense": "Specific mechanism that prevents false alarms on intentional details (eyes, tattoos, dark-on-dark, shadows)",
  "repo_integration": "Exact existing functions/modules in indx/ to reuse and what new function/file to add",
  "est_cost_and_latency": "Realistic per-model USD cost and wall-clock seconds on a 500k-triangle 3MF",
  "fatal_weakness": "Honest 1-sentence admission of the trickiest edge case your method could still miss"
}
"""

BOSS_JUDGE_SYSTEM = """\
You are the ruthless Engineering Boss auditing a swarm of Flash-Lite worker agents.
Your job is to INSTA-FIRE weak, generic, redundant, unworkable, or hand-wavy proposals and
keep ONLY truly strong, concrete, complementary mechanisms.

Be brutally honest and specific. Never give participation trophies.
- If a proposal just restates what `indx/audit.py` or `indx/check.py` already does -> FIRE IT.
- If a proposal says "render multiple angles and ask a VLM" without solving occlusion (like a
  staff blocking a forearm), resolution/zoom, 2D->3D localization, or false positives -> FIRE IT.
- If two workers propose essentially the same idea -> KEEP the sharper one, FIRE the duplicate.
- Enforce mass layoffs: keep AT MOST `max_survivors` agents (and fewer if quality is poor!).

Respond ONLY with valid JSON.
"""


def make_worker_roster(n_workers: int, round_idx: int, start_id: int = 1) -> list[dict[str, str]]:
    roster = []
    for i in range(n_workers):
        slug, lens = SPECIALIST_LENSES[(start_id - 1 + i) % len(SPECIALIST_LENSES)]
        wid = f"r{round_idx}-{start_id + i:02d}-{slug}"
        roster.append({"id": wid, "slug": slug, "lens": lens, "origin": "new_hire"})
    return roster


async def run_worker(
    client: GeminiClient,
    model: str,
    worker: dict[str, str],
    round_idx: int,
    shared_parts: list[dict[str, Any]],
    cached_content: str | None,
    *,
    prior_proposal: dict[str, Any] | None = None,
    boss_critique: str | None = None,
    graveyard_summary: str = "",
    survivor_titles: list[str] | None = None,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    lines = [
        f"ROUND {round_idx} | AGENT ID: {worker['id']}",
        f"YOUR SPECIALIST LENS:\n{worker['lens']}",
        "",
    ]
    if prior_proposal and boss_critique:
        lines.append(
            "YOU SURVIVED THE PREVIOUS LAYOFF ROUND, BUT YOUR JOB IS STILL ON THE LINE.\n"
            f"BOSS CRITIQUE OF YOUR PRIOR PROPOSAL:\n{boss_critique}\n\n"
            f"YOUR PRIOR PROPOSAL:\n{json.dumps(prior_proposal, indent=2)}\n\n"
            "Upgrade, harden, or combine your design to directly crush the Boss's critique. "
            "Do NOT resubmit the same draft unchanged."
        )
    elif graveyard_summary:
        lines.append(
            "YOU ARE A FRESH REPLACEMENT HIRE brought in after mass layoffs. "
            "Beat the current survivors with a sharper angle or a killer hybrid.\n"
            f"CURRENT SURVIVING TITLES (do not duplicate trivially): {survivor_titles or []}"
        )

    if graveyard_summary:
        lines.append(f"\nGRAVEYARD OF FIRED AGENTS (DO NOT REPEAT THESE MISTAKES):\n{graveyard_summary}")

    lines.append("\n" + WORKER_JSON_INSTRUCTIONS)
    prompt_text = "\n".join(lines)

    user_parts = (
        [{"text": prompt_text}]
        if cached_content
        else [*shared_parts, {"text": prompt_text}]
    )

    t0 = time.monotonic()
    try:
        raw, _ = await client.generate(
            model,
            user_parts,
            system_instruction=None if cached_content else WORKER_SYSTEM_PROMPT,
            cached_content=cached_content,
            response_mime_type="application/json",
            temperature=0.85 if not prior_proposal else 0.65,
            max_output_tokens=4096,
            thinking_level=thinking_level,
        )
        proposal = parse_json_lenient(raw)
        if not isinstance(proposal, dict) or not proposal.get("title"):
            raise ValueError("Missing 'title' in worker JSON")
        return {
            "id": worker["id"],
            "slug": worker["slug"],
            "origin": worker["origin"],
            "status": "ok",
            "elapsed_s": round(time.monotonic() - t0, 2),
            "proposal": proposal,
        }
    except Exception as e:
        return {
            "id": worker["id"],
            "slug": worker["slug"],
            "origin": worker["origin"],
            "status": "error",
            "elapsed_s": round(time.monotonic() - t0, 2),
            "error": str(e)[:260],
            "proposal": None,
        }


async def run_boss_judge(
    client: GeminiClient,
    model: str,
    round_idx: int,
    submissions: list[dict[str, Any]],
    max_survivors: int,
    shared_parts: list[dict[str, Any]],
    *,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    valid = [s for s in submissions if s["status"] == "ok" and s["proposal"]]
    compact_subs = [
        {"id": s["id"], "origin": s["origin"], "proposal": s["proposal"]}
        for s in valid
    ]
    judge_prompt = f"""\
ROUND {round_idx} AUDIT — {len(valid)} valid worker submissions.
MAXIMUM SURVIVORS ALLOWED THIS ROUND: {max_survivors} (keep fewer if fewer deserve to survive!).

Score EVERY submission on 4 axes (integer 0-10 each, total 0-40):
  - catches_real_defects: Would it undeniably catch the occluded forearm black bleed, staff bleed,
    and fingertip green bleed in the attached example(s), PLUS hidden backs/undersides/crevices?
  - novelty_vs_repo: Real leap beyond existing `indx/audit.py` + `indx/check.py` (0-3 if duplicate!)
  - concrete_engineering: Actionable math/rendering/API steps & thresholds, zero fluff
  - fp_and_cost: Realistic false-positive control, runtime, and cost per 3MF

SUBMISSIONS:
{json.dumps(compact_subs, indent=2)}

Return ONLY valid JSON:
{{
  "round_summary": "2-3 blunt sentences summarizing the quality of this round and why layoffs happened",
  "evaluations": [
    {{
      "id": "<exact worker id>",
      "verdict": "SURVIVED" | "FIRED",
      "scores": {{
        "catches_real_defects": 0,
        "novelty_vs_repo": 0,
        "concrete_engineering": 0,
        "fp_and_cost": 0
      }},
      "total": 0,
      "verdict_reason": "Sharp 1-sentence reason they survived or got insta-fired",
      "critique_for_next_round": "If SURVIVED, exact weakness they must fix next round; if FIRED, empty string"
    }}
  ]
}}
"""
    parsed: dict[str, Any] | None = None
    last_err: Exception | None = None
    for attempt in range(2):
        raw, _ = await client.generate(
            model,
            [*shared_parts, {"text": judge_prompt}],
            system_instruction=BOSS_JUDGE_SYSTEM,
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=16384,
            thinking_level=thinking_level,
        )
        try:
            parsed = parse_json_lenient(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("evaluations"), list):
                break
            raise ValueError("Boss JSON missing 'evaluations' list")
        except Exception as e:
            last_err = e
            print(f"  [retry] Boss JSON parse failed (attempt {attempt + 1}/2): {e}")
    if parsed is None:
        raise RuntimeError(f"Boss judge returned invalid JSON after retries: {last_err}")
    evals = parsed.get("evaluations", [])

    # Enforce hard survivor cap defensively even if the Boss was too generous
    for ev in evals:
        sc = ev.get("scores") or {}
        ev["total"] = int(
            sc.get("catches_real_defects", 0)
            + sc.get("novelty_vs_repo", 0)
            + sc.get("concrete_engineering", 0)
            + sc.get("fp_and_cost", 0)
        )
    evals.sort(key=lambda e: (-1 if e.get("verdict") == "SURVIVED" else 0, -e["total"]))

    kept = 0
    for ev in evals:
        if ev.get("verdict") == "SURVIVED":
            if kept < max_survivors:
                kept += 1
            else:
                ev["verdict"] = "FIRED"
                ev["verdict_reason"] = f"(Cut by cap: top {max_survivors} only) " + ev.get("verdict_reason", "")
    parsed["evaluations"] = evals
    return parsed


async def run_boss_synthesis(
    client: GeminiClient,
    model: str,
    final_survivors: list[dict[str, Any]],
    fired_highlights: list[str],
    shared_parts: list[dict[str, Any]],
    *,
    thinking_level: str | None = None,
) -> str:
    synth_prompt = f"""\
The swarm is done. Below are the FINAL SURVIVING proposals after multiple rounds of mass layoffs,
plus a short list of dead-end ideas that got fired.

FINAL SURVIVORS:
{json.dumps(final_survivors, indent=2)}

DEAD-END IDEAS ALREADY FIRED (for context on what we rejected):
{chr(10).join('- ' + x for x in fired_highlights[:20])}

Write a sharp, actionable Markdown architecture report for the engineer owning Meshy-Claude:
1. **Executive Recommendation**: The exact layered Paint-QA Gate to build (combining the best
   complementary parts of the survivors into one cohesive pipeline).
2. **How It Catches Every Real Failure Mode**: Trace specifically how it catches (a) the occluded
   forearm black bleed behind the staff, (b) fingertip/staff contact bleeds, (c) hidden undersides
   and backs, and (d) sculpted detail misses—without spamming false positives.
3. **Concrete Implementation Plan in This Repo**: Exact files/functions in `indx/` to add or extend,
   data flow, and CLI command (e.g. `indx_pipeline.py qa JOB`).
4. **Cost & Latency Budget per 3MF**: Realistic breakdown using Flash-Lite workers + stronger boss
   (and where explicit caching / Batch API helps).
5. **Ranked Surviving Proposals**: Brief summary of each surviving worker's unique contribution and
   what we grafted from it.
6. **What Got Fired & Why**: 5-8 lessons learned from the rejected ideas so we don't waste time on them.

Be crisp, concrete, and engineering-first. No filler.
"""
    text, _ = await client.generate(
        model,
        [*shared_parts, {"text": synth_prompt}],
        system_instruction=(
            "You are a principal computer-graphics and ML systems architect synthesizing the winning "
            "ideas from an adversarial agent swarm into a concrete, shippable QA pipeline."
        ),
        temperature=0.35,
        max_output_tokens=16384,
        thinking_level=thinking_level,
    )
    return text.strip()


def format_report(
    args: argparse.Namespace,
    worker_model: str,
    boss_model: str,
    rounds_log: list[dict[str, Any]],
    synthesis_md: str,
    usage: UsageTracker,
) -> str:
    lines = [
        "# Paint-QA Brainstorm Swarm Report",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Worker Model:** `{worker_model}` | **Boss Model:** `{boss_model}`",
        f"- **Config:** {args.workers} workers/round × {args.rounds} rounds (keep ratio {args.keep_ratio:.0%})",
        f"- **Attached Images:** {', '.join(str(p) for p in args.images) if args.images else 'none'}",
        f"- **API Calls:** {usage.calls} | **Total Cost:** `${usage.cost_usd:.4f}` "
        f"(in: {usage.input_tokens:,}, cached: {usage.cached_tokens:,}, "
        f"out: {usage.output_tokens:,}, thoughts: {usage.thought_tokens:,})",
        "",
        "---",
        "",
        synthesis_md,
        "",
        "---",
        "",
        "## Round-by-Round Firing Log",
        "",
    ]
    for r in rounds_log:
        lines.append(f"### Round {r['round']}")
        lines.append(f"> {r['boss'].get('round_summary', '')}")
        lines.append("")
        lines.append("| Status | Score | Agent | Proposal | Boss Verdict |")
        lines.append("| --- | ---: | --- | --- | --- |")
        sub_map = {s["id"]: s for s in r["submissions"]}
        for ev in r["boss"].get("evaluations", []):
            sid = ev["id"]
            title = (sub_map.get(sid, {}).get("proposal") or {}).get("title", "—").replace("|", "/")
            reason = ev.get("verdict_reason", "").replace("|", "/")
            badge = "SURVIVED" if ev.get("verdict") == "SURVIVED" else "FIRED"
            lines.append(f"| **{badge}** | {ev.get('total', 0)}/40 | `{sid}` | {title} | {reason} |")
        for s in r["submissions"]:
            if s["status"] != "ok":
                lines.append(f"| **ERROR** | 0/40 | `{s['id']}` | — | {s.get('error', '')[:120]} |")
        lines.append("")

    lines.append("## Token & Cost Breakdown")
    lines.append("")
    lines.append("| Model | Calls | Billable In | Cached In | Output | Thoughts | Cost (USD) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m, st in usage.by_model.items():
        lines.append(
            f"| `{m}` | {int(st['calls'])} | {int(st['input']):,} | {int(st['cached']):,} | "
            f"{int(st['output']):,} | {int(st['thoughts']):,} | `${st['cost_usd']:.4f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def estimate_dry_run(
    args: argparse.Namespace,
    worker_model: str,
    boss_model: str,
    shared_text_chars: int,
    n_images: int,
) -> None:
    est_ctx_tok = shared_text_chars // 4 + n_images * 600
    w_calls = args.workers * args.rounds
    w_out = w_calls * 800
    b_calls = args.rounds + 1
    b_in = b_calls * (est_ctx_tok + args.workers * 650)
    b_out = args.rounds * 2500 + 3500

    wp_in, wp_cache, wp_out = MODEL_PRICING.get(worker_model, (0.30, 0.03, 2.50))
    bp_in, _, bp_out = MODEL_PRICING.get(boss_model, (1.50, 0.15, 7.50))

    w_cost_cached = (est_ctx_tok * wp_in + (w_calls - 1) * est_ctx_tok * wp_cache + w_out * wp_out) / 1e6
    w_cost_uncached = (w_calls * est_ctx_tok * wp_in + w_out * wp_out) / 1e6
    b_cost = (b_in * bp_in + b_out * bp_out) / 1e6

    print("=== SWARM DRY RUN (zero API calls) ===")
    print(f"Worker model : {worker_model}  (${wp_in}/M in, ${wp_cache}/M cached, ${wp_out}/M out)")
    print(f"Boss model   : {boss_model}  (${bp_in}/M in, ${bp_out}/M out)")
    print(f"Schedule     : {args.workers} workers x {args.rounds} rounds (keep ratio {args.keep_ratio:.0%})")
    print(f"Shared ctx   : ~{est_ctx_tok:,} tokens ({shared_text_chars:,} chars + {n_images} image(s))")
    print(f"Est. cost    : ~${w_cost_cached + b_cost:.3f} (with cache) / ~${w_cost_uncached + b_cost:.3f} (no cache)")
    print(f"Output dir   : {args.out_dir}")
    print("\nRound 1 worker roster:")
    for w in make_worker_roster(args.workers, 1):
        print(f"  - {w['id']}: {w['lens'].split(':', 1)[0]}")


async def run_swarm(args: argparse.Namespace) -> int:
    worker_model = resolve_model(args.worker_model)
    boss_model = resolve_model(args.boss_model)

    problem = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else (args.prompt or DEFAULT_PROBLEM)
    repo_ctx = build_repo_context(args.context_files)

    shared_text = (
        f"## PROBLEM STATEMENT\n{problem.strip()}\n\n"
        f"## EXISTING REPO CAPABILITIES (DO NOT DUPLICATE)\n{repo_ctx}\n"
    )
    shared_parts: list[dict[str, Any]] = [{"text": shared_text}]

    image_paths: list[Path] = []
    for img in args.images:
        p = Path(img).expanduser().resolve()
        if not p.is_file():
            print(f"Error: image not found: {p}", file=sys.stderr)
            return 2
        image_paths.append(p)
        shared_parts.append({"text": f"Attached real failure example ({p.name}):"})
        shared_parts.append(encode_image_part(p))

    if args.dry_run:
        estimate_dry_run(args, worker_model, boss_model, len(shared_text), len(image_paths))
        return 0

    api_key = load_api_key()
    if not api_key:
        print(
            "Error: set GEMINI_API_KEY (or GOOGLE_API_KEY) in your shell or repo .env before running.",
            file=sys.stderr,
        )
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = GeminiClient(api_key, concurrency=args.concurrency)
    cache_name: str | None = None

    try:
        print(f"Swarm starting: {args.workers}x {worker_model} | Boss: {boss_model} | {args.rounds} rounds")
        if not args.no_cache:
            cache_name = await client.create_cache(worker_model, WORKER_SYSTEM_PROMPT, shared_parts, ttl_s=1200)
            if cache_name:
                print(f"  [cache] active: {cache_name} (90% off repeated worker input)")

        rounds_log: list[dict[str, Any]] = []
        survivors: list[dict[str, Any]] = []  # {worker, proposal, critique}
        fired_graveyard: list[str] = []
        next_hire_num = 1

        for r in range(1, args.rounds + 1):
            print(f"\n=== ROUND {r}/{args.rounds} ===")
            tasks = []

            # Existing survivors defend their seats
            for surv in survivors:
                w = dict(surv["worker"])
                w["origin"] = f"survivor_from_r{r - 1}"
                tasks.append(
                    run_worker(
                        client,
                        worker_model,
                        w,
                        r,
                        shared_parts,
                        cache_name,
                        prior_proposal=surv["proposal"],
                        boss_critique=surv["critique"],
                        graveyard_summary="\n".join(f"- {g}" for g in fired_graveyard[-18:]),
                        thinking_level=args.worker_thinking,
                    )
                )

            # Fill remaining slots with fresh replacement hires
            n_new = max(0, args.workers - len(survivors))
            new_roster = make_worker_roster(n_new, r, start_id=next_hire_num)
            next_hire_num += n_new
            surv_titles = [s["proposal"].get("title", "") for s in survivors]
            for w in new_roster:
                tasks.append(
                    run_worker(
                        client,
                        worker_model,
                        w,
                        r,
                        shared_parts,
                        cache_name,
                        graveyard_summary="\n".join(f"- {g}" for g in fired_graveyard[-18:]),
                        survivor_titles=surv_titles,
                        thinking_level=args.worker_thinking,
                    )
                )

            t0 = time.monotonic()
            submissions = await asyncio.gather(*tasks)
            ok_subs = [s for s in submissions if s["status"] == "ok"]
            err_subs = [s for s in submissions if s["status"] != "ok"]
            print(
                f"  Workers done in {time.monotonic() - t0:.1f}s: "
                f"{len(ok_subs)} ok, {len(err_subs)} errors | running cost ${client.usage.cost_usd:.4f}"
            )
            if not ok_subs:
                print("  All workers failed this round; aborting.", file=sys.stderr)
                return 1

            max_surv = max(2, min(len(ok_subs), round(len(ok_subs) * args.keep_ratio)))
            if r == args.rounds:
                max_surv = min(max_surv, 5)

            print(f"  Boss ({boss_model}) auditing {len(ok_subs)} proposals (max survivors: {max_surv})...")
            t_b = time.monotonic()
            boss = await run_boss_judge(
                client,
                boss_model,
                r,
                submissions,
                max_surv,
                shared_parts,
                thinking_level=args.boss_thinking,
            )
            print(f"  Boss verdict in {time.monotonic() - t_b:.1f}s: {boss.get('round_summary', '')}")

            sub_map = {s["id"]: s for s in ok_subs}
            worker_meta_map = {s["worker"]["id"]: s["worker"] for s in survivors}
            for w in new_roster:
                worker_meta_map[w["id"]] = w

            next_survivors: list[dict[str, Any]] = []
            for ev in boss.get("evaluations", []):
                sid = ev["id"]
                sub = sub_map.get(sid)
                if not sub:
                    continue
                title = sub["proposal"].get("title", "untitled")
                verdict = ev.get("verdict", "FIRED")
                total = ev.get("total", 0)
                reason = ev.get("verdict_reason", "")
                tag = "SURVIVED" if verdict == "SURVIVED" else "FIRED   "
                print(f"    [{tag}] {total:2d}/40  {sid:32s} | {title} -- {reason}")
                if verdict == "SURVIVED":
                    next_survivors.append(
                        {
                            "worker": worker_meta_map.get(
                                sid, {"id": sid, "slug": sub["slug"], "lens": "", "origin": "survivor"}
                            ),
                            "proposal": sub["proposal"],
                            "critique": ev.get("critique_for_next_round", "Sharpen concrete thresholds and edge cases."),
                            "score": total,
                        }
                    )
                else:
                    fired_graveyard.append(f"{title}: {reason}")

            survivors = next_survivors
            rounds_log.append({"round": r, "submissions": submissions, "boss": boss})
            print(f"  Survivors advancing: {len(survivors)} | cumulative cost: ${client.usage.cost_usd:.4f}")

        print(f"\n=== FINAL SYNTHESIS ({boss_model}) ===")
        final_payload = [
            {"id": s["worker"]["id"], "score": s.get("score", 0), "proposal": s["proposal"]}
            for s in survivors
        ]
        synthesis_md = await run_boss_synthesis(
            client,
            boss_model,
            final_payload,
            fired_graveyard,
            shared_parts,
            thinking_level=args.boss_thinking,
        )

        report_md = format_report(args, worker_model, boss_model, rounds_log, synthesis_md, client.usage)
        report_path = out_dir / "SWARM_REPORT.md"
        transcript_path = out_dir / "swarm_transcript.json"
        report_path.write_text(report_md, encoding="utf-8")
        transcript_path.write_text(
            json.dumps(
                {
                    "worker_model": worker_model,
                    "boss_model": boss_model,
                    "rounds": rounds_log,
                    "final_survivors": final_payload,
                    "usage": {
                        "calls": client.usage.calls,
                        "input_tokens": client.usage.input_tokens,
                        "cached_tokens": client.usage.cached_tokens,
                        "output_tokens": client.usage.output_tokens,
                        "thought_tokens": client.usage.thought_tokens,
                        "cost_usd": round(client.usage.cost_usd, 6),
                        "by_model": client.usage.by_model,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nDone! Total cost: ${client.usage.cost_usd:.4f} ({client.usage.calls} calls)")
        print(f"Report    : {report_path}")
        print(f"Transcript: {transcript_path}")
        return 0
    finally:
        await client.delete_cache(cache_name)
        await client.close()


def build_parser() -> argparse.ArgumentParser:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = argparse.ArgumentParser(
        description="Evolutionary Gemini swarm (cheap Flash-Lite workers + strict Boss with mass layoffs)."
    )
    p.add_argument(
        "--worker-model",
        default="gemini-3.5-flash-lite",
        help="Worker model ID or alias (2.5-flash-lite, 3.1-flash-lite, 3.5-flash-lite). Default: gemini-3.5-flash-lite",
    )
    p.add_argument(
        "--boss-model",
        default="gemini-4-hydrogen",
        help="Boss/auditor model ID or alias (3.8-flash, 4-hydrogen). Default: gemini-4-hydrogen",
    )
    p.add_argument("--workers", type=int, default=16, help="Workers per round (default: 16)")
    p.add_argument("--rounds", type=int, default=3, help="Evolutionary layoff rounds (default: 3)")
    p.add_argument(
        "--keep-ratio",
        type=float,
        default=0.35,
        help="Max fraction of workers surviving each round (default: 0.35 -> ~65%% fired)",
    )
    p.add_argument(
        "--images",
        nargs="*",
        default=[],
        help="One or more failure screenshots to attach to every worker and boss call",
    )
    p.add_argument(
        "--context-files",
        nargs="*",
        default=DEFAULT_CONTEXT_FILES,
        help="Repo files to digest into shared context so workers don't duplicate existing checks",
    )
    p.add_argument("--prompt", default="", help="Custom problem prompt (overrides default paint-QA prompt)")
    p.add_argument("--prompt-file", default="", help="Path to text/markdown problem prompt")
    p.add_argument(
        "--worker-thinking",
        default="low",
        choices=["minimal", "low", "medium", "high"],
        help="Thinking level for 3.x/4.x worker models (ignored on 2.5). Default: low",
    )
    p.add_argument(
        "--boss-thinking",
        default="medium",
        choices=["minimal", "low", "medium", "high"],
        help="Thinking level for 3.x/4.x boss models. Default: medium",
    )
    p.add_argument("--concurrency", type=int, default=12, help="Max concurrent Gemini requests (default: 12)")
    p.add_argument("--no-cache", action="store_true", help="Disable explicit Gemini context caching")
    p.add_argument("--dry-run", action="store_true", help="Show roster & estimated cost without calling the API")
    p.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "jobs" / f"_swarm_{stamp}"),
        help="Directory for SWARM_REPORT.md and swarm_transcript.json",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(run_swarm(args))


if __name__ == "__main__":
    raise SystemExit(main())
