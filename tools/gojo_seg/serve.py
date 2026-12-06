"""Image segmentation & background removal service (runs on gojo, Intel Arc via PyTorch XPU).

Models are lazy-loaded on first request so background removal doesn't pay the startup cost of
Grounding DINO + SAM 2 (and vice versa).
Binds to 127.0.0.1 only: the Mac reaches it through an SSH tunnel that also owns this process, so the
service (and its GPU memory) goes away when the tunnel closes.

POST /segment   {"images": [png base64...], "prompts": ["eyebrow", ...],
                 "box_threshold": 0.3, "text_threshold": 0.25}
-> {"results": [ {prompt: {"mask": png base64 (0/255, union of detections), "boxes": [[x0,y0,x1,y1,score]...]}}
                 per image ]}

POST /remove-bg {"images": [png/jpg base64...], "image_size": 1024, "batch_size": 4}
-> {"masks": [png base64 (8-bit L alpha 0..255) per image], "model": "PramaLLC/BEN3", "device": ..., "elapsed_s": ...}

GET /health -> device, dtype, loaded models
"""
from __future__ import annotations

import argparse
import base64
import builtins
import contextlib
import io
import sys
import threading
import time

import numpy as np
import torch
from PIL import Image

_print = builtins.print


def print(*a, **k):                                  # noqa: A001  logging must never take the service down
    try:
        _print(*a, **k)
    except OSError:
        pass


DINO_ID = "IDEA-Research/grounding-dino-base"
SAM2_ID = "facebook/sam2.1-hiera-large"
SAM1_ID = "facebook/sam-vit-huge"
BEN3_ID = "PramaLLC/BEN3"


def pick_device(prefer: str = "B60") -> tuple[str, bool]:
    """Return (device_string, fell_back_to_cpu)."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        names = [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())]
        idx = next((i for i, n in enumerate(names) if prefer.lower() in n.lower()), 0)
        print(f"xpu devices: {names}; using {idx}", flush=True)
        return f"xpu:{idx}", False
    print("WARNING: no XPU device, running on CPU", flush=True)
    return "cpu", True


class Segmenter:
    def __init__(self, device: str, use_bf16: bool = True, batch_size: int = 4):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.use_bf16 = bool(use_bf16 and device.startswith("xpu"))
        t = time.time()
        self.dino_proc = AutoProcessor.from_pretrained(DINO_ID)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(device).eval()
        try:
            from transformers import Sam2Model, Sam2Processor
            self.sam_proc = Sam2Processor.from_pretrained(SAM2_ID)
            self.sam = Sam2Model.from_pretrained(SAM2_ID).to(device).eval()
            self.sam_name, self.sam2 = SAM2_ID, True
        except Exception as e:                       # older transformers or no SAM 2 port: SAM 1
            print(f"SAM 2 unavailable ({e}); using SAM 1", flush=True)
            from transformers import SamModel, SamProcessor
            self.sam_proc = SamProcessor.from_pretrained(SAM1_ID)
            self.sam = SamModel.from_pretrained(SAM1_ID).to(device).eval()
            self.sam_name, self.sam2 = SAM1_ID, False
        self.dtype_label = "bfloat16-autocast" if self.use_bf16 else "float32"
        print(f"models loaded in {time.time() - t:.0f}s: {DINO_ID} + {self.sam_name} on {device} ({self.dtype_label})",
              flush=True)

    def _autocast(self):
        if self.use_bf16:
            return torch.amp.autocast(device_type="xpu", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @torch.inference_mode()
    def detect_batch(self, imgs: list[Image.Image], prompt: str, box_t: float, text_t: float) -> list[list[list[float]]]:
        """Run Grounding DINO across a list of images in batches of self.batch_size."""
        text = prompt.strip().lower().rstrip(".") + "."
        all_boxes: list[list[list[float]]] = []
        for i in range(0, len(imgs), self.batch_size):
            chunk = imgs[i:i + self.batch_size]
            inp = self.dino_proc(images=chunk, text=[text] * len(chunk), return_tensors="pt").to(self.device)
            with self._autocast():
                out = self.dino(**inp)
            sizes = [im.size[::-1] for im in chunk]
            try:
                res = self.dino_proc.post_process_grounded_object_detection(
                    out, inp.input_ids, threshold=box_t, text_threshold=text_t, target_sizes=sizes)
            except TypeError:                        # older argument name
                res = self.dino_proc.post_process_grounded_object_detection(
                    out, inp.input_ids, box_threshold=box_t, text_threshold=text_t, target_sizes=sizes)
            for r in res:
                all_boxes.append([[*map(float, b.tolist()), float(s)] for b, s in zip(r["boxes"].cpu(), r["scores"].cpu())])
        return all_boxes

    @torch.inference_mode()
    def detect(self, img: Image.Image, prompt: str, box_t: float, text_t: float) -> list[list[float]]:
        return self.detect_batch([img], prompt, box_t, text_t)[0]

    @torch.inference_mode()
    def masks(self, img: Image.Image, boxes: list[list[float]], image_embeddings=None) -> tuple[np.ndarray, object]:
        """Segment union of boxes on `img`, optionally reusing cached SAM image embeddings."""
        if not boxes:
            return np.zeros(img.size[::-1], bool), image_embeddings
        inp = self.sam_proc(images=img, input_boxes=[[b[:4] for b in boxes]], return_tensors="pt").to(self.device)
        with self._autocast():
            if hasattr(self.sam, "get_image_embeddings"):
                if image_embeddings is None:
                    image_embeddings = self.sam.get_image_embeddings(inp["pixel_values"])
                call_inp = {k: v for k, v in inp.items() if k != "pixel_values"}
                try:
                    out = self.sam(**call_inp, image_embeddings=image_embeddings, multimask_output=False)
                except TypeError:
                    image_embeddings = None
                    out = self.sam(**inp, multimask_output=False)
            else:
                out = self.sam(**inp, multimask_output=False)
        pred = out.pred_masks.float().cpu()
        if self.sam2:
            m = self.sam_proc.post_process_masks(pred, inp["original_sizes"].cpu())[0]
        else:
            m = self.sam_proc.post_process_masks(pred, inp["original_sizes"].cpu(),
                                                 inp["reshaped_input_sizes"].cpu())[0]
        m = np.asarray(m).astype(bool)               # (boxes, 1, H, W)
        return m.reshape(-1, *m.shape[-2:]).any(0), image_embeddings


class BgRemover:
    """Foreground alpha matting with PramaLLC/BEN3 (DINOv3 ViT-B/16 + DPT multi-hypothesis head)."""

    @staticmethod
    def _load_ben3(device: str, image_size: int):
        from ben3 import BEN3
        from ben3.model import DPTSegmentation
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(repo_id=BEN3_ID, filename="ben3.pth")
        try:
            return BEN3(ckpt_path, image_size=int(image_size), device=device, use_fp16=False)
        except RuntimeError as e:
            if "encoder.model.layer." not in str(e):
                raise
            # transformers 5.x moved DINOv3ViTModel's `layer.*` under `model.layer.*`; remap cleanly
            inst = object.__new__(BEN3)
            inst.image_size = int(image_size)
            inst._requested_fp16 = False
            inst.device = torch.device(device)
            inst.use_fp16 = False
            inst.fp = torch.float32
            inst.amp_dtype = torch.float16
            inst.model = DPTSegmentation().to(device=inst.device, dtype=inst.fp).eval()
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            remapped = {
                (k.replace("encoder.layer.", "encoder.model.layer.", 1) if k.startswith("encoder.layer.") else k): v
                for k, v in sd.items()
            }
            inst.model.load_state_dict(remapped, strict=True)
            inst._imagenet_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32,
                                               device=inst.device).view(1, 3, 1, 1)
            inst._imagenet_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32,
                                              device=inst.device).view(1, 3, 1, 1)
            inst._compiled = False
            inst._compile_mode = "reduce-overhead"
            print("remapped BEN3 DINOv3 encoder.layer.* -> encoder.model.layer.* for transformers 5.x", flush=True)
            return inst

    def __init__(self, device: str, use_bf16: bool = True, image_size: int = 1024):
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.startswith("xpu"))
        self.dtype_label = "bfloat16-autocast" if self.use_bf16 else "float32"
        t = time.time()
        self.model = self._load_ben3(device=device, image_size=image_size)
        print(f"bg model loaded in {time.time() - t:.1f}s: {BEN3_ID} on {device} ({self.dtype_label})", flush=True)

    def _autocast(self):
        if self.use_bf16:
            return torch.amp.autocast(device_type="xpu", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @torch.inference_mode()
    def masks(self, imgs: list[Image.Image], image_size: int | None = None,
              batch_size: int = 4) -> list[np.ndarray]:
        """Return list of uint8 (H, W) alpha masks (0..255) matching each input image's size."""
        if not imgs:
            return []
        bs = max(1, int(batch_size))
        prev_size = self.model.image_size
        if image_size is not None and int(image_size) > 0:
            self.model.image_size = int(image_size)
        try:
            out: list[np.ndarray] = []
            for i in range(0, len(imgs), bs):
                chunk = imgs[i:i + bs]
                with self._autocast():
                    out.extend(self.model.predict_masks(chunk))
            return out
        finally:
            self.model.image_size = prev_size


def b64png(a: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--selftest", action="store_true", help="load seg models, run one image, exit")
    ap.add_argument("--selftest-bg", action="store_true", help="load BEN3, run one image, exit")
    ap.add_argument("--preload", choices=["none", "seg", "bg", "all"], default="none",
                    help="models to load at startup (default: none, lazy-load on first request)")
    ap.add_argument("--device", help="xpu, xpu:N or cpu (default: the Arc Pro B60 if visible, else any XPU)")
    ap.add_argument("--fp32", action="store_true", help="disable bfloat16 autocast on XPU")
    ap.add_argument("--batch-size", type=int, default=4, help="default image batch size")
    a = ap.parse_args()
    if a.device:
        dev, cpu_fallback = a.device, False
    else:
        dev, cpu_fallback = pick_device()
    use_bf16 = not a.fp32
    dtype_label = "bfloat16-autocast" if (use_bf16 and dev.startswith("xpu")) else "float32"

    gpu_lock = threading.Lock()
    models: dict[str, object] = {"seg": None, "bg": None}

    def get_seg() -> Segmenter:
        if models["seg"] is None:
            models["seg"] = Segmenter(dev, use_bf16=use_bf16, batch_size=a.batch_size)
        return models["seg"]

    def get_bg() -> BgRemover:
        if models["bg"] is None:
            models["bg"] = BgRemover(dev, use_bf16=use_bf16)
        return models["bg"]

    if a.selftest or a.selftest_bg:
        img = Image.new("RGB", (512, 512), (230, 200, 180))
        from PIL import ImageDraw
        ImageDraw.Draw(img).ellipse((150, 150, 360, 360), fill=(200, 30, 30))
        if a.selftest:
            seg = get_seg()
            t = time.time()
            boxes = seg.detect(img, "red circle", 0.25, 0.2)
            m, _ = seg.masks(img, boxes)
            print(f"selftest: {len(boxes)} boxes, mask {m.sum()} px (expect ~34,600), {time.time() - t:.2f}s",
                  flush=True)
        if a.selftest_bg:
            bg = get_bg()
            t = time.time()
            m = bg.masks([img])[0]
            fg = int((m > 127).sum())
            print(f"selftest-bg: mask shape {m.shape}, fg {fg} px ({100 * fg / m.size:.1f}%), {time.time() - t:.2f}s",
                  flush=True)
        return 0

    if a.preload in ("seg", "all"):
        get_seg()
    if a.preload in ("bg", "all"):
        get_bg()

    from fastapi import FastAPI
    import uvicorn
    app = FastAPI()

    @app.get("/health")
    def health():
        seg = models["seg"]
        return {
            "device": dev,
            "dtype": dtype_label,
            "batch_size": a.batch_size,
            "cpu_fallback": cpu_fallback,
            "detector": DINO_ID,
            "segmenter": seg.sam_name if seg is not None else SAM2_ID,
            "bg_remover": BEN3_ID,
            "loaded": [k for k, v in models.items() if v is not None],
        }

    @app.post("/segment")
    def segment(req: dict):
        try:
            with gpu_lock:
                return _segment(get_seg(), req)
        except Exception:                            # send the traceback back so the Mac can show it
            import traceback
            from fastapi.responses import JSONResponse
            return JSONResponse({"error": traceback.format_exc()}, status_code=500)

    def _segment(seg: Segmenter, req: dict):
        t = time.time()
        bt, tt = float(req.get("box_threshold", 0.3)), float(req.get("text_threshold", 0.25))
        # boxes bigger than this share of the image are dropped before SAM: "arm" also boxes the whole figure,
        # and that mask would swallow the real detections in the union
        max_box = float(req.get("max_box", 1.0))
        imgs = [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB") for s in req["images"]]
        prompts = req["prompts"]
        # 1. Batched Grounding DINO per prompt across all views
        det_by_prompt = {p: seg.detect_batch(imgs, p, bt, tt) for p in prompts}
        # 2. SAM per image, reusing image embeddings across all prompts that detected boxes on that view
        results = []
        for idx, img in enumerate(imgs):
            area = img.size[0] * img.size[1]
            emb = None
            per = {}
            for p in prompts:
                boxes = [b for b in det_by_prompt[p][idx] if (b[2] - b[0]) * (b[3] - b[1]) <= max_box * area]
                if not boxes:
                    per[p] = {"mask": "", "boxes": []}
                    continue
                m, emb = seg.masks(img, boxes, image_embeddings=emb)
                per[p] = {"mask": b64png((m * 255).astype(np.uint8)) if m.any() else "", "boxes": boxes}
            results.append(per)
        print(f"segment: {len(imgs)} images x {len(prompts)} prompts in {time.time() - t:.1f}s ({seg.dtype_label})",
              flush=True)
        return {"results": results}

    @app.post("/remove-bg")
    def remove_bg(req: dict):
        try:
            with gpu_lock:
                return _remove_bg(get_bg(), req)
        except Exception:
            import traceback
            from fastapi.responses import JSONResponse
            return JSONResponse({"error": traceback.format_exc()}, status_code=500)

    def _remove_bg(bg: BgRemover, req: dict):
        t = time.time()
        image_size = int(req.get("image_size", 1024))
        batch_size = int(req.get("batch_size", a.batch_size))
        imgs = [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB") for s in req["images"]]
        masks = bg.masks(imgs, image_size=image_size, batch_size=batch_size)
        elapsed = time.time() - t
        print(f"remove-bg: {len(imgs)} image(s) @ {image_size}px in {elapsed:.2f}s ({bg.dtype_label})", flush=True)
        return {
            "masks": [b64png(m) for m in masks],
            "model": BEN3_ID,
            "device": bg.device,
            "dtype": bg.dtype_label,
            "elapsed_s": round(elapsed, 3),
        }

    print(f"READY http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
