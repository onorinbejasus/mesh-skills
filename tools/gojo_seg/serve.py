"""Text-prompted image segmentation service (runs on gojo, Intel Arc via PyTorch XPU).

Grounding DINO finds boxes for words ("eyebrow", "sideburn"), SAM 2 turns each box into a pixel mask.
Binds to 127.0.0.1 only: the Mac reaches it through an SSH tunnel that also owns this process, so the
service (and its GPU memory) goes away when the tunnel closes.

POST /segment  {"images": [png base64...], "prompts": ["eyebrow", ...],
                "box_threshold": 0.3, "text_threshold": 0.25}
-> {"results": [ {prompt: {"mask": png base64 (0/255, union of detections), "boxes": [[x0,y0,x1,y1,score]...]}}
                 per image ]}
GET /health -> device and model names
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
        self._lock = threading.Lock()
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


def b64png(a: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--selftest", action="store_true", help="load models, run one image, exit")
    ap.add_argument("--device", help="xpu, xpu:N or cpu (default: the Arc Pro B60 if visible, else any XPU)")
    ap.add_argument("--fp32", action="store_true", help="disable bfloat16 autocast on XPU")
    ap.add_argument("--batch-size", type=int, default=4, help="Grounding DINO image batch size")
    a = ap.parse_args()
    if a.device:
        dev, cpu_fallback = a.device, False
    else:
        dev, cpu_fallback = pick_device()
    seg = Segmenter(dev, use_bf16=not a.fp32, batch_size=a.batch_size)

    if a.selftest:
        img = Image.new("RGB", (512, 512), (230, 200, 180))
        from PIL import ImageDraw
        ImageDraw.Draw(img).ellipse((150, 150, 360, 360), fill=(200, 30, 30))
        t = time.time()
        boxes = seg.detect(img, "red circle", 0.25, 0.2)
        m, _ = seg.masks(img, boxes)
        print(f"selftest: {len(boxes)} boxes, mask {m.sum()} px (expect ~34,600), {time.time() - t:.2f}s", flush=True)
        return 0

    from fastapi import FastAPI
    import uvicorn
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"device": seg.device, "dtype": seg.dtype_label, "batch_size": seg.batch_size,
                "cpu_fallback": cpu_fallback, "detector": DINO_ID, "segmenter": seg.sam_name}

    @app.post("/segment")
    def segment(req: dict):
        try:
            with seg._lock:
                return _segment(req)
        except Exception:                            # send the traceback back so the Mac can show it
            import traceback
            from fastapi.responses import JSONResponse
            return JSONResponse({"error": traceback.format_exc()}, status_code=500)

    def _segment(req: dict):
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

    print(f"READY http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
