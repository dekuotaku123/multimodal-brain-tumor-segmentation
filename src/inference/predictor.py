"""Volume-level inference: preprocess -> 2.5D slice-wise prediction -> reassemble
in the original grid -> threshold -> hierarchical BraTS label map."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import context_stack
from ..data.labels import brats_to_regions, regions_to_brats
from ..data.preprocess import preprocess_case, uncrop
from ..models import build_model


@torch.no_grad()
def predict_slices(model, img: np.ndarray, context: int, device, batch_size=16, amp=True, tta_flip=False):
    """img (Zk,4,H,W) float -> probabilities (3,Zk,H,W) float32."""
    model.eval()
    zk = img.shape[0]
    out = np.zeros((3, zk) + img.shape[-2:], dtype=np.float32)
    use_amp = amp and device.type == "cuda"
    for s in range(0, zk, batch_size):
        zs = range(s, min(s + batch_size, zk))
        x = torch.from_numpy(np.stack([context_stack(img, z, context) for z in zs]).astype(np.float32)).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
            if tta_flip:
                logits = (logits + model(x.flip(-1)).flip(-1)) / 2
        out[:, s:s + len(zs)] = torch.sigmoid(logits.float()).cpu().numpy().transpose(1, 0, 2, 3)
    return out


def load_checkpoint_model(ckpt_path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = ckpt["model"]
    text = (sd["tokens.emb"], sd["tokens.mask"]) if "tokens.emb" in sd and "tokens.mask" in sd else None
    if cfg["model"].get("tsa") == "learned":
        cfg["model"]["n_learned_tokens"] = sd["tokens.emb"].shape[0]
    model = build_model(cfg, text=text)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg, device, ckpt


class Predictor:
    def __init__(self, ckpt_path, device=None, threshold=0.5):
        self.model, self.cfg, self.device, ckpt = load_checkpoint_model(ckpt_path, device)
        self.ckpt_path = str(ckpt_path)
        self.threshold = threshold
        self.context = self.cfg["data"]["context"]
        self.info = {
            "experiment": self.cfg.get("name"),
            "model": self.cfg["model"],
            "epoch": ckpt.get("epoch"),
            "best_val_dice": ckpt.get("best_metric"),
            "device": str(self.device),
            "parameters": int(sum(p.numel() for p in self.model.parameters())),
            "input": f"{4 * (2 * self.context + 1)}x{self.cfg['data']['crop']}x{self.cfg['data']['crop']} "
                     f"(2.5D: {2 * self.context + 1} slices x T1,T1ce,T2,FLAIR)",
            "threshold": threshold,
        }

    def predict(self, case_id, vols, affine, zooms, label=None):
        t0 = time.time()
        img, seg, meta = preprocess_case(case_id, vols, affine, zooms, label, crop=self.cfg["data"]["crop"])
        t1 = time.time()
        probs_crop = predict_slices(self.model, img, self.context, self.device)
        t2 = time.time()
        probs = uncrop(probs_crop, meta)  # (3,X,Y,Z)
        raw = (probs > self.threshold).astype(np.uint8)
        # hierarchy enforcement (the only post-processing): TC <- TC u ET, WT <- WT u TC u ET,
        # so report volumes, metrics and the exported label map are mutually consistent
        labelmap = regions_to_brats(raw)
        regions = brats_to_regions(labelmap)
        return {
            "meta": meta.to_dict(),
            "probs": probs,
            "regions": regions,
            "labelmap": labelmap,
            "timing": {"preprocess_s": t1 - t0, "inference_s": t2 - t1},
        }
