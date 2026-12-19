"""Resumable training loop: AMP (bf16), gradient accumulation, warmup+cosine LR,
early stopping on validation mean Dice (per-patient 3D), checkpointing, logging."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import SliceDataset, ThreadedBatchLoader, TumorOversampler
from .gpu_aug import gpu_augment
from ..data.labels import brats_to_regions
from ..evaluation.metrics import case_metrics, aggregate
from ..inference.predictor import predict_slices
from ..losses.dice_focal import build_loss
from ..models import build_model, count_parameters


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    # give each DataLoader worker a distinct numpy stream (augmentation uses np.random)
    np.random.seed((torch.initial_seed() + worker_id) % 2 ** 32)


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f


@torch.no_grad()
def validate_cases(model, cache_dir, case_ids, context, device, compute_hd=False):
    """Per-patient Dice on the cropped cache volumes (fast, used during training).
    The final reported test metrics are computed in the original grid by scripts/evaluate.py."""
    per = []
    for cid in case_ids:
        d = Path(cache_dir) / cid
        img = np.load(d / "image.npy")  # float16, freed after the case; predict_slices converts per batch
        seg = np.load(d / "seg.npy")
        probs = predict_slices(model, img, context, device, batch_size=32)
        pred = (probs > 0.5).astype(np.uint8)
        gt = brats_to_regions(seg)
        per.append(case_metrics(pred, gt, compute_hd=compute_hd))
    return aggregate(per)


class Trainer:
    def __init__(self, cfg, cache_dir, split, out_dir, device=None):
        self.cfg, self.cache_dir, self.split = cfg, cache_dir, split
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        t = cfg["train"]
        seed_everything(t["seed"])
        self.model = build_model(cfg).to(self.device)
        self.loss_fn = build_loss(cfg)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        self.steps_per_epoch = math.ceil(t["samples_per_epoch"] / (t["batch_size"] * t["grad_accum"]))
        self.total_steps = self.steps_per_epoch * t["epochs"]
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(t["warmup_steps"], self.total_steps))
        self.gpu_loader = t.get("loader", "dataloader") == "threads"
        self.train_ds = SliceDataset(cache_dir, split["train"], cfg["data"]["context"], augment=not self.gpu_loader,
                                     raw=self.gpu_loader,
                                     samples_per_epoch=t["samples_per_epoch"],
                                     tumor_fraction=t["tumor_fraction"], seed=t["seed"])
        rng = random.Random(t["seed"])
        val = list(split["val"])
        self.val_ids = sorted(rng.sample(val, min(t.get("val_cases", len(val)), len(val))))
        self.start_epoch, self.best, self.bad_epochs = 0, -1.0, 0
        self.history = []
        self.log_path = self.out / "train_log.jsonl"
        self.n_params = count_parameters(self.model)
        self._maybe_resume()

    # ---- checkpointing ----
    def _state(self, epoch):
        return {
            "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(), "epoch": epoch, "best_metric": self.best,
            "bad_epochs": self.bad_epochs, "history": self.history, "config": self.cfg,
            "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "ds": self.train_ds.rng.bit_generator.state},
        }

    def _maybe_resume(self):
        last = self.out / "last.pt"
        if not last.exists():
            return
        ck = torch.load(last, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        self.start_epoch = ck["epoch"] + 1
        self.best, self.bad_epochs, self.history = ck["best_metric"], ck["bad_epochs"], ck["history"]
        r = ck["rng"]
        random.setstate(r["py"]); np.random.set_state(r["np"]); torch.set_rng_state(r["torch"])
        if r["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r["cuda"])
        self.train_ds.rng.bit_generator.state = r["ds"]
        print(f"Resumed from epoch {ck['epoch']} (best={self.best:.4f})", flush=True)

    def _save(self, epoch, is_best):
        st = self._state(epoch)
        tmp = self.out / "last.pt.tmp"
        torch.save(st, tmp)
        tmp.replace(self.out / "last.pt")
        if is_best:
            torch.save({"model": st["model"], "config": self.cfg, "epoch": epoch, "best_metric": self.best},
                       self.out / "best.pt")

    # ---- loop ----
    def train(self):
        t = self.cfg["train"]
        use_amp = t.get("amp", True) and self.device.type == "cuda"
        (self.out / "config.json").write_text(json.dumps(self.cfg, indent=2))
        print(f"[{self.cfg['name']}] params={self.n_params/1e6:.2f}M device={self.device} "
              f"steps/epoch={self.steps_per_epoch} val_cases={len(self.val_ids)}", flush=True)
        for epoch in range(self.start_epoch, t["epochs"]):
            if self.bad_epochs >= t["patience"]:
                print("Early stopping already triggered.")
                break
            self.train_ds.resample()
            if self.gpu_loader and not hasattr(self, "_loader"):
                self._loader = ThreadedBatchLoader(self.train_ds, t["batch_size"], threads=t.get("loader_threads", 4))
            if not hasattr(self, "_loader"):
                nw = t["num_workers"]
                self._loader = DataLoader(self.train_ds, batch_size=t["batch_size"],
                                          sampler=TumorOversampler(self.train_ds), num_workers=nw,
                                          pin_memory=True, drop_last=True, persistent_workers=nw > 0, worker_init_fn=_worker_init,
                                          prefetch_factor=4 if nw > 0 else None)
            loader = self._loader
            self.model.train()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0, losses, comps = time.time(), [], {}
            self.opt.zero_grad(set_to_none=True)
            for i, (x, y) in enumerate(loader):
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                if self.gpu_loader:
                    x, y = gpu_augment(x.float(), y.float())
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = self.model(x)
                loss, parts = self.loss_fn(logits, y)
                (loss / t["grad_accum"]).backward()
                if (i + 1) % t["grad_accum"] == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), t["grad_clip"])
                    self.opt.step()
                    self.sched.step()
                    self.opt.zero_grad(set_to_none=True)
                losses.append(loss.item())
                for k, v in parts.items():
                    comps.setdefault(k, []).append(v)
            train_time = time.time() - t0
            peak_mem = torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.type == "cuda" else 0.0
            v0 = time.time()
            val = validate_cases(self.model, self.cache_dir, self.val_ids, self.cfg["data"]["context"], self.device)
            val_loss = self._val_loss()
            metric = val["mean_dice"]
            is_best = metric > self.best
            if is_best:
                self.best, self.bad_epochs = metric, 0
            else:
                self.bad_epochs += 1
            rec = {
                "epoch": epoch, "train_loss": float(np.mean(losses)),
                **{k: float(np.mean(v)) for k, v in comps.items()},
                "val_loss": val_loss, "val_dice_WT": val["WT"]["dice"]["mean"], "val_dice_TC": val["TC"]["dice"]["mean"],
                "val_dice_ET": val["ET"]["dice"]["mean"], "val_mean_dice": metric, "lr": self.sched.get_last_lr()[0],
                "train_time_s": train_time, "val_time_s": time.time() - v0, "peak_gpu_mem_gb": peak_mem,
            }
            if hasattr(self.model, "tsa3"):
                rec["tsa_gates"] = [float(torch.tanh(g)) for g in (self.model.tsa3.gate_attn, self.model.tsa3.gate_ff,
                                                                     self.model.tsa4.gate_attn, self.model.tsa4.gate_ff)]
            self.history.append(rec)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self._save(epoch, is_best)
            print(f"ep {epoch:3d} loss {rec['train_loss']:.4f} vloss {val_loss:.4f} | val Dice WT {rec['val_dice_WT']:.3f} "
                  f"TC {rec['val_dice_TC']:.3f} ET {rec['val_dice_ET']:.3f} mean {metric:.4f}{' *' if is_best else ''} "
                  f"| {train_time:.0f}s mem {peak_mem:.2f}GB", flush=True)
            if self.bad_epochs >= t["patience"]:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break
        return self.best

    @torch.no_grad()
    def _val_loss(self, n=512):
        """Loss on a fixed set of validation slices (tumour-enriched, same sampler as training)."""
        if not hasattr(self, "_val_ds"):
            self._val_ds = SliceDataset(self.cache_dir, self.val_ids, self.cfg["data"]["context"], augment=False,
                                        samples_per_epoch=n, tumor_fraction=self.cfg["train"]["tumor_fraction"], seed=123)
        self.model.eval()
        loader = DataLoader(self._val_ds, batch_size=32, sampler=TumorOversampler(self._val_ds), num_workers=0)
        tot, cnt = 0.0, 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(x)
            loss, _ = self.loss_fn(logits, y)
            tot += loss.item() * len(x)
            cnt += len(x)
        return tot / cnt
