"""Evaluate a checkpoint on a split, in the ORIGINAL 240x240x155 grid, from the raw NIfTI files.

  python scripts/evaluate.py artifacts/checkpoints/E1_unet_dicebce/best.pt --split test

Outputs (artifacts/results/<exp>/):
  per_case_<split>.json, summary_<split>.json
  text_sensitivity_<split>.json  (TSA models only: effect of replacing text tokens)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.labels import brats_to_regions, msd_to_brats  # noqa: E402
from src.data.preprocess import load_msd_case, preprocess_case, uncrop  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.evaluation.metrics import aggregate, case_metrics  # noqa: E402
from src.inference.predictor import Predictor, predict_slices  # noqa: E402


class _TextOverride(torch.nn.Module):
    """Wraps a TSA model so forward() uses replacement text tokens."""

    def __init__(self, model, emb, mask):
        super().__init__()
        self.m, self.emb, self.mask = model, emb, mask

    def forward(self, x):
        return self.m(x, text_override=(self.emb, self.mask))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--raw", default=str(ROOT / "data_raw" / "Task01_BrainTumour"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-hd", action="store_true")
    a = ap.parse_args()
    pred = Predictor(a.ckpt)
    name = pred.cfg["name"]
    out = ROOT / "artifacts" / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    ids = load_split(ROOT / "configs" / "split.json")[a.split]
    if a.limit:
        ids = ids[:a.limit]
    raw = Path(a.raw)
    is_tsa = getattr(pred.model, "tsa_mode", None) is not None
    per, sens = [], []
    t0 = time.time()
    for n, cid in enumerate(ids, 1):
        vols, aff, zooms, lab = load_msd_case(raw / "imagesTr" / f"{cid}.nii.gz", raw / "labelsTr" / f"{cid}.nii.gz")
        gt = brats_to_regions(msd_to_brats(lab))
        r = pred.predict(cid, vols, aff, zooms)
        m = case_metrics(r["regions"], gt, spacing=tuple(r["meta"]["spacing"]), compute_hd=not a.no_hd)
        m["case_id"] = cid
        per.append(m)
        if is_tsa:  # text-sensitivity: does changing the text tokens change predictions?
            img, _, meta = preprocess_case(cid, vols, aff, zooms)
            emb, mask = pred.model.tokens()
            g = torch.Generator().manual_seed(n)
            variants = {
                "zero_tokens": torch.zeros_like(emb),
                "shuffled_tokens": emb[torch.randperm(emb.shape[0], generator=g).to(emb.device)],
                "random_tokens": torch.randn(emb.shape, generator=g).to(emb.device) * emb.std(),
            }
            rec = {"case_id": cid}
            for k, e in variants.items():
                pr = predict_slices(_TextOverride(pred.model, e, mask), img, pred.context, pred.device)
                reg = (uncrop(pr, meta) > 0.5).astype(np.uint8)
                mm = case_metrics(reg, gt, compute_hd=False)
                rec[k] = {
                    "voxels_changed_frac_of_WT": float((reg != r["regions"]).sum() / max(1, r["regions"][0].sum())),
                    "mean_abs_prob_diff": float(np.abs(uncrop(pr, meta) - r["probs"]).mean()),
                    **{f"dice_{rg}": mm[rg]["dice"] for rg in ("WT", "TC", "ET")},
                }
            sens.append(rec)
        if n % 10 == 0 or n == len(ids):
            print(f"{n}/{len(ids)}  WT {np.mean([c['WT']['dice'] for c in per]):.3f} "
                  f"TC {np.mean([c['TC']['dice'] for c in per]):.3f} ET {np.mean([c['ET']['dice'] for c in per]):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    summ = aggregate(per)
    summ.update({"experiment": name, "split": a.split, "n_cases": len(per), "checkpoint": str(a.ckpt),
                 "epoch": pred.info["epoch"], "eval_time_s": time.time() - t0, "params": pred.info["parameters"],
                 "protocol": "per-patient 3D metrics in original 240x240x155 grid, macro-averaged; threshold 0.5; "
                             "no post-processing; empty-empty=1/0mm, one-empty=0/373.13mm"})
    (out / f"per_case_{a.split}.json").write_text(json.dumps(per, indent=1))
    (out / f"summary_{a.split}.json").write_text(json.dumps(summ, indent=2))
    if sens:
        agg = {}
        for k in ("zero_tokens", "shuffled_tokens", "random_tokens"):
            agg[k] = {kk: float(np.mean([s[k][kk] for s in sens])) for kk in sens[0][k]}
        agg["reference_dice"] = {rg: summ[rg]["dice"]["mean"] for rg in ("WT", "TC", "ET")}
        (out / f"text_sensitivity_{a.split}.json").write_text(json.dumps({"summary": agg, "cases": sens}, indent=1))
        print("text sensitivity:", json.dumps(agg, indent=1))
    print(json.dumps({r: {k: summ[r][k] for k in ("dice", "hd95") if k in summ[r]} for r in ("WT", "TC", "ET")}, indent=1))


if __name__ == "__main__":
    main()
