"""Per-patient (3D volume) segmentation metrics for binary regions.

Conventions (documented in README / EVALUATION section):
* Metrics are computed per patient on the full reassembled 3D volume in the
  original 240x240x155 grid, then macro-averaged over patients (each patient
  weighs equally). Global (micro) Dice pooled over all voxels is reported too.
* Empty-mask handling (BraTS convention):
    - GT empty & prediction empty  -> Dice = IoU = 1, HD95 = 0, precision/recall = 1
    - exactly one empty            -> Dice = IoU = 0, HD95 = 373.13 mm (volume diagonal)
* HD95: 95th percentile of the pooled symmetric surface distances (as medpy.hd95),
  surfaces = mask XOR erosion(mask) with 3D 6-connectivity, distances in mm
  using voxel spacing.
* Threshold: sigmoid probability > 0.5 per region (fixed a priori; not tuned on test),
  followed by hierarchy enforcement ET ⊆ TC ⊆ WT by union (src/inference/predictor.py).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

HD_MAX = float(np.sqrt(240 ** 2 + 240 ** 2 + 155 ** 2))  # 373.13 mm


def confusion(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size) - tp - fp - fn
    return tp, fp, fn, tn


def _surface(mask):
    return mask ^ ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(mask.ndim, 1))


def hd95(pred, gt, spacing=(1.0, 1.0, 1.0)):
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return HD_MAX
    # crop to joint bounding box (+margin) for speed
    idx = np.argwhere(pred | gt)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = idx.max(0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def region_metrics(pred, gt, spacing=(1.0, 1.0, 1.0), compute_hd=True):
    tp, fp, fn, tn = confusion(pred, gt)
    gt_empty, pred_empty = tp + fn == 0, tp + fp == 0
    if gt_empty and pred_empty:
        dice = iou = precision = recall = 1.0
    else:
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else (1.0 if pred_empty else 0.0)
    specificity = tn / (tn + fp) if tn + fp else 1.0
    out = dict(dice=float(dice), iou=float(iou), precision=float(precision), recall=float(recall),
               sensitivity=float(recall), specificity=float(specificity), tp=tp, fp=fp, fn=fn, tn=tn, gt_voxels=tp + fn, pred_voxels=tp + fp)
    if compute_hd:
        out["hd95"] = hd95(pred, gt, spacing)
    return out


def case_metrics(pred_regions, gt_regions, spacing=(1.0, 1.0, 1.0), regions=("WT", "TC", "ET"), compute_hd=True):
    """pred/gt: (3, X, Y, Z) binary. Returns {region: metrics}."""
    return {r: region_metrics(pred_regions[i], gt_regions[i], spacing, compute_hd) for i, r in enumerate(regions)}


def aggregate(per_case: list[dict], regions=("WT", "TC", "ET")):
    """Macro (mean/std/median over patients) + micro (pooled voxel) summaries."""
    keys = ["dice", "iou", "precision", "recall", "sensitivity", "specificity", "hd95"]
    summary = {}
    for r in regions:
        s = {}
        for k in keys:
            vals = np.array([c[r][k] for c in per_case if k in c[r]], dtype=float)
            if len(vals):
                s[k] = dict(mean=float(vals.mean()), std=float(vals.std()), median=float(np.median(vals)))
        tp = sum(c[r]["tp"] for c in per_case)
        fp = sum(c[r]["fp"] for c in per_case)
        fn = sum(c[r]["fn"] for c in per_case)
        s["micro_dice"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
        s["n_cases"] = len(per_case)
        s["n_empty_gt"] = sum(1 for c in per_case if c[r]["gt_voxels"] == 0)
        summary[r] = s
    summary["mean_dice"] = float(np.mean([summary[r]["dice"]["mean"] for r in regions]))
    return summary
