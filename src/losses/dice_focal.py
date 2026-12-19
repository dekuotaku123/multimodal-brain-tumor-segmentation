r"""Segmentation losses for the 3 overlapping binary regions (WT, TC, ET).

Sigmoid outputs p = σ(z) per region r (regions overlap, so no softmax).

Soft Dice (batch-level, per region, averaged over regions):
    D_r = 1 - (2 Σ p g + s) / (Σ p + Σ g + s)
Sums run over batch and pixels together ("batch Dice"). This is stable for
slices where a region is absent (common for ET/TC): an empty-target sample
does not produce a degenerate 0/0 Dice on its own; it only contributes its
false-positive mass to the denominator. s = 1 smooths the all-empty batch case
(then D_r -> 0 when predictions are also empty, i.e. no penalty).

Focal loss (Lin et al. 2017), sigmoid form, computed from logits for numerical
stability (log-sigmoid via BCE-with-logits):
    FL = -α_t (1 - p_t)^γ log p_t,  p_t = p if g=1 else 1-p
γ = 2 down-weights the vast majority of easy background pixels, so gradient
concentrates on hard/rare tumour pixels — complementary to Dice, which is a
region-overlap (global) criterion insensitive to class frequency.

DiceFocal = λ_d · Dice + λ_f · Focal  (default λ_d = λ_f = 1)
DiceBCE   = λ_d · Dice + λ_b · BCE    (baseline loss)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits, target, smooth=1.0):
    p = torch.sigmoid(logits.float())
    g = target.float()
    dims = (0, 2, 3)
    inter = (p * g).sum(dims)
    denom = p.sum(dims) + g.sum(dims)
    dice = (2 * inter + smooth) / (denom + smooth)
    return (1 - dice).mean(), dice.detach()


def focal_loss(logits, target, gamma=2.0, alpha=None):
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = torch.exp(-bce)  # = p if g=1 else 1-p, computed stably
    loss = (1 - p_t) ** gamma * bce
    if alpha is not None:
        loss = (alpha * target + (1 - alpha) * (1 - target)) * loss
    return loss.mean()


class DiceFocalLoss(nn.Module):
    def __init__(self, lambda_dice=1.0, lambda_focal=1.0, gamma=2.0, alpha=None, smooth=1.0):
        super().__init__()
        self.ld, self.lf, self.gamma, self.alpha, self.smooth = lambda_dice, lambda_focal, gamma, alpha, smooth

    def forward(self, logits, target):
        d, _ = soft_dice_loss(logits, target, self.smooth)
        f = focal_loss(logits, target, self.gamma, self.alpha)
        return self.ld * d + self.lf * f, {"dice_loss": d.item(), "focal_loss": f.item()}


class DiceBCELoss(nn.Module):
    def __init__(self, lambda_dice=1.0, lambda_bce=1.0, smooth=1.0):
        super().__init__()
        self.ld, self.lb, self.smooth = lambda_dice, lambda_bce, smooth

    def forward(self, logits, target):
        d, _ = soft_dice_loss(logits, target, self.smooth)
        b = F.binary_cross_entropy_with_logits(logits.float(), target.float())
        return self.ld * d + self.lb * b, {"dice_loss": d.item(), "bce_loss": b.item()}


def build_loss(cfg):
    l = cfg["loss"]
    if l["name"] == "dice_focal":
        return DiceFocalLoss(l.get("lambda_dice", 1.0), l.get("lambda_focal", 1.0), l.get("gamma", 2.0), l.get("alpha"))
    if l["name"] == "dice_bce":
        return DiceBCELoss(l.get("lambda_dice", 1.0), l.get("lambda_bce", 1.0))
    raise ValueError(l["name"])
