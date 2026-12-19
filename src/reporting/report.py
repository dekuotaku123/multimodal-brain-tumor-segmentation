"""Evidence-grounded segmentation report.

Every statement is computed from the predicted masks / probabilities (and,
only if supplied, the ground truth). No clinical content (symptoms, history,
grade, diagnosis, prognosis, treatment) is generated.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from scipy import ndimage

DISCLAIMER = ("Research prototype output. These are automated segmentation predictions from a model trained on "
              "the MSD Task01_BrainTumour (BraTS 2016/2017-derived) dataset. They are not a medical diagnosis, "
              "have not been clinically validated, and must not be used for patient care.")
REGION_NAMES = {"WT": "whole tumor (edema + tumor core)", "TC": "tumor core (necrotic/non-enhancing + enhancing)",
                "ET": "enhancing tumor"}


def region_stats(mask: np.ndarray, probs: np.ndarray | None, spacing, axcodes: str):
    vox_ml = float(np.prod(spacing)) / 1000.0
    n = int(mask.sum())
    s = {"voxels": n, "volume_ml": round(n * vox_ml, 3)}
    if n == 0:
        return s
    lab, ncomp = ndimage.label(mask)
    sizes = np.bincount(lab.ravel())[1:]
    areas = mask.sum(axis=(0, 1))  # per axial slice (Z)
    zs = np.nonzero(areas)[0]
    idx = np.argwhere(mask)
    lo, hi = idx.min(0), idx.max(0)
    centroid = idx.mean(0)
    s.update({
        "connected_components": int(ncomp),
        "largest_component_fraction": round(float(sizes.max() / n), 4),
        "axial_slice_range": [int(zs.min()), int(zs.max())],
        "max_area_axial_slice": int(np.argmax(areas)),
        "max_axial_area_mm2": round(float(areas.max() * spacing[0] * spacing[1]), 1),
        "bounding_box_extent_mm": [round(float((h - l + 1) * sp), 1) for l, h, sp in zip(lo, hi, spacing)],
        "centroid_voxel": [round(float(c), 1) for c in centroid],
        "axis_codes": axcodes,
    })
    if probs is not None:
        p = probs[mask.astype(bool)]
        s["mean_probability_inside"] = round(float(p.mean()), 4)
        s["fraction_voxels_prob_gt_0.9"] = round(float((p > 0.9).mean()), 4)
    return s


def side_of_midline(centroid_x, brain_mask, axcode0):
    """Which image side (along axis 0) the centroid lies on relative to the brain mask's centre."""
    xs = np.nonzero(brain_mask.any(axis=(1, 2)))[0]
    mid = (xs.min() + xs.max()) / 2
    offset = centroid_x - mid
    if abs(offset) < 5:
        return "near the brain-mask midline (|offset| < 5 voxels along axis 0)", float(offset)
    # axis code letter gives direction of increasing index (e.g. 'L' -> increases towards patient left)
    opposite = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
    toward = axcode0 if offset > 0 else opposite.get(axcode0, "?")
    return f"offset {abs(offset):.0f} voxels from the brain-mask centre towards the '{toward}' direction of axis 0", float(offset)


def build_report(prediction_id, regions, probs, meta, brain_mask=None, metrics=None, figures=None):
    spacing = tuple(meta["spacing"])
    ax = meta.get("orientation", "???")
    stats = {r: region_stats(regions[i], probs[i] if probs is not None else None, spacing, ax)
             for i, r in enumerate(("WT", "TC", "ET"))}
    wt = stats["WT"]["volume_ml"]
    props = {}
    if wt > 0:
        props = {"TC_fraction_of_WT": round(stats["TC"]["volume_ml"] / wt, 4),
                 "ET_fraction_of_WT": round(stats["ET"]["volume_ml"] / wt, 4),
                 "ET_fraction_of_TC": round(stats["ET"]["volume_ml"] / stats["TC"]["volume_ml"], 4)
                 if stats["TC"]["volume_ml"] > 0 else None,
                 "edema_only_volume_ml": round(wt - stats["TC"]["volume_ml"], 3)}
    findings = []
    if wt == 0:
        findings.append("No voxels exceeded the 0.5 probability threshold for any tumor region; the model predicts no tumor.")
    else:
        w = stats["WT"]
        findings.append(f"Predicted {REGION_NAMES['WT']} volume: {w['volume_ml']:.1f} mL ({w['voxels']} voxels at "
                        f"{spacing[0]:g}x{spacing[1]:g}x{spacing[2]:g} mm).")
        for r in ("TC", "ET"):
            s = stats[r]
            findings.append(f"Predicted {REGION_NAMES[r]} volume: {s['volume_ml']:.1f} mL"
                            + (f" ({100 * s['volume_ml'] / wt:.1f}% of whole tumor)." if wt else "."))
        findings.append(f"Whole tumor spans axial slices {w['axial_slice_range'][0]}-{w['axial_slice_range'][1]}; "
                        f"largest cross-section on slice {w['max_area_axial_slice']} ({w['max_axial_area_mm2']:.0f} mm^2).")
        findings.append(f"Whole-tumor bounding box extent: {' x '.join(f'{e:.0f}' for e in w['bounding_box_extent_mm'])} mm "
                        f"(axes {ax[0]}/{ax[1]}/{ax[2]} index directions).")
        findings.append(f"Whole-tumor mask has {w['connected_components']} connected component(s); the largest holds "
                        f"{100 * w['largest_component_fraction']:.1f}% of predicted voxels.")
        if brain_mask is not None:
            desc, _ = side_of_midline(w["centroid_voxel"][0], brain_mask, ax[0])
            findings.append(f"Whole-tumor centroid lies {desc} (image-geometry statement, not anatomical localisation).")
        if stats["ET"]["voxels"] == 0:
            findings.append("No enhancing-tumor voxels were predicted.")
    conf_note = ("'mean_probability_inside' is the average sigmoid output within each predicted region. The model "
                 "was not calibrated, so these values indicate relative model certainty only, not a probability "
                 "of correctness.")
    rep = {
        "prediction_id": prediction_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "input": {"orig_shape": meta["orig_shape"], "spacing_mm": list(spacing), "orientation": ax,
                  "brain_voxels": meta.get("brain_voxels")},
        "region_statistics": stats,
        "proportions": props,
        "findings": findings,
        "confidence_note": conf_note,
        "figures": figures or {},
    }
    if metrics is not None:
        rep["ground_truth_comparison"] = {r: {k: round(float(v), 4) for k, v in m.items()
                                             if k in ("dice", "iou", "precision", "recall", "specificity", "hd95")}
                                          for r, m in metrics.items() if isinstance(m, dict)}
    return rep


def report_markdown(rep):
    lines = [f"# Segmentation report — {rep['prediction_id']}", "", f"> {rep['disclaimer']}", "",
             "## Measured findings", ""]
    lines += [f"- {f}" for f in rep["findings"]]
    lines += ["", "## Region statistics", "", "| Region | Volume (mL) | Voxels | Slice range | Mean prob. inside |",
              "|---|---|---|---|---|"]
    for r, s in rep["region_statistics"].items():
        rng = s.get("axial_slice_range", ["-", "-"])
        lines.append(f"| {r} | {s['volume_ml']:.2f} | {s['voxels']} | {rng[0]}–{rng[1]} | {s.get('mean_probability_inside', '-')} |")
    if rep.get("ground_truth_comparison"):
        lines += ["", "## Comparison with provided ground truth", "", "| Region | Dice | IoU | HD95 (mm) |", "|---|---|---|---|"]
        for r, m in rep["ground_truth_comparison"].items():
            lines.append(f"| {r} | {m.get('dice', '-')} | {m.get('iou', '-')} | {m.get('hd95', '-')} |")
    lines += ["", f"_{rep['confidence_note']}_", ""]
    return "\n".join(lines)
