"""Training curves, comparison table, ablation plot and sample prediction figures
from the artifacts actually produced by train.py / evaluate.py."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CK, RES, FIG = ROOT / "artifacts" / "checkpoints", ROOT / "artifacts" / "results", ROOT / "artifacts" / "figures"
EXPS = ["E1_unet_dicebce", "E2_swinunet_dicebce", "E3_swinunet_dicefocal", "E4_swinunet_tsa_text", "E5_swinunet_tsa_learned_notext"]
SHORT = {"E1_unet_dicebce": "E1 U-Net", "E2_swinunet_dicebce": "E2 Swin-UNet", "E3_swinunet_dicefocal": "E3 +DiceFocal",
         "E4_swinunet_tsa_text": "E4 +TSA(text)", "E5_swinunet_tsa_learned_notext": "E5 +TSA(learned, no text)"}
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#9D755D"]


def load_log(e):
    p = CK / e / "train_log.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def curves():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for c, e in zip(COLORS, EXPS):
        h = load_log(e)
        if not h:
            continue
        ep = [r["epoch"] for r in h]
        axs[0].plot(ep, [r["train_loss"] for r in h], color=c, label=SHORT[e])
        axs[1].plot(ep, [r["val_loss"] for r in h], color=c, label=SHORT[e])
        axs[2].plot(ep, [r["val_mean_dice"] for r in h], color=c, label=SHORT[e])
    for ax, t in zip(axs, ["Training loss", "Validation loss (fixed val slices)", "Validation mean Dice (25 val patients, 3D)"]):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.text(0.01, 0.01, "Note: E1/E2 use Dice+BCE and E3-E5 Dice+Focal, so loss values are not comparable across the two groups.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "training_curves.png", dpi=120)
    plt.close(fig)
    # per-region val dice
    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for i, r in enumerate(["WT", "TC", "ET"]):
        for c, e in zip(COLORS, EXPS):
            h = load_log(e)
            if h:
                axs[i].plot([x["epoch"] for x in h], [x[f"val_dice_{r}"] for x in h], color=c, label=SHORT[e])
        axs[i].set_title(f"Validation {r} Dice", fontsize=10)
        axs[i].grid(alpha=0.3)
        axs[i].set_xlabel("epoch")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "validation_region_dice.png", dpi=120)
    plt.close(fig)


def table(split):
    rows, avail = [], []
    for e in EXPS:
        p = RES / e / f"summary_{split}.json"
        if not p.exists():
            rows.append(f"| {SHORT[e]} | not run | | | | | | | | | |")
            continue
        s = json.loads(p.read_text())
        avail.append((e, s))
        f = lambda r, k: s[r][k]["mean"] if k in s[r] else float("nan")  # noqa: E731
        rows.append(f"| {SHORT[e]} | {f('WT','dice'):.4f} | {f('TC','dice'):.4f} | {f('ET','dice'):.4f} | {s['mean_dice']:.4f} | "
                    f"{f('WT','iou'):.4f} | {f('TC','iou'):.4f} | {f('ET','iou'):.4f} | "
                    f"{f('WT','hd95'):.2f} | {f('TC','hd95'):.2f} | {f('ET','hd95'):.2f} |")
    hdr = ("| Experiment | WT Dice | TC Dice | ET Dice | Mean Dice | WT IoU | TC IoU | ET IoU | WT HD95 | TC HD95 | ET HD95 |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|")
    md = hdr + "\n" + "\n".join(rows)
    rows2 = []
    for e, s in avail:
        for r in ("WT", "TC", "ET"):
            rows2.append(f"| {SHORT[e]} | {r} | {s[r]['precision']['mean']:.4f} | {s[r]['recall']['mean']:.4f} | "
                         f"{s[r]['specificity']['mean']:.5f} | {s[r]['dice']['median']:.4f} | {s[r]['micro_dice']:.4f} | {s[r]['n_empty_gt']} |")
    md2 = ("| Experiment | Region | Precision | Recall/Sensitivity | Specificity | Median Dice | Micro (pooled) Dice | #cases empty GT |\n"
           "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows2))
    (RES / f"comparison_{split}.md").write_text(md + "\n\n" + md2 + "\n")
    if avail:
        fig, ax = plt.subplots(figsize=(10, 4))
        w = 0.8 / len(avail)
        for i, (e, s) in enumerate(avail):
            m = [s[r]["dice"]["mean"] for r in ("WT", "TC", "ET")]
            sd = [s[r]["dice"]["std"] for r in ("WT", "TC", "ET")]
            ax.bar(np.arange(3) + i * w, m, w, yerr=sd, capsize=2, color=COLORS[EXPS.index(e)], label=SHORT[e])
        ax.set_xticks(np.arange(3) + w * (len(avail) - 1) / 2, ["WT", "TC", "ET"])
        ax.set_ylabel(f"Dice ({split}, mean ± sd over patients)")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / f"ablation_dice_{split}.png", dpi=120)
        plt.close(fig)
    return md


def samples(exp, n=4, split="test"):
    from src.data.labels import brats_to_regions, msd_to_brats
    from src.data.preprocess import load_msd_case
    from src.data.split import load_split
    from src.inference.predictor import Predictor
    from src.inference.visualize import overlay_figure
    per = json.loads((RES / exp / f"per_case_{split}.json").read_text())
    per = sorted(per, key=lambda c: c["WT"]["dice"])
    picks = [per[0], per[len(per) // 3], per[2 * len(per) // 3], per[-1]][:n]  # worst .. best, not cherry-picked
    pred = Predictor(CK / exp / "best.pt")
    raw = ROOT / "data_raw" / "Task01_BrainTumour"
    for c in picks:
        cid = c["case_id"]
        vols, aff, z, lab = load_msd_case(raw / "imagesTr" / f"{cid}.nii.gz", raw / "labelsTr" / f"{cid}.nii.gz")
        gt = brats_to_regions(msd_to_brats(lab))
        r = pred.predict(cid, vols, aff, z)
        zz = int(np.argmax(gt[0].sum((0, 1))))
        overlay_figure(vols["flair"][:, :, zz], gt[:, :, :, zz], r["regions"][:, :, :, zz],
                       title=f"{SHORT[exp]} · {cid} axial {zz} · Dice WT {c['WT']['dice']:.3f} TC {c['TC']['dice']:.3f} ET {c['ET']['dice']:.3f}",
                       path=FIG / f"sample_{exp}_{cid}.png")
        print("saved sample", cid)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-from", default=None)
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    curves()
    for sp in ("val", "test"):
        print(table(sp))
    if a.samples_from:
        samples(a.samples_from)
