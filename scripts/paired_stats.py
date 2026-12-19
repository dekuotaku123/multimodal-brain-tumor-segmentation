"""Paired bootstrap comparison of experiments on the same test patients.

For each pair (A, B) and region, resample the 72 test patients with replacement (10,000 times),
compute mean Dice(A) - mean Dice(B) on each resample, and report the observed difference,
its 95% percentile CI, and the fraction of resamples with difference <= 0 (one-sided p).
Patients are the unit of resampling, so per-patient pairing is preserved.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "artifacts" / "results"
EXPS = ["E1_unet_dicebce", "E2_swinunet_dicebce", "E3_swinunet_dicefocal", "E4_swinunet_tsa_text",
        "E5_swinunet_tsa_learned_notext"]
SHORT = {e: e.split("_")[0] for e in EXPS}


def load(e, split):
    p = RES / e / f"per_case_{split}.json"
    if not p.exists():
        return None
    per = json.loads(p.read_text())
    ids = [c["case_id"] for c in per]
    d = {r: np.array([c[r]["dice"] for c in per]) for r in ("WT", "TC", "ET")}
    d["mean"] = (d["WT"] + d["TC"] + d["ET"]) / 3
    return ids, d


def main(split="test", n_boot=10000, seed=0):
    data = {e: load(e, split) for e in EXPS}
    data = {e: v for e, v in data.items() if v is not None}
    ref_ids = next(iter(data.values()))[0]
    for e, (ids, _) in data.items():
        assert ids == ref_ids, f"{e}: case order differs"
    rng = np.random.default_rng(seed)
    n = len(ref_ids)
    idx = rng.integers(0, n, (n_boot, n))
    rows, out = [], []
    for a, b in combinations(data, 2):
        for r in ("mean", "WT", "TC", "ET"):
            diff = data[a][1][r] - data[b][1][r]
            boots = diff[idx].mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rec = dict(a=a, b=b, region=r, diff=float(diff.mean()), ci95=[float(lo), float(hi)],
                       p_a_not_better=float((boots <= 0).mean()), significant=bool(lo > 0 or hi < 0))
            out.append(rec)
            rows.append(f"| {SHORT[a]} − {SHORT[b]} | {r} | {rec['diff']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                        f"{'yes' if rec['significant'] else 'no'} |")
    md = (f"Paired bootstrap over {n} {split} patients ({n_boot} resamples). "
          "Significant = 95% CI of the mean Dice difference excludes 0.\n\n"
          "| Comparison | Region | Δ mean Dice | 95% CI | CI excludes 0 |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    (RES / f"paired_bootstrap_{split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / f"paired_bootstrap_{split}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["test"]))
