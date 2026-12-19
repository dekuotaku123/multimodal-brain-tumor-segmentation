"""Train one experiment (resumable: re-running continues from <out>/last.pt).

  python scripts/train.py configs/e1_unet.yaml [--out artifacts/checkpoints/E1...] [-o train.epochs=2 ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.split import load_split  # noqa: E402
from src.training.config import load_config  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=None)
    ap.add_argument("-o", "--override", action="append", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.override)
    out = Path(a.out) if a.out else ROOT / "artifacts" / "checkpoints" / cfg["name"]
    split = load_split(ROOT / cfg["data"]["split"])
    t0 = time.time()
    tr = Trainer(cfg, ROOT / cfg["data"]["cache_dir"], split, out)
    best = tr.train()
    elapsed = time.time() - t0
    summary = {"name": cfg["name"], "best_val_mean_dice": best, "params": tr.n_params,
               "epochs_run": len(tr.history), "wall_time_s_this_session": elapsed,
               "total_train_time_s": sum(h["train_time_s"] + h["val_time_s"] for h in tr.history)}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
