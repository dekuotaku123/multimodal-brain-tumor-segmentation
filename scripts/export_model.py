"""Strip a best.pt checkpoint down to an inference artifact (weights + config) for deployment.

  python scripts/export_model.py artifacts/checkpoints/E3_swinunet_dicefocal/best.pt [--out artifacts/checkpoints/deploy/model.pt]
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--out", default=str(ROOT / "artifacts" / "checkpoints" / "deploy" / "model.pt"))
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
state = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"model": state, "config": ck["config"], "epoch": ck.get("epoch"), "best_metric": ck.get("best_metric")}, out)
sha = hashlib.sha256(out.read_bytes()).hexdigest()
meta = {"source_checkpoint": str(a.ckpt), "experiment": ck["config"]["name"], "epoch": ck.get("epoch"),
        "best_val_mean_dice": ck.get("best_metric"), "sha256": sha, "size_mb": round(out.stat().st_size / 2**20, 2)}
(out.parent / "model_card.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
