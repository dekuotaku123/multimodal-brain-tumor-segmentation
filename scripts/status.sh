#!/usr/bin/env bash
# One-shot progress summary (used for periodic updates).
cd "$(dirname "$0")/.."
date "+%H:%M IST"
.venv/Scripts/python - <<'PY'
import json, os
E = ["E1_unet_dicebce", "E3_swinunet_dicefocal", "E4_swinunet_tsa_text", "E5_swinunet_tsa_learned_notext", "E2_swinunet_dicebce"]
for e in E:
    f = f"artifacts/checkpoints/{e}/train_log.jsonl"
    st = "queued"
    line = ""
    if os.path.exists(f):
        L = [json.loads(l) for l in open(f)]
        if L:
            b = max(L, key=lambda r: r["val_mean_dice"])
            line = f"epochs {len(L)}, best val {b['val_mean_dice']:.4f}@{b['epoch']}, last {L[-1]['val_mean_dice']:.4f}"
        st = "training"
    if os.path.exists(f"artifacts/checkpoints/{e}/train_summary.json"):
        st = "trained, evaluating"
    t = f"artifacts/results/{e}/summary_test.json"
    if os.path.exists(t):
        s = json.load(open(t))
        st = "DONE"
        line += f" | TEST mean {s['mean_dice']:.4f} WT {s['WT']['dice']['mean']:.4f} TC {s['TC']['dice']['mean']:.4f} ET {s['ET']['dice']['mean']:.4f}"
    print(f"{e:32s} {st:20s} {line}")
PY
grep -h "ALL TRAINING DONE" artifacts/logs/*.log 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
powershell -NoProfile -Command "'available RAM MB: ' + (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue"
