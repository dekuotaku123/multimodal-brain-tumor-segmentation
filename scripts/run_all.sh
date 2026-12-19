#!/usr/bin/env bash
# Sequential, resumable training queue; each experiment is evaluated right after it trains
# (never concurrently, to limit RAM). Re-run to continue after interruption.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
declare -A NAME=([e1_unet]=E1_unet_dicebce [e3_swin_dicefocal]=E3_swinunet_dicefocal [e4_swin_tsa_text]=E4_swinunet_tsa_text
                 [e5_swin_tsa_learned]=E5_swinunet_tsa_learned_notext [e2_swin]=E2_swinunet_dicebce)
for c in e1_unet e3_swin_dicefocal e4_swin_tsa_text e5_swin_tsa_learned e2_swin; do
  e=${NAME[$c]}
  echo "=== $c $(date) ==="
  if [ ! -f artifacts/checkpoints/$e/train_summary.json ]; then
    $PY scripts/train.py configs/$c.yaml 2>&1 | grep --line-buffered -v Warning | tee -a artifacts/logs/$c.log
  fi
  if [ -f artifacts/checkpoints/$e/train_summary.json ] && [ ! -f artifacts/results/$e/summary_test.json ]; then
    $PY scripts/evaluate.py artifacts/checkpoints/$e/best.pt --split test 2>&1 | grep --line-buffered -v Warn | tail -40 > artifacts/logs/eval_${e}_test.log
    $PY scripts/evaluate.py artifacts/checkpoints/$e/best.pt --split val --no-hd 2>&1 | grep --line-buffered -v Warn | tail -5 > artifacts/logs/eval_${e}_val.log
    echo "evaluated $e $(date)"
  fi
done
echo "ALL TRAINING DONE $(date)"
