#!/usr/bin/env bash
# Evaluate each experiment (test + val) as soon as its training summary appears.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
for e in E3_swinunet_dicefocal E4_swinunet_tsa_text E5_swinunet_tsa_learned_notext E2_swinunet_dicebce; do
  until [ -f artifacts/checkpoints/$e/train_summary.json ]; do sleep 60; done
  if [ ! -f artifacts/results/$e/summary_test.json ]; then
    $PY scripts/evaluate.py artifacts/checkpoints/$e/best.pt --split test 2>&1 | grep --line-buffered -v Warn | tail -40 > artifacts/logs/eval_${e}_test.log
    $PY scripts/evaluate.py artifacts/checkpoints/$e/best.pt --split val --no-hd 2>&1 | grep --line-buffered -v Warn | tail -5 > artifacts/logs/eval_${e}_val.log
  fi
  echo "evaluated $e $(date)"
done
echo "ALL EVAL DONE"
