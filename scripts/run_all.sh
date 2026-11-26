#!/usr/bin/env bash
# Full pipeline for a single 24 GB GPU (RTX 3090): SFT -> RL (+2 ablations) -> benchmark -> plots.
# Every stage is skipped if its output already exists, so the script is safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
ITERS=${ITERS:-300}
mkdir -p runs results

[ -d runs/sft/adapter ] || $PY -m tcrl.sft --model "$MODEL" --out runs/sft 2>&1 | tee runs/sft.log

# main run: PPO-clip GRPO + self-imitation
[ -d runs/rl/last ] || $PY -m tcrl.grpo --model "$MODEL" --init runs/sft/adapter --out runs/rl \
    --iters "$ITERS" 2>&1 | tee runs/rl.log
# ablation 1: no self-imitation
[ -d runs/rl_no_sil/last ] || $PY -m tcrl.grpo --model "$MODEL" --init runs/sft/adapter --out runs/rl_no_sil \
    --iters "$ITERS" --sil-coef 0 2>&1 | tee runs/rl_no_sil.log
# ablation 2: plain REINFORCE with the group baseline (no clipping, single epoch, no SIL)
[ -d runs/rl_reinforce/last ] || $PY -m tcrl.grpo --model "$MODEL" --init runs/sft/adapter --out runs/rl_reinforce \
    --iters "$ITERS" --algo reinforce --sil-coef 0 2>&1 | tee runs/rl_reinforce.log

$PY -m tcrl.evaluate --model "$MODEL" --k 8 --out results/eval \
    --policy base=base \
    --policy sft=runs/sft/adapter \
    --policy rl=runs/rl/best \
    --policy rl_no_sil=runs/rl_no_sil/best \
    --policy rl_reinforce=runs/rl_reinforce/best

$PY -m tcrl.plot --out results/curves.png \
    --run "ppo+sil=runs/rl" --run "ppo=runs/rl_no_sil" --run "reinforce=runs/rl_reinforce"
echo "done: results/eval.md, results/curves.png"
