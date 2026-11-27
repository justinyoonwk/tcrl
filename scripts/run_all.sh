#!/usr/bin/env bash
# Full pipeline for a single 24 GB GPU (RTX 3090):
#   SFT -> RL main (policy iteration, 25 + 25 rounds) -> 2 ablations -> benchmark -> plots.
# Every stage is skipped if its output already exists, so the script is safe to re-run.
# The earlier GRPO-only pipeline (old prompt) and its results are in results/v1_old_prompt/ and the README.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
mkdir -p runs results

[ -d runs/sft_v2/adapter ] || $PY -m tcrl.sft --model "$MODEL" --out runs/sft_v2 2>&1 | tee runs/sft_v2.log

# main: approximate policy iteration (branching search with the policy itself + exact cost, then distil).
# Run as 25 rounds, then continued for 25 more from the last adapter (fresh optimizer, new instance seed),
# because the val gap was still improving at round 25.
PI="--instances 256 --keep-unimproved --lr 1e-4 --epochs 2"
[ -d runs/expit/last ] || $PY -m tcrl.expit --model "$MODEL" --init runs/sft_v2/adapter --out runs/expit \
    --rounds 25 $PI 2>&1 | tee runs/expit.log
[ -d runs/expit_cont/last ] || $PY -m tcrl.expit --model "$MODEL" --init runs/expit/last --out runs/expit_cont \
    --rounds 25 --seed 1 $PI 2>&1 | tee runs/expit_cont.log
# ablation A: same distillation, exploration by temperature sampling only (K=16, no branching)
[ -d runs/expit_sampling/last ] || $PY -m tcrl.expit --model "$MODEL" --init runs/sft_v2/adapter --out runs/expit_sampling \
    --rounds 10 $PI --no-branch --k 16 --temperature 1.0 2>&1 | tee runs/expit_sampling.log
# ablation B: multi-step GRPO (PPO-clip + self-imitation), settings from the first pipeline
[ -d runs/grpo_v2/last ] || $PY -m tcrl.grpo --model "$MODEL" --init runs/sft_v2/adapter --out runs/grpo_v2 \
    --iters 300 --lr 3e-6 --temperature 1.3 2>&1 | tee runs/grpo_v2.log

# main checkpoint: lowest val gap over both halves of the main run (runs/expit_cont/best in our run;
# runs/expit/best was 0.170, runs/expit_cont/best 0.143)
$PY -m tcrl.evaluate --model "$MODEL" --k 8 --out results/eval \
    --policy base=base \
    --policy sft=runs/sft_v2/adapter \
    --policy policy_iter=runs/expit_cont/best \
    --policy policy_iter_sampling=runs/expit_sampling/best \
    --policy grpo=runs/grpo_v2/best

$PY -m tcrl.plot --x time --out results/curves.png \
    --run "policy iteration (branching)=runs/expit+runs/expit_cont" \
    --run "policy iteration (sampling only)=runs/expit_sampling" \
    --run "GRPO PPO+SIL=runs/grpo_v2"
echo "done: results/eval.md, results/curves.png"
