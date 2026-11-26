"""Training curves from one or more GRPO runs.

Usage: python -m tcrl.plot --run main=runs/rl --run no_sil=runs/rl_no_sil --out results/curves.png
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run_dir: str) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    with open(os.path.join(run_dir, "log.jsonl")) as f:
        for line in f:
            rec = json.loads(line)
            (val if "val" in rec else train).append(rec)
    return train, val


def smooth(xs: list[float], k: int = 10) -> list[float]:
    out, acc = [], 0.0
    for i, x in enumerate(xs):
        acc += x - (xs[i - k] if i >= k else 0.0)
        out.append(acc / min(i + 1, k))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=run_dir")
    ap.add_argument("--out", default="results/curves.png")
    args = ap.parse_args()

    panels = [
        ("val", "gap_bits", "validation gap to optimal (bits, greedy decode)"),
        ("train", "reward_mean", "sampled reward: bits saved vs greedy"),
        ("train", "beats_greedy", "fraction of rollouts beating greedy"),
        ("train", "entropy", "action-token entropy"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8))
    for spec in args.run:
        label, run_dir = spec.split("=", 1)
        train, val = load(run_dir)
        for ax, (src, key, title) in zip(axes, panels):
            if src == "val":
                ax.plot([r["iter"] for r in val], [r["val"][key] for r in val], marker="o", ms=3, label=label)
            else:
                rows = [r for r in train if key in r]
                ax.plot([r["iter"] for r in rows], smooth([r[key] for r in rows]), label=label)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("iteration")
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
