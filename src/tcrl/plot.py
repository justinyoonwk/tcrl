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


def load(run_dirs: str) -> tuple[list[dict], list[dict]]:
    """`run_dirs` may chain continued runs with '+': iterations and time are offset."""
    train, val = [], []
    it0 = t0 = 0.0
    for k, run_dir in enumerate(run_dirs.split("+")):
        last_it = last_t = 0.0
        with open(os.path.join(run_dir, "log.jsonl")) as f:
            for line in f:
                rec = json.loads(line)
                if k > 0 and rec["iter"] == 0:
                    continue  # the continued run's round 0 is the previous run's last round
                rec = {**rec, "iter": rec["iter"] + it0, "time": rec.get("time", 0.0) + t0}
                last_it, last_t = max(last_it, rec["iter"]), max(last_t, rec["time"])
                (val if "val" in rec else train).append(rec)
        it0, t0 = last_it, last_t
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
    ap.add_argument("--x", choices=["iter", "time"], default="iter",
                    help="x axis: iteration/round, or wall-clock hours (comparable across methods)")
    args = ap.parse_args()

    panels = [
        ("val", "gap_bits", "validation gap to optimal (bits, greedy decode)"),
        ("train", "reward_mean", "train reward: bits saved vs greedy"),
        ("train", "beats_greedy", "fraction of train episodes beating greedy"),
        ("train", "entropy", "action-token entropy"),
    ]
    def xval(r: dict) -> float:
        return r["time"] / 3600 if args.x == "time" else r["iter"]

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8))
    for n, spec in enumerate(args.run):
        label, run_dir = spec.split("=", 1)
        color = f"C{n}"  # fixed per run, so a run missing a panel does not shift colours
        train, val = load(run_dir)
        for ax, (src, key, title) in zip(axes, panels):
            if src == "val":
                ax.plot([xval(r) for r in val], [r["val"][key] for r in val], marker="o", ms=3, label=label, color=color)
            else:
                rows = [r for r in train if key in r]
                if rows:
                    k = 10 if len(rows) > 60 else 1
                    ax.plot([xval(r) for r in rows], smooth([r[key] for r in rows], k), label=label, color=color)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("wall-clock hours" if args.x == "time" else "iteration / round")
            ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
