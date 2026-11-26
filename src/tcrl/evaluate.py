"""Benchmark harness: fixed instance suites, exact optimality gaps, classical
baselines, and LLM policies (greedy decoding and verifier-guided best-of-K).

Usage:
  python -m tcrl.evaluate --policy sft=runs/sft/adapter --policy rl=runs/rl/best --k 8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st

from .env import path_cost
from .network import OOD_FAMILIES, TRAIN_FAMILIES, TensorNetwork, sample_network
from .solvers import greedy_path, optimal_path, random_path
from .verify import verify_path

SUITES = {
    # name: (seed, n_range, families)
    "val": (999, (5, 8), TRAIN_FAMILIES),  # model selection only; never reported
    "in_dist": (1001, (5, 8), TRAIN_FAMILIES),
    "ood_size": (1002, (9, 10), TRAIN_FAMILIES),
    "ood_topology": (1003, (6, 10), OOD_FAMILIES),
}


def build_suite(name: str, size: int, max_log2dim: int = 6) -> list[dict]:
    seed, n_range, fams = SUITES[name]
    rng = random.Random(seed)
    items = []
    for _ in range(size):
        net = sample_network(rng, n_range, fams, max_log2dim)
        opt, _ = optimal_path(net)
        items.append({
            "net": net.to_dict(),
            "optimal": opt,
            "greedy": path_cost(net, greedy_path(net, "cost")),
            "greedy_size": path_cost(net, greedy_path(net, "size")),
        })
    return items


def load_suite(name: str, size: int, data_dir: str = "data") -> list[dict]:
    path = os.path.join(data_dir, f"bench_{name}_{size}.json")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(build_suite(name, size), f)
    with open(path) as f:
        items = json.load(f)
    for it in items:
        it["net"] = TensorNetwork.from_dict(it["net"])
    return items


def summarize(costs: list[int], items: list[dict], valid: list[bool] | None = None) -> dict:
    gaps = [math.log2(c / it["optimal"]) for c, it in zip(costs, items)]
    return {
        "gap_bits": st.mean(gaps),  # mean log2(cost / optimal); 0 = always optimal
        "cost_ratio_geo": 2 ** st.mean(gaps),
        "optimal_rate": st.mean(c == it["optimal"] for c, it in zip(costs, items)),
        "beats_greedy": st.mean(c < it["greedy"] for c, it in zip(costs, items)),
        "worse_than_greedy": st.mean(c > it["greedy"] for c, it in zip(costs, items)),
        "valid_rate": st.mean(valid) if valid is not None else 1.0,
    }


def eval_policy(policy, items: list[dict], k: int = 1, temperature: float = 1.0,
                batch_size: int = 64, verify: bool = False) -> dict:
    """k == 1: greedy decoding. k > 1: sample k episodes per instance and keep the
    cheapest one, as judged by the environment's cost model (search with a verifier)."""
    from .rollout import run_episodes

    nets = [it["net"] for it in items]
    if k == 1:
        eps = run_episodes(policy, nets, greedy=True, batch_size=batch_size)
        best = eps
    else:
        eps = run_episodes(policy, [n for n in nets for _ in range(k)],
                           temperature=temperature, batch_size=batch_size)
        best = [min(eps[i * k:(i + 1) * k], key=lambda e: (not e.valid, e.cost)) for i in range(len(nets))]
    out = summarize([e.cost for e in best], items, [e.valid for e in best])
    out["episode_valid_rate"] = st.mean(e.valid for e in eps)
    if verify:  # execution-based check of every returned plan
        out["numerically_verified"] = st.mean(verify_path(e.net, e.path) for e in best)
    return out


def eval_baselines(items: list[dict], k: int, seed: int = 0) -> dict:
    rng = random.Random(seed)
    nets = [it["net"] for it in items]
    res = {
        "optimal (DP oracle)": summarize([it["optimal"] for it in items], items),
        "greedy-cost (SFT teacher)": summarize([it["greedy"] for it in items], items),
        "greedy-size": summarize([it["greedy_size"] for it in items], items),
        "random": summarize([path_cost(n, random_path(n, rng)) for n in nets], items),
    }
    if k > 1:
        res[f"random best-of-{k}"] = summarize(
            [min(path_cost(n, random_path(n, rng)) for _ in range(k)) for n in nets], items)
    return res


def to_markdown(results: dict) -> str:
    lines = []
    for suite, rows in results.items():
        lines += [f"### {suite}", "",
                  "| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |",
                  "|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            lines.append(f"| {name} | {r['gap_bits']:.3f} | {r['cost_ratio_geo']:.3f}x | {100 * r['optimal_rate']:.1f} | "
                         f"{100 * r['beats_greedy']:.1f} | {100 * r['worse_than_greedy']:.1f} | {100 * r['valid_rate']:.1f} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--policy", action="append", default=[], help="name=adapter_dir, or name=base for the untuned model")
    ap.add_argument("--suites", nargs="+", default=["in_dist", "ood_size", "ood_topology"])
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/eval")
    args = ap.parse_args()

    suites = {s: load_suite(s, args.size) for s in args.suites}
    results = {s: eval_baselines(items, args.k) for s, items in suites.items()}
    for spec in args.policy:
        from .policy import LLMPolicy

        name, path = spec.split("=", 1)
        policy = LLMPolicy(args.model, adapter=None if path == "base" else path,
                           no_lora=path == "base", trainable=False)
        for s, items in suites.items():
            results[s][f"{name} (greedy decode)"] = eval_policy(policy, items, 1, batch_size=args.batch_size, verify=True)
            if args.k > 1:
                results[s][f"{name} best-of-{args.k}"] = eval_policy(
                    policy, items, args.k, args.temperature, args.batch_size, verify=True)
            print(f"[{s}] {name} done", flush=True)
        del policy
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(results, f, indent=2)
    md = to_markdown(results)
    with open(args.out + ".md", "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
