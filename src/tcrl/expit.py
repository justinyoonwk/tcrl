"""Stage 2 (alternative) - approximate policy iteration with the exact verifier.

Per round:
  1. sample B fresh instances; greedy-decode the current policy on each (base plans);
  2. explore: at every non-forced decision of a base plan, branch to each alternative
     legal action and let the *policy itself* finish the episode (a one-step rollout
     algorithm); optionally add K temperature samples;
  3. score every candidate with the environment's exact cost (the reward) and keep the
     cheapest valid plan per instance - by construction never worse than the policy;
  4. distil: cross-entropy on the decisions of the kept plans (a replay of the last
     --keep-rounds rounds is mixed in);
  5. evaluate greedy decoding on the `val` suite; the best round is saved to <out>/best.

The greedy heuristic is never a candidate or a training target here: its cost is
only logged, so any gain over it comes from the policy's own search + the verifier.

Usage: python -m tcrl.expit --init runs/sft/adapter --out runs/expit
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import statistics as st
import time

import torch

from .env import ContractionEnv, path_cost
from .evaluate import eval_policy, load_suite
from .network import sample_network
from .policy import LLMPolicy
from .rollout import run_episodes
from .solvers import greedy_path


def plan_decisions(policy: LLMPolicy, net, path) -> list[tuple[str, list[int]]]:
    """(prompt, action tokens) for every non-forced decision of a full path."""
    env, out = ContractionEnv(net), []
    for i, j in path:
        if len(env.legal_actions()) > 1:
            out.append((policy.format(env.render()), policy.encode_action((i, j))))
        env.step(i, j)
    return out


def collect_candidates(policy: LLMPolicy, nets, args):
    """Policy-iteration exploration (a one-step 'rollout algorithm').

    1. greedy-decode the policy on every instance (the base plans);
    2. at every non-forced decision of a base plan, branch to each alternative legal
       action and let the policy finish the episode greedily from there;
    3. optionally add K temperature samples per instance.
    Returns (episodes, owner) with the base plans first, so the best candidate is never
    worse than the current policy (policy improvement with an exact evaluator).
    """
    base = run_episodes(policy, nets, greedy=True, batch_size=args.rollout_batch_size)
    starts, owner = [], []
    for b, (net, e) in enumerate(zip(nets, base)):
        if not e.valid or args.no_branch:
            continue
        env = ContractionEnv(net)
        for i, j in e.path:
            legal = env.legal_actions()
            if len(legal) > 1:
                for a, c, _ in legal:
                    if (a, c) != (i, j):
                        br = env.clone()
                        br.step(a, c)
                        starts.append(br)
                        owner.append(b)
            env.step(i, j)
    branch = run_episodes(policy, [nets[b] for b in owner], greedy=True,
                          batch_size=args.rollout_batch_size, envs=starts) if starts else []
    cands, own = list(base) + branch, list(range(len(nets))) + owner
    if args.k > 0:
        smp = run_episodes(policy, [n for n in nets for _ in range(args.k)],
                           temperature=args.temperature, batch_size=args.rollout_batch_size)
        cands += smp
        own += [b for b in range(len(nets)) for _ in range(args.k)]
    return cands, own


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--init", default="runs/sft/adapter")
    ap.add_argument("--out", default="runs/expit")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--instances", type=int, default=256, help="fresh instances per round (B)")
    ap.add_argument("--k", type=int, default=0, help="extra temperature samples per instance")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no-branch", action="store_true",
                    help="ablation: no branching search, only the K temperature samples")
    ap.add_argument("--keep-unimproved", action="store_true",
                    help="also train on instances where search found nothing better (anchor)")
    ap.add_argument("--keep-rounds", type=int, default=3, help="replay window (rounds)")
    ap.add_argument("--epochs", type=float, default=1.0, help="passes over the current round's data")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--rollout-batch-size", type=int, default=256)
    ap.add_argument("--n-min", type=int, default=5)
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--val-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(30_000 + args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    policy = LLMPolicy(args.model, adapter=args.init, trainable=True)
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=args.lr, weight_decay=0.0)
    val_items = load_suite("val", args.val_size)
    log = open(os.path.join(args.out, "log.jsonl"), "w")
    replay: collections.deque = collections.deque(maxlen=args.keep_rounds)
    best_val, t0 = float("inf"), time.time()

    def evaluate(r: int) -> None:
        nonlocal best_val
        v = eval_policy(policy, val_items, batch_size=args.rollout_batch_size)
        log.write(json.dumps({"iter": r, "val": v, "time": time.time() - t0}) + "\n")
        log.flush()
        print(f"[val @ {r}] gap={v['gap_bits']:.3f} bits  beats_greedy={v['beats_greedy']:.2f}  "
              f"worse={v['worse_than_greedy']:.2f}  valid={v['valid_rate']:.2f}", flush=True)
        if v["gap_bits"] < best_val:
            best_val = v["gap_bits"]
            policy.save(os.path.join(args.out, "best"))

    evaluate(0)
    for r in range(1, args.rounds + 1):
        nets = [sample_network(rng, (args.n_min, args.n_max)) for _ in range(args.instances)]
        refs = [path_cost(n, greedy_path(n, "cost")) for n in nets]  # logged only, never trained on
        cands, owner = collect_candidates(policy, nets, args)
        best = {}  # instance -> cheapest valid episode
        for b, e in zip(owner, cands):
            if e.valid and (b not in best or e.cost < best[b].cost):
                best[b] = e
        base = cands[:len(nets)]  # the policy's own greedy-decode plans
        data, gains = [], []
        for b, net in enumerate(nets):
            if b not in best:
                continue
            e = best[b]
            if base[b].valid and e.cost < base[b].cost:
                gains.append(math.log2(base[b].cost / e.cost))
            elif not args.keep_unimproved:
                continue
            data += plan_decisions(policy, net, e.path)
        rewards = [math.log2(r / e.cost) if e.valid else -4.0 for r, e in zip(refs, base)]
        best_r = [math.log2(refs[b] / best[b].cost) if b in best else -4.0 for b in range(len(nets))]
        n_better = len(gains)
        replay.append(data)
        pool = [x for d in replay for x in d]
        n_steps = max(1, int(args.epochs * len(data) / args.batch_size))

        policy.model.train()
        losses = []
        for _ in range(n_steps):
            batch = rng.sample(pool, min(args.batch_size, len(pool)))
            tot = 0.0
            for m in range(0, len(batch), args.micro_batch_size):
                part = batch[m:m + args.micro_batch_size]
                lp, _ = policy.score([x[0] for x in part], [x[1] for x in part])
                loss = -lp.mean() * len(part) / len(batch)
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(tot)

        rec = {
            "iter": r,
            "reward_mean": st.mean(rewards),
            "reward_best_of_group": st.mean(best_r),
            "beats_greedy": st.mean(x > 1e-9 for x in rewards),
            "worse_than_greedy": st.mean(x < -1e-9 for x in rewards),
            "invalid_rate": st.mean(not e.valid for e in base),
            "improved_rate": n_better / len(nets),  # search found a plan cheaper than the policy's own
            "search_beats_greedy": st.mean(x > 1e-9 for x in best_r),
            "mean_gain_when_improved": st.mean(gains) if gains else 0.0,
            "candidates": len(cands),
            "train_samples": len(data),
            "sft_loss": st.mean(losses),
            "time": time.time() - t0,
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"round {r:3d} | policy R {rec['reward_mean']:+.3f} beat {rec['beats_greedy']:.2f} worse {rec['worse_than_greedy']:.2f} | "
              f"search: improved {rec['improved_rate']:.2f} (+{rec['mean_gain_when_improved']:.2f} bits) "
              f"beats greedy {rec['search_beats_greedy']:.2f} R {rec['reward_best_of_group']:+.3f} | cands {len(cands)} | "
              f"inv {rec['invalid_rate']:.3f} | n {len(data)} steps {n_steps} loss {rec['sft_loss']:.3f} | "
              f"{rec['time']:.0f}s", flush=True)
        evaluate(r)
        policy.save(os.path.join(args.out, "last"))


if __name__ == "__main__":
    main()
