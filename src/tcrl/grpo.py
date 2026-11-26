"""Stage 2 - RL post-training with a from-scratch, multi-step GRPO.

Per iteration:
  1. sample B fresh instances, roll out G episodes for each (a "group");
  2. reward = log2 cost improvement over the greedy reference (exact, verifiable);
  3. advantage = reward - group mean (the group is the baseline: no critic),
     shared by every decision of the episode (Monte-Carlo credit, gamma = 1);
  4. policy update with the PPO clipped surrogate on stored behaviour log-probs,
     or plain REINFORCE (--algo reinforce) for the ablation;
  5. optional self-imitation: episodes that beat greedy by a margin enter an
     elite buffer and are replayed with a cross-entropy loss (--sil-coef 0 disables).

Usage: python -m tcrl.grpo --init runs/sft/adapter --out runs/rl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics as st
import time

import torch

from .env import path_cost
from .evaluate import eval_policy, load_suite
from .network import sample_network
from .policy import LLMPolicy
from .rollout import episode_reward, run_episodes
from .solvers import greedy_path


def group_advantages(rewards: list[float], group_size: int, norm: str = "global") -> list[float]:
    """Group-mean baseline. norm='global': divide by the batch std of the centred
    rewards (keeps relative magnitudes across groups). norm='group': classic GRPO
    per-group std. norm='none': raw centred rewards."""
    adv = []
    for s in range(0, len(rewards), group_size):
        g = rewards[s:s + group_size]
        m = st.mean(g)
        sd = st.pstdev(g)
        adv += [(r - m) / (sd + 1e-6) if norm == "group" and sd > 0 else (r - m) for r in g]
    if norm == "global":
        sd = st.pstdev(adv)
        if sd > 0:
            adv = [a / sd for a in adv]
    return adv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--init", default="runs/sft/adapter", help="SFT adapter to start from")
    ap.add_argument("--out", default="runs/rl")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--groups", type=int, default=32, help="instances per iteration (B)")
    ap.add_argument("--group-size", type=int, default=8, help="rollouts per instance (G)")
    ap.add_argument("--algo", choices=["ppo", "reinforce"], default="ppo")
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--adv-norm", choices=["global", "group", "none"], default="global")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--sil-coef", type=float, default=0.5)
    ap.add_argument("--sil-margin", type=float, default=0.05, help="bits better than greedy to enter the elite buffer")
    ap.add_argument("--sil-buffer", type=int, default=4096)
    ap.add_argument("--sil-batch", type=int, default=32)
    ap.add_argument("--reward-clip", type=float, default=4.0)
    ap.add_argument("--invalid-reward", type=float, default=-4.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--train-batch-size", type=int, default=32)
    ap.add_argument("--rollout-batch-size", type=int, default=128)
    ap.add_argument("--micro-batch-size", type=int, default=8,
                    help="gradient-accumulation chunk; bounds activation memory, does not change the update")
    ap.add_argument("--n-min", type=int, default=5)
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--val-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(20_000 + args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    policy = LLMPolicy(args.model, adapter=args.init, trainable=True)
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=args.lr, weight_decay=0.0)
    val_items = load_suite("val", args.val_size)  # separate from every reported test suite
    elite: collections.deque = collections.deque(maxlen=args.sil_buffer)
    log = open(os.path.join(args.out, "log.jsonl"), "w")
    best_val, t0 = float("inf"), time.time()

    def evaluate(it: int) -> None:
        nonlocal best_val
        v = eval_policy(policy, val_items, batch_size=args.rollout_batch_size)
        rec = {"iter": it, "val": v, "time": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[val @ {it}] gap={v['gap_bits']:.3f} bits  beats_greedy={v['beats_greedy']:.2f}  "
              f"worse={v['worse_than_greedy']:.2f}  valid={v['valid_rate']:.2f}", flush=True)
        if v["gap_bits"] < best_val:
            best_val = v["gap_bits"]
            policy.save(os.path.join(args.out, "best"))

    evaluate(0)
    for it in range(1, args.iters + 1):
        # ---- 1. collect ------------------------------------------------
        nets = [sample_network(rng, (args.n_min, args.n_max)) for _ in range(args.groups)]
        refs = [path_cost(n, greedy_path(n, "cost")) for n in nets]
        G = args.group_size
        eps = run_episodes(policy, [n for n in nets for _ in range(G)],
                           temperature=args.temperature, batch_size=args.rollout_batch_size)
        rewards = [episode_reward(e, refs[k // G], args.reward_clip, args.invalid_reward)
                   for k, e in enumerate(eps)]
        adv = group_advantages(rewards, G, args.adv_norm)
        batch = [(s.prompt, s.action_ids, s.logprob, a)
                 for e, a in zip(eps, adv) if abs(a) > 1e-8 for s in e.steps]
        for g in range(args.groups):  # elite buffer for self-imitation
            k = max(range(g * G, (g + 1) * G), key=lambda i: rewards[i])
            if eps[k].valid and rewards[k] >= args.sil_margin:
                elite.extend((s.prompt, s.action_ids) for s in eps[k].steps)

        # ---- 2. update -------------------------------------------------
        policy.model.train()
        stats = collections.defaultdict(list)
        epochs = args.ppo_epochs if args.algo == "ppo" else 1
        for _ in range(epochs):
            rng.shuffle(batch)
            for s in range(0, len(batch), args.train_batch_size):
                mb = batch[s:s + args.train_batch_size]
                sb = (rng.sample(list(elite), args.sil_batch)
                      if args.sil_coef > 0 and len(elite) >= args.sil_batch else [])
                # Gradient accumulation over micro-batches: the minibatch loss and update are
                # unchanged, but only one micro-batch's activations live on the GPU at a time.
                acc = collections.defaultdict(float)
                for m in range(0, len(mb), args.micro_batch_size):
                    part = mb[m:m + args.micro_batch_size]
                    w = len(part) / len(mb)
                    lp, ent = policy.score([b[0] for b in part], [b[1] for b in part], args.temperature)
                    old = torch.tensor([b[2] for b in part], device=lp.device)
                    A = torch.tensor([b[3] for b in part], device=lp.device)
                    if args.algo == "ppo":
                        ratio = torch.exp(lp - old)
                        pg = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                        acc["clip_frac"] += w * ((ratio - 1).abs() > args.clip).float().mean().item()
                    else:
                        pg = -(lp * A).mean()
                    (w * (pg - args.ent_coef * ent.mean())).backward()
                    acc["pg_loss"] += w * pg.item()
                    acc["entropy"] += w * ent.mean().item()
                    acc["approx_kl"] += w * (old - lp).mean().item()
                for m in range(0, len(sb), args.micro_batch_size):
                    part = sb[m:m + args.micro_batch_size]
                    w = len(part) / len(sb)
                    slp, _ = policy.score([b[0] for b in part], [b[1] for b in part])
                    sil = -slp.mean()
                    (w * args.sil_coef * sil).backward()
                    acc["sil_loss"] += w * sil.item()
                torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                for k, v in acc.items():
                    stats[k].append(v)

        # ---- 3. log ----------------------------------------------------
        best_r = [max(rewards[g * G:(g + 1) * G]) for g in range(args.groups)]
        rec = {
            "iter": it,
            "reward_mean": st.mean(rewards),  # bits saved vs greedy, sampled policy
            "reward_best_of_group": st.mean(best_r),
            "beats_greedy": st.mean(r > 1e-9 for r in rewards),
            "worse_than_greedy": st.mean(r < -1e-9 for r in rewards),
            "invalid_rate": st.mean(not e.valid for e in eps),
            "train_samples": len(batch),
            "elite_size": len(elite),
            "time": time.time() - t0,
            "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0,
            **{k: st.mean(v) for k, v in stats.items()},
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"it {it:4d} | R {rec['reward_mean']:+.3f} best-of-G {rec['reward_best_of_group']:+.3f} | "
              f"beat {rec['beats_greedy']:.2f} worse {rec['worse_than_greedy']:.2f} inv {rec['invalid_rate']:.3f} | "
              f"H {rec.get('entropy', float('nan')):.3f} kl {rec.get('approx_kl', float('nan')):+.4f} | "
              f"n {len(batch)} elite {len(elite)} | mem {rec['gpu_peak_gb']:.1f}G | {rec['time']:.0f}s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if it % args.eval_every == 0 or it == args.iters:
            evaluate(it)
            policy.save(os.path.join(args.out, "last"))


if __name__ == "__main__":
    main()
