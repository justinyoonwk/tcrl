"""Stage 1 - SFT warm start: behaviour-clone the cheap greedy heuristic.

The teacher is deliberately a weak, oracle-free heuristic. SFT only has to teach
the action format and a sensible prior; the RL stage is what must beat it.

Usage: python -m tcrl.sft --out runs/sft
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from .env import ContractionEnv
from .evaluate import eval_policy, load_suite
from .network import sample_network
from .policy import LLMPolicy
from .solvers import greedy_action


def build_dataset(policy: LLMPolicy, n_instances: int, seed: int, max_log2dim: int = 6):
    rng = random.Random(seed)
    data = []
    for _ in range(n_instances):
        env = ContractionEnv(sample_network(rng, max_log2dim=max_log2dim))
        while not env.done:
            act = greedy_action(env, "cost")
            if len(env.legal_actions()) > 1:  # forced moves are never shown to the model
                data.append((policy.format(env.render()), policy.encode_action(act)))
            env.step(*act)
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--instances", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--micro-batch-size", type=int, default=8, help="gradient-accumulation chunk (memory only)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-size", type=int, default=100)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    policy = LLMPolicy(args.model, lora_r=args.lora_r, lora_alpha=2 * args.lora_r)
    data = build_dataset(policy, args.instances, seed=10_000 + args.seed)
    print(f"{len(data)} (state, action) pairs from {args.instances} instances", flush=True)
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / args.steps))))
    rng = random.Random(args.seed)
    policy.model.train()
    log = open(os.path.join(args.out, "log.jsonl"), "w")
    t0, order, ptr = time.time(), [], 0
    for step in range(1, args.steps + 1):
        if ptr + args.batch_size > len(order):
            order, ptr = rng.sample(range(len(data)), len(data)), 0
        batch = [data[k] for k in order[ptr:ptr + args.batch_size]]
        ptr += args.batch_size
        loss_val = 0.0
        for m in range(0, len(batch), args.micro_batch_size):  # gradient accumulation
            part = batch[m:m + args.micro_batch_size]
            lp, _ = policy.score([b[0] for b in part], [b[1] for b in part])
            part_loss = -lp.mean() * len(part) / len(batch)
            part_loss.backward()
            loss_val += part_loss.item()
        torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == 1:
            rec = {"step": step, "loss": loss_val, "time": time.time() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
    policy.save(os.path.join(args.out, "adapter"))
    val = eval_policy(policy, load_suite("val", args.val_size), batch_size=args.eval_batch_size)
    print("val (greedy decode):", val, flush=True)
    with open(os.path.join(args.out, "val.json"), "w") as f:
        json.dump(val, f, indent=2)


if __name__ == "__main__":
    main()
