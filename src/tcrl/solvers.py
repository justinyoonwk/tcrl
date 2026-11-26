"""Reference solvers: random, two greedy heuristics, and an exact subset DP."""
from __future__ import annotations

import random

from .env import Action, ContractionEnv
from .network import TensorNetwork


def random_path(net: TensorNetwork, rng: random.Random) -> list[Action]:
    env = ContractionEnv(net)
    while not env.done:
        i, j, _ = rng.choice(env.legal_actions())
        env.step(i, j)
    return env.path


def greedy_action(env: ContractionEnv, key: str = "cost") -> Action:
    """key='cost': cheapest step. key='size': opt_einsum-style, minimise
    size(result) - size(a) - size(b). Ties broken by the other criterion, then ids."""
    best, best_k = None, None
    for i, j, c in env.legal_actions():
        mi, mj = env.live[i], env.live[j]
        size_score = (1 << env.log2w(mi ^ mj)) - (1 << env.log2w(mi)) - (1 << env.log2w(mj))
        k = (c, size_score, i, j) if key == "cost" else (size_score, c, i, j)
        if best_k is None or k < best_k:
            best, best_k = (i, j), k
    return best


def greedy_path(net: TensorNetwork, key: str = "cost") -> list[Action]:
    env = ContractionEnv(net)
    while not env.done:
        env.step(*greedy_action(env, key))
    return env.path


def complete_greedy(env: ContractionEnv, key: str = "cost") -> None:
    """Finish an episode in place with the greedy heuristic."""
    while not env.done:
        env.step(*greedy_action(env, key))


def optimal_path(net: TensorNetwork) -> tuple[int, list[Action]]:
    """Exact minimum-cost path via DP over subsets (O(3^n)); fine up to n ~ 12.

    Uses the same action space as the environment: two groups may be merged only
    if they share an index. Networks are assumed connected.
    """
    env = ContractionEnv(net)
    n = len(env.init_masks)
    full = (1 << n) - 1
    idx = [0] * (full + 1)  # open indices of each subset (XOR of members)
    for s in range(1, full + 1):
        low = s & -s
        idx[s] = idx[s ^ low] ^ env.init_masks[low.bit_length() - 1]
    INF = float("inf")
    best: list = [INF] * (full + 1)
    split = [0] * (full + 1)
    for k in range(n):
        best[1 << k] = 0
    # increasing integer order visits every proper submask before its superset
    for s in range(1, full + 1):
        if s & (s - 1) == 0:
            continue
        low = s & -s
        a = (s - 1) & s
        while a:
            if a & low:  # canonical side contains the lowest member
                b = s ^ a
                if best[a] != INF and best[b] != INF and idx[a] & idx[b]:
                    c = best[a] + best[b] + (1 << env.log2w(idx[a] | idx[b]))
                    if c < best[s]:
                        best[s], split[s] = c, a
            a = (a - 1) & s
    if best[full] == INF:
        raise ValueError("network is not connected")

    path: list[Action] = []
    counter = [n]

    def build(s: int) -> int:
        if s & (s - 1) == 0:
            return s.bit_length() - 1
        ia, ib = build(split[s]), build(s ^ split[s])
        path.append((min(ia, ib), max(ia, ib)))
        counter[0] += 1
        return counter[0] - 1

    build(full)
    return best[full], path
