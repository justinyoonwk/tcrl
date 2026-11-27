"""Contraction environment: a deterministic MDP with an exact, verifiable cost.

State   : the set of live tensors (id -> index set).
Action  : a pair (i, j) of live tensors that share at least one index.
Dynamics: i and j are replaced by a new tensor (fresh id, SSA style) whose
          indices are the symmetric difference of the two index sets.
Cost    : product of the sizes of all indices touched by the step, i.e.
          2 ** (sum of log2 sizes over idx(i) | idx(j)). Episode cost is the sum.
"""
from __future__ import annotations

import math

from .network import TensorNetwork

Action = tuple[int, int]


class ContractionEnv:
    def __init__(self, net: TensorNetwork):
        self.net = net
        self.letters = sorted(net.log2dim)
        self.bit = {c: k for k, c in enumerate(self.letters)}
        self.weights = [net.log2dim[c] for c in self.letters]
        self.init_masks = [sum(1 << self.bit[c] for c in t) for t in net.tensors]
        self.reset()

    # -- core MDP ---------------------------------------------------------
    def reset(self) -> "ContractionEnv":
        self.live: dict[int, int] = dict(enumerate(self.init_masks))
        self.next_id = len(self.init_masks)
        self.cost = 0  # exact integer
        self.path: list[Action] = []
        return self

    def clone(self) -> "ContractionEnv":
        other = object.__new__(ContractionEnv)
        other.__dict__.update(self.__dict__)
        other.live = dict(self.live)
        other.path = list(self.path)
        return other

    @property
    def done(self) -> bool:
        return len(self.live) <= 1

    def log2w(self, mask: int) -> int:
        s, k = 0, 0
        while mask:
            if mask & 1:
                s += self.weights[k]
            mask >>= 1
            k += 1
        return s

    def legal_actions(self) -> list[tuple[int, int, int]]:
        """All (i, j, log2 step cost) with i < j sharing an index.

        If no pair shares an index (disconnected remainder) every pair is legal.
        """
        ids = sorted(self.live)
        shared, anyp = [], []
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                mi, mj = self.live[i], self.live[j]
                item = (i, j, self.log2w(mi | mj))
                anyp.append(item)
                if mi & mj:
                    shared.append(item)
        return shared or anyp

    def is_legal(self, i: int, j: int) -> bool:
        if i == j or i not in self.live or j not in self.live:
            return False
        i, j = min(i, j), max(i, j)
        return any(a == i and b == j for a, b, _ in self.legal_actions())

    def step(self, i: int, j: int) -> int:
        """Contract i and j. Returns the (integer) cost of this step."""
        if not self.is_legal(i, j):
            raise ValueError(f"illegal action {(i, j)}")
        mi, mj = self.live.pop(i), self.live.pop(j)
        c = 1 << self.log2w(mi | mj)
        self.live[self.next_id] = mi ^ mj
        self.next_id += 1
        self.cost += c
        self.path.append((min(i, j), max(i, j)))
        return c

    @property
    def log2cost(self) -> float:
        return math.log2(self.cost) if self.cost > 0 else 0.0

    # -- text rendering ---------------------------------------------------
    def mask_str(self, mask: int) -> str:
        return "".join(c for c in self.letters if mask >> self.bit[c] & 1)

    def render(self) -> str:
        live_bits = 0
        for m in self.live.values():
            live_bits |= m
        lines = ["dims " + " ".join(f"{c}:{self.net.log2dim[c]}" for c in self.letters
                                    if live_bits >> self.bit[c] & 1)]
        for i in sorted(self.live):
            lines.append(f"T{i} {self.mask_str(self.live[i]) or '-'}")
        # each pair: `i-j:c>r` = log2 step cost c, log2 size r of the tensor it creates
        lines.append("pairs " + " ".join(f"{i}-{j}:{c}>{self.log2w(self.live[i] ^ self.live[j])}"
                                         for i, j, c in self.legal_actions()))
        return "\n".join(lines)


def path_cost(net: TensorNetwork, path: list[Action]) -> int:
    """Exact cost of a full SSA path. Raises on illegal / incomplete paths."""
    env = ContractionEnv(net)
    for i, j in path:
        env.step(i, j)
    if not env.done:
        raise ValueError("incomplete path")
    return env.cost
