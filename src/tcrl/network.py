"""Tensor-network instances and random generators.

A network is a list of tensors, each tensor a set of named indices. Every index
appears in exactly one tensor (an open/output leg) or exactly two tensors (a
bond that is summed when the two sides are merged). Index sizes are powers of
two and are stored as log2 exponents, so every cost is an exact integer.
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass, field

LETTERS = string.ascii_lowercase + string.ascii_uppercase

TRAIN_FAMILIES = ("chain", "ring", "tree", "sparse")
OOD_FAMILIES = ("ladder",)
ALL_FAMILIES = TRAIN_FAMILIES + OOD_FAMILIES


@dataclass
class TensorNetwork:
    tensors: tuple[str, ...]  # each entry: sorted string of index letters
    log2dim: dict[str, int]  # index letter -> log2(size)
    family: str = "custom"
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.tensors)

    @property
    def output(self) -> str:
        """Indices that appear exactly once (open legs), sorted."""
        count: dict[str, int] = {}
        for t in self.tensors:
            for c in t:
                count[c] = count.get(c, 0) + 1
        return "".join(sorted(c for c, k in count.items() if k == 1))

    def validate(self) -> None:
        count: dict[str, int] = {}
        for t in self.tensors:
            assert t, "tensor with no indices"
            assert len(set(t)) == len(t), "repeated index inside a tensor"
            for c in t:
                count[c] = count.get(c, 0) + 1
        assert all(k in (1, 2) for k in count.values()), "index must appear 1 or 2 times"
        assert set(count) == set(self.log2dim), "dims do not match indices"

    def to_dict(self) -> dict:
        return {"tensors": list(self.tensors), "log2dim": self.log2dim, "family": self.family}

    @staticmethod
    def from_dict(d: dict) -> "TensorNetwork":
        return TensorNetwork(tuple(d["tensors"]), dict(d["log2dim"]), d.get("family", "custom"))


def _build(n, edges, legs, rng: random.Random, family: str, max_log2dim: int) -> TensorNetwork:
    letters = rng.sample(LETTERS, len(edges) + len(legs))
    perm = list(range(n))
    rng.shuffle(perm)  # tensor ids carry no topology information
    idx: list[list[str]] = [[] for _ in range(n)]
    dims: dict[str, int] = {}
    for (u, v), l in zip(edges, letters):
        idx[perm[u]].append(l)
        idx[perm[v]].append(l)
        dims[l] = rng.randint(1, max_log2dim)
    for u, l in zip(legs, letters[len(edges):]):
        idx[perm[u]].append(l)
        dims[l] = rng.randint(1, max_log2dim)
    net = TensorNetwork(tuple("".join(sorted(x)) for x in idx), dims, family)
    net.validate()
    return net


def _legs(n: int, p: float, rng: random.Random) -> list[int]:
    return [u for u in range(n) if rng.random() < p]


def gen_chain(n: int, rng: random.Random, max_log2dim: int = 6) -> TensorNetwork:
    """Matrix-chain-like: a path with open ends, plus occasional physical legs."""
    edges = [(i, i + 1) for i in range(n - 1)]
    legs = [0, n - 1] + _legs(n, 0.15, rng)
    return _build(n, edges, legs, rng, "chain", max_log2dim)


def gen_ring(n: int, rng: random.Random, max_log2dim: int = 6) -> TensorNetwork:
    edges = [(i, (i + 1) % n) for i in range(n)]
    return _build(n, edges, _legs(n, 0.3, rng), rng, "ring", max_log2dim)


def _random_tree(n: int, rng: random.Random) -> list[tuple[int, int]]:
    return [(rng.randrange(i), i) for i in range(1, n)]


def gen_tree(n: int, rng: random.Random, max_log2dim: int = 6) -> TensorNetwork:
    return _build(n, _random_tree(n, rng), _legs(n, 0.3, rng), rng, "tree", max_log2dim)


def gen_sparse(n: int, rng: random.Random, max_log2dim: int = 6) -> TensorNetwork:
    """Random connected graph: spanning tree plus a few extra bonds."""
    edges = set(_random_tree(n, rng))
    extra = rng.randint(1, max(1, n // 2))
    tries = 0
    while extra > 0 and tries < 100:
        tries += 1
        u, v = sorted(rng.sample(range(n), 2))
        if (u, v) not in edges:
            edges.add((u, v))
            extra -= 1
    return _build(n, sorted(edges), _legs(n, 0.2, rng), rng, "sparse", max_log2dim)


def gen_ladder(n: int, rng: random.Random, max_log2dim: int = 6) -> TensorNetwork:
    """2 x k grid (held out of training: used as an unseen-topology test)."""
    k = n // 2
    edges = [(i, i + 1) for i in range(k - 1)]
    edges += [(k + i, k + i + 1) for i in range(k - 1)]
    edges += [(i, k + i) for i in range(k)]
    n2 = 2 * k
    return _build(n2, edges, _legs(n2, 0.2, rng), rng, "ladder", max_log2dim)


GENERATORS = {
    "chain": gen_chain,
    "ring": gen_ring,
    "tree": gen_tree,
    "sparse": gen_sparse,
    "ladder": gen_ladder,
}


def sample_network(
    rng: random.Random,
    n_range: tuple[int, int] = (5, 8),
    families: tuple[str, ...] = TRAIN_FAMILIES,
    max_log2dim: int = 6,
) -> TensorNetwork:
    fam = rng.choice(families)
    n = rng.randint(*n_range)
    return GENERATORS[fam](n, rng, max_log2dim)
