"""Execution-based verification: actually run a path with numpy and compare it
against a direct einsum of the whole network.

Path semantics do not depend on index sizes, so the check uses tiny dimensions.
"""
from __future__ import annotations

import numpy as np

from .env import Action
from .network import TensorNetwork


def execute_path(net: TensorNetwork, path: list[Action], arrays: list[np.ndarray]) -> np.ndarray:
    live = {i: (t, a) for i, (t, a) in enumerate(zip(net.tensors, arrays))}
    nxt = len(arrays)
    for i, j in path:
        (ti, ai), (tj, aj) = live.pop(i), live.pop(j)
        out = "".join(sorted(set(ti) ^ set(tj)))
        live[nxt] = (out, np.einsum(f"{ti},{tj}->{out}", ai, aj))
        nxt += 1
    assert len(live) == 1, "path does not contract the whole network"
    (out, arr), = live.values()
    assert out == net.output
    return arr


def verify_path(net: TensorNetwork, path: list[Action], seed: int = 0, dim: int = 2) -> bool:
    rng = np.random.default_rng(seed)
    arrays = [rng.standard_normal((dim,) * len(t)) for t in net.tensors]
    ref = np.einsum(",".join(net.tensors) + "->" + net.output, *arrays)
    got = execute_path(net, path, arrays)
    return bool(np.allclose(ref, got, rtol=1e-8, atol=1e-8))
