import itertools
import random

import pytest

from tcrl.env import ContractionEnv, path_cost
from tcrl.network import ALL_FAMILIES, GENERATORS, TensorNetwork, sample_network
from tcrl.solvers import greedy_path, optimal_path, random_path
from tcrl.verify import verify_path


def brute_force(net):
    """Exhaustive search over every legal action sequence."""
    best = [None]

    def rec(env):
        if env.done:
            if best[0] is None or env.cost < best[0]:
                best[0] = env.cost
            return
        for i, j, _ in env.legal_actions():
            e = env.clone()
            e.step(i, j)
            if best[0] is None or e.cost < best[0]:
                rec(e)

    rec(ContractionEnv(net))
    return best[0]


def test_matrix_chain_known_optimum():
    # classic matrix-chain: A(2x32) B(32x2) C(2x32): (AB)C = 128+128, A(BC) = 2048+2048
    net = TensorNetwork(("ab", "bc", "cd"), {"a": 1, "b": 5, "c": 1, "d": 5})
    cost, path = optimal_path(net)
    assert cost == 2 ** 7 + 2 ** 7
    assert path == [(0, 1), (2, 3)]
    assert path_cost(net, [(1, 2), (0, 3)]) == 2 ** 11 + 2 ** 11


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_dp_matches_brute_force(family):
    rng = random.Random(0)
    for _ in range(25):
        net = GENERATORS[family](rng.randint(4, 6), rng)
        cost, path = optimal_path(net)
        assert path_cost(net, path) == cost
        assert cost == brute_force(net)


def test_optimal_lower_bounds_everything():
    rng = random.Random(1)
    for _ in range(100):
        net = sample_network(rng, (5, 9), ALL_FAMILIES)
        opt, _ = optimal_path(net)
        for key in ("cost", "size"):
            assert path_cost(net, greedy_path(net, key)) >= opt
        assert path_cost(net, random_path(net, rng)) >= opt


def test_paths_are_numerically_correct():
    rng = random.Random(2)
    for _ in range(40):
        net = sample_network(rng, (4, 8), ALL_FAMILIES)
        for path in (random_path(net, rng), greedy_path(net), optimal_path(net)[1]):
            assert verify_path(net, path)


def test_illegal_actions_rejected():
    net = TensorNetwork(("ab", "bc", "cd"), {"a": 1, "b": 2, "c": 3, "d": 1})
    env = ContractionEnv(net)
    assert not env.is_legal(0, 2)  # no shared index
    assert not env.is_legal(0, 0)
    assert not env.is_legal(0, 7)
    with pytest.raises(ValueError):
        env.step(0, 2)
    env.step(1, 0)
    assert not env.is_legal(0, 1) and env.is_legal(2, 3)


def test_render_roundtrip():
    net = TensorNetwork(("ab", "bc", "cd"), {"a": 1, "b": 2, "c": 3, "d": 1})
    env = ContractionEnv(net)
    assert env.render() == "dims a:1 b:2 c:3 d:1\nT0 ab\nT1 bc\nT2 cd\npairs 0-1:6>4 1-2:6>3"
    env.step(0, 1)
    assert env.render() == "dims a:1 c:3 d:1\nT2 cd\nT3 ac\npairs 2-3:5>2"


def test_group_advantages():
    from tcrl.grpo import group_advantages

    adv = group_advantages([1.0, 3.0, 2.0, 2.0], 2, "none")
    assert adv == [-1.0, 1.0, 0.0, 0.0]  # centred per group; a tied group gives no signal
    adv = group_advantages([1.0, 3.0, 0.0, 8.0], 2, "global")
    assert abs(adv[0] + adv[1]) < 1e-9 and abs(adv[3] / adv[1] - 4.0) < 1e-9  # magnitudes kept
    adv = group_advantages([1.0, 3.0, 0.0, 8.0], 2, "group")
    assert abs(adv[1] - adv[3]) < 1e-4  # per-group std removes magnitude
