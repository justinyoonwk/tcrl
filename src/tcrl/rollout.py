"""Batched multi-step rollouts of an LLM policy in the contraction environment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .env import ContractionEnv
from .network import TensorNetwork
from .policy import LLMPolicy, parse_action
from .solvers import complete_greedy


@dataclass
class Step:
    prompt: str
    action_ids: list[int]
    logprob: float


@dataclass
class Episode:
    net: TensorNetwork
    steps: list[Step] = field(default_factory=list)
    valid: bool = True
    cost: int = 0  # exact cost; if invalid, cost after greedy fallback completion
    path: list = field(default_factory=list)

    @property
    def log2cost(self) -> float:
        return math.log2(self.cost)


def run_episodes(policy: LLMPolicy, nets: list[TensorNetwork], temperature: float = 1.0,
                 greedy: bool = False, batch_size: int = 64,
                 envs: list[ContractionEnv] | None = None) -> list[Episode]:
    """One episode per network, all advanced in lock-step so every LLM call is batched.

    States with a single legal action are played automatically (no decision to make).
    An unparsable or illegal action ends the episode as invalid; the remainder is
    completed with the greedy heuristic so a cost is always defined (guard-railed agent).
    `envs` optionally gives mid-episode start states (copied, not modified); the episode's
    cost and path then include the given prefix.
    """
    envs = [ContractionEnv(n) for n in nets] if envs is None else [e.clone() for e in envs]
    eps = [Episode(n) for n in nets]
    active = list(range(len(nets)))
    while active:
        need = []
        for k in active:
            env = envs[k]
            while not env.done:
                legal = env.legal_actions()
                if len(legal) > 1:
                    break
                env.step(legal[0][0], legal[0][1])
            if not env.done:
                need.append(k)
        if not need:
            break
        prompts = [policy.format(envs[k].render()) for k in need]
        samples = policy.sample(prompts, temperature=temperature, greedy=greedy, batch_size=batch_size)
        active = []
        for k, p, s in zip(need, prompts, samples):
            eps[k].steps.append(Step(p, s.token_ids, s.logprob))
            act = parse_action(s.text)
            if act is not None and envs[k].is_legal(*act):
                envs[k].step(*act)
                active.append(k)
            else:
                eps[k].valid = False
                complete_greedy(envs[k])
    for env, ep in zip(envs, eps):
        ep.cost, ep.path = env.cost, env.path
    return eps


def episode_reward(ep: Episode, ref_cost: int, clip: float = 4.0, invalid_reward: float = -4.0) -> float:
    """Verifiable reward: log2 cost improvement over a reference (greedy) solution."""
    if not ep.valid:
        return invalid_reward
    return max(-clip, min(clip, math.log2(ref_cost) - ep.log2cost))
