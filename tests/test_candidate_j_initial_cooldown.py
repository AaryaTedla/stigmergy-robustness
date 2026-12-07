"""Boundary fixtures for the longer initial-search cooldown.

Use local 58-value rows with an eligible revisit loop and visible trail.
These exercise which actions can be redirected at exact decision offsets,
including the first redirect and the transition to the original rule.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def cooldown(monkeypatch):
    """Import the opt-in rule and its pinned PPO dependencies."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_initial_cooldown")


def decide(rule, decision, observation):
    """Set an eligible local history and present a single eastward proposal."""
    rule.step = decision - 1
    rule.previous_action = 0
    rule.revisits.extend([True] * 16)
    return rule.select_action(observation, 2)


def test_first_redirect_and_exact_32_free_decisions(cooldown):
    """A redirect at step 20 leaves steps 21 through 52 to PPO."""
    observation = np.zeros(58, dtype=np.float32)
    observation[26] = 0.8
    rule = cooldown.InitialCooldown(0.17)
    assert decide(rule, 20, observation) != 2
    assert rule.last_override == 20
    for step in range(21, 53):
        assert decide(rule, step, observation) == 2
        assert rule.last_override == 20
    assert decide(rule, 53, observation) != 2


def test_first_pickup_reinstates_original_cooldown(cooldown):
    """Carrying stays protected and a completed trip uses the original rule."""
    observation = np.zeros(58, dtype=np.float32)
    observation[26] = 0.8
    rule = cooldown.InitialCooldown(0.17)
    assert decide(rule, 20, observation) != 2
    observation[54:56] = 1
    assert decide(rule, 21, observation) == 2
    assert rule.has_picked_up
    observation[55] = 0
    assert decide(rule, 29, observation) == 2
    observation[54] = 0
    observation[56] = 1
    assert decide(rule, 30, observation) == 2
    observation[56] = 0
    assert decide(rule, 38, observation) != 2
