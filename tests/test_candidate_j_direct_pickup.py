"""Check direct-pickup priority with synthetic Candidate J local observations.

Only the nine-cell observation, carrying bit and boundary values are used.
Fixtures exercise the ordinary select_action entry point and confirm that
the escape's motion history tracks the action actually selected.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pickup(monkeypatch):
    """Import the opt-in scoring module with the pinned PPO dependencies."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_direct_pickup")


def test_direct_pickup_prefers_ppo_when_its_move_collects(pickup):
    """With two stocked neighbors, accept a legal PPO pickup and end the burst."""
    rule = pickup.DirectPickup(0.17)
    observation = np.zeros(58, dtype=np.float32)
    observation[[6, 30]] = 1  # North and east are stocked.
    rule.remaining = 2
    rule.last_override = 7
    assert rule.select_action(observation, 2) == 2
    assert (rule.pickup_move, rule.previous_action, rule.remaining, rule.last_override) == (2, 2, 0, 7)


def test_direct_pickup_redirects_empty_agent_on_later_trip(pickup):
    """An empty repeat forager may stay on stocked food without resetting cooldown."""
    rule = pickup.DirectPickup(0.17)
    observation = np.zeros(58, dtype=np.float32)
    observation[24] = 1  # The current cell is stocked.
    rule.has_picked_up = True
    before = rule.last_override
    assert rule.select_action(observation, 4) == 0
    assert (rule.pickup_move, rule.previous_action, rule.last_override) == (0, 0, before)


@pytest.mark.parametrize("stocked,carrying", [(0, False), (6, True)])
def test_no_legal_empty_pickup_delegates_to_escape(pickup, stocked, carrying):
    """Diagonal visibility and carrying give the existing controller priority."""
    rule, baseline = pickup.DirectPickup(0.17), pickup.LocalSearchEscape(0.17)
    observation = np.zeros(58, dtype=np.float32)
    observation[stocked] = 1
    observation[54] = carrying
    assert rule.select_action(observation, 4) == baseline.select_action(observation, 4)
    assert rule.pickup_move is None
