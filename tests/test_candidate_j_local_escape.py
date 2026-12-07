"""Exercise the short escape with synthetic local observations and motion history.

Each fixture supplies a valid 58-value row and an eligible first-search
loop. The tests check legal and novel moves, handoff, the move cap and
the original controller after the first pickup.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def escape(monkeypatch):
    """Import the local experiment with the optional pinned PPO stack."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_local_escape")


def eligible(rule):
    """Seed a revisit loop that makes the westward proposal repeat an old cell."""
    rule.step = 19
    rule.previous_action = 0
    rule.positions.extend(((0, -1), (0, 0)))
    rule.revisits.extend([True] * 16)
    observation = np.zeros(58, dtype=np.float32)
    observation[26] = 0.8
    return observation


def test_escape_moves_are_legal_novel_and_bounded(escape):
    """The candidate leaves the visited cells for at most three moves."""
    rule = escape.LocalSearchEscape(0.17)
    observation = eligible(rule)
    observation[11] = 1  # North padding leaves east as the first legal new cell.
    for stage in (1, 2, 3):
        assert rule.select_action(observation, 4) == 2
        assert rule.escape_move == stage
    assert rule.select_action(observation, 4) == 4
    assert rule.escape_move == 0
    assert rule.last_override == 22


def test_visible_food_hands_back_the_same_decision(escape):
    """A visible stocked cell ends the burst before another action is changed."""
    rule = escape.LocalSearchEscape(0.17)
    observation = eligible(rule)
    assert rule.select_action(observation, 4) == 1
    observation[0] = 1
    assert rule.select_action(observation, 3) == 3
    assert (rule.remaining, rule.escape_move, rule.last_override) == (0, 0, 20)


def test_no_novel_neighbor_leaves_ppo_and_cooldown_intact(escape):
    """A fully revisited neighborhood yields without logging a redirect."""
    rule = escape.LocalSearchEscape(0.17)
    observation = eligible(rule)
    rule.positions.extend(((-1, 0), (1, 0), (0, 1), (0, 0)))
    assert rule.select_action(observation, 4) == 4
    assert rule.escape_move == 0 and rule.last_override < 0


def test_after_first_pickup_matches_the_previous_controller(escape):
    """The original repeat-search behavior applies after a completed trip."""
    updated = escape.LocalSearchEscape(0.17)
    original = escape.InitialCooldown(0.17)
    observation = eligible(updated)
    eligible(original)
    for step in range(25):
        observation[54:57] = (step == 0, step == 0, step == 4)
        assert updated.select_action(observation, 4) == original.select_action(observation, 4)
    assert updated.has_picked_up and updated.escape_move == 0
