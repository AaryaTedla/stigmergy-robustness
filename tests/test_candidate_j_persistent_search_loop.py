"""Check that the stricter timeout changes only eligibility during initial search.

Use synthetic local observations with alternating executed moves. The
fixture evaluates timing, two-window evidence and carrying protection
without loading checkpoints or changing a simulator profile.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    """Import the optional pinned rollout stack."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_persistent_search_loop")


def test_initial_search_requires_two_full_windows(pilot):
    """A repeated loop triggers at decision 16 during initial search."""
    rule = pilot.PersistentSearchLoop()
    observation = np.zeros(58, dtype=np.float32)
    proposals = [2, 4] * 8
    assert [rule.select_action(observation, move) for move in proposals] == proposals
    assert rule.select_action(observation, 2) == 1


def test_both_windows_require_revisits_and_pickup_restores_single_window(pilot):
    """A recent loop with an empty earlier block cannot trigger initially."""
    rule = pilot.PersistentSearchLoop()
    rule.revisits.extend([False] * 8 + [True] * 8)
    assert not rule.has_recent_loop()
    observation = np.zeros(58, dtype=np.float32)
    observation[54:56] = 1
    assert rule.select_action(observation, 2) == 2
    assert rule.has_recent_loop()
