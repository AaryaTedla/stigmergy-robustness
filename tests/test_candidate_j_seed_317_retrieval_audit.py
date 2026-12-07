"""Check the audit's local food reachability and timing for route differences.

Use synthetic 58-value observations and short paired action sequences.
The test uses no simulator perturbation and changes no policy behavior.
"""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    """Import the opt-in audit with the optional pinned PPO stack."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_seed_317_retrieval_audit")


def test_visible_food_is_not_always_one_move_away(audit):
    """Diagonal food is visible and staying can collect food at the center."""
    obs = np.zeros(58, dtype=np.float32)
    crop = obs[:54].reshape(3, 3, 6)
    crop[0, 0, 0] = 1
    assert audit.pickup_actions(obs) == ()
    crop[1, 1, 0] = crop[0, 1, 0] = 1
    assert audit.pickup_actions(obs) == (0, 1)
    obs[54] = 1
    assert audit.pickup_actions(obs) == ()


def test_route_split_separates_ppo_proposals_from_execution(audit):
    """A changed trail can precede the first different action or override."""
    local = np.zeros(58, dtype=np.float32)
    altered = local.copy()
    altered[2] = 0.8
    cell = np.zeros((3, 2), dtype=int)
    keep = ((0, 0, 0), (0, 0, 0))
    redirected = (keep[0], (0, 0, 1))
    proposed = ((0, 0, 2), (0, 0, 2))
    base = SimpleNamespace(inputs=[local] * 3, actions=[keep] * 3, path=[cell] * 4)
    escape = SimpleNamespace(inputs=[altered] * 3, actions=[keep, redirected, proposed], path=[cell] * 4)
    rows = audit.split_rows(base, escape, 0, 3)
    assert [(r["kind"], r["decision"]) for r in rows] == [("observation", 0), ("proposal", 2), ("executed", 1)]
    assert rows[2]["changed_observation_fields"] == ["food_pheromone"]
