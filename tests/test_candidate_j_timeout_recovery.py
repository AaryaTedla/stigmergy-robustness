"""Check action timing and signed recovery for the Candidate J defense pilot.

Synthetic local observations represent two neighboring cells, food and
carrying flags. Scripted proposals exercise local controller state and
never serve as learned-policy evidence.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    """Import the experiment runner on the pinned optional training stack."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_timeout_recovery")


def loop(rule, observation, count):
    """Feed alternating east/west proposals along one repeated short path."""
    proposals = [2, 4] * (count // 2 + 1)
    return [rule.select_action(observation, proposed) for proposed in proposals[:count]]


def test_gentle_timeout_waits_for_revisits_and_allows_ppo_after_redirect(pilot):
    """At decision eight, move north once and pass through during cooldown."""
    observation = np.zeros(58, dtype=np.float32)
    rule = pilot.GentleTimeout()
    assert loop(rule, observation, 9) == [2, 4, 2, 4, 2, 4, 2, 4, 1]
    assert loop(rule, observation, 8) == [2, 4] * 4
    assert rule.last_override == 8


@pytest.mark.parametrize("condition", ["carrying", "moving_to_food", "single_cell"])
def test_gentle_timeout_preserves_productive_or_non_revisit_proposals(pilot, condition):
    """The intervention spares carrying, imminent pickup and pure waiting."""
    observation = np.zeros(58, dtype=np.float32)
    rule = pilot.GentleTimeout()
    if condition == "carrying":
        observation[54] = 1
    if condition == "moving_to_food":
        # Both east and west proposals lead to an adjacent visible food cell.
        observation[:54].reshape(3, 3, 6)[1, [0, 2], 0] = 1
    if condition == "single_cell":
        assert [rule.select_action(observation, 0) for _ in range(16)] == [0] * 16
    else:
        assert loop(rule, observation, 16) == [2, 4] * 8


def test_gentle_timeout_excludes_boundary_and_resets_patience_on_progress(pilot):
    """At a north wall use a different legal action, unless a pickup just occurred."""
    observation = np.zeros(58, dtype=np.float32)
    observation[:54].reshape(3, 3, 6)[0, :, 5] = 1
    rule = pilot.GentleTimeout()
    assert loop(rule, observation, 9)[-1] == 3
    rule = pilot.GentleTimeout()
    loop(rule, observation, 8)
    observation[55] = 1
    assert rule.select_action(observation, 2) == 2
    assert rule.last_progress == 8


def test_paired_metrics_keep_recovery_and_cost_signs(pilot):
    """Positive recovery increases perturbed delivery and positive cost loses clean delivery."""
    key = {"group_id": "fixture", "training_seed": 157, "map_seed": 1132, "action_seed": 801}
    baseline = [{**key, "arm": pilot.UNDEFENDED, "scenario": scenario,
                 "honest_delivered": honest, "total_delivered": team}
                for scenario, honest, team in zip(pilot.SCENARIOS, (75, 75, 40), (100, 100, 55), strict=True)]
    defended = [{**row, "arm": pilot.TIMEOUT, "honest_delivered": honest, "total_delivered": team}
                for row, honest, team in zip(baseline, (70, 70, 50), (95, 95, 65), strict=True)]
    (pair,) = pilot.paired_rows(baseline, defended)
    assert pair["honest_recovery"] == pair["team_recovery"] == 10
    assert pair["honest_clean_cost"] == pair["team_clean_cost"] == 5
    assert pair["honest_disabled_gain"] == -5
    with pytest.raises(ValueError, match="incomplete"):
        pilot.paired_rows(baseline, defended[:2])
