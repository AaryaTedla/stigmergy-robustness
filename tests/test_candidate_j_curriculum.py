"""Verify curriculum boundaries, map isolation and return-aware acceptance.

Small fixtures exercise the same masked vector adapter and PPO save path
without running the full five-seed experiment. The synthetic scoring check
makes sure pickup alone cannot pass when carriers fail to deliver.
"""

from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from stigmergy.environment import GridConfig
from stigmergy.training import TrainingConfig


@pytest.fixture
def modules(monkeypatch):
    """Load the optional curriculum runner and its analysis utilities."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_curriculum"), import_module("analyze_candidate_j_curriculum")


def test_frozen_training_and_evaluation_layouts(modules):
    """Keep paired warm-up orientations away from the distant evaluation panel."""
    runner, _ = modules
    grid = GridConfig(**runner.read_json(runner.GRID_PATH))
    panels = runner.training_panels(grid.size)
    for name, lower, upper in (("near", 2, 4), ("medium", 6, 9)):
        coords = [tuple(tuple(p) for p in r["food"]) for r in panels[name]]
        assert len(coords) == len(set(coords)) == 16
        assert sum(a[0] == b[0] for a, b in coords) == 8
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in coords)
        assert all(lower <= min(max(r - 1, 0) + max(c - 1, 0) for r, c in pair) <= upper for pair in coords)
    selected = runner.fresh_layouts(grid)
    assert [r["seed"] for r in selected] == list(runner.MAPS)
    assert len({r["layout_id"] for r in selected}) == 5
    assert all(r["distance"] >= 14 for r in selected)


def test_curriculum_changes_layout_only_after_reset(modules):
    """Count the final transition in the old phase and preserve the target map cycle."""
    runner, _ = modules
    grid = GridConfig(size=12, n_agents=4, horizon=2, food_layout="distant_cluster")
    config = TrainingConfig(seed=157, train_map_seeds=(0, 1), diagnostic_map_seeds=(100,))
    env = runner.ScheduledGrid(grid, config, "curriculum", runner.training_panels(grid.size), (4, 12))
    env.seed(config.seed)
    env.reset()
    assert env.phase == "near"
    stay = np.zeros(4, dtype=int)
    env.step(stay)
    assert env.transitions == 4 and env.phase == "near"
    env.step(stay)
    assert env.transitions == 8 and env.phase == "medium"
    env.step(stay)
    assert env.transitions == 12 and env.phase == "medium"
    env.step(stay)
    assert env.transitions == 16 and env.phase == "target"
    assert env.current_map_seed == config.train_map_seeds[config.seed % len(config.train_map_seeds)]
    assert env.phase_totals == {"near": 8, "medium": 8, "target": 0}
    assert [r["phase"] for r in env.episode_records] == ["near", "medium"]
    assert all(r["pickups"] == 0 for r in env.episode_records)
    env.close()


def test_curriculum_ppo_roundtrip_and_phase_accounting(modules, tmp_path):
    """Exercise all three placements within one continuous optimizer run."""
    runner, _ = modules
    grid = GridConfig(**{**runner.read_json(runner.GRID_PATH), "horizon": 16})
    config = {**runner.settings((157, 300000, "full")), "total_transitions": 1024,
              "diagnostic_map_seeds": [100]}
    runner.train_policy(grid, config, "curriculum", runner.training_panels(grid.size), (64, 128), tmp_path / "policy")
    record = runner.read_json(tmp_path / "policy/training.json")
    assert record["roundtrip"] and record["actual_agent_transitions"] == 1024
    assert record["stage_transitions"] == {"near": 64, "medium": 64, "target": 896}


def test_search_success_cannot_hide_failed_returns(modules):
    """The delivery gain and pickup gates can pass while returns fall short."""
    runner, analyzer = modules

    def row(delivered, picked):
        return {"pickups": picked, "deliveries": delivered, "completed": False,
                "first_food_sighting": 5, "first_pickup": 6, "first_delivery": 10 if delivered else None}

    indexed = {}
    for j, m, a in product(runner.JOBS, runner.MAPS, (*runner.ACTIONS, None)):
        if j[1:] == ("curriculum", "full"):
            delivered = 0 if a == runner.ACTIONS[-1] else 50
        else:
            delivered = 10
        indexed[(*j, m, a)] = row(delivered, delivered + 1)
    for m, a in product(runner.MAPS, runner.ACTIONS):
        indexed[None, "random", "random", m, a] = row(2, 3)
    result = analyzer.summarize(indexed, {"gain": 5, "positive_seeds": 4, "pickup_rate": 0.8, "episode_return_rate": 0.8})
    assert result["gates"]["delivery_gain"] and result["gates"]["pickup"]
    assert not result["gates"]["return"] and not result["clean_confirmation_passed"]


def test_archived_perturbation_audit_preserves_failed_harm_gate(modules):
    """Verify the pre-action residual fixture and archived effect without scoring new policies."""
    runner, analyzer = modules
    result = analyzer.audit_archive(GridConfig(**runner.read_json(runner.GRID_PATH)))
    assert result["episodes_with_applied_mass"] == 120
    assert result["control_episodes_with_applied_mass"] == 0
    assert result["exposure_timing_fixture"]["first_exposed_decision"] == 1
    assert result["exposure_timing_fixture"]["first_unexposed_decision_after_exposure"] == 114
    assert result["local_input_column_count"] == 70
    assert result["benign_exposure_fixture"]["max_normalized_food"] >= 0.9
    assert result["benign_exposure_fixture"]["max_local_occupancy"] == 1
    assert result["benign_exposure_fixture"]["food_depleted_by_pickup"]
    assert result["benign_exposure_fixture"]["max_audit_exposure"] == 0
    assert not result["previous_policies"]["practical_pass"]
    assert not result["detector_dataset_ready"]
