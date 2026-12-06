"""Check the late curriculum's reset pattern and advancement boundary.

Use short constructor fixtures and synthetic per-band metrics. These
checks exercise layout selection and gate arithmetic independently of
PPO training or the archived learned policies.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    """Load the optional pinned MaskablePPO experiment module."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_mixed_curriculum")


def test_mixed_late_resets_repeat_medium_then_three_target(runner):
    """The shared medium cursor continues and the target map cycle stays intact."""
    config = runner.TrainingConfig(**runner.settings((207, 500000, "full")))
    grid = runner.GridConfig(food_layout="distant_cluster")
    medium = [{"seed": 20400, "food": [[4, 5], [4, 6]]}, {"seed": 20401, "food": [[4, 6], [5, 6]]}]
    adapter = runner.MixedGrid(grid, config, "mixed", {"near": medium, "medium": medium}, [4, 8])
    try:
        adapter.transitions = 4
        adapter.reset()
        initial_medium = adapter.current_map_seed
        adapter.transitions = 8
        phases, medium_seeds, target_seeds = [], [], []
        for _ in range(8):
            obs = adapter.reset()
            assert obs.shape == (grid.n_agents, 58) and np.isfinite(obs).all()
            phases.append(adapter.phase)
            (medium_seeds if adapter.phase == "late_medium" else target_seeds).append(adapter.current_map_seed)
        assert phases == ["late_medium", "target", "target", "target"] * 2
        assert medium_seeds == [20400, initial_medium]
        assert target_seeds == list(config.train_map_seeds[:6])
        assert adapter.late_resets == 8 and adapter.late_medium_resets == 2
    finally:
        adapter.close()


def test_screen_requires_each_band_and_preserves_seed_217(runner):
    """A high pooled pickup rate cannot hide a failing distance band."""
    cases = []
    for seed in (207, 217):
        for band in ("distant", "shorter"):
            for schedule in ("mixed", "original"):
                cases.append({"training_seed": seed, "schedule": schedule, "mode": "full", "snapshot": "final",
                              "band": band, "pickup_rate": 0.8, "return_given_pickup": 0.8, "mean_deliveries": 50})
    assert runner.gate(cases, "screen")["cleared_gate"]
    cases[0]["pickup_rate"] = 0.79
    assert not runner.gate(cases, "screen")["seed_pass"]["207"]
    cases[4]["mean_deliveries"] = 44
    assert not runner.gate(cases, "screen")["seed_pass"]["217"]
