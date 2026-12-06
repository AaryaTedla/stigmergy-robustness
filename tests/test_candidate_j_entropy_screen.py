"""Regression tests for opt-in PPO entropy training and screen selection.

A short zero-coefficient run compares the current experiment path with the
archived trainer on identical local observations and map seeds. A synthetic
screen checks that selection requires pickup, delivery and the healthy-seed
guard. The full Candidate J screen is exercised by its separate run.
"""

from dataclasses import asdict
import importlib
from itertools import product
from pathlib import Path

import pytest

from stigmergy.environment import GridConfig


@pytest.fixture
def modules(monkeypatch):
    """Import the experiment scripts without running their CLI stages."""
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return importlib.import_module("candidate_j_entropy_screen"), importlib.import_module("analyze_candidate_j_entropy_screen")


@pytest.mark.parametrize("mode", ("full", "no_pheromone"))
def test_zero_entropy_matches_existing_seeded_trainer(modules, tmp_path, mode):
    """Verify original policy weights, transitions, and episode scores at zero."""
    pytest.importorskip("stable_baselines3")
    from stigmergy.training import run_training

    runner, _ = modules
    grid = GridConfig(**{**runner.read_json(runner.GRID_PATH), "horizon": 60})
    training = {**runner.settings((67, 300000, mode)), "total_transitions": 4096,
                "diagnostic_map_seeds": [100]}
    grid_path, settings_path = tmp_path / "grid.json", tmp_path / "training.json"
    runner.write_json(grid_path, asdict(grid))
    runner.write_json(settings_path, training)
    original = run_training(grid_path, settings_path, tmp_path / "original")
    runner.train_ppo(grid, training, 0.0, tmp_path / "opt-in")
    current = runner.read_json(tmp_path / "opt-in" / "summary.json")
    assert current["actual_transitions"] == original["actual_agent_transitions"] == 4096
    assert current["initial_parameter_sha256"] == original["initial_parameter_sha256"]
    assert current["parameter_sha256"] == original["final_parameter_sha256"]
    assert current["roundtrip"] and original["checkpoint_roundtrip"]
    assert (current["before"], current["after"]) == (original["before"], original["after"])


def test_gates_and_ranking_respect_seed97_and_pickup_requirements(modules):
    """The higher scoring pair is ineligible if it harms the working seed."""
    runner, analyzer = modules
    scores = {}
    for seed, c in product(runner.SEEDS, runner.COEFFICIENTS):
        means = {0.0: 78 if seed == 97 else 0, 0.01: 75 if seed == 97 else 30,
                 0.03: 70 if seed == 97 else 50}
        scores[runner.job_name((seed, c, "full"))] = {
            "mean_deliveries": means[c], "first_pickup": {"rate": 0.9},
        }
    gates = {"minimum_delivery": 20, "minimum_pickup_rate": 0.8, "seed_97_maximum_loss": 5}
    selected, results = analyzer.select_setting(scores, gates)
    assert selected == 0.01
    assert not results[0.03]["passes"]
    scores[runner.job_name((77, 0.01, "full"))]["first_pickup"]["rate"] = 0.79
    assert analyzer.select_setting(scores, gates)[0] is None
