"""Check physical boundary masks and their use by the training and scoring paths.

Corner and interior fixtures use the simulator's own 58-value observations.
A small shared PPO run in each pheromone input mode validates mask-aware
rollouts and archive roundtrip, then scores a clean episode.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.observations import apply_observation_mode


@pytest.fixture
def runner(monkeypatch):
    """Load the opt-in experiment with its pinned optional library."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_boundary_screen")


def test_boundary_uses_local_indices_in_both_observation_modes(runner):
    """Verify compass order and that pheromone masking leaves legality unchanged."""
    grid = GridConfig(size=12, n_agents=4)
    world = ResourceRetrievalEnv(grid)
    observations, _ = world.reset(seed=0)
    world.positions[:] = ((0, 0), (0, 11), (11, 11), (5, 5))
    rows = np.stack(list(world._observations().values()))
    expected = [[True, False, True, True, False], [True, False, False, True, True],
                [True, True, False, False, True], [True, True, True, True, True]]
    for mode in runner.OBSERVATION_MODES:
        assert runner.legal_actions(apply_observation_mode(rows, mode)).tolist() == expected
    with pytest.raises(ValueError):
        rows[0, runner.BOUNDARY_INDICES[0]] = 0.5
        runner.legal_actions(rows)
    world.close()


@pytest.mark.parametrize("mode", ("full", "no_pheromone"))
def test_shared_ppo_boundary_training_and_frozen_scoring(runner, tmp_path, mode):
    """Check a train/reload roundtrip and frozen inference at both sensor modes."""
    grid = GridConfig(**{**runner.read_json(runner.ROOT / "configs/phase2a/env/candidate_j_12x12_scout_follow_capacity.json"),
                        "horizon": 64})
    training = {**runner.settings((67, 300000, mode)), "total_transitions": 1024,
                "diagnostic_map_seeds": [100]}
    adapter = runner.BoundaryGridVecEnv(grid, [0], mode)
    adapter.reset()
    masks = adapter.env_method("action_masks")
    assert len(masks) == grid.n_agents
    assert not masks[0][1]
    with pytest.raises(ValueError, match="out-of-grid"):
        adapter.step_async([1, 0, 0, 0])
    adapter.step([0, 0, 0, 0])
    adapter.close()
    folder = tmp_path / "trained"
    runner.train_boundary(grid, training, folder)
    record = runner.read_json(folder / "training.json")
    assert record["roundtrip"] and record["actual_agent_transitions"] == 1024
    model = runner.MaskablePPO.load(folder / "policy.zip", device="cpu")
    result = runner.score_episode(runner.MaskedPredictor(model), mode, grid, 100, 811)
    assert result["blocked_actions"] == 0
    assert runner.policy_digest(model) == record["parameter_sha256"]
