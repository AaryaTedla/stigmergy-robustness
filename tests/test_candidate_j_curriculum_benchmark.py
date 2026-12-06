"""Verify the local boundary rule is preserved in frozen benchmark diagnostics.

The test uses an untrained actor with controlled local rows. Comparing its
diagnostic distribution with deterministic predictions does not run the
simulator perturbation or change any policy weights.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from stigmergy.environment import GridConfig


def test_frozen_benchmark_distribution_uses_live_boundary_mask(monkeypatch):
    """Verify the diagnostic sees the same legal categorical distribution as sampling."""
    import torch

    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    runner = import_module("candidate_j_curriculum")
    benchmark = import_module("candidate_j_curriculum_benchmark")
    boundary = import_module("candidate_j_boundary_screen")
    grid = GridConfig(size=12, n_agents=4)
    env = boundary.BoundaryGridVecEnv(grid, [0])
    rows = env.reset()
    model = runner.MaskablePPO("MlpPolicy", env, n_steps=4, batch_size=16, seed=9, device="cpu")
    actor = benchmark.FrozenBenchmarkActor(model)
    tensor, _ = actor.policy.obs_to_tensor(rows)
    with torch.no_grad():
        probabilities = actor.policy.get_distribution(tensor).distribution.probs.cpu().numpy()
    legal = boundary.legal_actions(rows)
    actions, _ = actor.predict(rows, deterministic=True)
    assert np.all(probabilities[~legal] == 0)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.array_equal(actions, probabilities.argmax(axis=1))
    assert runner.policy_digest(actor) == runner.policy_digest(model)
    env.close()
