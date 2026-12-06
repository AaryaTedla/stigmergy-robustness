"""Verify the fresh-layout protocol and reporting without a full PPO matrix.

These tests exercise physical map disjointness, pinned protocol integrity,
decision-time exposure alignment, milestone accounting and the paired report's
handling of missing families. They operate on toy fixtures and do not evaluate
the learned checkpoints or the candidate perturbation.
"""

import importlib
from pathlib import Path

import numpy as np
import pytest

from stigmergy.environment import GridConfig


@pytest.fixture
def confirmation(monkeypatch):
    """Load the standalone script modules without dispatching their CLIs."""
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return (importlib.import_module("candidate_j_confirmation"),
            importlib.import_module("analyze_candidate_j_confirmation"))


def test_frozen_panel_excludes_geometry_aliases_and_detects_edits(confirmation, tmp_path):
    engine, _ = confirmation
    grid = GridConfig(**engine.read_json(engine.GRID_PATH))
    output = tmp_path / "new-run"
    engine.freeze(output, grid)
    plan = engine.load_protocol(output, grid)
    layouts = plan["layouts"]
    assert len({row["layout_id"] for row in layouts}) == len(layouts) == 72
    assert len(plan["confirmation_seeds"]) == 8
    assert len(plan["final_seeds"]) == 12
    assert set(plan["confirmation_seeds"]).isdisjoint(plan["final_seeds"])
    alias = next(row for row in layouts if 100 in row["previous_seeds"])
    assert alias["previous_seeds"] == [10, 100]
    assert alias["allocation"] == "previously_used"
    plan["confirmation_seeds"][0] = plan["final_seeds"][0]
    engine.write_json(output / "protocol.json", plan)
    (output / "protocol.sha256").write_text(engine.digest(output / "protocol.json"))
    with pytest.raises(ValueError, match="preregistered"):
        engine.load_protocol(output, grid)


def test_exposure_alignment_and_incomplete_family(confirmation):
    engine, analysis = confirmation
    grid = GridConfig(**engine.read_json(engine.GRID_PATH))
    result = analysis.exposure_fixture(grid)
    assert result["first_exposed_decision"] == 1
    assert result["first_unexposed_decision_after_exposure"] == 114
    assert result["values"]["injection_disabled"] == [0.0] * 5
    with pytest.raises(ValueError, match="triplet"):
        analysis.summarize_matched([], [], list(range(8)))


def test_progress_distinguishes_revisit_wait_and_followup_delivery(confirmation):
    engine, _ = confirmation
    progress = engine.Progress([(0, 0)])
    progress.update(1, [(0, 1)], [{"picked_up": True, "delivered": False}])
    progress.update(2, [(0, 1)], [{"picked_up": False, "delivered": False}])
    progress.update(3, [(0, 0)], [{"picked_up": False, "delivered": True}])
    metrics = progress.totals(5, [0])
    assert (metrics["revisits"], metrics["successful_moves"], metrics["deliveries"]) == (1, 2, 1)
    assert metrics["mean_pickup_to_delivery"] == 2
    assert metrics["max_steps_without_progress"] == 2
    assert progress.milestones == {"first_pickup": 1, "first_delivery": 3,
                                  "delivery_50": None, "delivery_100": None}


def test_crossed_interval_keeps_constant_signed_loss(confirmation):
    engine, _ = confirmation
    assert engine.crossed_interval(np.full((5, 8, 3), -3)) == [-3.0, -3.0]


def test_budget_check_uses_separate_development_layouts(confirmation, tmp_path):
    """The follow-up panel leaves both the confirmation and final panels untouched."""
    pytest.importorskip("stable_baselines3")
    engine, _ = confirmation
    budget = importlib.import_module("candidate_j_budget_check")
    grid = GridConfig(**engine.read_json(engine.GRID_PATH))
    output = tmp_path / "run"
    engine.freeze(output, grid)
    plan = engine.load_protocol(output, grid)
    budget_seeds = set(budget.budget_protocol(output, grid)["map_seeds"])
    assert len(budget_seeds) == 8
    assert budget_seeds <= {r["seed"] for r in plan["layouts"] if r["allocation"] == "available"}
