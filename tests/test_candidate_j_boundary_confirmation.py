"""Verify the fresh-layout split, random action rule, and clean confirmation gates.

The tests use the published layout manifests and synthetic outcomes so they
do not rerun the 20-checkpoint experiment. The random reference has access to
the same local boundary bits as the treated policies.
"""

from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from stigmergy.environment import GridConfig


@pytest.fixture
def modules(monkeypatch):
    """Load the opt-in confirmation utilities without dispatching their CLIs."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return (import_module("candidate_j_boundary_confirmation"),
            import_module("analyze_candidate_j_boundary_confirmation"))


def test_confirmation_maps_are_unused_and_leave_final_layouts_reserved(modules):
    """Recreate the selected physical identities from published manifests."""
    runner, _ = modules
    screen = runner.read_json(runner.ROOT / "output/review2/candidate-j-boundary-screen/protocol.json")["protocol"]
    selected = runner.fresh_layouts(GridConfig(**screen["grid"]), screen)
    old = runner.read_json(runner.PRIOR / "protocol.json")
    assert [r["seed"] for r in selected] == list(runner.MAPS)
    assert len({r["layout_id"] for r in selected}) == 8
    assert set(r["seed"] for r in selected).isdisjoint(old["final_seeds"])


def test_random_reference_uses_same_local_boundary_rule(modules):
    """Uniform sampling gives support to each legal move and none to invalid moves."""
    runner, _ = modules
    count = 250
    rows = np.zeros((count, 58), dtype=np.float32)
    rows[:, 11] = 1
    rows[:, 23] = 1
    actions, _ = runner.LocalRandom().predict(rows)
    assert set(actions) == {0, 2, 3}


def test_confirmation_keeps_seedwise_full_and_pickup_gates(modules):
    """A positive mean alone cannot advance a full policy that loses to its baseline."""
    runner, analyzer = modules
    indexed = {}
    for job, map_seed, action in product(runner.JOBS, runner.MAPS, (*runner.ACTIONS, None)):
        _, c, mode = job
        deliveries = 50 if c == "control" else 80 if mode == "full" else 70
        indexed[(*job, map_seed, action)] = {"deliveries": deliveries, "completed": False, "pickup": True}
    for map_seed, action in product(runner.MAPS, runner.ACTIONS):
        indexed[(None, "boundary_mask", "random", map_seed, action)] = {
            "deliveries": 3, "completed": False, "pickup": True,
        }
    gates = {"minimum_gain": 5, "minimum_positive_seeds": 4, "minimum_pickup_rate": 0.8}
    result = analyzer.summarize(indexed, gates)
    assert result["confirmation_passed"]
    assert result["paired_gain_95_percent_interval"] == [30, 30]
    for m, a in product(runner.MAPS, runner.ACTIONS):
        indexed[107, "boundary_mask", "full", m, a]["deliveries"] = 69
    fails = analyzer.summarize(indexed, gates)
    assert fails["gain_gate"] and fails["pickup_gate"]
    assert not fails["full_beats_masked"] and not fails["confirmation_passed"]
