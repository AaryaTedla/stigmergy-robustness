"""Regression fixtures for the retrieval-phase intervention and alarm calibration.

Synthetic local rows exercise an agent's own pickup and delivery flags.
Tiny grouped episodes check that clean alarm reductions preserve exposed
decision counts and existing exposure periods.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    """Load the optional pinned training and calibration modules."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return (import_module("candidate_j_timeout_phases"),
            import_module("candidate_j_phase_alarm_calibration"),
            import_module("candidate_j_multiseed_detector"))


def test_phase_gates_use_only_own_retrieval_events(modules):
    """Initial search stops on pickup, while later search begins after delivery."""
    phases, _, _ = modules
    initial = phases.PhaseTimeout(phases.INITIAL, 0.2)
    later = phases.PhaseTimeout(phases.AFTER_DELIVERY, 0.2)
    for rule in (initial, later):
        rule.revisits.extend([True] * 16)
    assert initial.has_recent_loop() and not later.has_recent_loop()
    obs = np.zeros(58, dtype=np.float32)
    obs[54:56] = 1
    assert initial.select_action(obs, 2) == later.select_action(obs, 2) == 2
    assert not initial.has_recent_loop() and not later.has_recent_loop()
    obs[54:57] = (0, 0, 1)
    assert later.select_action(obs, 2) == 2
    assert later.has_recent_loop()


def test_phase_pair_preserves_coverage_when_raising_carry_cutoff(modules):
    """A valid pair can suppress clean carry alarms while retaining both periods."""
    _, calibration, pilot = modules
    inputs = np.zeros((4, 3, 70))
    inputs[:, 0, 54] = 1
    clean = np.zeros((4, 3), bool)
    truth = clean.copy()
    truth[1:3, :2] = True
    strata = np.zeros((4, 3, 3), bool)
    episodes = [pilot.Episode({"map_seed": 1, "training_seed": 2, "group_id": "pair", "scenario": scenario},
                              inputs, labels, strata)
                for scenario, labels in (("clean", clean), ("attacked", truth))]
    panel = pilot.Panel(episodes, interval=1)
    scores = np.r_[np.tile([0.6, 0.3, 0.3], 4), np.tile([0.7, 0.7, 0.3], 4)]
    pair, _ = calibration.optimize_pair(panel, episodes, scores, 0.5)
    result, _ = calibration.score_pair("fixture", "fit", panel, episodes, scores, pair, 0.5)
    assert result["clean_alarm_steps"] == result["baseline_periods_lost"] == 0
    assert result["exposed_decisions_caught"] == 4
    assert result["detected_periods"] == 2
