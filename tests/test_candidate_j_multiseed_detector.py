"""Check exposure-period timing and the pilot's high-recall threshold logic.

Synthetic zero-based decisions exercise periods between anchors, score
confirmation at an episode boundary, and ties at an inclusive cutoff.
These arrays are test fixtures and contain no simulator trajectories.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    """Import the experiment CLI when the optional pinned stack is installed."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_multiseed_detector")


def test_periods_between_anchors_remain_counted(pilot):
    """Audit counts a brief, unscorable period and starts delay at real onset."""
    truth = np.zeros((16, 3), dtype=bool)
    truth[1:3, 0] = True
    truth[5:8, 1] = True
    truth[14:16, 2] = True
    clean = np.zeros_like(truth)
    episodes = [
        pilot.Episode({"map_seed": 1011, "group_id": "a", "training_seed": 17, "scenario": scenario},
                      np.zeros((2, 3, 70)), outcome, np.zeros((2, 3, 3), bool))
        for scenario, outcome in (("clean", clean), ("attacked", truth))
    ]
    panel = pilot.Panel(episodes)
    assert panel.lengths.tolist() == [0, 2, 3, 2]
    assert panel.observable.tolist() == [2, 3]
    delay = panel.detection_delays(panel.targets)
    assert np.isinf(delay[1])
    assert delay[2:].tolist() == [2.0, 1.0]
    scores = np.linspace(0.1, 0.9, len(panel.targets))
    threshold, feasible = pilot.operating_point(scores, panel)
    assert feasible
    assert np.all(scores[panel.targets] >= threshold)
    confirmed = panel.confirmed(scores, np.ones(len(scores), dtype=bool))
    assert np.all(confirmed[panel.first_anchor] == 0)
    assert np.all(confirmed[~panel.first_anchor] < scores[~panel.first_anchor])


def test_recall_threshold_keeps_tied_positive_scores(pilot):
    """A tie at the operating point includes all rows with that score."""
    scores = np.array([0.8, 0.4, 0.1, 0.4, 0.9])
    threshold = pilot.recall_cutoff(scores, 0.60)
    assert threshold == 0.4
    assert np.sum(scores >= threshold) == 4
    assert pilot.recall_cutoff(scores, 1.0) == 0.1
