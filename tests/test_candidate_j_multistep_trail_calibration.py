"""Check local same-cell alignment and the matched exposure threshold.

Synthetic 58-value observations follow the simulator's local layout,
with six values per cell and a blocked flag at index 57. The threshold
fixture has two distinct per-agent exposure periods in a tiny episode.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def calibration(monkeypatch):
    """Import the experiment with the optional pinned dependencies."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_multistep_trail_calibration")


def local_observation(food, *, blocked=False, padding=False):
    """Put normalized food values in the 3×3 crop and optionally pad its left edge."""
    observation = np.zeros(58, dtype=np.float32)
    cells = observation[:54].reshape(3, 3, 6)
    cells[:, :, 2] = food
    cells[:, 0, 5] = padding
    observation[57] = blocked
    return observation


def test_two_steps_align_same_food_cells(calibration):
    """Passive decay leaves zero residual when the agent moves east twice."""
    tracker = calibration.MultiStepFoodChange(0.25)
    world = np.arange(18, dtype=np.float32).reshape(3, 6) / 32
    tracker.update(local_observation(world[:, :3]), None)
    tracker.update(local_observation(0.75 * world[:, 1:4]), 2)
    crop = 0.75**2 * world[:, 2:5]
    crop[1, 0] += 0.375
    values = tracker.update(local_observation(crop), 2)
    np.testing.assert_allclose(values[:4], [0.375, 0.0625, 0.375, 0.125])
    np.testing.assert_array_equal(values[4:], 0)


def test_blocked_moves_and_padding_do_not_shift_or_signal(calibration):
    """Use only valid shared cells and keep blocked moves at the same position."""
    tracker = calibration.MultiStepFoodChange(0.25)
    tracker.update(local_observation(0.5, padding=True), None)
    crop = np.full((3, 3), 0.375)
    crop[:, 0] = 1
    values = tracker.update(local_observation(crop, blocked=True, padding=True), 4)
    assert (tracker.row, tracker.column) == (0, 0)
    np.testing.assert_array_equal(values, 0)


def test_match_requires_every_baseline_period(calibration):
    """Two alarms in one period cannot replace an alarm in the other period."""
    episode = import_module("candidate_j_multiseed_detector").Episode
    labels = np.zeros((4, 3), dtype=bool)
    labels[:2, 0] = labels[2:, 1] = True
    panel = calibration.Panel([episode(
        {"map_seed": 1, "training_seed": 2, "group_id": "fixture", "scenario": "attacked"},
        np.zeros((4, 3, 78)), labels, np.zeros((4, 3, 3), dtype=bool),
    )], interval=1)
    baseline = np.zeros(12, dtype=bool)
    baseline[[0, 7]] = True
    scores = np.zeros(12)
    scores[[0, 3, 7, 10]] = [0.9, 0.8, 0.3, 0.2]
    assert calibration.matched_cutoff(panel, scores, baseline) == 0.3
