"""Regression fixtures for local trail alignment and decision-time metrics.

Use synthetic 58-value crops to verify movement alignment, border exclusion
and evaporation arithmetic. Small synthetic decision streams check alarm
duration and matched-strength ranking independently of archived PPO data.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    """Load the archived replay runner with the repository's optional stack."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_aligned_detector")


def observation(field, boundary=None, blocked=False):
    """Encode a normalized food crop, optional padding and the last move result."""
    obs = np.zeros(58, dtype=np.float32)
    patch = obs[:54].reshape(3, 3, 6)
    patch[:, :, 2] = field
    if boundary is not None:
        patch[:, :, 5] = boundary
    obs[57] = blocked
    return obs


@pytest.mark.parametrize(("action", "dr", "dc"), [(1, -1, 0), (2, 0, 1), (3, 1, 0), (4, 0, -1)])
def test_moving_view_does_not_confuse_new_cells_with_reinforcement(pilot, action, dr, dc):
    """A newly visible strong field contributes no same-cell residual."""
    field = np.arange(25, dtype=np.float32).reshape(5, 5) / 30
    current = field[1 + dr:4 + dr, 1 + dc:4 + dc].copy() * 0.75
    change = pilot.AlignedFoodChange(0.25)
    assert change.update(observation(field[1:4, 1:4]), None).tolist() == [0.0, 0.0]
    current[1 + dr, 1 + dc] = 1
    current[1, 1] += 0.125
    assert change.update(observation(current), action) == pytest.approx([0.125, 0.125 / 6])


def test_blocked_move_keeps_alignment_and_excludes_boundary(pilot):
    """The attempted move has no displacement and padded cells contribute zero."""
    boundary = np.zeros((3, 3))
    boundary[0] = 1
    previous = np.full((3, 3), 0.5)
    current = previous * 0.75
    current[0] = 1
    current[1, 2] += 0.25
    change = pilot.AlignedFoodChange(0.25)
    change.update(observation(previous, boundary), None)
    assert change.update(observation(current, boundary, blocked=True), 1) == pytest.approx([0.25, 0.25 / 6])


def test_query_holds_until_next_query_or_end(pilot):
    """Alarm duration clips the last hold and counts agent runs independently."""
    alarms = np.zeros((7, 2), dtype=bool)
    alarms[[1, 3, 6], 0] = True
    alarms[[3, 5], 1] = True
    assert pilot.alarm_burden(alarms, 2) == (4, 2, 8)
    assert pilot.alarm_burden(alarms[:6], 2) == (4, 2, 7)
    assert pilot.alarm_burden(alarms, 1) == (5, 5, 5)
    assert pilot.alarm_burden(alarms, 8) == (0, 0, 0)


def test_exact_strength_comparison_weights_shared_support(pilot):
    """Equal raw strength ties and disjoint strengths add no weight."""
    strength = np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.75])
    clean = np.array([True, True, False, True, False, False])
    results = pilot.matched_strength(strength, clean, ~clean,
                                     {"strength": strength, "example": np.array([0, 2, 1, 0, 1, 2])})
    assert results[0]["weighted_within_strength_auc"] == 0.5
    assert results[1]["weighted_within_strength_auc"] == 0.75
    assert results[1]["matched_count_per_class"] == 2
    assert results[1]["clean_on_shared_strength"] == 3
    assert results[1]["exposed_on_shared_strength"] == 2
