"""Regression checks for exposure thresholds and grouped window isolation.

The arrays are synthetic unit-test fixtures. Actual trace reconciliation,
hashes and benign simulator evidence are checked by the pilot runner.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    """Load the experiment CLI when the pinned optional PPO stack is present."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_labelled_pilot")


def test_exposure_uses_visible_source_and_inclusive_cutoff(pilot):
    """A strong legitimate trail gets no label and attributable 1% qualifies."""
    observation = np.zeros(58, dtype=np.float32)
    observation[2:54:6] = 0.98
    crop = np.zeros((3, 3))
    assert pilot.exposure_label(observation, crop) == 0
    crop[1, 1] = pilot.CUTOFF - 0.00001
    assert pilot.exposure_label(observation, crop) == 0
    crop[1, 1] = pilot.CUTOFF
    assert pilot.exposure_label(observation, crop) == 1
    for invalid in (float("nan"), -0.1, 1.0):
        crop[1, 1] = invalid
        with pytest.raises(ValueError, match="invalid visible exposure"):
            pilot.exposure_label(observation, crop)


def make_family(pilot, partition, layout, anchor, values):
    """Give three matched variants one input fingerprint each."""
    return [
        pilot.Window({"partition": partition, "layout_id": layout, "group_id": layout,
                      "scenario": scenario, "agent_id": "agent_0", "decision_end": anchor},
                     np.full((8, 70), value, dtype=np.float32), int(scenario == "attacked"))
        for scenario, value in zip(pilot.SCENARIOS, values, strict=True)
    ]


def test_duplicate_window_excludes_all_matched_training_twins(pilot):
    """Exclude a cross-split input match and preserve other same-split twins."""
    windows = (
        make_family(pilot, "train", "A", 7, (1, 1, 2))
        + make_family(pilot, "train", "A", 15, (3, 3, 4))
        + make_family(pilot, "validation", "B", 7, (2, 2, 5))
    )
    partitions, audit = pilot.partition_windows(windows)
    assert {w.provenance["decision_end"] for w in partitions["train"]} == {15}
    assert len(partitions["train"]) == len(partitions["validation"]) == 3
    assert audit["training_windows_removed"] == 3
    assert audit["cross_partition_hashes_before_exclusion"] == 1
    assert audit["cross_partition_hashes_after_exclusion"] == 0


def test_shared_layout_across_partitions_is_rejected(pilot):
    """Independent input values cannot hide a physical layout collision."""
    windows = (make_family(pilot, "train", "same", 7, (1, 1, 2))
               + make_family(pilot, "validation", "same", 7, (3, 3, 4)))
    with pytest.raises(ValueError, match="physical layout crosses"):
        pilot.partition_windows(windows)
