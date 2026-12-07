"""Verify that the path audit measures completed decisions after an override.

Use a tiny single-agent trace with a known departure cell, actual pause
decisions and a pickup. This checks the interval used in the published
path evidence without changing the simulator or policy.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


def test_pause_interval_starts_after_override_and_stops_at_pickup(monkeypatch):
    """Count the return and new cell after the redirect, through first pickup."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    audit = import_module("candidate_j_seed_317_paths")
    trace = audit.PathTrace()
    trace.start(np.array([[0, 0]]), [0], [[0, 2], [0, 3]])
    trace.path = [np.array([[0, c]]) for c in (0, 1, 0, 1, 2, 3)]
    trace.actions = [((2,), (2,)), ((2,), (4,)), ((2,), (2,)), ((2,), (2,)), ((2,), (2,))]
    trace.pickups = [(False,), (False,), (False,), (True,), (False,)]
    trace.visible = [(False,), (False,), (True,), (True,), (True,)]
    trace.events = [{"decision": 1, "agent": 0, "honest": True, "prior_pickup": False,
                     "row": 0, "column": 1}]
    window, = trace.pause_windows()
    assert window["ppo_decisions"] == 2
    assert window["new_cells"] == 1
    assert window["returned_to_departure"] and window["saw_food"] and window["picked_up"]
