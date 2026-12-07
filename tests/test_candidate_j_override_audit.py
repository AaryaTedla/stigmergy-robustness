"""Check one-decision suppression and exact replay matching for the timeout audit.

The local fixtures use a 58-value observation with a valid 3×3 crop and
completed-transition flags. They exercise the audit wrapper around the
frozen controller and the error raised for an unrelated action change.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    """Load the audit and its optional trained-policy dependencies."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_override_audit")


def test_skip_restores_cooldown_and_executed_move(audit):
    """The suppressed move uses PPO and keeps the old override cooldown."""
    observation = np.zeros(58, dtype=np.float32)
    observation[26] = 0.8
    for target in (None, (16, (0,))):
        trace = audit.OverrideTrace(skip=target)
        trace.start(np.array([[2, 2]]), [0], None)
        trace.actions = [None] * 16
        rule = audit.PhaseTimeout(audit.ALARMED, 0.17)
        rule.step = 15
        rule.previous_action = 0
        rule.revisits.extend([True] * 16)
        wrapper = audit.RecordedTimeout(rule, trace, 0)
        if target is None:
            assert wrapper.select_action(observation, 2) == 1
            assert rule.previous_action == 1 and rule.last_override == 16
            assert trace.targets() == {"first_joint": (16, (0,))}
        else:
            assert wrapper.select_action(observation, 2) == 2
            assert rule.previous_action == 2 and rule.last_override == -9
            assert trace.suppressed == [0] and not trace.events


def test_prefix_rejects_an_unrelated_action_change(audit):
    """An honest replay changes only specified proposals at the fork decision."""
    original, alternate = audit.OverrideTrace(), audit.OverrideTrace()
    for trace in (original, alternate):
        trace.pre_state = ["initial", "fork"]
        trace.actions = [((0, 0), (0, 0)), ((2, 3), (1, 4))]
    alternate.actions[1] = ((2, 3), (2, 4))
    audit.verify_prefix(original, alternate, 1, (0,))
    alternate.actions[1] = ((2, 3), (2, 3))
    with pytest.raises(ValueError, match="beyond"):
        audit.verify_prefix(original, alternate, 1, (0,))
