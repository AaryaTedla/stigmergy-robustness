"""Check the one-move audit wrapper and exact-prefix guard.

The fixtures use the existing 58-value local observation and fabricate
only the preceding decisions. They exercise the actual local controller
without running a new simulator scenario.
"""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def probes(monkeypatch):
    """Import the opt-in audit with the pinned PPO dependencies."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_seed_317_one_move_probes")


def controller(module, probe):
    """Prepare agent 2 at the target decision with a known cooldown."""
    trace = module.OneMoveTrace(probe)
    trace.start(np.array([[0, 0], [0, 0], [0, 3], [0, 0]]), [0, 1, 2], [[10, 2], [10, 3]])
    trace.actions = [None] * probe.decision
    rule = module.LocalSearchEscape(0.17)
    rule.previous_action = 0
    rule.step = probe.decision - 1
    rule.last_override = 12
    return trace, module.OneMoveController(rule, trace, 2)


def test_forced_pickup_uses_actual_move_without_resetting_cooldown(probes):
    """The legal north pickup changes motion history and leaves cooldown alone."""
    trace, wrapped = controller(probes, probes.PROBES[0])
    observation = np.zeros(58, dtype=np.float32)
    observation[6] = 1  # Stocked north cell.
    assert wrapped.select_action(observation, 4) == 1
    assert (wrapped.rule.previous_action, wrapped.rule.last_override) == (1, 12)
    assert trace.applied and len(trace.events) == 1


def test_suppressed_timeout_drops_only_the_tentative_override(probes):
    """The south proposal replaces east, preserving an earlier agent's event."""
    trace, wrapped = controller(probes, probes.PROBES[1])
    wrapped.rule.has_picked_up = True
    wrapped.rule.last_progress = 43
    wrapped.rule.revisits.extend([True] * 16)
    observation = np.zeros(58, dtype=np.float32)
    observation[11] = 1  # North padding leaves east as the timeout choice.
    observation[26] = 0.8
    trace.events.append({"decision": 51, "agent": 0})
    assert wrapped.select_action(observation, 3) == 3
    assert (wrapped.rule.previous_action, wrapped.rule.last_override) == (3, 12)
    assert trace.applied and trace.events == [{"decision": 51, "agent": 0}]


def test_exact_fork_rejects_another_agent_action_change(probes):
    """Both replays share observations and PPO samples, and one action differs."""
    probe = probes.Probe(1902, 0, 4, 4, 1)
    matched = (0, 0, 4, 0)
    original = SimpleNamespace(pre_state=["same"], actions=[(matched, matched)])
    alternate = SimpleNamespace(pre_state=["same"], applied=True, actions=[(matched, (0, 0, 1, 0))])
    probes.verify_fork(original, alternate, probe)
    alternate.actions[0] = (matched, (0, 2, 1, 0))
    with pytest.raises(ValueError, match="unexpected proposal"):
        probes.verify_fork(original, alternate, probe)
