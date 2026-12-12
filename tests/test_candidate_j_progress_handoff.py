"""Exercise the Decision 0050 trip audit and Decision 0051 controller locally.

Synthetic 58-entry observations use the own pickup/delivery flags and
visible local food channel. Tiny movement records exercise stocked search,
depletion and decision-to-transition timing. No weights or held-out layouts
are needed. Run with the pinned opt-in PPO environment and pytest.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    """Load optional experiment modules with the scripts import path."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return import_module("candidate_j_progress_handoff"), import_module("analyze_candidate_j_repeat_trips")


def test_loop_only_suppressed_after_own_delivery(modules):
    """The same back-and-forth route triggers the older repeat timeout only."""
    h, _ = modules
    original, new = h.DirectPickup(0.1), h.ProgressHandoff(0.1)
    obs = np.zeros(58, dtype=np.float32)
    obs[2] = 1
    for t in range(12):
        obs[54:57] = (t == 0, t == 0, t == 1)
        proposed = 2 if t % 2 else 4
        old = original.select_action(obs, proposed)
        assert new.select_action(obs, proposed) == proposed
        if t == 9:
            assert old != proposed
    obs[6] = 1
    assert new.select_action(obs, 3) == 1
    obs[54:56] = 1
    assert new.select_action(obs, 3) == 3
    assert new.has_delivered and not h.ProgressHandoff(0.1).has_delivered


def test_initial_escape_preserved(modules):
    """A persistent initial loop still receives the original bounded escape."""
    h, _ = modules
    original, new = h.DirectPickup(0.1), h.ProgressHandoff(0.1)
    obs = np.zeros(58, dtype=np.float32)
    obs[2] = 1
    changed = False
    for proposed in [2, 4] * 20:
        actual = new.select_action(obs, proposed)
        assert actual == original.select_action(obs, proposed)
        changed |= actual != proposed
    assert changed


def test_search_flags_and_depleted_tail(modules):
    """Count pickup on the transition and keep depletion out of missed sightings."""
    _, audit = modules
    start = audit.Move("test", "clean", 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 2, 1, 1, 0, 0, 1, 0)
    carry = start._replace(decision=1, stock=1, carrying=1, reachable=0, pickup=0, delivery=1)
    empty = start._replace(decision=2, stock=1, visible=0, reachable=0, pickup=0)
    rows = [start, carry, empty, empty._replace(decision=3, stock=0)]
    searches = list(audit.split(rows))
    totals = audit.summarize(rows, searches)
    assert (totals["repeat_attempts"], totals["no_sighting_steps"], totals["repeat_steps"]) == (1, 1, 2)
    assert audit.follow(rows, 0, 0) == dict(next_sighting=0, pickup_transition=1, return_transition=2)
    assert audit.follow(rows, 2, 0)["pickup_transition"] is None
    with pytest.raises(ValueError):
        list(audit.split([start, empty]))


def test_divergence_checks_proposals_and_same_path(modules):
    """Different arm names alone do not indicate a trajectory change."""
    _, audit = modules
    first = audit.Move("ppo", "clean", 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 2, 0, 0, 0, 0, 0, 0)
    base = [first._replace(agent=i) for i in range(4)]
    direct = [r._replace(arm="direct") for r in base]
    assert all(r["decision"] is None for r in audit.divergence(1, 1, base, direct))
    direct[1] = direct[1]._replace(executed=3)
    assert next(audit.divergence(1, 1, base, direct))["agent"] == 1
    direct[1] = direct[1]._replace(proposed=2)
    with pytest.raises(ValueError):
        list(audit.divergence(1, 1, base, direct))


def test_committed_handoff_evidence():
    """Check the saved evidence and recompute all food deltas from the locked controls."""
    import csv
    import hashlib
    import json

    root = Path(__file__).resolve().parents[1] / "output/review2/candidate-j-repeat-trips"

    def records(path):
        """Index one arm and scenario per matched case, rejecting duplicates."""
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        data = {(r["group_id"], r["arm"], r["scenario"]): r for r in rows}
        assert len(data) == len(rows)
        return data

    for folder in ("replay", "analysis", "handoff", "handoff-trace/analysis"):
        for line in (root / folder / "checksums.sha256").read_text().splitlines():
            sha, name = line.split("  ")
            assert hashlib.sha256((root / folder / name).read_bytes()).hexdigest() == sha
    manifest = json.loads((root / "handoff-trace/analysis/protocol.json").read_text())
    for name, sha in manifest["movement_sha256"].items():
        assert hashlib.sha256((root / "handoff-trace/movements" / name).read_bytes()).hexdigest() == sha
    archive = records(root.parent / "candidate-j-pickup-confirmation/evidence/episodes.csv")
    replay = records(root / "replay/episodes.csv")
    assert len(replay) == 216 and replay == {k: v for k, v in archive.items() if v["training_seed"] == "427"}
    new = records(root / "handoff/episodes.csv")
    assert len(new) == 360
    with (root / "handoff/contrasts.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == len({(p["group_id"], p["reference"]) for p in pairs}) == 360
    for pair in pairs:
        group, ref = pair["group_id"], pair["reference"]
        clean = new[group, "progress_handoff", "clean"]
        actual = new[group, "progress_handoff", "attacked"]
        before = archive[group, ref, "attacked"]
        assert clean["local_sha256"] == new[group, "progress_handoff", "injection_disabled"]["local_sha256"]
        assert actual["audit_selected_agents"] == before["audit_selected_agents"]
        assert int(pair["honest_recovery"]) == int(actual["honest_delivered"]) - int(before["honest_delivered"])
        assert int(pair["honest_clean_cost"]) == (int(archive[group, ref, "clean"]["honest_delivered"])
                                                   - int(clean["honest_delivered"]))
        assert int(pair["honest_repeat_pickups_change"]) == (int(actual["honest_repeat_pickups"])
                                                             - int(before["honest_repeat_pickups"]))
