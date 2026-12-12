"""Regression checks for the independent Decision 0052 development comparison.

The selection test reconstructs the unused physical pairs from committed
inventories only. A synthetic panel exercises the same analysis function as
the actual runs. The handoff helps four policies and ties one, but direct
pickup matches its average. These fixtures test units and gate separation,
without requiring the private training directories or using final layouts.
"""

from importlib import import_module
from itertools import product
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "output/review2"


@pytest.fixture
def experiment(monkeypatch):
    """Import the opt-in scorers on machines with the pinned MaskablePPO package."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(ROOT / "scripts")
    return import_module("candidate_j_progress_confirmation")


def test_fresh_physical_pairs(experiment):
    """All prior warmups, the inventory and three shorter panels are excluded."""
    training = import_module("candidate_j_progress_training")
    old = json.loads((REPORTS / "candidate-j-alarm-gate-transfer/recovery/protocol.json").read_text())[
        "frozen_training_protocol"]
    middle, recent = [json.loads((REPORTS / name / "training-protocol.json").read_text())
                      for name in ("candidate-j-initial-cooldown", "candidate-j-pickup-confirmation")]
    chosen = training.scoring_layouts(old, middle, recent)
    assert [r["seed"] for r in chosen] == list(range(33000, 33008))
    assert not set(training.SEEDS).intersection(old["policy_seeds"])
    assert not set(training.SEEDS).intersection(middle["policy_seeds"] + recent["policy_seeds"])
    seen = {tuple(sorted(map(tuple, r["food"]))) for panel in (
        *old["warmup_panels"].values(), *old["layouts"].values(), middle["layouts"]["shorter"],
        recent["layouts"]["shorter"], json.loads(training.INVENTORY.read_text())["layouts"]) for r in panel}
    assert len(set(training.FOOD)) == 8 and not seen.intersection(training.FOOD)
    recent["layouts"]["shorter"].append(chosen[0])
    with pytest.raises(ValueError):
        training.scoring_layouts(old, middle, recent)


def test_recovery_cost_and_direct_contrast(experiment):
    """Simulated counts fix the sign of costs and separate the two comparisons."""
    x = experiment
    maps = list(range(33000, 33008))
    rows = []
    for seed, m, action, arm, case in product(x.SEEDS, maps, x.ACTIONS, x.RULES, x.SCENARIOS):
        gain = 10 if seed != x.SEEDS[-1] and arm != x.UNDEFENDED else 0
        count = 30 + gain if case == "attacked" else 50 - int(arm != x.UNDEFENDED)
        rows.append(dict(training_seed=seed, map_seed=m, action_seed=action, arm=arm, scenario=case,
                         group_id=f"{seed}-{m}-{action}", honest_delivered=count, total_delivered=count,
                         honest_decisions=300, honest_overrides=0, honest_carrying_overrides=0,
                         honest_pickups=count, honest_repeat_pickups=count-3, honest_second_delivery_agents=3,
                         stocked_steps=10, no_sighting_steps=0, distance=10 + m % 2))
    x.validate(rows, maps, x.ACTIONS)
    with pytest.raises(ValueError):
        x.validate(rows[:-1] + rows[:1], maps, x.ACTIONS)
    tables, summary = x.analyze(rows, maps)
    result = summary[f"{x.HANDOFF}_vs_{x.UNDEFENDED}"]
    assert len(tables["contrasts"]) == 360
    assert result["honest_recovery"]["mean"] == 8 and result["honest_clean_cost"]["mean"] == 1
    assert result["positive_seeds"] == 4 and result["passed_gate"]
    assert not summary[f"{x.HANDOFF}_vs_{x.DIRECT}"]["added_recovery_supported"]
    assert summary["undefended_loss"]["mean"] == 20


def test_confirmation_records():
    """Recompute signed changes and verify all published repeats without training."""
    import csv
    from hashlib import sha256
    from statistics import fmean

    folder = REPORTS / "candidate-j-progress-confirmation"

    def read_rows(name):
        """Read the committed CSV and preserve empty first-event fields."""
        with (folder / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    for stage in ("evidence", "repeat", "training"):
        for line in (folder / stage / "checksums.sha256").read_text().splitlines():
            expected, name = line.split("  ")
            assert sha256((folder / stage / name).read_bytes()).hexdigest() == expected

    plan = json.loads((folder / "evidence/protocol.json").read_text())
    assert sha256((folder / "training-protocol.json").read_bytes()).hexdigest() == plan["training_protocol_sha256"]
    assert len({v["parameter_sha256"] for v in plan["checkpoints"].values()}) == 5
    assert all(v["transitions"] == 500224 for v in plan["checkpoints"].values())
    for s, checkpoint in plan["checkpoints"].items():
        trained = json.loads((folder / f"training/seed-{s}.json").read_text())
        assert trained["status"] == "completed" and trained["roundtrips"]
        assert trained["snapshots"]["final"] == checkpoint
        assert trained["training"]["seed"] == int(s)
        assert trained["training"]["observation_mode"] == "full"
    rows = read_rows("evidence/episodes.csv")
    by_key = {(r["group_id"], r["arm"], r["scenario"]): r for r in rows}
    assert len(by_key) == len(rows) == 1080
    expected_groups = {f"policy-{s}_map-{m}_action-{a}" for s, m, a in
                       product(range(457, 498, 10), range(33000, 33008), (1019, 2019, 3019))}
    assert set(r["group_id"] for r in rows) == expected_groups
    repeats = read_rows("repeat/episodes.csv")
    assert len(repeats) == 45 and repeats == [r for r in rows if r["map_seed"] == "33000" and r["action_seed"] == "1019"]
    for row in rows:
        g, arm = row["group_id"], row["arm"]
        assert row["audit_selected_agents"] == by_key[g, "undefended", "clean"]["audit_selected_agents"]
        assert by_key[g, arm, "clean"]["local_sha256"] == by_key[g, arm, "injection_disabled"]["local_sha256"]
        assert int(row["honest_pickups"]) - int(row["unfinished_honest_trips"]) == int(row["honest_delivered"])
        assert int(row["honest_carrying_overrides"]) == 0
        assert int(row["no_sighting_steps"]) <= int(row["stocked_steps"])
    results = json.loads((folder / "evidence/summary.json").read_text())["results"]
    pairs = read_rows("evidence/contrasts.csv")
    assert len(pairs) == len({(p["group_id"], p["arm"], p["reference"]) for p in pairs}) == 360
    for p in pairs:
        g, arm, ref = p["group_id"], p["arm"], p["reference"]
        for key, case, a, b in (("honest_recovery", "attacked", arm, ref), ("honest_clean_cost", "clean", ref, arm)):
            assert int(p[key]) == (int(by_key[g, a, case]["honest_delivered"])
                                   - int(by_key[g, b, case]["honest_delivered"]))
    for left, right in (("progress_handoff", "undefended"), ("progress_handoff", "direct_pickup_escape"),
                        ("direct_pickup_escape", "undefended")):
        selected = [p for p in pairs if p["arm"] == left and p["reference"] == right]
        assert len(selected) == 120
        for key in ("honest_clean_cost", "honest_recovery"):
            assert results[f"{left}_vs_{right}"][key]["mean"] == fmean(int(p[key]) for p in selected)
