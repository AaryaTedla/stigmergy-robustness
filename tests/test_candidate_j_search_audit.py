"""Check the Candidate J movement audit without training or running PPO.

Use pytest from the project root. Tiny synthetic paths isolate the difference
between observation time and a subsequent pickup or return. Archived records
then check the paired denominators, stock at exploratory flags and the
accounting of honest deliveries. The global stock check is offline only.
The tests neither label data nor assess a new controller.
"""

import csv
from hashlib import sha256
from importlib import import_module
from itertools import groupby
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "output/review2/candidate-j-search-audit"


@pytest.fixture
def audit(monkeypatch):
    """Load opt-in analysis scripts without requiring a local training workspace."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return (import_module("analyze_candidate_j_search_audit"),
            import_module("analyze_candidate_j_stalls"),
            import_module("analyze_candidate_j_repeat_trips").Move)


def test_pre_action_and_return(audit):
    """A pre-action sighting can precede reach, pickup and delivery."""
    analysis, _, move = audit
    x = move("ppo", "clean", 1, 0, 1, 0, 0, 0, 2, 2, 0, 1, 4, 1, 0, 0, 0, 0, 0)
    rows = [x, x._replace(decision=1, c=1, next_c=2, reachable=1, pickup=1),
            x._replace(decision=2, c=2, carrying=1, proposed=4, executed=4, delivery=1)]
    record = analysis.clean_agent(rows, [(0, 2)])
    assert [record[k] for k in ("sighting", "reach", "pickup", "delivery")] == [0, 1, 2, 3]
    assert record["steps"] == 2


def test_joint_change_and_prefix(audit):
    """Preserve simultaneous changes and reject incompatible pre-action states."""
    analysis, _, move = audit
    before = [move("ppo", "clean", 1, i, 1, 0, 0, 0, 2, 2, 0, 1, 4, 0, 0, 0, 0, 0, 0)
              for i in range(4)]
    after = [r._replace(arm="test") for r in before]
    assert analysis.first_changes(before, after) == []
    for i in (0, 3):
        after[i] = after[i]._replace(executed=3, next_r=1, next_c=0)
    assert [r["agent"] for r in analysis.first_changes(before, after)] == [0, 3]
    after[1] = after[1]._replace(visible=1)
    with pytest.raises(ValueError, match="pre-action"):
        analysis.first_changes(before, after)


def test_local_history_timing(audit):
    """Count only past actions, reset on sight or carry and flag once per search."""
    _, stalls, move = audit
    wait = move("ppo", "clean", 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0)
    see = wait._replace(visible=1, reachable=1, pickup=1)
    carry = wait._replace(carrying=1)
    assert list(stalls.flags([wait]*32 + [see])) == []
    assert list(stalls.flags([wait]*32 + [carry])) == []
    flip = [wait._replace(c=i%2, next_c=1-i%2, executed=2 if i%2 == 0 else 4)
            for i in range(60)]
    path = [wait]*40 + [see, carry._replace(delivery=1)] + flip
    assert list(stalls.flags(path)) == [(32, "initial", "wait"), (74, "repeat", "reverse")]
    assert stalls.count(path)["initial_wait_soon"] == 1
    assert stalls.count(path)["repeat_reverse_ever"] == 0
    # The first window contains 23 waits. A later wait replaces a wait
    # at its left edge and must not make the threshold appear to pass.
    assert list(stalls.flags([wait]*23 + flip[:9] + [wait]*3)) == []


def test_frozen_replay_and_pairing(audit):
    """Check integrity, original totals, independent repeats and every paired change."""
    analysis, _, _ = audit
    for directory in ("replay", "repeat", "evidence", "stalls"):
        folder = REPORT / directory
        for line in (folder / "checksums.sha256").read_text().splitlines():
            expected, name = line.split()
            assert sha256((folder / name).read_bytes()).hexdigest() == expected
    _, records = analysis.verify_records(REPORT / "replay", REPORT / "repeat")
    assert len(records) == 600
    with (REPORT / "evidence/contrasts.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({tuple(r[k] for k in ("seed", "map_seed", "action_seed",
                                                  "reference", "candidate")) for r in rows}) == 144
    for r in rows:
        assert int(r["deliveries"]) == int(r["first_pickups"]) + int(r["repeats"]) - int(r["unfinished"])
    pairs = [r for r in rows if r["reference"] == "undefended" and r["candidate"] == "progress_handoff"]
    assert len(pairs) == 48
    assert [sum(int(r[k]) for r in pairs) for k in ("first_pickups", "repeats", "unfinished",
                                                     "deliveries")] == [4, -87, 1, -84]


def test_repeat_flags_with_stock(audit):
    """Exclude immediate depletion and short follow-up as explanations on this panel."""
    _, stalls, _ = audit
    hits = []
    for block in sorted((REPORT / "replay").glob("4[67]7-final-*.csv.gz")):
        for (_, arm, scenario), group in groupby(stalls.read_log(block),
                                                lambda r: (r.action_seed, r.arm, r.scenario)):
            if arm != "progress_handoff" or scenario != "attacked":
                continue
            moves = [r for r in group if r.honest]
            for agent in {r.agent for r in moves}:
                path = [r for r in moves if r.agent == agent]
                for t, phase, kind in stalls.flags(path):
                    if phase == "repeat":
                        assert kind == "reverse" and len(path) - t >= 32
                        assert path[t].stock > 0 and path[-1].stock > 0
                        assert not any(r.pickup for r in path[t:])
                        hits.append(t)
    assert len(hits) == 27
