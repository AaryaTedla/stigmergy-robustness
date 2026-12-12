"""Check the medium reset gate and strictly local repeat-search intervention.

Use pytest in the pinned PPO environment. Synthetic histories exercise
edge cases without training, loading checkpoints or accessing reserved
layouts. Evidence checks verify matched denominators, recovery signs and
the absence of a new escape on clean trajectories in this development run.
"""

import csv
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "output/review2/candidate-j-promotion-and-escape"


@pytest.fixture
def modules(monkeypatch):
    """Import the opt-in runners with their sibling modules available."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return import_module("candidate_j_medium_promotion"), import_module("candidate_j_repeat_escape")


def test_promotion_threshold_and_deadline(modules):
    """Require ten episodes and charge only the latest ten, including the terminal one."""
    m, _ = modules
    assert m.promotion(m.START - 4, [1]*10) is None
    assert m.promotion(m.START, [1]*9) is None
    assert m.promotion(m.START, [1]*20 + [0]*3) is None
    assert m.promotion(m.START, [0]*2 + [1]*8)["passed"]
    assert m.promotion(m.LIMIT + 16, [0]*4 + [1]*6) == dict(end=m.LIMIT+16, successes=6, passed=False)


def loop(rule, obs):
    """Execute exactly 32 moves after a delivery and leave the next decision pending."""
    for t in range(32):
        obs[56] = int(t == 0)
        action = 2 if t % 2 == 0 else 4
        assert rule.select_action(obs, action) == action
    assert not rule.used


def test_one_move_then_release_and_rearm(modules):
    """Respect edges, hand back to PPO immediately and require a new delivery to rearm."""
    _, m = modules
    rule = m.RepeatEscape(0.1)
    obs = np.zeros(58, dtype=np.float32)
    obs[11] = 1  # north boundary
    loop(rule, obs)
    assert rule.select_action(obs, 2) == 3
    assert rule.attempts == [(32, 31, 1)]
    for a in [2, 4]*24:
        assert rule.select_action(obs, a) == a
    assert len(rule.attempts) == 1
    obs[54:56] = 1
    rule.select_action(obs, 2)
    obs[54:56] = 0
    loop(rule, obs)
    assert rule.select_action(obs, 2) == 3
    assert len(rule.attempts) == 2


@pytest.mark.parametrize("index,expected", [(54, 2), (0, 2), (6, 1)])
def test_carrying_diagonal_stock_and_direct_pickup(modules, index, expected):
    """A loop must never displace visible food handling or a carrying action."""
    _, m = modules
    rule = m.RepeatEscape(0.1)
    obs = np.zeros(58, dtype=np.float32)
    loop(rule, obs)
    obs[index] = 1
    assert rule.select_action(obs, 2) == expected
    assert not rule.attempts and not rule.route


def test_no_intervention_on_novel_proposal_or_blocked_history(modules):
    """A novel proposal is preserved and blocked moves cannot count as reversals."""
    _, m = modules
    rule = m.RepeatEscape(0.1)
    obs = np.zeros(58, dtype=np.float32)
    loop(rule, obs)
    assert rule.select_action(obs, 3) == 3 and rule.attempts == [(32, 31, 0)]
    rule = m.RepeatEscape(0.1)
    obs[57] = 1
    loop(rule, obs)
    assert rule.select_action(obs, 2) == 2 and not rule.attempts


def test_verified_panels():
    """Recompute each signed contrast from the same archived honest agent subset."""
    def read(folder, name):
        with (folder / (name + ".csv")).open() as handle:
            return list(csv.DictReader(handle))

    for folder in (REPORT / "clean", REPORT / "escape"):
        for line in (folder / "checksums.sha256").read_text().splitlines():
            expected, name = line.split()
            assert sha256((folder / name).read_bytes()).hexdigest() == expected
        assert all(r in read(folder, "episodes") for r in read(folder, "repeat"))
    clean = read(REPORT / "clean", "episodes")
    assert len(clean) == len({(r["seed"], r["mode"], r["layout"], r["action"]) for r in clean}) == 176
    baseline = {(r["group_id"], r["scenario"], r["arm"]): r
                for r in read(REPORT.parent / "candidate-j-progress-confirmation/evidence", "episodes")}
    current = {(r["group_id"], r["scenario"]): r for r in read(REPORT / "escape", "episodes")}
    pairs = read(REPORT / "escape", "contrasts")
    assert len(pairs) == len(current) == 144
    for r in pairs:
        g, ref = r["group_id"], r["reference"]
        for scenario, metric, sign in [("clean", "honest_clean_cost", -1), ("attacked", "honest_recovery", 1)]:
            old, new = baseline[g, scenario, ref], current[g, scenario]
            assert old["audit_selected_agents"] == new["audit_selected_agents"]
            assert sign * (int(new["honest_delivered"]) - int(old["honest_delivered"])) == int(r[metric])
        assert current[g, "clean"]["redirects"] == "0"
