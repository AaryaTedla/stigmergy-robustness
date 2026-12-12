"""Check the portable review comparison against the published development cases.

Run pytest tests/test_demo_comparison.py from the project root. The browser
bundle stores a reset plus one 297-byte record per world step. These tests
check the generated artifact directly, without training assets, a browser or
Node. The simulator's position and field overlays are for presentation only.
"""

from base64 import b64decode
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "output"
SITE = ROOT / "demo/comparison"
CURRENT = ROOT / "review2/candidate-j-promotion-and-escape"
BASE = ROOT / "review2/candidate-j-progress-confirmation/evidence"
PAGE = (SITE / "index.html").read_text()
SCENES = json.loads(PAGE.split("const app=lab(", 1)[1].split(")\nconst el=", 1)[0])["scenes"]


def rows(folder):
    """Read a published table without accessing local training checkpoints."""
    with (folder / "episodes.csv").open(newline="") as source:
        return list(csv.DictReader(source))


def test_portable_frames():
    """Check all moves, cumulative counters, carrying bits and remaining stock."""
    assert (SITE / "render.js").read_text() in PAGE
    assert len(SCENES) == 10
    for run in SCENES.values():
        stream = b64decode(run["frames"], validate=True)
        assert len(stream) == 297 * (run["steps"] + 1)
        prev = stream[:9]
        assert prev[4:] == bytes([0, 0, 0, 50, 50])
        for offset in range(0, len(stream), 297):
            data = stream[offset:offset+9]
            assert data[4] < 16
            assert data[5] + data[4].bit_count() + sum(data[7:]) == 100
            assert prev[6] <= data[6] <= data[5] and prev[5] <= data[5]
            for a, b in zip(prev[:4], data[:4]):
                assert b < 144 and abs(a // 12 - b // 12) + abs(a % 12 - b % 12) <= 1
            prev = data


def test_examples_and_means():
    """Bind each replay to its exact condition, outcome and source fingerprint."""
    old = hashlib.sha256((SITE.parent / "replay.json.gz").read_bytes()).hexdigest()
    for key, expected in (("injection_disabled", 37), ("attacked", 24)):
        assert SCENES[key]["hash"] == old
        assert b64decode(SCENES[key]["frames"])[-297+6] == expected
    clean = rows(CURRENT / "clean")
    for band, layout, action in (("shorter", "33001", "3019"), ("distant", "1132", "801")):
        for mode in ("mixed", "promotion"):
            panel = [r for r in clean if (r["seed"], r["band"], r["mode"]) == ("497", band, mode)]
            assert len(panel) == (24 if band == "shorter" else 20)
            assert sum(int(r["delivered"]) for r in panel) == (438 if band+mode == "shorterpromotion" else 0)
            row, = [r for r in panel if (r["layout"], r["action"]) == (layout, action)]
            run = SCENES[band+mode]
            assert run["hash"] == row["local_sha256"]
            assert b64decode(run["frames"])[-297+5] == int(row["delivered"])
    records = rows(BASE) + rows(CURRENT / "escape")
    cases = {(r["group_id"], r["arm"], r["scenario"]): r for r in records
             if r["training_seed"] in ("467", "477") and r["band"] == "shorter"}
    for name, arm in (("control", "undefended"), ("ppo", "undefended"),
                      ("handoff", "progress_handoff"), ("escape", "repeat_escape")):
        scenario = "injection_disabled" if name == "control" else "attacked"
        row = cases["policy-467_map-33003_action-3019", arm, scenario]
        assert SCENES[name]["hash"] == row["local_sha256"]
        assert b64decode(SCENES[name]["frames"])[-297+6] == int(row["honest_delivered"])
    losses = []
    for group in {key[0] for key in cases}:
        off = cases[group, "undefended", "injection_disabled"]
        on = cases[group, "undefended", "attacked"]
        losses.append(int(off["honest_delivered"]) - int(on["honest_delivered"]))
        assert (cases[group, "progress_handoff", "attacked"]["honest_delivered"] ==
                cases[group, "repeat_escape", "attacked"]["honest_delivered"])
    assert len(losses) == 48 and sum(x > 0 for x in losses) == 38
    assert round(sum(losses) / 48, 2) == 53.40
