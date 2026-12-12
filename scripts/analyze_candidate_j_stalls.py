"""Count exploratory Decision 0054 movement patterns on saved 0053 paths.

Run with PYTHONPATH=src:scripts, the completed replay directory and a
new output folder. Read compressed observations from the already executed
episodes. A diagnostic sees only the empty agent's own recent movements
and visible stock before a decision. The summary joins future pickup
information after counting the first flag per search. Each output row
is an episode aggregate, never a detector training example. The analysis
does not alter actions or estimate recovery from a hypothetical change.
"""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from analyze_candidate_j_repeat_trips import read_log
from candidate_j_confirmation import ROOT, digest, read_json
from candidate_j_mixed_curriculum import SNAPSHOTS
from candidate_j_persistent_search_loop import verified_table
from candidate_j_search_audit import CLEAN, MATCHED, UNDEFENDED, filename
from candidate_j_timeout_confirmation import finish_files

DECISION = ROOT / "docs/decisions/0054-candidate-j-local-stall-counts.md"
WINDOW, MIN_COUNT = 32, 24


def flags(path):
    """Yield first local flag per search before the current move, never using a later event."""
    repeat = flagged = False
    quiet = waits = reversals = 0
    for t, r in enumerate(path):
        if r.carrying or r.visible:
            quiet = waits = reversals = 0
        elif not flagged and quiet >= WINDOW and max(waits, reversals) >= MIN_COUNT:
            yield t, "repeat" if repeat else "initial", "wait" if waits >= MIN_COUNT else "reverse"
            flagged = True
        if r.delivery:
            repeat, flagged = True, False
        if flagged or r.carrying or r.visible:
            continue
        quiet += 1
        waits += r.executed == 0
        if quiet > 1:
            reversals += backtrack(path[t-1], r)
        if quiet > WINDOW:
            # Remove the oldest action and the reversal spanning the outgoing edge.
            waits -= path[t-WINDOW].executed == 0
            reversals -= backtrack(path[t-WINDOW], path[t-WINDOW+1])


def backtrack(a, b):
    """Test whether two consecutive own displacements are nonzero and opposite."""
    return (a.r, a.c) != (b.r, b.c) and (a.r, a.c) == (b.next_r, b.next_c)


def count(moves):
    """Join first flags to the same agent's later pickup for descriptive follow-up."""
    counts = Counter()
    for agent in sorted({m.agent for m in moves}):
        path = [m for m in moves if m.agent == agent]
        for t, phase, kind in flags(path):
            key = f"{phase}_{kind}"
            counts[key] += 1
            counts[key + "_soon"] += any(r.pickup for r in path[t:t + WINDOW])
            counts[key + "_ever"] += any(r.pickup for r in path[t:])
    return {f"{phase}_{kind}{suffix}": counts[f"{phase}_{kind}{suffix}"]
            for phase in ("initial", "repeat") for kind in ("wait", "reverse") for suffix in ("", "_soon", "_ever")}


def run(replay, output):
    """Separate the all-agent checkpoint comparison from matched honest outcomes."""
    plan = read_json(verified_table(replay, "protocol.json"))
    if plan["repeat"]:
        raise ValueError("full audit required")
    rows, totals = [], defaultdict(Counter)
    for seed in sorted(set(CLEAN + MATCHED)):
        for stage in SNAPSHOTS if seed in CLEAN else ("final",):
            for layout in plan["layouts"]:
                m = layout["seed"]
                stream = read_log(verified_table(replay, filename(seed, stage, m)))
                for (a, arm, case), group in groupby(stream, lambda r: (r.action_seed, r.arm, r.scenario)):
                    if case == "injection_disabled":
                        continue
                    moves = list(group)
                    panels = {}
                    if seed in CLEAN and case == "clean" and arm == UNDEFENDED:
                        panels["all"] = moves
                    if seed in MATCHED and stage == "final":
                        panels["honest"] = [r for r in moves if r.honest]
                    for label, panel in panels.items():
                        stats = count(panel)
                        rows.append(dict(seed=seed, stage=stage, map_seed=m, action_seed=a, arm=arm,
                                         scenario=case, subset=label, **stats))
                        total = totals[seed, stage, arm, case, label]
                        total["episodes"] += 1
                        for k, v in stats.items():
                            total[k] += v
                            if not k.endswith(("_soon", "_ever")):
                                total[k + "_cases"] += v > 0
    if len(totals) != 20 or any(v["episodes"] != 24 for v in totals.values()):
        raise ValueError("incomplete panel")
    summary = [dict(seed=s, stage=t, arm=arm, scenario=c, subset=label, **v)
               for (s, t, arm, c, label), v in totals.items()]
    finish_files(output, dict(decision=digest(DECISION), runner=digest(Path(__file__)),
                              replay=digest(replay / "checksums.sha256"), window=WINDOW, threshold=MIN_COUNT),
                 {"episodes": rows, "counts": summary}, {"panel_rows": len(rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
