"""Audit the frozen handoff on the same 24 perturbed seed-427 cases.

Run after the three Decision 0050/0051 commands, passing the original
training directory, benchmark and report root. Recheck every handoff
episode against its scored hash, then trace the first difference against
PPO and direct pickup. All four agents remain in the movement log.
Search totals only use the same three honest agents per episode. Global
coordinates and roles are recorded after execution and never reach PPO.
"""

import argparse
import csv
import gzip
from io import TextIOWrapper
from itertools import groupby
from pathlib import Path

from analyze_candidate_j_repeat_trips import divergence, read_log, split, summarize
from candidate_j_confirmation import check_frozen, digest
from candidate_j_direct_pickup import DIRECT, PickupTrace, evidence_row
from candidate_j_persistent_search_loop import verified_table
from candidate_j_progress_handoff import HANDOFF, ProgressHandoff
from candidate_j_repeat_trip_audit import ACTIONS, HEADER, episode, inputs, movements
from candidate_j_timeout_confirmation import finish_files, predictor
from candidate_j_timeout_recovery import UNDEFENDED, csv_rows


def first_change(before, after):
    """Find the first joint difference between two defended trajectories."""
    for left, right in zip(before, after):
        if left.executed != right.executed:
            if left[1:9] != right[1:9] or left[12:16] != right[12:16]:
                raise ValueError("inconsistent first change")
            return dict(decision=left.decision, agent=left.agent, honest=left.honest, proposed=left.proposed,
                        direct=left.executed, handoff=right.executed)
        if left[1:] != right[1:]:
            raise ValueError("mismatch before changed move")
    if len(before) != len(after):
        raise ValueError("different lengths without intervention")
    return dict.fromkeys(("decision", "agent", "honest", "proposed", "direct", "handoff"))


def run(work, benchmark, report):
    """Reconcile movement and aggregate counts without changing the scoring run."""
    plan, fixture, weights, _ = inputs(work, benchmark, (427,))
    actor = predictor(weights[427])
    scored = verified_table(report / "handoff", "episodes.csv")
    expected = {(int(r["map_seed"]), int(r["action_seed"])): evidence_row(r, "scored")
                for r in csv_rows(scored) if r["training_seed"] == "427" and r["scenario"] == "attacked"}
    target = report / "handoff-trace"
    logs = target / "movements"
    if target.exists():
        raise FileExistsError(target)
    logs.mkdir(parents=True)
    cases, searches, events, changes = [], [], [], []
    hashes = {}
    for layout in plan["layouts"]["shorter"]:
        m = layout["seed"]
        old = read_log(verified_table(report / "replay", f"map-{m}.csv.gz"))
        paths = {(a, arm): list(group) for (a, arm, case), group in
                 groupby(old, lambda r: (r.action_seed, r.arm, r.scenario)) if case == "attacked"}
        path = logs / f"map-{m}.csv.gz"
        with (path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped,
              TextIOWrapper(zipped, encoding="ascii", newline="") as handle):
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(HEADER)
            for action in ACTIONS:
                trace = PickupTrace()
                row = episode(actor, plan, fixture, (427, m, action), layout, "attacked", ProgressHandoff, trace)
                if evidence_row({**row, "arm": HANDOFF}, "scored") != expected.pop((m, action)):
                    raise ValueError("handoff replay mismatch")
                writer.writerows(movements(trace, HANDOFF, "attacked", action))
        hashes[path.name] = digest(path)
        for action, group in groupby(read_log(path), lambda r: r.action_seed):
            moves = list(group)
            key = dict(map_seed=m, action_seed=action)
            changes.append({**key, **first_change(paths[action, DIRECT], moves)})
            for e in divergence(m, action, paths[action, UNDEFENDED], moves):
                events.append({k.replace("direct_", "handoff_"): v for k, v in e.items()})
            honest = [r for r in moves if r.honest]
            trips = [s for i in range(4) for s in split(r for r in honest if r.agent == i)]
            searches.extend({**key, **s} for s in trips)
            stats = summarize(honest, trips)
            cases.append({**key, **stats})
    if expected or len(cases) != 24:
        raise ValueError("incomplete handoff replay")
    check_frozen(actor.model, weights[427])
    finish_files(target / "analysis", {"runner": digest(Path(__file__)), "original": digest(scored),
                                      "movement_sha256": hashes},
                 {"cases": cases, "searches": searches, "vs-ppo": events, "vs-direct": changes},
                 {k: sum(row[k] for row in cases) for k in stats})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "benchmark", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.work, args.benchmark, args.report)
