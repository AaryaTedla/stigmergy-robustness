"""Reconstruct the Decision 0049 seed-427 trajectories for Decision 0050.

Run with PYTHONPATH=src:scripts and the original training work, benchmark
directory and a new output path. Each worker replays a single layout with
the frozen PPO and three original controller variants. The simulator still
owns actions, observations and accounting. After each rollout we reconstruct
pre-decision stock from the two 50-unit cells and check it against local
sightings. The compressed CSV logs use zero-based decisions, rows and columns.
Coordinates and honest roles are audit-only. No detector labels are produced.
See output/review2/candidate-j-repeat-trips/README.md for commands and schema.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
from io import TextIOWrapper
from itertools import product
import multiprocessing
from pathlib import Path

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_direct_pickup import DIRECT, KEYS, DirectPickup, PickupTrace, evidence_row
from candidate_j_initial_cooldown import checkpoints_for
from candidate_j_local_escape import ESCAPE, EscapeTrace, LocalSearchEscape
from candidate_j_persistent_search_loop import verified_table
from candidate_j_pickup_confirmation import ARMS
from candidate_j_pickup_confirmation_training import ACTIONS, SEEDS
from candidate_j_seed_317_paths import PathTrace
from candidate_j_timeout_confirmation import predictor, scenario_config
from candidate_j_confirmation import write_json
from stigmergy.phase2b import _write_csv
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, rollout, verify_family
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0050-candidate-j-repeat-trip-replay.md"
SOURCE = ROOT / "output/review2/candidate-j-pickup-confirmation/evidence"
HEADER = ("arm scenario action_seed agent honest decision r c proposed executed next_r next_c "
          "stock visible reachable carrying blocked pickup delivery").split()


def inputs(work, benchmark_dir, seeds):
    """Bind all weights, scoring inputs and archived rows to the published protocol."""
    archived = read_json(verified_table(SOURCE, "protocol.json"))
    plan, sha = read_json(work / "protocol.json"), digest(work / "protocol.json")
    benchmark, fixture = load_protocol(benchmark_dir)
    if (sha != archived["training_protocol_sha256"] or fixture != archived["benchmark_protocol_sha256"]
            or fixture != plan["benchmark_protocol_sha256"] or plan["layouts"]["shorter"] != archived["map_layouts"]
            or any(digest(ROOT / "scripts" / name) != value for name, value in plan["frozen_sources"].items())):
        raise ValueError("changed protocol, layouts, source or fixture")
    weights = checkpoints_for(work, seeds, plan, sha, archived["checkpoints"])
    rows = [evidence_row(row, "scored") for row in csv_rows(verified_table(SOURCE, "episodes.csv"))]
    validate_keys(rows, SEEDS, plan["layouts"]["shorter"], ARMS)
    return plan, benchmark, weights, rows


def validate_keys(rows, seeds, layouts, arms):
    """Require one result per declared family, arm and condition."""
    expected = set(product(seeds, (m["seed"] for m in layouts), ACTIONS, arms, SCENARIOS))
    if len(rows) != len(expected) or {tuple(row[k] for k in KEYS) for row in rows} != expected:
        raise ValueError("missing, duplicate or undeclared episode")


def episode(actor, plan, benchmark, key, layout, case, controller, trace):
    """Use the original rollout and its local controller factory with a passive observer."""
    factory = partial(trace.wrap, partial(controller, plan["visible_strength_cutoff"])) if controller else None
    row = rollout(actor, GridConfig(**plan["grid"]), scenario_config(benchmark), key, case,
                  GENTLE if controller else UNDEFENDED, layout["food"], explicit_food=True,
                  audit_observer=trace, gentle_factory=factory)
    row.update(trace.counts(row), band="shorter",
               honest_second_delivery_agents=sum(trace.delivered[i] >= 2 for i in trace.honest))
    if isinstance(trace, PickupTrace):
        for prefix, counts in (("direct", trace.direct), ("honest_direct", trace.honest_direct)):
            row.update({f"{prefix}_{k}": v for k, v in counts.items()})
    return row


def movements(trace, arm, case, action):
    """Rebuild stock before simultaneous moves, decrementing only realized pickups."""
    path = [p.tolist() for p in trace.path]
    stock = dict.fromkeys(map(tuple, trace.food.tolist()), 50)
    carrying = [False] * 4
    for t, (proposals, executed) in enumerate(trace.actions):
        active = [cell for cell, count in stock.items() if count]
        seen = trace.visible[t - 1] if t else trace.initial_sighting
        for i, (r, c) in enumerate(path[t]):
            rr, cc = path[t + 1][i]
            visible = any(max(abs(r - a), abs(c - b)) <= 1 for a, b in active)
            reach = not carrying[i] and any(abs(r - a) + abs(c - b) <= 1 for a, b in active)
            pickup, delivery = trace.pickups[t][i], trace.deliveries[t][i]
            if visible != seen[i] or (pickup and not reach) or (delivery and not carrying[i]):
                raise ValueError("movement and observation histories disagree")
            yield (arm, case, action, i, int(i in trace.honest), t, r, c, proposals[i], executed[i], rr, cc,
                   sum(stock.values()), int(visible), int(reach), int(carrying[i]),
                   int(executed[i] != 0 and (r, c) == (rr, cc)), int(pickup), int(delivery))
            carrying[i] = pickup or (carrying[i] and not delivery)
        for i, pickup in enumerate(trace.pickups[t]):
            if pickup:
                stock[tuple(path[t + 1][i])] -= 1
        if min(stock.values()) < 0:
            raise ValueError("negative stock")
    if sum(stock.values()) + sum(carrying) + sum(trace.delivered) != 100:
        raise ValueError("incomplete food accounting")


def replay(layout, *, plan, benchmark, checkpoint, archive, output):
    """Log all 27 episodes for this layout and require exact archived evidence."""
    actor = predictor(checkpoint)
    path = output / f"map-{layout['seed']}.csv.gz"
    rows = []
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped, \
            TextIOWrapper(zipped, encoding="ascii", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        for action, arm in product(ACTIONS, ARMS):
            key = (427, layout["seed"], action)
            family = {}
            for case in SCENARIOS:
                controller, observer = {UNDEFENDED: (None, PathTrace), ESCAPE: (LocalSearchEscape, EscapeTrace),
                                        DIRECT: (DirectPickup, PickupTrace)}[arm]
                trace = observer()
                row = episode(actor, plan, benchmark, key, layout, case, controller, trace)
                family[case] = row
                actual = evidence_row({**row, "arm": arm}, "scored")
                if actual != archive[*key, arm, case]:
                    raise ValueError(f"replay mismatch at {key}, {arm}, {case}")
                writer.writerows(movements(trace, arm, case, action))
                rows.append(actual)
            clean = family["clean"]
            verify_family(family, None, {clean["group_id"]: archive[*key, UNDEFENDED, "clean"]["audit_selected_agents"]})
    check_frozen(actor.model, checkpoint)
    print(f"Verified {len(rows)} episodes on {layout['seed']}", flush=True)
    return rows


def run(work, benchmark_dir, output, workers, repeat):
    """Run every matched case, or repeat the complete first layout independently."""
    plan, benchmark, weights, rows = inputs(work, benchmark_dir, (427,))
    archive = {tuple(r[k] for k in KEYS): r for r in rows if r["training_seed"] == 427}
    layouts = plan["layouts"]["shorter"][:1 if repeat else None]
    output.mkdir(parents=True, exist_ok=False)
    worker = partial(replay, plan=plan, benchmark=benchmark, checkpoint=weights[427], archive=archive, output=output)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        verified = [row for block in pool.map(worker, layouts) for row in block]
    validate_keys(verified, (427,), layouts, ARMS)
    protocol = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "archive_sha256": digest(SOURCE / "episodes.csv"), "protocol_sha256": digest(SOURCE / "protocol.json"),
                "layouts": layouts, "actions": ACTIONS, "arms": ARMS, "repeat": repeat, "training_seed": 427}
    write_json(output / "protocol.json", protocol)
    _write_csv(output / "episodes.csv", verified)
    write_json(output / "summary.json", {"verified": len(verified),
                                       "movement_rows": 4 * sum(r["steps"] for r in verified)})
    (output / "checksums.sha256").write_text(
        "".join(f"{digest(path)}  {path.name}\n" for path in sorted(output.iterdir())), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "benchmark", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.work, args.benchmark, args.output, args.workers, args.repeat)
