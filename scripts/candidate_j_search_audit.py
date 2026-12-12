"""Reconstruct fixed Candidate J searches for Decision 0053.

Run with PYTHONPATH=src:scripts, the Decision 0052 work directory, the
frozen benchmark directory and a new destination. A worker loads a saved
PPO once per layout and snapshot. The ordinary simulator and controllers
execute unchanged. All archived final episode fields must agree. Additional
clean snapshot runs measure the four agents together. The final 477 clean
PPO arm belongs to both studies and runs once. Each gzip file stores the
four agents' zero-based movements for a block. Simulator positions, stock
and audit roles are only examined after actions. No detector data or
training updates. Use analyze_candidate_j_search_audit.py for the tables.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
from io import TextIOWrapper
from itertools import product
import multiprocessing
from pathlib import Path

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json, write_json
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_direct_pickup import PickupTrace, evidence_row
from candidate_j_mixed_curriculum import SNAPSHOTS, verified
from candidate_j_persistent_search_loop import verified_table
from candidate_j_progress_confirmation import RULES, search_counts
from candidate_j_progress_training import ACTIONS
from candidate_j_repeat_trip_audit import HEADER, episode, movements
from candidate_j_seed_317_paths import PathTrace
from candidate_j_timeout_confirmation import predictor
from candidate_j_timeout_recovery import UNDEFENDED, csv_rows, verify_family
from stigmergy.phase2b import _write_csv

DECISION = ROOT / "docs/decisions/0053-candidate-j-search-audit.md"
SOURCE = ROOT / "output/review2/candidate-j-progress-confirmation"
CLEAN = (497, 477)
MATCHED = (467, 477)


def bind(work, benchmark):
    """Verify the archived protocol, inputs, snapshot metadata and unchanged rules."""
    reference = read_json(verified_table(SOURCE / "evidence", "protocol.json"))
    plan = read_json(work / "protocol.json")
    sha = digest(work / "protocol.json")
    fixture, fixture_sha = load_protocol(benchmark)
    if (sha != reference["training_protocol_sha256"] or sha != digest(SOURCE / "training-protocol.json")
            or fixture_sha != reference["benchmark_protocol_sha256"]
            or list(ACTIONS) != reference["actions"] or list(RULES) != reference["arms"]
            or reference["layouts"] != plan["layouts"]["shorter"]):
        raise ValueError("scoring key or configuration mismatch")
    sources = {**plan["frozen_sources"], "candidate_j_progress_confirmation.py": reference["runner_sha256"],
               "analyze_candidate_j_repeat_trips.py": reference["search_audit_sha256"]}
    for file, value in sources.items():
        if digest(ROOT / "scripts" / file) != value:
            raise ValueError(f"source drift in {file}")
    weights = {}
    for seed in sorted(set(CLEAN + MATCHED)):
        folder, saved = verified(work, (seed, "mixed", "full"), plan, sha)
        if (saved != read_json(verified_table(SOURCE / "training", f"seed-{seed}.json"))
                or saved["snapshots"]["final"] != reference["checkpoints"][str(seed)]):
            raise ValueError("training metadata mismatch")
        for stage in SNAPSHOTS if seed in CLEAN else ("final",):
            weights[seed, stage] = dict(path=str(folder / f"{stage}.zip"), **saved["snapshots"][stage])
    return plan, fixture, weights


def conditions(seed, stage):
    """Only the two final replay policies use all arms and scenarios."""
    if seed in MATCHED and stage == "final":
        return list(product(RULES, SCENARIOS))
    return [(UNDEFENDED, "clean")]


def filename(seed, stage, layout):
    """Use a unique compressed movement file for each block."""
    return f"{seed}-{stage}-{layout}.csv.gz"


def record(seed, stage, layout, actions, checkpoint, plan, fixture, output):
    """Replay one block, verifying role parity and the local record on each final key."""
    actor = predictor(checkpoint)
    archived = {(int(r["action_seed"]), r["arm"], r["scenario"]): r
                for r in csv_rows(verified_table(SOURCE / "evidence", "episodes.csv"))
                if int(r["training_seed"]) == seed and int(r["map_seed"]) == layout["seed"]}
    path = output / filename(seed, stage, layout["seed"])
    results = []
    with (path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped,
          TextIOWrapper(zipped, encoding="ascii", newline="") as handle):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        for action in actions:
            families = {}
            key = seed, layout["seed"], action
            for arm, case in conditions(seed, stage):
                trace = PathTrace() if arm == UNDEFENDED else PickupTrace()
                row = episode(actor, plan, fixture, key, layout, case, RULES[arm], trace)
                families.setdefault(arm, {})[case] = row
                entry = evidence_row({**row, "arm": arm}, "scored")
                entry.update(search_counts(trace, arm, case, action, row), distance=layout["distance"])
                if stage == "final":
                    actual = {k: "" if v is None else str(v) for k, v in entry.items()}
                    if actual != archived[action, arm, case]:
                        raise ValueError(f"archive mismatch {key} {arm} {case}")
                results.append(dict(stage=stage, transitions=checkpoint["transitions"], **entry))
                writer.writerows(movements(trace, arm, case, action))
            if stage == "final" and seed in MATCHED:
                base = archived[action, UNDEFENDED, "clean"]
                for family in families.values():
                    verify_family(family, None, {base["group_id"]: base["audit_selected_agents"]})
    check_frozen(actor.model, checkpoint)
    return results


def run(work, benchmark, output, workers, repeat):
    """Validate every declared key and checkpoint before sealing the output."""
    plan, fixture, weights = bind(work, benchmark)
    layouts = plan["layouts"]["shorter"][:1 if repeat else None]
    actions = ACTIONS[:1] if repeat else ACTIONS
    output.mkdir(parents=True, exist_ok=False)
    jobs = list(product(weights, layouts))
    blocks = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(record, seed, stage, layout, actions, weights[seed, stage], plan, fixture, output): i
                   for i, ((seed, stage), layout) in enumerate(jobs)}
        for future in as_completed(futures):
            blocks[futures[future]] = future.result()
            if len(blocks) % 8 == 0 or len(blocks) == len(jobs):
                print(f"Verified {len(blocks)}/{len(jobs)} blocks", flush=True)
    rows = [r for i in range(len(jobs)) for r in blocks[i]]
    expected = {(seed, stage, layout["seed"], a, arm, case) for (seed, stage), layout in jobs
                for a in actions for arm, case in conditions(seed, stage)}
    fields = ("training_seed", "stage", "map_seed", "action_seed", "arm", "scenario")
    if len(rows) != len(expected) or {tuple(r[k] for k in fields) for r in rows} != expected:
        raise ValueError("missing or duplicate result")
    if bind(work, benchmark)[2] != weights:
        raise ValueError("checkpoint drift")
    write_json(output / "protocol.json", dict(decision=digest(DECISION), runner=digest(Path(__file__)),
               reference=digest(SOURCE / "evidence/protocol.json"), archive=digest(SOURCE / "evidence/episodes.csv"),
               layouts=layouts, actions=actions, repeat=repeat,
               checkpoints={f"{s}-{t}": {k: v for k, v in w.items() if k != "path"} for (s, t), w in weights.items()}))
    _write_csv(output / "episodes.csv", rows)
    (output / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(output.iterdir())), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "benchmark", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--repeat", action="store_true")
    run(**vars(parser.parse_args()))
