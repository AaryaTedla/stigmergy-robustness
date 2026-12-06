"""Audit Candidate J recovery trajectories and clean-trail alarms.

Use the pinned Python environment with PYTHONPATH=src:scripts. The recovery
stage replays the three archived controllers for selected policies, measures
retrieval progress with a read-only observer, and checks exact trace hashes.
The alarm stage replays the existing detector validation panel and compares
the frozen strength alarm with local progress eligibility gates. It reports
both cleaner alarm counts and lost exposure coverage. It changes no rollout
actions and writes only episode summaries, aggregate scores and provenance.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np

from candidate_j_aligned_detector import burden_by_episode, detection_summary
from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_curriculum_benchmark import load_protocol
from candidate_j_mixed_curriculum import verified
from candidate_j_multiseed_detector import STRATA, Panel, archive_jobs, extract_shard
from candidate_j_persistent_search_loop import ARMS, STRICT, GentleTimeout, PersistentSearchLoop, verified_table
from candidate_j_pilot_detectors import Detector, FOOD
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_failure_audit import SearchAudit
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, rollout
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0039-candidate-j-recovery-and-alarm-audit.md"
REPORT = ROOT / "output/review2/candidate-j-persistent-search-loop"
ALIGNED_REPORT = ROOT / "output/review2/candidate-j-aligned-detector"
SEEDS = (267, 277, 297)


def trace_band(seed, band, plan, benchmark, checkpoint, saved):
    """Verify all three original perturbed trajectories for one seed and band."""
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    rows = []
    for layout, action, arm in product(plan["layouts"][band], plan["actions"][band][:3], ARMS):
        audit = SearchAudit()
        factory = PersistentSearchLoop if arm == STRICT else GentleTimeout
        key = (seed, layout["seed"], action)
        row = rollout(actor, grid, config, key, "attacked", GENTLE if arm == STRICT else arm, layout["food"],
                      explicit_food=band == "shorter", audit_observer=audit, gentle_factory=factory)
        row.update({"arm": arm, "band": band, **audit.results()})
        previous = saved[row["group_id"], arm]
        required = ("local_sha256", "honest_delivered", "total_delivered", "steps", "honest_overrides")
        if (any(str(row[k]) != previous[k] for k in required)
                or row["honest_pickups"] - row["unfinished_honest_trips"] != row["honest_delivered"]):
            raise ValueError(f"trace or pickup accounting drifted for {row['group_id']}/{arm}")
        rows.append(row)
    check_frozen(actor.model, checkpoint)
    return rows


def recovery_summary(rows):
    """Summarize pickup and return changes on the exact paired perturbed keys."""
    index = {(r["group_id"], r["arm"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != 351:
        raise ValueError("missing or duplicate recovery-audit cases")
    pairs, aggregate = [], []
    for r in rows:
        if r["arm"] != STRICT:
            continue
        for reference in (UNDEFENDED, GENTLE):
            base = index[r["group_id"], reference]
            pickups = r["honest_pickups"] - base["honest_pickups"]
            unfinished = r["unfinished_honest_trips"] - base["unfinished_honest_trips"]
            gain = r["honest_delivered"] - base["honest_delivered"]
            if gain != pickups - unfinished:
                raise ValueError("pickup arithmetic disagrees with signed delivery change")
            ids = ("group_id", "training_seed", "map_seed", "action_seed", "band")
            pairs.append({**{k: r[k] for k in ids}, "reference": reference, "delivery_change": gain,
                          "pickup_change": pickups, "unfinished_change": unfinished,
                          "before_first_pickup": base["first_honest_pickup"],
                          "after_first_pickup": r["first_honest_pickup"]})
    for seed, reference in product(SEEDS, (UNDEFENDED, GENTLE)):
        group = [r for r in pairs if r["training_seed"] == seed and r["reference"] == reference]
        values = [r["delivery_change"] for r in group]
        separate = [r for r in rows if r["training_seed"] == seed and r["arm"] in (STRICT, reference)]
        paired_delays = [r["after_first_pickup"] - r["before_first_pickup"] for r in group
                         if r["before_first_pickup"] is not None and r["after_first_pickup"] is not None]
        aggregate.append({
            "training_seed": seed, "reference": reference, "cases": len(group),
            "mean_delivery_change": fmean(values), "wins": sum(v > 0 for v in values), "ties": values.count(0),
            "losses": sum(v < 0 for v in values), "total_pickup_change": sum(r["pickup_change"] for r in group),
            "total_unfinished_change": sum(r["unfinished_change"] for r in group),
            "lost_first_pickup_cases": sum(r["before_first_pickup"] is not None and r["after_first_pickup"] is None
                                           for r in group),
            "gained_first_pickup_cases": sum(r["before_first_pickup"] is None and r["after_first_pickup"] is not None
                                             for r in group),
            "matched_first_pickup_cases": len(paired_delays),
            "mean_matched_first_pickup_delay": fmean(paired_delays) if paired_delays else None,
            **{f"{label}_{metric}": sum(r[metric] for r in separate if r["arm"] == arm)
               for label, arm in (("reference", reference), ("strict", STRICT))
               for metric in ("honest_pre_first_pickup_overrides", "honest_overrides")},
        })
    return pairs, aggregate


def recovery(work, benchmark_path, output, workers):
    """Bind selected checkpoint and episode fingerprints, then run the trace audit."""
    plan_path = work / "protocol.json"
    plan, protocol_hash = read_json(plan_path), digest(plan_path)
    source = read_json(verified_table(REPORT, "protocol.json"))
    if source["training_protocol_sha256"] != protocol_hash:
        raise ValueError("recovery archive belongs to a different training protocol")
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    if source["benchmark_protocol_sha256"] != benchmark_hash:
        raise ValueError("recovery archive belongs to a different benchmark")
    saved = {(r["group_id"], r["arm"]): r for r in csv_rows(verified_table(REPORT, "episodes.csv"))
             if r["scenario"] == "attacked"}
    checkpoints = {}
    for seed in SEEDS:
        folder, record = verified(work, (seed, "mixed", "full"), plan, protocol_hash)
        trained = record["snapshots"]["final"]
        if any(trained[k] != source["checkpoints"][str(seed)][k] for k in trained):
            raise ValueError("changed recovery checkpoint")
        checkpoints[seed] = {"path": str(folder / "final.zip"), **trained}
    specs = tuple(product(SEEDS, plan["layouts"]))
    completed = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(trace_band, seed, band, plan, benchmark, checkpoints[seed], saved): (seed, band)
                for seed, band in specs}
        for future in as_completed(jobs):
            seed, band = jobs[future]
            completed[seed, band] = future.result()
            print(f"Verified recovery traces for seed {seed}, {band} layouts", flush=True)
    rows = [r for spec in specs for r in completed[spec]]
    pairs, aggregate = recovery_summary(rows)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "training_protocol_sha256": protocol_hash, "benchmark_protocol_sha256": benchmark_hash,
                "recovery_checksums_sha256": digest(REPORT / "checksums.sha256"),
                "policy_seeds": SEEDS, "checkpoint_fingerprints": source["checkpoints"]}
    finish_files(output, manifest, {"trace-audit": rows, "pairs": pairs, "stage-summary": aggregate},
                 {"episodes": len(rows), "paired_contrasts": len(pairs), "archived_trace_matches": len(rows)})


def alarm(benchmark, confirmation, output, workers):
    """Score frozen alarms and intervention eligibility without changing trajectories."""
    jobs, grid, config, bindings = archive_jobs(benchmark, confirmation)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(extract_shard, shard, grid, config, interval=1) for shard in jobs["validation"]]
        episodes = [episode for future in pending for episode in future.result()]
    panel = Panel(episodes, interval=1)
    path = verified_table(ALIGNED_REPORT, "frozen-models.json")
    recorded = read_json(path)["strength"]
    model = Detector(**{k: recorded[k] for k in ("name", "threshold", "mean", "scale", "weights")})
    strength = panel.inputs[:, FOOD].max(axis=1, keepdims=True)
    base = model.score_values(strength) >= model.threshold
    search = panel.inputs[:, 54] == 0
    stale = panel.inputs[:, 68]
    variants = {"frozen_strength": base, "search_only": base & search,
                "search_and_stale_8": base & search & (stale >= np.float32(8 / 20)),
                "search_and_stale_20": base & search & (stale >= np.float32(1))}
    scope = np.ones_like(panel.targets)
    baseline = np.isfinite(panel.detection_delays(base))
    scores, strata = [], []
    for name, alarms in variants.items():
        delays = panel.detection_delays(alarms)
        scores.append({"rule": name, **detection_summary(panel, alarms, burden_by_episode(episodes, alarms), scope),
                       "periods_lost_vs_strength": int((baseline & ~np.isfinite(delays)).sum())})
        for i, stratum in enumerate(STRATA):
            selected = panel.clean & panel.strata[:, i]
            strata.append({"rule": name, "stratum": stratum, "decisions": int(selected.sum()),
                           "alarms": int((alarms & selected).sum())})
    original = next(r for r in csv_rows(verified_table(ALIGNED_REPORT, "cadence.csv"))
                    if r["model"] == "strength" and r["cadence"] == "1")
    if any(str(scores[0][k]) != original[k] for k in ("clean_alarm_steps", "decision_recall", "detected_periods")):
        raise ValueError("frozen alarm baseline did not reproduce")
    protocol = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "frozen_models_sha256": digest(path), "decision_interval": 1, "episodes": len(episodes),
                **bindings}
    finish_files(output, protocol, {"alarm-gates": scores, "benign-strata": strata},
                 {"episodes": len(episodes), "frozen_baseline_verified": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("recovery", "alarm"))
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("source", type=Path, help="Mixed training work directory or detector confirmation archive")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a fresh result directory")
    if args.stage == "recovery":
        recovery(args.source, args.benchmark, args.output, args.workers)
    else:
        alarm(args.benchmark, args.source, args.output, args.workers)
