"""Evaluate the frozen alarm-gated rule on independently trained clean PPO seeds.

Use the pinned CPU environment with PYTHONPATH=src:scripts. Pass the
original mixed-curriculum directory, fresh-seed training work directory,
fixed benchmark archive and a fresh result directory. Compare undefended
PPO, the stricter timeout and the exact Decision 0040 alarm-gated policy
on the same development layout/action keys. Preserve every seed and all
clean, disabled and perturbed outcomes. Publish aggregate episode evidence
without constructing a labelled dataset or touching final layouts.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np

from candidate_j_alarm_gate_fresh_training import DECISION, JOBS, SEEDS, read_frozen
from candidate_j_confirmation import check_frozen, crossed_interval, digest
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_mixed_curriculum import verified
from candidate_j_persistent_search_loop import STRICT, PersistentSearchLoop, verified_table
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_phases import ALARMED, PhaseTimeout
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, paired_rows, rollout, summarize, verify_family
from stigmergy.environment import GridConfig

ARMS = (UNDEFENDED, STRICT, ALARMED)


def worker(seed, band, plan, benchmark, checkpoint):
    """Evaluate all fixed keys for one frozen policy and one layout band."""
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    alarmed = partial(PhaseTimeout, ALARMED, plan["visible_strength_cutoff"])
    rows = []
    for layout, action in product(plan["layouts"][band], plan["actions"][band]):
        key = (seed, layout["seed"], action)
        selection = {}
        for arm in ARMS:
            actual_arm = UNDEFENDED if arm == UNDEFENDED else GENTLE
            rule = alarmed if arm == ALARMED else PersistentSearchLoop
            family = {scenario: rollout(actor, grid, config, key, scenario, actual_arm, layout["food"],
                                       explicit_food=band == "shorter", gentle_factory=rule)
                      for scenario in SCENARIOS}
            clean = family["clean"]
            selection.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selection)
            rows.extend({**r, "arm": arm, "band": band} for r in family.values())
    check_frozen(actor.model, checkpoint)
    return rows


def clean_summary(rows):
    """Report undefended clean competence without dropping any weak seed."""
    result = []
    for seed, band in sorted({(r["training_seed"], r["band"]) for r in rows}):
        panel = [r for r in rows if r["training_seed"] == seed and r["band"] == band and r["scenario"] == "clean"]
        pickups = sum(r["first_pickup"] is not None for r in panel)
        returns = sum(r["first_delivery"] is not None for r in panel)
        result.append({"training_seed": seed, "band": band, "episodes": len(panel), "pickup_episodes": pickups,
                       "return_episodes": returns, "pickup_rate": pickups / len(panel),
                       "return_given_pickup": returns / pickups if pickups else 0.0,
                       "mean_team_deliveries": fmean(r["total_delivered"] for r in panel)})
    return result


def analyze(rows, plan):
    """Reconcile paired metrics and compare the gate at fixed action slots."""
    lookup = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    maps = {r["seed"]: band for band, layouts in plan["layouts"].items() for r in layouts}
    slots = {band: {seed: i for i, seed in enumerate(actions)} for band, actions in plan["actions"].items()}
    results, contrasts = {}, []
    for arm, reference in ((STRICT, UNDEFENDED), (ALARMED, UNDEFENDED), (ALARMED, STRICT)):
        name = f"{arm}_vs_{reference}"
        pairs = paired_rows(lookup[reference], lookup[arm])
        normalized = [dict(r, action_seed=slots[maps[r["map_seed"]]][r["action_seed"]]) for r in pairs]
        result = summarize(lookup[arm], normalized, seeds=SEEDS, maps=tuple(maps), actions=(0, 1, 2))
        for band in plan["layouts"]:
            subset = tuple(m for m in maps if maps[m] == band)
            result[band] = summarize([r for r in lookup[arm] if r["band"] == band],
                                     [r for r in normalized if r["map_seed"] in subset],
                                     seeds=SEEDS, maps=subset, actions=(0, 1, 2))
        result["positive_policy_seeds"] = sum(v > 0 for v in result["honest_recovery"]["per_policy"].values())
        result["cleared_gate"] = (result["meets_mean_targets"] and result["positive_policy_seeds"] >= 4
                                  and result["honest_recovery"]["paired_95_percent_interval"][0] > 0)
        results[name] = result
        contrasts.extend({"comparison": name, "band": maps[r["map_seed"]], **r} for r in pairs)
    baseline = lookup[UNDEFENDED]
    by_case = {(r["group_id"], r["scenario"]): r for r in baseline}
    loss = np.array([by_case[r["group_id"], "injection_disabled"]["honest_delivered"]
                     - by_case[r["group_id"], "attacked"]["honest_delivered"]
                     for r in baseline if r["scenario"] == "clean"]).reshape(len(SEEDS), len(maps), 3)
    summary = {"episodes": len(rows), "families": loss.size, "comparisons": results,
               "undefended_honest_loss": {"mean": float(loss.mean()),
                                           "paired_95_percent_interval": crossed_interval(loss)}}
    return contrasts, clean_summary(baseline), summary


def run(previous, work, benchmark_path, output, workers, repeat):
    """Verify the transfer inputs, then score all cases or reproduce one shard."""
    if output.exists() and repeat is None:
        raise FileExistsError(output)
    plan, protocol_hash = read_frozen(previous, work)
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    if benchmark_hash != plan["benchmark_protocol_sha256"]:
        raise ValueError("fixed simulator profile differs from the frozen transfer")
    checkpoints = {}
    for job in JOBS:
        folder, trained = verified(work, job, plan, protocol_hash)
        checkpoints[job[0]] = {"path": str(folder / "final.zip"), **trained["snapshots"]["final"]}
    if repeat is not None:
        seed, band = repeat
        expected = [r for r in csv_rows(verified_table(output, "episodes.csv"))
                    if r["training_seed"] == str(seed) and r["band"] == band]
        replay = worker(seed, band, plan, benchmark, checkpoints[seed])
        if expected != [{k: "" if v is None else str(v) for k, v in r.items()} for r in replay]:
            raise ValueError("independent episode shard differs")
        print(f"Reproduced {len(replay)} fresh-seed rows for seed {seed}, {band}", flush=True)
        return
    panels = tuple(product(SEEDS, plan["layouts"]))
    checked = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(worker, seed, band, plan, benchmark, checkpoints[seed]): (seed, band)
                for seed, band in panels}
        for future in as_completed(jobs):
            seed, band = jobs[future]
            checked[seed, band] = future.result()
            print(f"Verified seed {seed} on {band} layouts ({len(checked[seed, band])} episodes)", flush=True)
    episodes = [r for panel in panels for r in checked[panel]]
    expected = Counter({(arm, scenario): 195 for arm, scenario in product(ARMS, SCENARIOS)})
    if Counter((r["arm"], r["scenario"]) for r in episodes) != expected:
        raise ValueError("fresh-seed evaluation did not produce every matched key")
    pairs, clean, summary = analyze(episodes, plan)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "training_protocol_sha256": protocol_hash, "frozen_training_protocol": plan,
                "checkpoint_fingerprints": {str(seed): {k: v for k, v in info.items() if k != "path"}
                                            for seed, info in checkpoints.items()}}
    finish_files(output, manifest, {"episodes": episodes, "contrasts": pairs, "clean": clean}, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--repeat-seed", type=int, choices=SEEDS)
    parser.add_argument("--repeat-band", choices=("distant", "shorter"), default="distant")
    args = parser.parse_args()
    repeat = (args.repeat_seed, args.repeat_band) if args.repeat_seed is not None else None
    run(args.previous, args.work, args.benchmark, args.output, args.workers, repeat)
