"""Score the frozen direct-pickup confirmation and its two comparison arms.

Run with the pinned CPU environment and PYTHONPATH=src:scripts. Provide the
earlier alarm-gate and cooldown work, the new trained work, the existing
benchmark and a fresh report path. Each policy, physical layout and action
seed has clean, injection-disabled and perturbed episodes for all arms.
The shared rollout keeps policy input local. Audit observations only count
food events and checked controller actions. Outputs contain episode-level
summaries and paired comparisons, never detector inputs or labels.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np

from candidate_j_confirmation import check_frozen, crossed_interval, digest
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_direct_pickup import DIRECT, KEYS, evidence_row, score_shard
from candidate_j_initial_cooldown import checkpoints_for
from candidate_j_local_escape import ESCAPE
from candidate_j_pickup_confirmation_training import ACTIONS, DECISION, SEEDS, read_frozen
from candidate_j_seed_317_paths import PathTrace
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import UNDEFENDED, paired_rows, rollout, summarize, verify_family
from stigmergy.environment import GridConfig

ARMS = (UNDEFENDED, ESCAPE, DIRECT)


def score(seed, cases, plan, benchmark, checkpoint):
    """Run all three controllers on the same frozen keys and verify the audit subset."""
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    rows = []
    for layout, action in cases:
        family = {}
        for case in SCENARIOS:
            trace = PathTrace()
            row = rollout(actor, grid, config, (seed, layout["seed"], action), case, UNDEFENDED,
                          layout["food"], explicit_food=True, audit_observer=trace)
            row.update(trace.counts(row), band="shorter",
                       honest_second_delivery_agents=sum(trace.delivered[i] >= 2 for i in trace.honest))
            family[case] = row
        clean = family["clean"]
        verify_family(family, None, {clean["group_id"]: clean["audit_selected_agents"]})
        rows.extend(evidence_row(row, "scored") for row in family.values())
    check_frozen(actor.model, checkpoint)
    rows.extend(score_shard(seed, "shorter", cases, {seed: checkpoint}, plan, benchmark, (ESCAPE, DIRECT)))
    subsets = {r["group_id"]: r["audit_selected_agents"] for r in rows if r["arm"] == UNDEFENDED}
    if any(r["audit_selected_agents"] != subsets[r["group_id"]] for r in rows):
        raise ValueError("audit subset changed across matched controllers")
    return rows


def policy_table(rows):
    """Return pickup, repeat return and clean outcome summaries by seed and arm."""
    table = []
    for seed, arm in product(SEEDS, ARMS):
        selected = [row for row in rows if row["training_seed"] == seed and row["arm"] == arm]
        perturbed = [r for r in selected if r["scenario"] == "attacked"]
        clean = [r for r in selected if r["scenario"] == "clean"]
        table.append({"training_seed": seed, "arm": arm, "cases": len(perturbed),
                      "mean_honest_attacked": fmean(r["honest_delivered"] for r in perturbed),
                      "mean_honest_clean": fmean(r["honest_delivered"] for r in clean),
                      "mean_team_clean": fmean(r["total_delivered"] for r in clean),
                      "attacked_cases_with_pickup": sum(r["first_honest_pickup"] is not None for r in perturbed),
                      "attacked_cases_with_delivery": sum(r["first_honest_delivery"] is not None for r in perturbed),
                      **{f"attacked_{key}": sum(r[key] for r in perturbed) for key in
                         ("honest_pickups", "honest_repeat_pickups", "honest_second_delivery_agents")}})
    return table


def analyze(rows, plan):
    """Evaluate the original gate and direct head-to-head contrast on complete keys."""
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    indexed = {(r["group_id"], r["arm"], r["scenario"]): r for r in rows}
    layouts = tuple(r["seed"] for r in plan["layouts"]["shorter"])
    comparisons, outcome = [], {}
    for arm, reference in ((ESCAPE, UNDEFENDED), (DIRECT, UNDEFENDED), (DIRECT, ESCAPE)):
        pairs = paired_rows(by_arm[reference], by_arm[arm])
        result = summarize(by_arm[arm], pairs, seeds=SEEDS, maps=layouts, actions=ACTIONS)
        recovery = result["honest_recovery"]
        positives = sum(value > 0 for value in recovery["per_policy"].values())
        result["positive_policy_seeds"] = positives
        if reference == UNDEFENDED:
            result["cleared_gate"] = (result["meets_mean_targets"] and positives >= 4
                                      and recovery["paired_95_percent_interval"][0] > 0)
        else:
            result["interval_supports_added_recovery"] = recovery["paired_95_percent_interval"][0] > 0
        for pair in pairs:
            group = pair["group_id"]
            before, after = (indexed[group, name, "attacked"] for name in (reference, arm))
            comparisons.append({"reference": reference, **pair,
                                "honest_repeat_pickup_change": after["honest_repeat_pickups"] - before["honest_repeat_pickups"],
                                "honest_second_delivery_agents_change": after["honest_second_delivery_agents"]
                                                                        - before["honest_second_delivery_agents"]})
        outcome[f"{arm}_vs_{reference}"] = result
    # The loss in undefended PPO establishes how much scope there was to
    # recover in these cases. The axes use the same paired bootstrap order.
    baseline = {(r["training_seed"], r["map_seed"], r["action_seed"], r["scenario"]): r["honest_delivered"]
                for r in by_arm[UNDEFENDED]}
    loss = np.array([baseline[*key, "injection_disabled"] - baseline[*key, "attacked"]
                     for key in product(SEEDS, layouts, ACTIONS)]).reshape(len(SEEDS), len(layouts), len(ACTIONS))
    outcome["undefended_honest_loss"] = {"mean": float(loss.mean()), "harmed": int((loss > 0).sum()),
                                         "paired_95_percent_interval": crossed_interval(loss)}
    return {"contrasts": comparisons, "per-seed": policy_table(rows)}, outcome


def run(previous, cooldown, work, benchmark_path, output, workers, repeat):
    """Bind the protocol, evaluate or repeat all declared work, then write evidence."""
    if output.exists():
        raise FileExistsError(output)
    plan, protocol_sha = read_frozen(previous, cooldown, work)
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    if benchmark_hash != plan["benchmark_protocol_sha256"]:
        raise ValueError("confirmation benchmark differs from the frozen protocol")
    checkpoints = checkpoints_for(work, SEEDS, plan, protocol_sha)
    layouts = plan["layouts"]["shorter"]
    parts = ((layouts[:1], ACTIONS[:1]),) if repeat else ((layouts[:4], ACTIONS), (layouts[4:], ACTIONS))
    jobs = [(s, list(product(layouts, actions))) for s, (layouts, actions) in product(SEEDS, parts)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(score, seed, cases, plan, benchmark, checkpoints[seed]): i
                   for i, (seed, cases) in enumerate(jobs)}
        scored = {}
        for future in as_completed(pending):
            i = pending[future]
            scored[i] = future.result()
            print(f"Verified {len(scored[i])} episodes for seed {jobs[i][0]}", flush=True)
    rows = [r for i in range(len(jobs)) for r in scored[i]]
    expected = {(seed, layout["seed"], action, arm, case)
                for seed, layouts in jobs
                for (layout, action), arm, case in product(layouts, ARMS, SCENARIOS)}
    if len(rows) != len(expected) or {tuple(row[k] for k in KEYS) for row in rows} != expected:
        raise ValueError("confirmation has a missing or duplicate episode key")
    tables, results = ({}, {}) if repeat else analyze(rows, plan)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "benchmark_protocol_sha256": benchmark_hash, "training_protocol_sha256": protocol_sha,
                "policy_seeds": SEEDS, "map_layouts": layouts[:1] if repeat else layouts, "arms": ARMS,
                "action_seeds": ACTIONS[:1] if repeat else ACTIONS, "repeat": repeat,
                "checkpoints": {str(seed): {k: v for k, v in data.items() if k != "path"}
                                for seed, data in checkpoints.items()}}
    finish_files(output, manifest, {"episodes": rows, **tables}, {"episodes": len(rows), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("cooldown", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.previous, args.cooldown, args.work, args.benchmark, args.output, args.workers, args.repeat)
