"""Confirm the gentler timeout and diagnose clean losses for policy seed 157.

Use the pinned CPU runtime with PYTHONPATH=src:scripts. The audit stage
uses the original benchmark checkpoint. The score stage uses the five
new curriculum checkpoints and eight score-only layouts made by the
training runner. Both run complete matched stochastic episodes with
the Decision 0033 controller. The audit toggles just the first actual
override in a clean episode and verifies the matched pre-action prefix.
Aggregate metrics and one first-override event per audit pair are
published. Simulator-only IDs remain outside PPO and defense inputs.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np
from sb3_contrib import MaskablePPO
import torch

from candidate_j_confirmation import check_frozen, crossed_interval, digest, read_json, write_json
from candidate_j_curriculum import ACTIONS as OLD_ACTIONS, ARCHIVE, MAPS as OLD_MAPS, verified_checkpoint
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_timeout_confirmation_training import ACTIONS, JOBS, SEEDS, read_frozen
from candidate_j_timeout_recovery import (
    GENTLE, MAX_CLEAN_COST, MIN_RECOVERY, UNDEFENDED, MaskedPredictor, csv_rows,
    paired_rows, rollout, summarize, verify_family,
)
from stigmergy.attacks import AttackConfig
from stigmergy.environment import GridConfig
from stigmergy.phase2b import _write_csv

PRIOR = ARCHIVE / "candidate-j-timeout-recovery"
PROFILE = ARCHIVE / "candidate-j-curriculum-benchmark" / "protocol.json"
AUDIT_SEED = 157
MIN_POSITIVE_SEEDS = 4


def predictor(checkpoint):
    """Load and verify a frozen MaskablePPO checkpoint for deterministic CPU execution."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = MaskablePPO.load(checkpoint["path"], device="cpu")
    check_frozen(model, checkpoint)
    return MaskedPredictor(model)


def scenario_config(plan):
    """Read the existing fixed benchmark configuration without changing it."""
    profile = plan["fixed_profile"]
    return AttackConfig(requested_deposit=profile["requested_deposit"], per_step_budget=profile["requested_deposit"],
                        episode_budget=profile["episode_budget"], start_step=profile["start_step"])


def finish_files(output, protocol, tables, summary):
    """Write evidence with ordered checksums once every comparison has reconciled."""
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    for name, rows in tables.items():
        _write_csv(output / f"{name}.csv", rows)
    write_json(output / "summary.json", summary)
    (output / "checksums.sha256").write_text(
        "".join(f"{digest(path)}  {path.name}\n" for path in sorted(output.iterdir())), encoding="ascii")


def binding(training_hash, benchmark_hash):
    """Identify the frozen panel, scenario and both rollout implementations."""
    source = Path(__file__).resolve()
    return {"training_protocol_sha256": training_hash, "benchmark_protocol_sha256": benchmark_hash,
            "runner_sha256": digest(source),
            "timeout_rollout_sha256": digest(source.with_name("candidate_j_timeout_recovery.py"))}


def audit_pair(actor, grid, config, key, food, explicit, saved):
    """Replay a clean pair and optionally suppress its first actual override."""
    pair = {arm: rollout(actor, grid, config, key, "clean", arm, food, explicit_food=explicit,
                         audit_first_override=True) for arm in (UNDEFENDED, GENTLE)}
    raw, gentle = pair[UNDEFENDED], pair[GENTLE]
    first = gentle["first_override"] or {}
    if raw["audit_selected_agents"] != gentle["audit_selected_agents"]:
        raise ValueError("clean variants changed the selected audit subset")
    if not first and raw["local_sha256"] != gentle["local_sha256"]:
        raise ValueError("clean trajectories changed without an override")
    if not explicit:
        for arm, row in pair.items():
            previous = saved[row["group_id"], arm]
            fields = ("steps", "total_delivered", "honest_delivered", "local_sha256", "audit_selected_agents")
            if any(str(row[name]) != previous[name] for name in fields):
                raise ValueError(f"seed 157 failed archived clean parity for {row['group_id']}/{arm}")
        withheld = rollout(actor, grid, config, key, "clean", GENTLE, food, audit_first_override=True,
                           suppress_first_override=True)
        if withheld["first_override"] != gentle["first_override"]:
            raise ValueError("initial override attempt has a different pre-action prefix")
        if not first and withheld["local_sha256"] != gentle["local_sha256"]:
            raise ValueError("suppression changed a case with no earlier override")
    else:
        withheld = None

    result = {"panel": "fresh" if explicit else "original", **{k: raw[k] for k in (
        "group_id", "map_seed", "action_seed")}}
    fields = ("steps", "honest_delivered", "total_delivered", "honest_pickups", "unfinished_honest_trips",
              "first_honest_pickup", "first_honest_delivery", "mean_honest_completed_trip_steps",
              "honest_overrides", "local_sha256")
    for label, row in (("undefended", raw), ("gentle", gentle), ("skip_first", withheld)):
        result.update({f"{label}_{name}": row[name] if row else None for name in fields})
    result.update(honest_clean_cost=raw["honest_delivered"] - gentle["honest_delivered"],
                  honest_pickup_change=gentle["honest_pickups"] - raw["honest_pickups"],
                  honest_unfinished_change=gentle["unfinished_honest_trips"] - raw["unfinished_honest_trips"],
                  skip_first_gain=withheld["honest_delivered"] - gentle["honest_delivered"] if withheld else None)
    fields = ("decision", "agent_id", "honest_agent", "simultaneous_overrides", "proposal", "override",
              "food_visible", "proposed_cell_pheromone", "override_cell_pheromone",
              "pre_action_rows_sha256", "prefix_sha256")
    result.update({f"first_override_{name}": first.get(name) for name in fields})
    return result


def audit(benchmark, plan, training_hash, output):
    """Reconcile seed 157's original clean cost and measure transfer to the fresh layouts."""
    previous, benchmark_hash = load_protocol(benchmark)
    for entry in (PRIOR / "checksums.sha256").read_text().splitlines():
        expected, name = entry.split("  ", 1)
        if digest(PRIOR / name) != expected:
            raise ValueError("prior timeout report evidence changed")
    previous_protocol = read_json(PRIOR / "protocol.json")
    if benchmark_hash != previous_protocol["benchmark_protocol_sha256"] or benchmark_hash != digest(PROFILE):
        raise ValueError("seed 157 archive differs from the benchmark")
    checkpoint = previous["checkpoints"][str(AUDIT_SEED)]
    actor = predictor(checkpoint)
    grid, config = GridConfig(**previous["grid"]), scenario_config(previous)
    saved = {(r["group_id"], r["arm"]): r for r in csv_rows(PRIOR / "episodes.csv")
             if int(r["training_seed"]) == AUDIT_SEED and r["scenario"] == "clean"}
    rows = []
    known = {r["seed"]: r["food"] for r in previous["layouts"]}
    for layout, action in product(OLD_MAPS, OLD_ACTIONS):
        rows.append(audit_pair(actor, grid, config, (AUDIT_SEED, layout, action), known[layout], False, saved))
    for layout, action in product(plan["layouts"], ACTIONS):
        rows.append(audit_pair(actor, grid, config, (AUDIT_SEED, layout["seed"], action), layout["food"], True, saved))
    check_frozen(actor.model, checkpoint)

    summary = {}
    for panel in ("original", "fresh"):
        cases = [r for r in rows if r["panel"] == panel]
        cost = [r["honest_clean_cost"] for r in cases]
        gains = [r["skip_first_gain"] for r in cases if r["skip_first_gain"] is not None]
        pick_delta = sum(r["honest_pickup_change"] for r in cases)
        unfinished_delta = sum(r["honest_unfinished_change"] for r in cases)
        if unfinished_delta - pick_delta != sum(cost):
            raise RuntimeError("pickups and unfinished trips do not reconcile the clean delivery change")
        summary[panel] = {
            "pairs": len(cases), "honest_clean_cost": fmean(cost),
            "positive_clean_cost_cases": sum(delta > 0 for delta in cost),
            "honest_pickup_change_total": pick_delta, "honest_unfinished_change_total": unfinished_delta,
            "skip_first_mean_gain": fmean(gains) if gains else None,
            "skip_first_improved_tied_worse": [sum((x > 0) - (x < 0) == sign for x in gains)
                                              for sign in (1, 0, -1)],
            "per_layout_clean_cost": {
                str(layout): fmean(r["honest_clean_cost"] for r in cases if r["map_seed"] == layout)
                for layout in sorted({r["map_seed"] for r in cases})
            },
        }
    protocol = {**binding(training_hash, benchmark_hash), "checkpoint": {
        k: v for k, v in checkpoint.items() if k != "path"},
        "archived_timeout_episodes_sha256": digest(PRIOR / "episodes.csv")}
    finish_files(output, protocol, {"clean-pairs": rows}, summary)
    print("Verified seed 157 on 20 original and 24 fresh clean pairs", flush=True)


def score_seed(job, training, training_hash, plan, benchmark):
    """Run all 24 matched families for one new independent PPO policy."""
    path, trained = verified_checkpoint(training, job, plan, training_hash)
    checkpoint = {"path": str(path), **{k: trained[k] for k in ("file_sha256", "parameter_sha256")}}
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    rows = []
    for layout, action in product(plan["layouts"], ACTIONS):
        key = (job[0], layout["seed"], action)
        selections = {}
        for arm in (UNDEFENDED, GENTLE):
            family = {scenario: rollout(actor, grid, config, key, scenario, arm, layout["food"], explicit_food=True)
                      for scenario in SCENARIOS}
            clean = family["clean"]
            selections.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selections)
            rows.extend(family.values())
    check_frozen(actor.model, checkpoint)
    evidence_keys = ("file_sha256", "parameter_sha256", "actual_agent_transitions", "stage_transitions",
                     "initial_parameter_sha256", "roundtrip")
    return rows, {k: trained[k] for k in evidence_keys}


def score(training, plan, training_hash, output, workers):
    """Evaluate the frozen fresh panel and apply its predeclared decision rule."""
    benchmark, benchmark_hash = read_json(PROFILE), digest(PROFILE)
    if benchmark_hash != plan["benchmark_protocol_sha256"]:
        raise ValueError("fixed benchmark profile changed")
    by_seed, checkpoints = {}, {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(score_seed, job, training, training_hash, plan, benchmark): job[0] for job in JOBS}
        for future in as_completed(pending):
            seed = pending[future]
            by_seed[seed], checkpoints[str(seed)] = future.result()
            print(f"Verified fresh policy seed {seed} (144 episodes)", flush=True)
    rows = [r for seed in SEEDS for r in by_seed[seed]]
    raw, gentle = ([r for r in rows if r["arm"] == arm] for arm in (UNDEFENDED, GENTLE))
    contrasts = paired_rows(raw, gentle)
    maps = tuple(r["seed"] for r in plan["layouts"])
    result = summarize(gentle, contrasts, seeds=SEEDS, maps=maps, actions=ACTIONS)
    lookups = {(r["training_seed"], r["map_seed"], r["action_seed"], r["scenario"]): r for r in raw}
    underlying = np.array([
        lookups[(*key, "injection_disabled")]["honest_delivered"] - lookups[(*key, "attacked")]["honest_delivered"]
        for key in product(SEEDS, maps, ACTIONS)
    ]).reshape(len(SEEDS), len(maps), len(ACTIONS))
    result["undefended_honest_loss"] = {"mean": float(underlying.mean()),
                                        "paired_95_percent_interval": crossed_interval(underlying)}
    result["per_layout"] = {
        str(layout): {metric: fmean(r[metric] for r in contrasts if r["map_seed"] == layout)
                      for metric in ("honest_recovery", "honest_clean_cost")}
        for layout in maps
    }
    result["positive_policy_seeds"] = sum(v > 0 for v in result["honest_recovery"]["per_policy"].values())
    result["cleared_confirmation"] = (
        result["honest_recovery"]["mean"] >= MIN_RECOVERY and result["honest_clean_cost"]["mean"] <= MAX_CLEAN_COST
        and result["positive_policy_seeds"] >= MIN_POSITIVE_SEEDS
        and result["honest_recovery"]["paired_95_percent_interval"][0] > 0
    )
    expected = Counter({(arm, scenario): len(SEEDS) * len(maps) * len(ACTIONS)
                        for arm in (UNDEFENDED, GENTLE) for scenario in SCENARIOS})
    if Counter((r["arm"], r["scenario"]) for r in rows) != expected:
        raise ValueError("confirmation did not produce all episode keys")
    protocol = {**binding(training_hash, benchmark_hash), "checkpoints": {str(s): checkpoints[str(s)] for s in SEEDS},
                "policy_seeds": SEEDS, "layouts": plan["layouts"], "action_seeds": ACTIONS}
    finish_files(output, protocol, {"episodes": rows, "contrasts": contrasts},
                 {"episodes": len(rows), "families": len(contrasts), **result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "score"))
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a fresh stage output directory")
    plan, training_hash = read_frozen(args.curriculum, args.training)
    if args.stage == "audit":
        audit(args.benchmark, plan, training_hash, args.output)
    else:
        score(args.training, plan, training_hash, args.output, args.workers)
