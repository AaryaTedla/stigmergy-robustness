"""Confirm the frozen Candidate J handoff on independent development cases.

Run after candidate_j_progress_training.py, with the same four paths plus
the fixed benchmark and a fresh evidence directory. Each frozen full-input
PPO acts with no defense, legal direct pickup or the Decision 0051 handoff.
One worker checks a matched layout block, using identical stochastic seeds
and scenarios in each arm. Agents see their usual 58 values. The observer
reconstructs stock and honest repeat-search intervals only after rollout.

Output CSVs record one row per episode, paired food-unit differences and
policy summaries. The primary gate is versus PPO. The direct comparison
has its own uncertainty test. See output/review2/candidate-j-progress-confirmation
for the declared protocol and repeat commands. No detector labels are built.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean, median

import numpy as np

from analyze_candidate_j_repeat_trips import Move, split, summarize as trip_counts
from candidate_j_confirmation import check_frozen, crossed_interval, digest
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_direct_pickup import DIRECT, DirectPickup, PickupTrace, evidence_row
from candidate_j_initial_cooldown import checkpoints_for
from candidate_j_progress_handoff import HANDOFF, ProgressHandoff
from candidate_j_progress_training import ACTIONS, DECISION, SEEDS, read_frozen
from candidate_j_repeat_trip_audit import episode, movements
from candidate_j_seed_317_paths import PathTrace
from candidate_j_timeout_confirmation import finish_files, predictor
from candidate_j_timeout_recovery import UNDEFENDED, paired_rows, summarize, verify_family

RULES = {UNDEFENDED: None, DIRECT: DirectPickup, HANDOFF: ProgressHandoff}


def search_counts(trace, arm, case, action, row):
    """Count stocked decisions in repeat searches with no sighting before the end."""
    honest = [Move(*m) for m in movements(trace, arm, case, action) if m[4]]
    searches = [s for i in trace.honest for s in split(r for r in honest if r.agent == i)]
    counts = trip_counts(honest, searches)
    if (counts["repeats"] != row["honest_repeat_pickups"] or counts["deliveries"] != row["honest_delivered"]
            or counts["decisions"] != row["honest_decisions"]):
        raise ValueError("movement counts disagree with rollout")
    return {k: counts[k] for k in ("repeat_attempts", "saw", "stocked_steps", "no_sighting_steps")}


def score(seed, layout, actions, plan, benchmark, checkpoint):
    """Use one frozen model for all three controllers and verify every matched family."""
    actor = predictor(checkpoint)
    rows = []
    for action in actions:
        key = seed, layout["seed"], action
        selection = {}
        for arm, controller in RULES.items():
            family = {}
            for case in SCENARIOS:
                trace = PickupTrace() if controller else PathTrace()
                row = episode(actor, plan, benchmark, key, layout, case, controller, trace)
                if arm == HANDOFF and any(e["prior_delivery"] and not e["override_cell_has_food"]
                                          for e in trace.events):
                    raise ValueError("handoff changed a later search move without reachable food")
                family[case] = row
                record = evidence_row({**row, "arm": arm}, "scored")
                record.update(search_counts(trace, arm, case, action, row), distance=layout["distance"])
                rows.append(record)
            clean = family["clean"]
            selection.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selection)
    check_frozen(actor.model, checkpoint)
    return rows


def validate(rows, maps, actions):
    """Ensure exact episode keys for the main panel or the smaller repeat check."""
    fields = ("training_seed", "map_seed", "action_seed", "arm", "scenario")
    expected = set(product(SEEDS, maps, actions, RULES, SCENARIOS))
    if len(rows) != len(expected) or {tuple(r[k] for k in fields) for r in rows} != expected:
        raise ValueError("missing, duplicate or undeclared episode")


def contrast_summary(rows, pairs, maps):
    """Apply the original crossed bootstrap and record descriptive tails in food units."""
    result = summarize(rows, pairs, seeds=SEEDS, maps=maps, actions=ACTIONS)
    recovery = result["honest_recovery"]
    gains = [p["honest_recovery"] for p in pairs]
    recovery.update(median=median(gains), minimum=min(gains), maximum=max(gains))
    result["positive_seeds"] = sum(v > 0 for v in recovery["per_policy"].values())
    return result


def analyze(rows, maps):
    """Separate defense recovery, clean cost and underlying honest loss on all policies."""
    panels = {arm: [r for r in rows if r["arm"] == arm] for arm in RULES}
    index = {(r["group_id"], r["arm"], r["scenario"]): r for r in rows}
    contrasts, policies, summary = [], [], {}
    for arm, ref in ((HANDOFF, UNDEFENDED), (HANDOFF, DIRECT), (DIRECT, UNDEFENDED)):
        pairs = paired_rows(panels[ref], panels[arm])
        result = contrast_summary(panels[arm], pairs, maps)
        positive = result["honest_recovery"]["paired_95_percent_interval"][0] > 0
        if ref == UNDEFENDED:
            result["passed_gate"] = result["meets_mean_targets"] and result["positive_seeds"] >= 4 and positive
        else:
            result["added_recovery_supported"] = positive
        distances = {}
        for p in pairs:
            before, after = (index[p["group_id"], name, "attacked"] for name in (ref, arm))
            distance = after["distance"]
            distances.setdefault(distance, []).append(p)
            contrasts.append({"reference": ref, **p, "distance": distance,
                              **{field + "_change": after[field] - before[field] for field in
                                 ("honest_repeat_pickups", "honest_second_delivery_agents", "no_sighting_steps")}})
        result["by_distance"] = {str(d): {"cases": len(group),
                                           "recovery": fmean(p["honest_recovery"] for p in group),
                                           "clean_cost": fmean(p["honest_clean_cost"] for p in group)}
                                 for d, group in distances.items()}
        summary[f"{arm}_vs_{ref}"] = result

    for seed, arm in product(SEEDS, RULES):
        clean, attacked = [[r for r in panels[arm] if r["training_seed"] == seed and r["scenario"] == case]
                           for case in ("clean", "attacked")]
        policies.append(dict(training_seed=seed, arm=arm, cases=len(attacked),
                             clean_mean=fmean(r["honest_delivered"] for r in clean),
                             clean_team_mean=fmean(r["total_delivered"] for r in clean),
                             clean_pickup_cases=sum(r["honest_pickups"] > 0 for r in clean),
                             clean_delivery_cases=sum(r["honest_delivered"] > 0 for r in clean),
                             perturbed_mean=fmean(r["honest_delivered"] for r in attacked),
                             perturbed_pickup_cases=sum(r["honest_pickups"] > 0 for r in attacked),
                             **{k: sum(r[k] for r in attacked) for k in ("honest_pickups", "honest_repeat_pickups",
                                "honest_second_delivery_agents", "honest_overrides", "stocked_steps", "no_sighting_steps")}))
    base = {(r["training_seed"], r["map_seed"], r["action_seed"], r["scenario"]): r["honest_delivered"]
            for r in panels[UNDEFENDED]}
    loss = np.array([base[*k, "injection_disabled"] - base[*k, "attacked"]
                     for k in product(SEEDS, maps, ACTIONS)]).reshape(len(SEEDS), len(maps), len(ACTIONS))
    summary["undefended_loss"] = {"mean": float(loss.mean()), "harmed": int((loss > 0).sum()),
                                  "per_seed": dict(zip(map(str, SEEDS), loss.mean(axis=(1, 2)).tolist())),
                                  "paired_95_percent_interval": crossed_interval(loss)}
    return {"per-seed": policies, "contrasts": contrasts}, summary


def run(previous, cooldown, pickup, work, benchmark, output, workers, repeat):
    """Verify all inputs, execute in parallel, then merge in declared key order."""
    if output.exists():
        raise FileExistsError(output)
    plan, sha = read_frozen(previous, cooldown, pickup, work)
    fixture, fixture_sha = load_protocol(benchmark)
    if fixture_sha != plan["benchmark_protocol_sha256"]:
        raise ValueError("changed development benchmark")
    weights = checkpoints_for(work, SEEDS, plan, sha)
    layouts = plan["layouts"]["shorter"][:1 if repeat else None]
    actions = ACTIONS[:1] if repeat else ACTIONS
    maps = [m["seed"] for m in layouts]
    jobs = list(product(SEEDS, layouts))
    blocks = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(score, s, m, actions, plan, fixture, weights[s]): i
                   for i, (s, m) in enumerate(jobs)}
        for future in as_completed(pending):
            blocks[pending[future]] = future.result()
            print(f"Verified {len(blocks)}/{len(jobs)} blocks", flush=True)
    rows = [r for i in range(len(jobs)) for r in blocks[i]]
    validate(rows, maps, actions)
    if weights != checkpoints_for(work, SEEDS, plan, sha) or read_frozen(previous, cooldown, pickup, work)[1] != sha:
        raise ValueError("changed frozen evidence during scoring")
    tables, results = ({}, {}) if repeat else analyze(rows, maps)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "search_audit_sha256": digest(Path(__file__).with_name("analyze_candidate_j_repeat_trips.py")),
                "training_protocol_sha256": sha, "benchmark_protocol_sha256": fixture_sha,
                "repeat": repeat, "arms": list(RULES), "seeds": SEEDS, "layouts": layouts, "actions": actions,
                "checkpoints": {str(s): {k: v for k, v in state.items() if k != "path"} for s, state in weights.items()}}
    finish_files(output, manifest, {"episodes": rows, **tables}, {"episodes": len(rows), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "cooldown", "pickup", "work", "benchmark", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--repeat", action="store_true")
    run(**vars(parser.parse_args()))
