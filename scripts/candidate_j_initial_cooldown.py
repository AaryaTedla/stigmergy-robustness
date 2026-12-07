"""Compare a 32-decision initial-search pause in the Candidate J alarm gate.

Use the pinned CPU stack and PYTHONPATH=src:scripts. Pass the previous
alarm-gate training work, fresh cooldown training work, fixed benchmark
archive and a new result directory. The diagnostic stage runs the new
controller on the two archived seeds and binds the earlier reference rows
by hash. The fresh stage runs all three controllers on independent policies
and explicit scoring layouts. The observer verifies intervention spacing,
pickup accounting and matched controls. Its audit subset is used only for
measurement. The runner exports episode summaries and paired delivery
changes, never detector examples.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np

from candidate_j_alarm_gate_transfer import clean_summary
from candidate_j_confirmation import check_frozen, crossed_interval, digest, read_json
from candidate_j_cooldown_training import ACTIONS, COOLDOWN, DECISION, REFERENCE, REPORTS, SEEDS, read_frozen
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_mixed_curriculum import verified
from candidate_j_override_audit import OverrideTrace
from candidate_j_persistent_search_loop import STRICT, verified_table
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_phases import ALARMED, PhaseTimeout
from candidate_j_timeout_recovery import GENTLE, PATIENCE, UNDEFENDED, csv_rows, paired_rows, rollout, summarize, verify_family
from stigmergy.environment import GridConfig

COOLED = "alarm_initial_cooldown_32"
FRESH_ARMS = (UNDEFENDED, ALARMED, COOLED)
DIAGNOSTIC_SEEDS = (317, 337)
DIAGNOSTIC_REFERENCE = REPORTS / "candidate-j-override-audit/evidence"
PAIR_KEYS = ("group_id", "training_seed", "map_seed", "action_seed", "band")


class InitialCooldown(PhaseTimeout):
    """Allow 32 uninterrupted PPO decisions after each redirect before first pickup."""

    def __init__(self, cutoff):
        super().__init__(ALARMED, cutoff)

    def has_recent_loop(self):
        """Gate only a follow-on override during the first search.

        The parent updates local displacement, revisit history and pickup state
        before calling this predicate. The first redirect and redirected move
        selection therefore use the original alarm-gated rule.
        """
        waiting = (not self.has_picked_up and self.last_override >= 0
                   and self.step - self.last_override <= COOLDOWN)
        return not waiting and super().has_recent_loop()


def override_spacing(trace, arm):
    """Validate and summarize actual per-agent spacing and initial interventions."""
    previous = {}
    initial_gaps = []
    first_search, honest_first_search = 0, 0
    for event in trace.events:
        agent, step = event["agent"], event["decision"]
        initial = not event["prior_pickup"]
        if agent in previous:
            gap = step - previous[agent]
            spacing = COOLDOWN if initial and arm == COOLED else PATIENCE
            if gap <= spacing:
                raise ValueError("actual overrides violated the declared cooldown")
            if initial:
                initial_gaps.append(gap)
        previous[agent] = step
        first_search += initial
        honest_first_search += initial and event["honest"]
    return {"initial_overrides": first_search, "honest_initial_overrides": honest_first_search,
            "min_initial_override_gap": min(initial_gaps, default=None)}


def score_shard(seed, band, layouts, plan, benchmark, checkpoint, arms, repeat):
    """Score verified scenario triplets for a policy and layout shard."""
    actor = predictor(checkpoint)
    grid, scenario = GridConfig(**plan["grid"]), scenario_config(benchmark)
    cutoff = plan["visible_strength_cutoff"]
    rules = {ALARMED: partial(PhaseTimeout, ALARMED, cutoff), COOLED: partial(InitialCooldown, cutoff)}
    results = []
    action_seeds = plan["actions"][band]
    for layout, action in product(layouts[:1] if repeat else layouts, action_seeds[:1] if repeat else action_seeds):
        key = (seed, layout["seed"], action)
        selections = {}
        for arm in arms:
            family = {}
            for case in SCENARIOS:
                trace = OverrideTrace()
                factory = partial(trace.wrap, rules[arm]) if arm in rules else None
                row = rollout(actor, grid, scenario, key, case, UNDEFENDED if arm == UNDEFENDED else GENTLE,
                              layout["food"], explicit_food=band == "shorter", audit_observer=trace,
                              gentle_factory=factory)
                family[case] = {**row, **trace.counts(row), **override_spacing(trace, arm), "band": band}
            clean = family["clean"]
            selections.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selections)
            results.extend({**row, "arm": arm} for row in family.values())
    check_frozen(actor.model, checkpoint)
    return results


def checkpoints_for(work, seeds, plan, protocol_sha, archived=None):
    """Load and bind training metadata for every declared policy seed."""
    checkpoints = {}
    for seed in seeds:
        folder, trained = verified(work, (seed, "mixed", "full"), plan, protocol_sha)
        final = trained["snapshots"]["final"]
        if archived is not None and final != archived[str(seed)]:
            raise ValueError("diagnostic checkpoint differs from the published arm")
        checkpoints[seed] = {"path": str(folder / "final.zip"), **final}
    return checkpoints


def verify_keys(rows, shards, plan, arms, repeat):
    """Require exactly one episode for each frozen key and controller."""
    fields = ("training_seed", "map_seed", "action_seed", "arm", "scenario")
    seen = {tuple(row[k] for k in fields) for row in rows}
    expected = {(seed, layout["seed"], action, arm, scenario)
                for seed, band, layouts in shards
                for layout, action, arm, scenario in product(
                    layouts[:1] if repeat else layouts,
                    plan["actions"][band][:1] if repeat else plan["actions"][band], arms, SCENARIOS)}
    if len(rows) != len(seen) or seen != expected:
        raise ValueError("episode keys contain a duplicate or gap")


def diagnostic_results(rows):
    """Join the original matched results and the exact pickup audit to new cases."""
    published = verified_table(REFERENCE, "episodes.csv")
    traced = verified_table(DIAGNOSTIC_REFERENCE, "episodes.csv")
    fields = ("training_seed", "map_seed", "action_seed", "honest_delivered", "total_delivered")
    original = {(r["group_id"], r["arm"], r["scenario"]): {**r, **{k: int(r[k]) for k in fields}}
                for r in csv_rows(published)}
    pickups = {(r["group_id"], r["arm"]): r for r in csv_rows(traced)}
    contrasts, retrieval = [], []
    for reference in (UNDEFENDED, STRICT, ALARMED):
        archived = [original[r["group_id"], reference, r["scenario"]] for r in rows]
        if any(r["audit_selected_agents"] != prev["audit_selected_agents"] for r, prev in zip(rows, archived, strict=True)):
            raise ValueError("diagnostic audit subset changed")
        contrasts.extend({"reference": reference, **r} for r in paired_rows(archived, rows))
    for row in rows:
        if row["scenario"] != "attacked":
            continue
        group = row["group_id"]
        joined = {arm: pickups[group, arm] for arm in (UNDEFENDED, STRICT, ALARMED)}
        for arm, previous in joined.items():
            if previous["local_sha256"] != original[group, arm, "attacked"]["local_sha256"]:
                raise ValueError("pickup audit belongs to a different original rollout")
        joined[COOLED] = row
        fields = ("honest_delivered", "first_honest_pickup", "honest_first_pickups", "honest_repeat_pickups",
                  "unfinished_honest_trips")
        retrieval.append({**{k: row[k] for k in PAIR_KEYS},
                          **{f"{arm}_{k}": record[k] for arm, record in joined.items() for k in fields},
                          "cooldown_honest_initial_overrides": row["honest_initial_overrides"],
                          "cooldown_min_initial_override_gap": row["min_initial_override_gap"]})
    summary = {}
    for seed in DIAGNOSTIC_SEEDS:
        per_reference = {}
        for reference in (UNDEFENDED, STRICT, ALARMED):
            group = [r for r in contrasts if r["training_seed"] == seed and r["reference"] == reference]
            per_reference[reference] = {"mean_recovery": fmean(r["honest_recovery"] for r in group),
                                        "mean_clean_cost": fmean(r["honest_clean_cost"] for r in group)}
        summary[str(seed)] = per_reference
    return {"contrasts": contrasts, "retrieval": retrieval}, summary


def fresh_results(rows, plan):
    """Compare paired recovery and clean cost on the balanced fresh panel."""
    lookup = {arm: [r for r in rows if r["arm"] == arm] for arm in FRESH_ARMS}
    layouts = tuple(row["seed"] for row in plan["layouts"]["shorter"])
    contrasts, summary = [], {}
    for arm, reference in ((ALARMED, UNDEFENDED), (COOLED, UNDEFENDED), (COOLED, ALARMED)):
        pairs = paired_rows(lookup[reference], lookup[arm])
        outcome = summarize(lookup[arm], pairs, seeds=SEEDS, maps=layouts, actions=ACTIONS)
        recovered = outcome["honest_recovery"]
        count = sum(v > 0 for v in recovered["per_policy"].values())
        outcome["positive_policy_seeds"] = count
        if reference == UNDEFENDED:
            outcome["cleared_gate"] = outcome["meets_mean_targets"] and count >= 4 and recovered["paired_95_percent_interval"][0] > 0
        summary[f"{arm}_vs_{reference}"] = outcome
        contrasts.extend({"reference": reference, **r} for r in pairs)
    baseline = {(r["training_seed"], r["map_seed"], r["action_seed"], r["scenario"]): r["honest_delivered"]
                for r in lookup[UNDEFENDED]}
    losses = np.array([baseline[*key, "injection_disabled"] - baseline[*key, "attacked"]
                       for key in product(SEEDS, layouts, ACTIONS)]).reshape(len(SEEDS), len(layouts), len(ACTIONS))
    summary["undefended_honest_loss"] = {"mean": float(losses.mean()), "harmed": int((losses > 0).sum()),
                                          "paired_95_percent_interval": crossed_interval(losses)}
    return {"contrasts": contrasts, "clean": clean_summary(lookup[UNDEFENDED])}, summary


def run(stage, previous, work, benchmark_path, output, workers, repeat):
    """Dispatch frozen shards and publish evidence only after verification."""
    if output.exists():
        raise FileExistsError(output)
    old_source = read_json(verified_table(REFERENCE, "protocol.json"))
    fresh, fresh_sha = read_frozen(previous, work)
    benchmark, benchmark_sha = load_protocol(benchmark_path)
    if fresh["benchmark_protocol_sha256"] != benchmark_sha:
        raise ValueError("benchmark is not the frozen scenario")
    if stage == "diagnostic":
        plan = old_source["frozen_training_protocol"]
        protocol_sha = old_source["training_protocol_sha256"]
        arms = (COOLED,)
        checkpoints = checkpoints_for(previous, DIAGNOSTIC_SEEDS, plan, protocol_sha, old_source["checkpoint_fingerprints"])
        shards = [(seed, band, layouts) for seed, (band, layouts) in product(DIAGNOSTIC_SEEDS, plan["layouts"].items())]
    else:
        plan, protocol_sha, arms = fresh, fresh_sha, FRESH_ARMS
        checkpoints = checkpoints_for(work, SEEDS, plan, protocol_sha)
        layouts = plan["layouts"]["shorter"]
        shards = [(seed, "shorter", part) for seed, part in product(SEEDS, (layouts[:4], layouts[4:]))]
    if repeat:
        shards = shards[:1]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(score_shard, seed, band, layouts, plan, benchmark, checkpoints[seed], arms, repeat): index
                for index, (seed, band, layouts) in enumerate(shards)}
        checked = {}
        for future in as_completed(jobs):
            index = jobs[future]
            checked[index] = future.result()
            seed, band, _ = shards[index]
            print(f"Verified {len(checked[index])} episodes for seed {seed} on {band} layouts", flush=True)
    rows = [row for index in range(len(shards)) for row in checked[index]]
    verify_keys(rows, shards, plan, arms, repeat)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "fresh_training_protocol_sha256": fresh_sha, "runtime_training_protocol_sha256": protocol_sha,
                "benchmark_protocol_sha256": benchmark_sha, "stage": stage, "repeat": repeat, "panels": shards,
                "reference_episode_sha256": digest(verified_table(REFERENCE, "episodes.csv")),
                "reference_pickup_audit_sha256": digest(verified_table(DIAGNOSTIC_REFERENCE, "episodes.csv")),
                "checkpoints": {str(seed): {k: v for k, v in info.items() if k != "path"}
                                for seed, info in checkpoints.items()}}
    tables, summary = {}, {}
    if not repeat:
        tables, summary = diagnostic_results(rows) if stage == "diagnostic" else fresh_results(rows, plan)
    finish_files(output, manifest, {"episodes": rows, **tables}, {"episodes": len(rows), "results": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnostic", "fresh"))
    parser.add_argument("previous", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.previous, args.work, args.benchmark, args.output, args.workers, args.repeat)
