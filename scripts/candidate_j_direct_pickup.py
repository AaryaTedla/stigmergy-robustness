"""Evaluate a local direct-pickup rule on two fixed Candidate J panels.

Run from the repository root with the pinned CPU stack and PYTHONPATH=src:scripts.
Pass the Decision 0041 and 0043 training directories, the existing benchmark,
and a fresh evidence directory. The pickup variant extends the existing escape
with one decision based on the empty-agent flag and the stocked cells and edges
in the 58-value local observation. The diagnostic uses archived controls. The
five-policy panel replays both escape variants and checks the established gate.
Coordinates, role accounting and outcomes are audit-only. No training rows are
written. The separate two-move probe has its own entry point.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_cooldown_training import ACTIONS, REPORTS, SEEDS, read_frozen
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_initial_cooldown import COOLED, checkpoints_for
from candidate_j_local_escape import ESCAPE, EscapeTrace, LocalSearchEscape, panels
from candidate_j_persistent_search_loop import verified_table
from candidate_j_seed_317_paths import BASELINE, PathTrace
from candidate_j_seed_317_retrieval_audit import pickup_actions
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, paired_rows, rollout, summarize, verify_family
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0048-candidate-j-direct-pickup-and-second-trip.md"
DIAGNOSTIC = REPORTS / "candidate-j-local-escape/evidence"
GATE = REPORTS / "candidate-j-initial-cooldown/fresh"
DIRECT = "direct_pickup_escape"
KEYS = ("training_seed", "map_seed", "action_seed", "arm", "scenario")
TEXT_FIELDS = ("group_id", "arm", "scenario", "band", "local_sha256", "audit_selected_agents")
COUNTS = ("steps", "honest_delivered", "total_delivered", "honest_decisions", "honest_overrides", "honest_carrying_overrides",
          "honest_pickups", "honest_repeat_pickups", "unfinished_honest_trips")
OPTIONAL_COUNTS = ("first_honest_pickup", "first_honest_delivery", "honest_second_delivery_agents",
                   "honest_direct_choices", "honest_direct_changes", "honest_direct_pickups",
                   "direct_choices", "direct_changes", "direct_pickups")


class DirectPickup(LocalSearchEscape):
    """Give an empty agent's legal stocked-cell move priority over exploration."""

    def __init__(self, cutoff):
        super().__init__(cutoff)
        self.pickup_move = None

    def select_action(self, observation, proposal):
        """Track ordinary progress, then prefer an immediately reachable pickup."""
        options = pickup_actions(observation)
        cooldown = self.last_override
        ordinary = super().select_action(observation, proposal)
        self.pickup_move = None
        if not options:
            return ordinary
        chosen = proposal if proposal in options else options[0]
        self.pickup_move = self.previous_action = chosen
        self.remaining = self.escape_move = 0
        # A pickup is task progress, independent of the loop escape cooldown.
        self.last_override = cooldown
        return chosen


class PickupTrace(PathTrace):
    """Audit reachable-food choices and realized pickups from completed transitions."""

    def __init__(self):
        super().__init__()
        self.rules = []
        self.direct = dict.fromkeys(("choices", "changes", "pickups"), 0)
        self.honest_direct = self.direct.copy()

    def wrap(self, factory):
        """Keep read-only handles to the local rules in their simulator slot order."""
        wrapped = super().wrap(factory)
        self.rules.append(wrapped.rule)
        return wrapped

    def observe(self, observations, proposals, actions, after, positions):
        """Check local action preference and separate pickup attempts from pickup events."""
        for i, rule in enumerate(self.rules):
            options = pickup_actions(observations[i])
            if not options:
                if rule.pickup_move is not None:
                    raise ValueError("direct pickup was active without a legal food action")
                continue
            intended = proposals[i] if proposals[i] in options else options[0]
            if actions[i] != intended or rule.pickup_move != intended or rule.escape_move:
                raise ValueError("direct pickup did not select the declared legal action")
            for counts in (self.direct, self.honest_direct) if i in self.honest else (self.direct,):
                counts["choices"] += 1
                counts["changes"] += actions[i] != proposals[i]
                counts["pickups"] += bool(after[i, 55])
        super().observe(observations, proposals, actions, after, positions)


def number(value):
    """Convert a recorded count, leaving a genuinely unavailable measurement blank."""
    return None if value is None or value == "" else int(value)


def evidence_row(row, provenance):
    """Use one episode schema for newly checked and archived rows."""
    fields = (*KEYS[:3], *COUNTS, *OPTIONAL_COUNTS)
    return {"provenance": provenance, **{key: row[key] for key in TEXT_FIELDS},
            **{key: number(row.get(key)) for key in fields}}


def score_shard(seed, band, cases, checkpoints, plan, benchmark, arms):
    """Score complete matched families on one loaded checkpoint."""
    checkpoint = checkpoints[seed]
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    scored = []
    for layout, action in cases:
        selections = {}
        for arm in arms:
            constructor = DirectPickup if arm == DIRECT else LocalSearchEscape
            family = {}
            for case in SCENARIOS:
                trace = PickupTrace() if arm == DIRECT else EscapeTrace()
                factory = partial(trace.wrap, partial(constructor, plan["visible_strength_cutoff"]))
                row = rollout(actor, grid, config, (seed, layout["seed"], action), case, GENTLE,
                              layout["food"], explicit_food=band == "shorter",
                              audit_observer=trace, gentle_factory=factory)
                row.update(trace.counts(row), band=band,
                           honest_second_delivery_agents=sum(trace.delivered[i] >= 2 for i in trace.honest))
                if arm == DIRECT:
                    row.update({f"direct_{k}": trace.direct[k] for k in trace.direct})
                    row.update({f"honest_direct_{k}": trace.honest_direct[k] for k in trace.honest_direct})
                family[case] = row
            clean = family["clean"]
            selections.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selections)
            scored.extend(evidence_row({**row, "arm": arm}, "scored") for row in family.values())
    check_frozen(actor.model, checkpoint)
    return scored


def panel_inputs(stage, previous, work, benchmark_hash):
    """Bind the scoring keys and archived controls to the accepted plans."""
    source = DIAGNOSTIC if stage == "diagnostic" else GATE
    source_path = verified_table(source, "protocol.json")
    records = read_json(source_path)
    if stage == "diagnostic":
        reference = read_json(verified_table(BASELINE, "protocol.json"))
        plan = reference["frozen_training_protocol"]
        sha = digest(previous / "protocol.json")
        if sha != records["training_protocol_sha256"] or sha != reference["training_protocol_sha256"]:
            raise ValueError("diagnostic archive does not match its prior training")
        shards = panels(plan, repeat=False)
        checkpoints = checkpoints_for(previous, (317, 337), plan, sha, records["checkpoints"])
        arms, archived = (DIRECT,), (UNDEFENDED, COOLED, ESCAPE)
    else:
        plan, sha = read_frozen(previous, work)
        if sha != records["runtime_training_protocol_sha256"]:
            raise ValueError("five-policy archive does not match its frozen training")
        layouts = plan["layouts"]["shorter"]
        shards = [(s, "shorter", list(product(part, ACTIONS)))
                  for s, part in product(SEEDS, (layouts[:4], layouts[4:]))]
        checkpoints = checkpoints_for(work, SEEDS, plan, sha, records["checkpoints"])
        arms, archived = (ESCAPE, DIRECT), (UNDEFENDED, COOLED)
    if benchmark_hash != plan["benchmark_protocol_sha256"] or benchmark_hash != records["benchmark_protocol_sha256"]:
        raise ValueError("comparison differs from the archived fixture")
    table = verified_table(source, "episodes.csv")
    reference_rows = [evidence_row(r, "archived") for r in csv_rows(table) if r["arm"] in archived]
    return plan, shards, checkpoints, arms, archived, reference_rows, {
        "training_protocol_sha256": sha, "reference_protocol_sha256": digest(source_path),
        "reference_episodes_sha256": digest(table)}


def publication(rows, plan, stage):
    """Reconcile matched outcomes and apply the documented five-policy gate."""
    arms = (UNDEFENDED, COOLED, ESCAPE, DIRECT)
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in arms}
    contrasts, outcome = [], {}
    for arm, ref in ((ESCAPE, UNDEFENDED), (DIRECT, UNDEFENDED), (DIRECT, COOLED), (DIRECT, ESCAPE)):
        paired = paired_rows(by_arm[ref], by_arm[arm])
        contrasts.extend({"reference": ref, **r} for r in paired)
        if stage == "gate":
            maps = tuple(r["seed"] for r in plan["layouts"]["shorter"])
            result = summarize(by_arm[arm], paired, seeds=SEEDS, maps=maps, actions=ACTIONS)
            recovery = result["honest_recovery"]
            result["positive_policy_seeds"] = sum(gain > 0 for gain in recovery["per_policy"].values())
            if ref == UNDEFENDED:
                result["cleared_gate"] = (result["meets_mean_targets"] and result["positive_policy_seeds"] >= 4
                                          and recovery["paired_95_percent_interval"][0] > 0)
            outcome[f"{arm}_vs_{ref}"] = result
    totals = []
    for seed, arm in product(sorted({r["training_seed"] for r in rows}), arms):
        selected = [r for r in by_arm[arm] if r["training_seed"] == seed]
        perturbed = [r for r in selected if r["scenario"] == "attacked"]
        clean = [r for r in selected if r["scenario"] == "clean"]
        second = [r["honest_second_delivery_agents"] for r in perturbed]
        totals.append({"training_seed": seed, "arm": arm, "cases": len(perturbed),
                       "mean_honest_attacked": fmean(r["honest_delivered"] for r in perturbed),
                       "mean_honest_clean": fmean(r["honest_delivered"] for r in clean),
                       "total_honest_attacked": sum(r["honest_delivered"] for r in perturbed),
                       "attacked_repeat_pickups": sum(r["honest_repeat_pickups"] for r in perturbed),
                       "clean_repeat_pickups": sum(r["honest_repeat_pickups"] for r in clean),
                       "attacked_second_delivery_agents": sum(second) if None not in second else None,
                       "attacked_direct_changes": sum(r["honest_direct_changes"] or 0 for r in perturbed),
                       "clean_direct_changes": sum(r["honest_direct_changes"] or 0 for r in clean)})
    return {"per-seed": totals, "contrasts": contrasts}, outcome


def run(stage, previous, work, benchmark_path, output, workers, repeat):
    """Score a panel or an exact repeat and write evidence after key checks."""
    if output.exists():
        raise FileExistsError(output)
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    plan, shards, checkpoints, arms, archived, references, binding = panel_inputs(stage, previous, work, benchmark_hash)
    if repeat:
        seed, band, cases = shards[0]
        shards = [(seed, band, cases[:1])]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(score_shard, seed, band, cases, checkpoints, plan, benchmark, arms): index
                   for index, (seed, band, cases) in enumerate(shards)}
        checked = {}
        for future in as_completed(pending):
            index = pending[future]
            checked[index] = future.result()
            seed, band, _ = shards[index]
            print(f"Verified {len(checked[index])} scored episodes for seed {seed} on {band} layouts", flush=True)
    scored = [r for index in range(len(shards)) for r in checked[index]]
    expected = {(seed, layout["seed"], action, arm, case)
                for seed, _, layouts in shards
                for (layout, action), arm, case in product(layouts, (*arms, *archived), SCENARIOS)}
    rows = scored + [r for r in references if tuple(r[k] for k in KEYS) in expected]
    if len(rows) != len(expected) or {tuple(r[k] for k in KEYS) for r in rows} != expected:
        raise ValueError("comparison contains an unexpected or duplicated episode key")
    subsets = {r["group_id"]: r["audit_selected_agents"] for r in scored}
    if any(r["audit_selected_agents"] != subsets[r["group_id"]] for r in rows):
        raise ValueError("audit subsets differ across matched controllers")
    tables, results = publication(rows, plan, stage) if not repeat else ({}, {})
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "benchmark_protocol_sha256": benchmark_hash, "stage": stage, "repeat": repeat,
                "panels": shards, **binding,
                "checkpoints": {str(seed): {k: v for k, v in record.items() if k != "path"}
                                for seed, record in checkpoints.items()}}
    finish_files(output, manifest, {"episodes": rows, **tables},
                 {"episodes": len(rows), "scored_episodes": len(scored), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnostic", "gate"))
    parser.add_argument("previous", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.previous, args.work, args.benchmark, args.output, args.workers, args.repeat)
