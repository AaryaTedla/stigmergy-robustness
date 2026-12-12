"""Test the Decision 0051 post-delivery handoff in Candidate J.

Run with PYTHONPATH=src:scripts and the same work, benchmark and fresh
output arguments as candidate_j_repeat_trip_audit.py. Only the new arm
needs scoring. Every comparison uses an exact Decision 0049 family.
The agent sees the same 58 local inputs and keeps a per-episode delivery
flag. Role, map and intervention checks are confined to offline scoring.
Output includes per-episode counts, signed contrasts in food units and
paired uncertainty estimates. This is a development ablation on reused
maps and policies. It produces no detector data.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

from candidate_j_confirmation import ROOT, check_frozen, digest
from candidate_j_curriculum_benchmark import SCENARIOS
from candidate_j_direct_pickup import DIRECT, DirectPickup, PickupTrace, evidence_row
from candidate_j_pickup_confirmation import ARMS
from candidate_j_pickup_confirmation_training import ACTIONS, SEEDS
from candidate_j_repeat_trip_audit import SOURCE, episode, inputs, validate_keys
from candidate_j_timeout_confirmation import finish_files, predictor
from candidate_j_timeout_recovery import UNDEFENDED, paired_rows, summarize, verify_family

HANDOFF = "progress_handoff"
DECISION = ROOT / "docs/decisions/0051-candidate-j-progress-handoff.md"


class ProgressHandoff(DirectPickup):
    """After this agent first delivers, let PPO search and retain legal pickups."""

    def has_recent_loop(self):
        """The parent has already consumed the current own-delivery observation."""
        return not self.has_delivered and super().has_recent_loop()


def score(job):
    """Check all scenarios against the original role assignment and frozen PPO."""
    seed, cases, plan, fixture, checkpoint, selections = job
    actor = predictor(checkpoint)
    rows = []
    for layout, action in cases:
        family = {}
        for case in SCENARIOS:
            trace = PickupTrace()
            key = (seed, layout["seed"], action)
            row = episode(actor, plan, fixture, key, layout, case, ProgressHandoff, trace)
            # Include every agent in this check, even those excluded from honest totals.
            if any(e["prior_delivery"] and not e["override_cell_has_food"] for e in trace.events):
                raise ValueError("post-delivery override without stocked food")
            family[case] = row
            rows.append(evidence_row({**row, "arm": HANDOFF}, "scored"))
        verify_family(family, None, selections)
    check_frozen(actor.model, checkpoint)
    print(f"Verified {len(rows)} episodes for {seed} from {cases[0][0]['seed']}", flush=True)
    return rows


def compare(rows, controls, maps):
    """Calculate paired changes, preserving all seeds and a separate sensitivity view."""
    contrasts, results, policies = [], {}, []
    for ref in ARMS:
        base = [r for r in controls if r["arm"] == ref]
        pairs = paired_rows(base, rows)
        old, new = [{r["group_id"]: r for r in panel if r["scenario"] == "attacked"} for panel in (base, rows)]
        for pair in pairs:
            g = pair["group_id"]
            contrasts.append({"reference": ref, **pair, **{field + "_change": new[g][field] - old[g][field]
                             for field in ("honest_repeat_pickups", "honest_second_delivery_agents")}})
        result = summarize(rows, pairs, seeds=SEEDS, maps=maps, actions=ACTIONS)
        recovery = result["honest_recovery"]
        count = sum(x > 0 for x in recovery["per_policy"].values())
        positive = recovery["paired_95_percent_interval"][0] > 0
        result["positive_seeds"] = count
        if ref == UNDEFENDED:
            result["passed_screen"] = result["meets_mean_targets"] and count >= 4 and positive
        else:
            result["added_recovery_supported"] = positive
        other = [s for s in SEEDS if s != 427]
        result["recovery_excluding_427"] = summarize(
            [r for r in rows if r["training_seed"] in other], [p for p in pairs if p["training_seed"] in other],
            seeds=other, maps=maps, actions=ACTIONS)["honest_recovery"]
        results[ref] = result
    for seed, arm in product(SEEDS, (*ARMS, HANDOFF)):
        panel = [r for r in (rows if arm == HANDOFF else controls) if r["training_seed"] == seed and r["arm"] == arm]
        test, clean = [[r for r in panel if r["scenario"] == case] for case in ("attacked", "clean")]
        policies.append(dict(training_seed=seed, arm=arm, cases=len(test),
                             mean_clean=fmean(r["honest_delivered"] for r in clean),
                             mean_perturbed=fmean(r["honest_delivered"] for r in test),
                             cases_with_pickup=sum(r["honest_pickups"] > 0 for r in test),
                             **{k: sum(r[k] for r in test) for k in ("honest_delivered", "honest_pickups",
                                "honest_repeat_pickups", "honest_second_delivery_agents", "honest_overrides")}))
    return {"contrasts": contrasts, "per-seed": policies}, results


def run(work, benchmark, output, workers, repeat):
    """Use fixed jobs in deterministic result order. A repeat scores one family per seed."""
    if output.exists():
        raise FileExistsError(output)
    plan, fixture, weights, controls = inputs(work, benchmark, SEEDS)
    selections = {r["group_id"]: r["audit_selected_agents"] for r in controls if r["arm"] == DIRECT}
    if any(r["audit_selected_agents"] != selections[r["group_id"]] for r in controls):
        raise ValueError("archived controllers disagree on audit subset")
    layouts = plan["layouts"]["shorter"]
    cases = list(product(layouts, ACTIONS))
    parts = [cases[:1]] if repeat else [cases[i:i + 6] for i in range(0, len(cases), 6)]
    jobs = [(s, part, plan, fixture, weights[s], selections) for s, part in product(SEEDS, parts)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = [r for block in pool.map(score, jobs) for r in block]
    if repeat:
        expected = {(s, layouts[0]["seed"], ACTIONS[0], HANDOFF, c) for s, c in product(SEEDS, SCENARIOS)}
        if len(rows) != len(expected) or {(r["training_seed"], r["map_seed"], r["action_seed"], r["arm"],
                                          r["scenario"]) for r in rows} != expected:
            raise ValueError("repeat keys changed")
        tables, results = {}, {}
    else:
        validate_keys(rows, SEEDS, layouts, (HANDOFF,))
        tables, results = compare(rows, controls, tuple(m["seed"] for m in layouts))
    protocol = {"decision": digest(DECISION), "runner": digest(Path(__file__)),
                "replay_runner": digest(Path(__file__).with_name("candidate_j_repeat_trip_audit.py")),
                "source_protocol": digest(SOURCE / "protocol.json"), "source_episodes": digest(SOURCE / "episodes.csv"),
                "repeat": repeat, "seeds": SEEDS, "layouts": layouts[:1] if repeat else layouts,
                "actions": ACTIONS[:1] if repeat else ACTIONS, "arm": HANDOFF}
    finish_files(output, protocol, {"episodes": rows, **tables}, {"verified": len(rows), "vs": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "benchmark", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.work, args.benchmark, args.output, args.workers, args.repeat)
