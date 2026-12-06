"""Compare phase-specific local PPO timeout rules on the fixed development panel.

Use the pinned CPU stack with PYTHONPATH=src:scripts. The inputs are the
mixed-curriculum work directory, frozen benchmark work and a fresh report
directory. Three new arms share the original stricter timeout's local
history and action selection. They differ only in eligibility by own
retrieval phase or the frozen local strength alarm. Evaluation uses the
existing simulator scenario and publishes episode and contrast summaries.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
import math
import multiprocessing
from pathlib import Path

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_mixed_curriculum import verified
from candidate_j_persistent_search_loop import SEEDS, STRICT, PersistentSearchLoop, verified_table
from candidate_j_pilot_detectors import FOOD
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, paired_rows, rollout, summarize, verify_family
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0040-candidate-j-timeout-phase-and-alarm-calibration.md"
PRIOR = ROOT / "output/review2/candidate-j-persistent-search-loop"
ALARM_REPORT = ROOT / "output/review2/candidate-j-aligned-detector"
INITIAL, AFTER_DELIVERY, ALARMED = "initial_search_only", "after_delivery_only", "alarm_and_strict"
NEW_ARMS = (INITIAL, AFTER_DELIVERY, ALARMED)


class PhaseTimeout(PersistentSearchLoop):
    """Use the same local intervention with exactly one added eligibility rule."""

    def __init__(self, phase, strength_cutoff):
        super().__init__()
        self.phase = phase
        self.strength_cutoff = strength_cutoff
        self.has_delivered = False
        self.alarm = False

    def select_action(self, observation, proposed_action):
        """Track own delivery and the current local strength alarm."""
        self.has_delivered |= bool(observation[56])
        if self.phase == ALARMED:
            self.alarm = observation[FOOD].max() >= self.strength_cutoff
        return super().select_action(observation, proposed_action)

    def has_recent_loop(self):
        """Check the phase gate and the original revisit requirement."""
        if self.phase == INITIAL:
            eligible = not self.has_picked_up
        elif self.phase == AFTER_DELIVERY:
            eligible = self.has_delivered
        else:
            eligible = self.alarm
        return eligible and super().has_recent_loop()


def visible_strength_cutoff(model):
    """Invert the frozen monotone logistic score to its visible food maximum."""
    intercept, positive_slope = model["weights"]
    if positive_slope <= 0:
        raise ValueError("expected the frozen detector to increase with visible strength")
    threshold = model["threshold"]
    return float(model["mean"][0] + model["scale"][0] *
                 (math.log(threshold / (1 - threshold)) - intercept) / positive_slope)


def run_band(seed, band, plan, benchmark, checkpoint, refs, cutoff):
    """Run all fixed scenario keys for one policy and layout band."""
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    rows = []
    for layout, action in product(plan["layouts"][band], plan["actions"][band][:3]):
        key = (seed, layout["seed"], action)
        group = f"policy-{seed}_map-{layout['seed']}_action-{action}"
        selection = {group: refs[group, UNDEFENDED, "clean"]["audit_selected_agents"]}
        for arm in NEW_ARMS:
            factory = partial(PhaseTimeout, arm, cutoff)
            family = {scenario: rollout(actor, grid, config, key, scenario, GENTLE, layout["food"],
                                       explicit_food=band == "shorter", gentle_factory=factory)
                      for scenario in SCENARIOS}
            verify_family(family, None, selection)
            rows.extend({**r, "arm": arm, "band": band} for r in family.values())
    check_frozen(actor.model, checkpoint)
    return rows


def analyze(new, references, plan):
    """Compute paired effects and the frozen recovery gate against both references."""
    lookup = {name: [r for r in new if r["arm"] == name] for name in NEW_ARMS}
    for arm in (UNDEFENDED, STRICT):
        lookup[arm] = [r for r in references if r["arm"] == arm]
    maps = {r["seed"]: band for band, layouts in plan["layouts"].items() for r in layouts}
    slots = {band: {action: index for index, action in enumerate(actions[:3])}
             for band, actions in plan["actions"].items()}
    results, contrasts = {}, []
    for arm, reference in product(NEW_ARMS, (UNDEFENDED, STRICT)):
        name = f"{arm}_vs_{reference}"
        pairs = paired_rows(lookup[reference], lookup[arm])
        normalized = [dict(r, action_seed=slots[maps[r["map_seed"]]][r["action_seed"]]) for r in pairs]
        result = summarize(lookup[arm], normalized, seeds=SEEDS, maps=tuple(maps), actions=(0, 1, 2))
        for band in plan["layouts"]:
            subset_maps = tuple(m for m in maps if maps[m] == band)
            result[band] = summarize([r for r in lookup[arm] if r["band"] == band],
                                     [r for r in normalized if r["map_seed"] in subset_maps],
                                     seeds=SEEDS, maps=subset_maps, actions=(0, 1, 2))
        result["positive_policy_seeds"] = sum(v > 0 for v in result["honest_recovery"]["per_policy"].values())
        result["cleared_gate"] = (result["meets_mean_targets"] and result["positive_policy_seeds"] >= 4
                                  and result["honest_recovery"]["paired_95_percent_interval"][0] > 0)
        result["attacked_with_first_honest_pickup"] = sum(r["scenario"] == "attacked"
                                                        and r["first_honest_pickup"] is not None for r in lookup[arm])
        results[name] = result
        contrasts.extend({"comparison": name, "band": maps[r["map_seed"]], **r} for r in pairs)
    return contrasts, results


def run(work, benchmark_path, output, workers, repeat):
    """Verify archive and checkpoint fingerprints and run or reproduce the new arms."""
    if output.exists() and repeat is None:
        raise FileExistsError(output)
    protocol_path = work / "protocol.json"
    plan, protocol_hash = read_json(protocol_path), digest(protocol_path)
    prior = read_json(verified_table(PRIOR, "protocol.json"))
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    if (prior["training_protocol_sha256"] != protocol_hash
            or prior["benchmark_protocol_sha256"] != benchmark_hash):
        raise ValueError("frozen paths differ from Decision 0038")
    references = csv_rows(verified_table(PRIOR, "episodes.csv"))
    numeric = ("training_seed", "map_seed", "action_seed", "honest_delivered", "total_delivered",
               "honest_decisions", "honest_overrides", "honest_carrying_overrides")
    references = [{**r, **{k: int(r[k]) for k in numeric}} for r in references]
    refs = {(r["group_id"], r["arm"], r["scenario"]): r for r in references}
    checkpoints = {}
    for seed in SEEDS:
        folder, trained = verified(work, (seed, "mixed", "full"), plan, protocol_hash)
        state = trained["snapshots"]["final"]
        if state != prior["checkpoints"][str(seed)]:
            raise ValueError("timeout phase comparison changed a policy checkpoint")
        checkpoints[seed] = {"path": str(folder / "final.zip"), **state}
    alarm_path = verified_table(ALARM_REPORT, "frozen-models.json")
    cutoff = visible_strength_cutoff(read_json(alarm_path)["strength"])
    if repeat is not None:
        seed, band = repeat
        previous = [r for r in csv_rows(verified_table(output, "episodes.csv"))
                    if r["training_seed"] == str(seed) and r["band"] == band]
        current = run_band(seed, band, plan, benchmark, checkpoints[seed], refs, cutoff)
        serial = [{k: "" if v is None else str(v) for k, v in row.items()} for row in current]
        if previous != serial:
            raise ValueError("repeat execution differs from published result")
        print(f"Reproduced {len(current)} phase episodes for seed {seed}, {band}", flush=True)
        return
    specs = tuple(product(SEEDS, plan["layouts"]))
    finished = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(run_band, seed, band, plan, benchmark, checkpoints[seed], refs, cutoff): (seed, band)
                for seed, band in specs}
        for future in as_completed(jobs):
            seed, band = jobs[future]
            finished[seed, band] = future.result()
            print(f"Verified phase trajectories for seed {seed}, {band} layouts", flush=True)
    rows = [row for spec in specs for row in finished[spec]]
    expected = Counter({(arm, scenario): 195 for arm, scenario in product(NEW_ARMS, SCENARIOS)})
    if Counter((r["arm"], r["scenario"]) for r in rows) != expected:
        raise ValueError("incorrect matched episode counts")
    contrasts, results = analyze(rows, references, plan)
    source = Path(__file__).resolve()
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(source),
                "rollout_sha256": digest(source.with_name("candidate_j_timeout_recovery.py")),
                "training_protocol_sha256": protocol_hash, "benchmark_protocol_sha256": benchmark_hash,
                "reference_checksums_sha256": digest(PRIOR / "checksums.sha256"),
                "strength_model_sha256": digest(alarm_path), "visible_strength_cutoff": cutoff,
                "checkpoints": prior["checkpoints"]}
    finish_files(output, manifest, {"episodes": rows, "contrasts": contrasts},
                 {"episodes": len(rows), "families": 195, "comparisons": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--repeat-seed", type=int, choices=SEEDS)
    parser.add_argument("--repeat-band", choices=("distant", "shorter"), default="distant")
    args = parser.parse_args()
    rerun = (args.repeat_seed, args.repeat_band) if args.repeat_seed is not None else None
    run(args.work, args.benchmark, args.output, args.workers, rerun)
