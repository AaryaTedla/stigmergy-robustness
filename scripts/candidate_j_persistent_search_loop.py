"""Test one stricter local search-loop trigger on clean-qualified Candidate J PPO.

Run with PYTHONPATH=src:scripts and the pinned CPU stack. The runner compares
three controllers on both development layout bands and the unchanged fixed
simulator profile. A longer revisit requirement applies only before each
agent's own first pickup. Controller inputs stay local. Episode summaries,
paired contrasts and frozen source fingerprints constitute the output.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing
from pathlib import Path

import numpy as np

from candidate_j_confirmation import ROOT, check_frozen, crossed_interval, digest, read_json
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_mixed_curriculum import CONFIRM, verified
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import (
    GENTLE, MAX_CLEAN_COST, MIN_RECOVERY, PATIENCE, REVISIT_THRESHOLD, UNDEFENDED,
    GentleTimeout, csv_rows, paired_rows, rollout, summarize, verify_family,
)
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0038-candidate-j-persistent-search-loop.md"
STRICT = "persistent_search_loop"
ARMS = (UNDEFENDED, GENTLE, STRICT)
SEEDS = tuple(job[0] for job in CONFIRM if job[2] == "full")


class PersistentSearchLoop(GentleTimeout):
    """Require two persistent revisit blocks before the first own pickup.

    Each block contains eight completed decisions and must include at
    least three successful moves returning to a recently visited cell.
    The parent rule's eight-decision recent position store and all
    other action selection and cooldown behavior remain in use.
    """

    def __init__(self):
        super().__init__()
        self.revisits = deque(maxlen=PATIENCE * 2)
        self.has_picked_up = False

    def select_action(self, observation, proposed_action):
        """Track the first observed pickup, then reuse the existing local rule."""
        self.has_picked_up |= bool(observation[55])
        return super().select_action(observation, proposed_action)

    def has_recent_loop(self):
        """Check both initial-search windows or the usual one for subsequent trips."""
        history = list(self.revisits)
        recent = sum(history[-PATIENCE:]) >= REVISIT_THRESHOLD
        if self.has_picked_up:
            return recent
        return len(history) == 2 * PATIENCE and recent and sum(history[:PATIENCE]) >= REVISIT_THRESHOLD


def verified_table(folder, name):
    """Return a committed table only after comparing its published SHA-256."""
    path = folder / name
    checksums = dict(line.split("  ", 1)[::-1] for line in (folder / "checksums.sha256").read_text().splitlines())
    if checksums[name] != digest(path):
        raise ValueError(f"result table changed: {path}")
    return path


def worker(seed, band, plan, benchmark, checkpoint, confirmed):
    """Score one seed and one band with identical map, scenario and action keys."""
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    rows = []
    for layout, action in product(plan["layouts"][band], plan["actions"][band][:3]):
        key = (seed, layout["seed"], action)
        selected = {}
        for arm in ARMS:
            before_rename = GENTLE if arm == STRICT else arm
            factory = PersistentSearchLoop if arm == STRICT else GentleTimeout
            family = {scenario: rollout(actor, grid, config, key, scenario, before_rename, layout["food"],
                                       explicit_food=band == "shorter", gentle_factory=factory)
                      for scenario in SCENARIOS}
            clean = family["clean"]
            selected.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selected)
            if arm == UNDEFENDED:
                previous = confirmed[key]
                if (clean["total_delivered"], clean["steps"]) != (int(previous["deliveries"]), int(previous["steps"])):
                    raise ValueError(f"undefended clean replay disagrees with Decision 0037 for {key}")
            rows.extend({**r, "arm": arm, "band": band} for r in family.values())
    check_frozen(actor.model, checkpoint)
    return rows


def analyze(rows, plan):
    """Compute signed arm comparisons and balanced crossed bootstrap intervals."""
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    baseline = by_arm[UNDEFENDED]
    lookup = {(r["group_id"], r["scenario"]): r for r in baseline}
    maps = {r["seed"]: band for band, layouts in plan["layouts"].items() for r in layouts}
    slots = {band: {action: index for index, action in enumerate(actions[:3])}
             for band, actions in plan["actions"].items()}
    comparisons = ((UNDEFENDED, GENTLE), (UNDEFENDED, STRICT), (GENTLE, STRICT))
    results, contrasts = {}, []
    for reference, arm in comparisons:
        pairs = paired_rows(by_arm[reference], by_arm[arm])
        name = f"{arm}_vs_{reference}"
        normalized = [dict(r, action_seed=slots[maps[r["map_seed"]]][r["action_seed"]]) for r in pairs]
        results[name] = summarize(by_arm[arm], normalized, seeds=SEEDS, maps=tuple(maps), actions=(0, 1, 2))
        for band in plan["layouts"]:
            subset_maps = tuple(m for m in maps if maps[m] == band)
            results[name][band] = summarize(
                [r for r in by_arm[arm] if r["band"] == band],
                [r for r in normalized if r["map_seed"] in subset_maps],
                seeds=SEEDS, maps=subset_maps, actions=(0, 1, 2))
        result = results[name]
        means = result["honest_recovery"]["per_policy"]
        result["positive_policy_seeds"] = sum(value > 0 for value in means.values())
        result["cleared_gate"] = (
            result["meets_mean_targets"] and result["positive_policy_seeds"] >= 4
            and result["honest_recovery"]["paired_95_percent_interval"][0] > 0
        )
        contrasts.extend({"comparison": name, "band": maps[r["map_seed"]], **r} for r in pairs)
    loss = np.array([lookup[row["group_id"], "injection_disabled"]["honest_delivered"]
                     - lookup[row["group_id"], "attacked"]["honest_delivered"]
                     for row in baseline if row["scenario"] == "clean"]).reshape(len(SEEDS), len(maps), 3)
    summary = {"episodes": len(rows), "families": loss.size, "comparisons": results,
               "undefended_honest_loss": {"mean": float(loss.mean()), "paired_95_percent_interval": crossed_interval(loss)},
               "minimum_recovery": MIN_RECOVERY, "maximum_clean_cost": MAX_CLEAN_COST}
    return contrasts, summary


def run(work, clean, benchmark_path, output, workers, repeat_shard):
    """Bind clean confirmation and checkpoint evidence, then score the declared cases."""
    if output.exists() and repeat_shard is None:
        raise FileExistsError(output)
    protocol_path = work / "protocol.json"
    plan, protocol_hash = read_json(protocol_path), digest(protocol_path)
    confirmation = read_json(verified_table(clean, "protocol.json"))
    if (confirmation["training_protocol_sha256"] != protocol_hash
            or not read_json(verified_table(clean, "summary.json"))["cleared_gate"]):
        raise ValueError("requires a passing clean confirmation on the frozen mixed policy panel")
    base_rows = csv_rows(verified_table(clean, "episodes.csv"))
    confirmed = {(int(row["training_seed"]), int(row["map_seed"]), int(row["action_seed"])): row
                 for row in base_rows if row["mode"] == "full"}
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    checkpoints = {}
    for seed in SEEDS:
        job = (seed, "mixed", "full")
        folder, trained = verified(work, job, plan, protocol_hash)
        record = trained["snapshots"]["final"]
        if record != confirmation["checkpoints"][f"seed-{seed}_mixed_full"]["snapshots"]["final"]:
            raise ValueError(f"checkpoint for seed {seed} drifted after clean confirmation")
        checkpoints[seed] = {"path": str(folder / "final.zip"), **record}
    if repeat_shard is not None:
        seed, band = repeat_shard
        expected = [row for row in csv_rows(verified_table(output, "episodes.csv"))
                    if row["training_seed"] == str(seed) and row["band"] == band]
        actual = worker(seed, band, plan, benchmark, checkpoints[seed], confirmed)
        serial = [{k: "" if v is None else str(v) for k, v in row.items()} for row in actual]
        if expected != serial:
            raise ValueError("repeat shard differs from the published run")
        print(f"Reproduced {len(actual)} episodes for seed {seed} on the {band} panel", flush=True)
        return

    jobs = tuple(product(SEEDS, plan["layouts"]))
    checked = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(worker, seed, band, plan, benchmark, checkpoints[seed], confirmed):
                   (seed, band) for seed, band in jobs}
        for future in as_completed(pending):
            seed, band = pending[future]
            checked[seed, band] = future.result()
            print(f"Verified seed {seed} on {band} layouts ({len(checked[seed, band])} episodes)", flush=True)
    episodes = [row for job in jobs for row in checked[job]]
    counts = Counter((r["arm"], r["scenario"]) for r in episodes)
    expected = Counter({(arm, scenario): 195 for arm, scenario in product(ARMS, SCENARIOS)})
    if counts != expected:
        raise ValueError("missing matched development scenarios")
    pairs, summary = analyze(episodes, plan)
    source = Path(__file__).resolve()
    protocol = {"decision_sha256": digest(DECISION), "runner_sha256": digest(source),
                "rollout_sha256": digest(source.with_name("candidate_j_timeout_recovery.py")),
                "benchmark_protocol_sha256": benchmark_hash,
                "clean_confirmation_checksums_sha256": digest(clean / "checksums.sha256"),
                "training_protocol_sha256": protocol_hash,
                "checkpoints": {str(seed): {k: v for k, v in checkpoints[seed].items() if k != "path"} for seed in SEEDS},
                "initial_search_windows": 2, "revisits_per_window": REVISIT_THRESHOLD, "window_decisions": PATIENCE}
    finish_files(output, protocol, {"episodes": episodes, "contrasts": pairs}, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("clean", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--repeat-seed", type=int, choices=SEEDS)
    parser.add_argument("--repeat-band", choices=("distant", "shorter"), default="distant")
    args = parser.parse_args()
    replay = (args.repeat_seed, args.repeat_band) if args.repeat_seed is not None else None
    run(args.work, args.clean, args.benchmark, args.output, args.workers, replay)
