"""Trace Candidate J search failure and timeout transfer without policy changes.

Run with PYTHONPATH=src:scripts and the pinned CPU stack. Supply the
original curriculum and benchmark work directories, the confirmation
training directory and a fresh output directory. Decision 0035 fixes
the replay keys. Measure local food sighting and action use before an
agent's first pickup and reconcile resulting honest deliveries. The
observer runs after each transition. Its world-relative measurements
are audit data and never affect the PPO or timeout. Publish aggregates,
not step logs, model inputs or exposure labels.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np

from candidate_j_confirmation import ROOT, check_frozen, digest
from candidate_j_curriculum import ARCHIVE, verified_checkpoint
from candidate_j_curriculum_benchmark import load_protocol
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_confirmation_training import ACTIONS, JOBS, read_frozen
from candidate_j_timeout_recovery import (
    ACTIONS as OLD_ACTIONS, GENTLE, MAPS as OLD_MAPS, UNDEFENDED, csv_rows, rollout,
)
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0035-candidate-j-timeout-failure-audit.md"
CONFIRMATION = ARCHIVE / "candidate-j-timeout-confirmation"
PILOT = ARCHIVE / "candidate-j-timeout-recovery"
SPECS = tuple(product((207, 217, 157), ("original", "shorter")))
ACTION_NAMES = ("stay", "north", "east", "south", "west")


class SearchAudit:
    """Count when the team sees food, moves and progresses in a single episode.

    A sighting means at least one still-stocked food cell is present in an
    agent's current 3×3 crop. Reversal means returning to the last cell
    after two consecutive non-stationary moves. Pre-pickup statistics
    stop separately for each agent after its first pickup flag.
    """

    def start(self, positions, honest, food):
        """Initialize the observer from the declared starting cells and audit subset."""
        self.positions, self.older_positions = positions, None
        self.honest = np.asarray(honest)
        self.food = np.asarray(food)
        self.visited = [{tuple(p)} for p in positions.tolist()]
        self.has_pickup = np.zeros(len(positions), dtype=bool)
        self.has_sighting = self.has_pickup.copy()
        self.proposals = np.zeros(len(ACTION_NAMES), dtype=np.int64)
        self.pickups = 0
        self.team_pickups = 0
        self.search_decisions = self.search_nest_decisions = self.search_moves = self.search_reversals = 0
        self.first_sighting = self.first_override = None
        self.honest_search_overrides = 0
        self.minimum_distance = self.distance(positions)
        self.steps = 0

    def distance(self, positions):
        """Return the closest Manhattan distance to an original food cell."""
        return int(np.abs(positions[:, None] - self.food[None, :]).sum(axis=-1).min())

    def observe(self, observations, proposals, actions, after, positions):
        """Observe completed transitions while keeping pre-action and outcome timing distinct."""
        visible = observations[:, :54:6].any(axis=1)
        self.has_sighting |= visible
        if self.first_sighting is None and visible[self.honest].any():
            self.first_sighting = self.steps
        searching = ~self.has_pickup
        self.proposals += np.bincount(np.asarray(proposals)[searching], minlength=len(ACTION_NAMES))
        self.search_decisions += int(searching.sum())
        self.search_nest_decisions += int((searching & (self.positions < 2).all(axis=1)).sum())
        moved = (positions != self.positions).any(axis=1)
        self.search_moves += int((moved & searching).sum())
        if self.older_positions is not None:
            reversal = moved & (positions == self.older_positions).all(axis=1)
            self.search_reversals += int((searching & reversal).sum())
        changed = np.asarray(proposals) != np.asarray(actions)
        self.honest_search_overrides += int((changed & searching)[self.honest].sum())
        if self.first_override is None and changed.any():
            self.first_override = self.steps
        pickups = after[:, 55].astype(bool)
        self.team_pickups += int(pickups.sum())
        self.pickups += int(pickups[self.honest].sum())
        self.has_pickup |= pickups
        self.minimum_distance = min(self.minimum_distance, self.distance(positions))
        for visited, p in zip(self.visited, positions.tolist(), strict=True):
            visited.add(tuple(p))
        self.older_positions, self.positions = self.positions, positions.copy()
        self.steps += 1

    def results(self):
        """Export one episode's search statistics in decision and food-unit counts."""
        return {"team_agents_saw_food": int(self.has_sighting.sum()),
                "honest_agents_saw_food": int(self.has_sighting[self.honest].sum()),
                "first_honest_sighting": self.first_sighting, "first_override": self.first_override,
                "mean_team_cells_visited": fmean(map(len, self.visited)), "minimum_distance_to_food": self.minimum_distance,
                "pre_first_pickup_agent_decisions": self.search_decisions,
                "pre_first_pickup_nest_decisions": self.search_nest_decisions,
                "pre_first_pickup_moves": self.search_moves, "pre_first_pickup_reversals": self.search_reversals,
                "honest_pre_first_pickup_overrides": self.honest_search_overrides,
                "honest_pickups": self.pickups, "team_pickups": self.team_pickups,
                **{f"pre_first_pickup_proposed_{name}": int(self.proposals[i])
                   for i, name in enumerate(ACTION_NAMES)}}


def verified_rows(folder, name):
    """Read one committed reference table only if it matches its evidence checksum."""
    expected = dict(entry.split("  ", 1)[::-1] for entry in (folder / "checksums.sha256").read_text().splitlines())
    path = folder / name
    if digest(path) != expected[name]:
        raise ValueError(f"reference evidence changed for {path}")
    return csv_rows(path)


def references():
    """Index the previously scored keys from both panels, including seed 157 clean."""
    rows = verified_rows(PILOT, "episodes.csv") + verified_rows(CONFIRMATION / "confirmation", "episodes.csv")
    indexed = {(r["group_id"], r["arm"], r["scenario"]): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("published references contain duplicate keys")
    for r in verified_rows(CONFIRMATION / "audit", "clean-pairs.csv"):
        if r["panel"] != "fresh":
            continue
        for arm, prefix in ((UNDEFENDED, "undefended"), (GENTLE, "gentle")):
            key = (r["group_id"], arm, "clean")
            if key in indexed:
                raise ValueError("seed 157 clean audit duplicates a published key")
            indexed[key] = {name: r[f"{prefix}_{name}"] for name in
                            ("steps", "total_delivered", "honest_delivered", "local_sha256")}
    return indexed


def score_panel(spec, checkpoint, benchmark, confirmation, published):
    """Run both unchanged controllers for a policy on a complete fixed panel."""
    seed, panel = spec
    actor = predictor(checkpoint)
    grid, config = GridConfig(**benchmark["grid"]), scenario_config(benchmark)
    cases = benchmark["layouts"] if panel == "original" else confirmation["layouts"]
    actions = OLD_ACTIONS if panel == "original" else ACTIONS
    scenarios = ("clean",) if seed == 207 else ("clean", "attacked")
    rows = []
    for layout, action, scenario in product(cases, actions, scenarios):
        key = (seed, layout["seed"], action)
        recorded = []
        for arm in (UNDEFENDED, GENTLE):
            audit = SearchAudit()
            result = rollout(actor, grid, config, key, scenario, arm, layout["food"],
                             explicit_food=panel == "shorter", audit_observer=audit)
            if (audit.steps != result["steps"]
                    or audit.pickups - result["unfinished_honest_trips"] != result["honest_delivered"]):
                raise ValueError("search diagnosis disagrees with delivered and unfinished accounting")
            if audit.search_decisions != int(audit.proposals.sum()):
                raise ValueError("search audit lost pre-pickup action proposals")
            reference = published.get((result["group_id"], arm, scenario))
            if reference is not None and any(str(result[k]) != reference[k] for k in
                    ("steps", "total_delivered", "honest_delivered", "local_sha256")):
                raise ValueError(f"published trace mismatch for {result['group_id']}/{arm}/{scenario}")
            recorded.append(result["audit_selected_agents"])
            rows.append({"panel": panel, **result, "published_trace_verified": reference is not None, **audit.results()})
        if recorded[0] != recorded[1]:
            raise ValueError("paired audit subset differs")
    check_frozen(actor.model, checkpoint)
    return rows


def read_training(training, plan, protocol_hash):
    """Summarize each frozen curriculum phase and resolve its verified checkpoint."""
    rows, fresh = [], {}
    for job in JOBS:
        path, verified = verified_checkpoint(training, job, plan, protocol_hash)
        seed = job[0]
        fresh[seed] = {"path": str(path), **{k: verified[k] for k in ("file_sha256", "parameter_sha256")}}
        for phase, transitions in verified["stage_transitions"].items():
            episodes = [r for r in verified["episode_records"] if r["phase"] == phase]
            rows.append({"training_seed": seed, "phase": phase, "transitions": transitions,
                         "completed_episodes": len(episodes), "episodes_with_pickup": sum(r["pickups"] > 0 for r in episodes),
                         "episodes_with_delivery": sum(r["delivered"] > 0 for r in episodes),
                         "mean_deliveries": fmean(r["delivered"] for r in episodes),
                         "training_record_sha256": digest(path.with_name("training.json"))})
    return rows, fresh


def build_results(episodes):
    """Reconcile paired pickup changes and summarize the fixed panel by policy and scenario."""
    by_key = {(r["group_id"], r["scenario"], r["arm"]): r for r in episodes}
    if len(by_key) != len(episodes):
        raise ValueError("duplicate recorded episode key")
    pairs, panels = [], []
    for base in episodes:
        if base["arm"] != UNDEFENDED:
            continue
        defense = by_key[base["group_id"], base["scenario"], GENTLE]
        gain = defense["honest_delivered"] - base["honest_delivered"]
        pick_delta = defense["honest_pickups"] - base["honest_pickups"]
        unfinished_delta = defense["unfinished_honest_trips"] - base["unfinished_honest_trips"]
        if gain != pick_delta - unfinished_delta:
            raise ValueError("delivery gain disagrees with pickup and unfinished-trip difference")
        fields = ("honest_delivered", "first_honest_sighting", "first_honest_pickup",
                  "mean_honest_completed_trip_steps", "honest_agents_saw_food")
        pairs.append({**{k: base[k] for k in ("group_id", "training_seed", "map_seed", "action_seed", "panel", "scenario")},
                      "honest_delivery_change": gain, "honest_pickup_change": pick_delta,
                      "unfinished_honest_trip_change": unfinished_delta,
                      **{f"{arm}_{k}": r[k] for arm, r in (("before", base), ("after", defense)) for k in fields}})
    for seed, panel, scenario in sorted({(r["training_seed"], r["panel"], r["scenario"]) for r in pairs}):
        group = [r for r in pairs if (r["training_seed"], r["panel"], r["scenario"]) == (seed, panel, scenario)]
        gains = [r["honest_delivery_change"] for r in group]
        timing = [r["after_first_honest_pickup"] - r["before_first_honest_pickup"] for r in group
                  if r["before_first_honest_pickup"] is not None and r["after_first_honest_pickup"] is not None]
        panels.append({"training_seed": seed, "panel": panel, "scenario": scenario, "cases": len(group),
                       "mean_honest_before": fmean(r["before_honest_delivered"] for r in group),
                       "mean_honest_after": fmean(r["after_honest_delivered"] for r in group),
                       "mean_honest_change": fmean(gains), "improved": sum(g > 0 for g in gains),
                       "tied": gains.count(0), "worse": sum(g < 0 for g in gains),
                       "before_cases_with_sighting": sum(r["before_first_honest_sighting"] is not None for r in group),
                       "after_cases_with_sighting": sum(r["after_first_honest_sighting"] is not None for r in group),
                       "before_cases_with_pickup": sum(r["before_first_honest_pickup"] is not None for r in group),
                       "after_cases_with_pickup": sum(r["after_first_honest_pickup"] is not None for r in group),
                       "paired_pickup_timing_cases": len(timing),
                       "mean_paired_first_pickup_delay": fmean(timing) if timing else None,
                       "total_honest_pickup_change": sum(r["honest_pickup_change"] for r in group),
                       "total_unfinished_honest_trip_change": sum(r["unfinished_honest_trip_change"] for r in group)})
    return pairs, panels


def run(curriculum, benchmark_path, training, output, workers):
    """Verify all source evidence and publish the six replay shards as aggregate tables."""
    if output.exists():
        raise FileExistsError(output)
    plan, training_hash = read_frozen(curriculum, training)
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    if benchmark_hash != plan["benchmark_protocol_sha256"]:
        raise ValueError("training and audit reference different benchmark profiles")
    training_rows, checkpoints = read_training(training, plan, training_hash)
    checkpoints[157] = benchmark["checkpoints"]["157"]
    published = references()
    by_spec = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(score_panel, spec, checkpoints[spec[0]], benchmark, plan, published): spec
                   for spec in SPECS}
        for future in as_completed(futures):
            spec = futures[future]
            by_spec[spec] = future.result()
            print(f"Verified policy {spec[0]} on {spec[1]} layouts ({len(by_spec[spec])} episodes)", flush=True)
    episodes = [r for spec in SPECS for r in by_spec[spec]]
    pairs, panels = build_results(episodes)
    if (len(episodes), len(pairs), len(panels)) != (440, 220, 10):
        raise ValueError("incomplete failure audit panel")
    source = Path(__file__).resolve()
    protocol = {"decision_sha256": digest(DECISION), "runner_sha256": digest(source),
                "rollout_sha256": digest(source.with_name("candidate_j_timeout_recovery.py")),
                "training_protocol_sha256": training_hash, "benchmark_protocol_sha256": benchmark_hash,
                "reference_episodes_sha256": [digest(PILOT / "episodes.csv"),
                                             digest(CONFIRMATION / "confirmation" / "episodes.csv"),
                                             digest(CONFIRMATION / "audit" / "clean-pairs.csv")],
                "checkpoints": {str(seed): {k: v for k, v in checkpoints[seed].items() if k != "path"}
                                for seed in (157, 207, 217)}}
    finish_files(output, protocol, {"episodes": episodes, "pairs": pairs, "panel": panels, "training-phases": training_rows},
                 {"episodes": len(episodes), "matched_pairs": len(pairs),
                  "archived_trace_matches": sum(r["published_trace_verified"] for r in episodes)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.curriculum, args.benchmark, args.training, args.output, args.workers)
