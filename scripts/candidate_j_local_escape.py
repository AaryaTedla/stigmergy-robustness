"""Test a bounded, local search escape on archived Candidate J PPO policies.

Run from the repository root with the pinned CPU stack and PYTHONPATH=src:scripts.
Give the Decision 0041 training work, fixed benchmark archive and a fresh output
directory. The escape only uses the current 58-value observation and the
relative positions already maintained by the cooldown. It selects at most
three consecutive moves, then returns control to PPO. The read-only observer
checks that the chosen neighbor is legal and outside the recent eight states.
It also records second trips and compares outcome summaries with the two
archived controllers. Outputs are aggregate replay evidence, not detector data.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_cooldown_training import COOLDOWN
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_initial_cooldown import COOLED, InitialCooldown, checkpoints_for
from candidate_j_persistent_search_loop import verified_table
from candidate_j_seed_317_paths import BASELINE, COOLDOWN_EVIDENCE, FAILURES, MAP, PathTrace, verify_archived
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import GENTLE, PATIENCE, UNDEFENDED, csv_rows, paired_rows, rollout, verify_family
from stigmergy.environment import GridConfig, ResourceRetrievalEnv

DECISION = ROOT / "docs/decisions/0045-candidate-j-local-search-escape.md"
ESCAPE = "three_move_local_escape"
ARMS = (UNDEFENDED, COOLED, ESCAPE)
MAX_MOVES = 3
SEEDS = (317, 337)


class LocalSearchEscape(InitialCooldown):
    """Use one bounded burst to leave a recently visited patch during first search."""

    def __init__(self, cutoff):
        super().__init__(cutoff)
        self.remaining = self.escape_move = 0
        self.food_visible = False

    def has_recent_loop(self):
        """Defer the parent redirect during an active escape or when food is visible."""
        if not self.has_picked_up and (self.remaining or self.food_visible):
            return False
        return super().has_recent_loop()

    def novel_moves(self, observation):
        """Return legal cardinal moves outside the agent's latest position history."""
        r, c = self.positions[-1]
        patch = observation[:54].reshape(3, 3, 6)
        return tuple(action for action, (dr, dc) in enumerate(ResourceRetrievalEnv.MOVES[1:], 1)
                     if not patch[1 + dr, 1 + dc, 5] and (r + dr, c + dc) not in self.positions)

    def select_action(self, observation, proposal):
        """Advance the old local state once, then start, continue or stop an escape."""
        self.escape_move = 0
        self.food_visible = bool(observation[:54:6].any())
        previous_override = self.last_override
        # The parent owns history and progress updates, including the pickup
        # flag from the last transition. Its initial redirect is tentative.
        baseline = super().select_action(observation, proposal)
        if self.has_picked_up or observation[54] or self.food_visible:
            self.remaining = 0
            return baseline
        if not self.remaining and baseline == proposal:
            return proposal

        available = self.novel_moves(observation)
        if not available or (not self.remaining and proposal in available):
            self.remaining = 0
            self.previous_action = proposal
            self.last_override = previous_override
            return proposal
        if not self.remaining:
            self.remaining = MAX_MOVES
        chosen = proposal if proposal in available else available[0]
        self.remaining -= 1
        self.escape_move = MAX_MOVES - self.remaining
        self.previous_action = chosen
        self.last_override = self.step if chosen != proposal else previous_override
        return chosen


class EscapeTrace(PathTrace):
    """Check short escapes against the observed world without supplying policy inputs."""

    def __init__(self):
        super().__init__()
        self.rules = []
        self.escape_counts = Counter()
        self.previous_moves = {}
        self.last_initial_override = {}

    def wrap(self, factory):
        """Keep a read-only reference to each local controller for audit."""
        wrapped = super().wrap(factory)
        self.rules.append(wrapped.rule)
        return wrapped

    def observe(self, observations, proposals, actions, after, positions):
        """Verify novel legal moves, visible-food handoff and inter-escape spacing."""
        decision = len(self.actions)
        for agent, rule in enumerate(self.rules):
            if not isinstance(rule, LocalSearchEscape) or rule.has_picked_up:
                continue
            changed = actions[agent] != proposals[agent]
            food_visible = observations[agent, :54:6].any()
            move = rule.escape_move
            if (changed and not move) or (move and (food_visible or observations[agent, 54])):
                raise ValueError("escape ignored local handoff or progress")
            if not move:
                self.previous_moves.pop(agent, None)
                continue
            old_cells = {tuple(state[agent]) for state in self.path[-PATIENCE:]}
            if (actions[agent] == 0 or tuple(positions[agent]) in old_cells
                    or move != self.previous_moves.get(agent, 0) + 1 or move > MAX_MOVES):
                raise ValueError("escape exceeded its move limit or revisited a recent cell")
            prior = self.last_initial_override.get(agent)
            if move == 1 and prior is not None and decision - prior <= COOLDOWN:
                raise ValueError("new escape started inside the initial cooldown")
            if changed:
                self.last_initial_override[agent] = decision
            if move == MAX_MOVES:
                self.previous_moves.pop(agent, None)
            else:
                self.previous_moves[agent] = move
            if agent in self.honest:
                self.escape_counts[move] += 1
        super().observe(observations, proposals, actions, after, positions)


def replay(actor, grid, config, plan, seed, band, layout, action, case, arm):
    """Return the checked episode and per-agent retrieval milestones."""
    trace = EscapeTrace()
    constructor = LocalSearchEscape if arm == ESCAPE else InitialCooldown
    factory = partial(trace.wrap, partial(constructor, plan["visible_strength_cutoff"]))
    row = rollout(actor, grid, config, (seed, layout["seed"], action), case,
                  UNDEFENDED if arm == UNDEFENDED else GENTLE, layout["food"],
                  explicit_food=band == "shorter", gentle_factory=factory, audit_observer=trace)
    episode = {**row, **trace.counts(row), "arm": arm, "band": band,
               "honest_escape_starts": trace.escape_counts[1],
               "honest_escape_moves": sum(trace.escape_counts.values()),
               "honest_three_move_escapes": trace.escape_counts[3],
               "honest_second_pickup_agents": sum(sum(p[i] for p in trace.pickups) >= 2 for i in trace.honest),
               "honest_second_delivery_agents": sum(trace.delivered[i] >= 2 for i in trace.honest)}
    paths = [dict(action_seed=action, arm=arm, **trace.search(i, grid.size)) for i in trace.honest] if seed == 317 and case == "attacked" else []
    return episode, paths


def archived_rows():
    """Read checksummed reference tables for exact matching during the replay."""
    tables = {UNDEFENDED: verified_table(BASELINE, "episodes.csv"),
              COOLED: verified_table(COOLDOWN_EVIDENCE, "episodes.csv")}
    previous = {(r["group_id"], arm, r["scenario"]): r
                for arm, path in tables.items() for r in csv_rows(path)
                if int(r["training_seed"]) in SEEDS and r["arm"] == arm}
    return previous, {arm: digest(path) for arm, path in tables.items()}


def run_shard(seed, band, cases, plan, benchmark, checkpoint, archives):
    """Replay each frozen family with all controllers on one loaded checkpoint."""
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    rows, trips = [], []
    for layout, action in cases:
        selections = {}
        for arm in ARMS:
            family = {}
            for case in SCENARIOS:
                row, paths = replay(actor, grid, config, plan, seed, band, layout, action, case, arm)
                reference = archives.get((row["group_id"], arm, case))
                if arm != ESCAPE:
                    # The cooldown archive additionally stored verified spacing.
                    if arm == COOLED:
                        spacing_fields = ("initial_overrides", "honest_initial_overrides", "min_initial_override_gap")
                        reference = {k: value for k, value in reference.items() if k not in spacing_fields}
                    verify_archived(row, reference)
                family[case] = row
                trips.extend(paths)
            clean = family["clean"]
            selections.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selections)
            rows.extend(family.values())
    check_frozen(actor.model, checkpoint)
    return rows, trips


def panels(plan, repeat):
    """Declare both seed-317 failures and the complete archived seed-337 panel."""
    distant, shorter = (plan["layouts"][name] for name in ("distant", "shorter"))
    failure, = [r for r in shorter if r["seed"] == MAP]
    result = [(317, "shorter", [(failure, action) for action in FAILURES])]
    for band, layouts in (("distant", distant), ("shorter", shorter)):
        for subset in (layouts[:len(layouts) // 2], layouts[len(layouts) // 2:]):
            result.append((337, band, list(product(subset, plan["actions"][band]))))
    return [(seed, band, cases[:1]) for seed, band, cases in result[:2]] if repeat else result


def summarize(rows):
    """Publish matched gap, pickup accounting and clean cost by seed and band."""
    lookup = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    contrasts = [{"reference": ref, **p}
                 for ref in (UNDEFENDED, COOLED) for p in paired_rows(lookup[ref], lookup[ESCAPE])]
    output = []
    for seed, band in ((317, "all"), (337, "all"), (337, "distant"), (337, "shorter")):
        selected = [r for r in rows if r["training_seed"] == seed and (band == "all" or r["band"] == band)]
        groups = {r["group_id"] for r in selected}
        for arm in ARMS:
            attacked = [r for r in selected if r["arm"] == arm and r["scenario"] == "attacked"]
            clean = [r for r in selected if r["arm"] == arm and r["scenario"] == "clean"]
            output.append({"training_seed": seed, "band": band, "arm": arm, "cases": len(groups),
                           "mean_honest_attacked": fmean(r["honest_delivered"] for r in attacked),
                           "mean_honest_clean": fmean(r["honest_delivered"] for r in clean),
                           "honest_pickup_cases": sum(r["first_honest_pickup"] is not None for r in attacked),
                           **{k: sum(r[k] for r in attacked) for k in (
                               "honest_first_pickups", "honest_repeat_pickups", "honest_second_pickup_agents",
                               "honest_second_delivery_agents", "honest_escape_starts", "honest_escape_moves",
                               "honest_three_move_escapes")}})
    return contrasts, output


def run(previous, benchmark_path, output, workers, repeat):
    """Bind frozen inputs, verify complete cases and publish the diagnostic."""
    if output.exists():
        raise FileExistsError(output)
    base_file = verified_table(BASELINE, "protocol.json")
    cooldown_file = verified_table(COOLDOWN_EVIDENCE, "protocol.json")
    base, cooldown = map(read_json, (base_file, cooldown_file))
    plan = base["frozen_training_protocol"]
    training_sha = digest(previous / "protocol.json")
    benchmark, benchmark_sha = load_protocol(benchmark_path)
    if (training_sha != base["training_protocol_sha256"] or training_sha != cooldown["runtime_training_protocol_sha256"]
            or benchmark_sha != plan["benchmark_protocol_sha256"] or benchmark_sha != cooldown["benchmark_protocol_sha256"]):
        raise ValueError("archived comparison used a different training or simulator protocol")
    cases = panels(plan, repeat)
    checkpoints = checkpoints_for(previous, SEEDS, plan, training_sha, base["checkpoint_fingerprints"])
    for seed, info in checkpoints.items():
        if {k: v for k, v in info.items() if k != "path"} != cooldown["checkpoints"][str(seed)]:
            raise ValueError("archived comparison used a different checkpoint")
    archives, hashes = archived_rows()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(run_shard, seed, band, layouts, plan, benchmark, checkpoints[seed], archives): i
                for i, (seed, band, layouts) in enumerate(cases)}
        parts = {}
        for future in as_completed(jobs):
            i = jobs[future]
            parts[i] = future.result()
            print(f"Verified {len(parts[i][0])} episodes for seed {cases[i][0]} on {cases[i][1]} layouts", flush=True)
    episodes, trips = ([r for i in range(len(cases)) for r in parts[i][position]] for position in (0, 1))
    expected = {(seed, layout["seed"], action, arm, scenario) for seed, _, layouts in cases
                for (layout, action), arm, scenario in product(layouts, ARMS, SCENARIOS)}
    keys = ("training_seed", "map_seed", "action_seed", "arm", "scenario")
    if len(episodes) != len(expected) or {tuple(r[k] for k in keys) for r in episodes} != expected:
        raise ValueError("episode keys contain a duplicate or gap")
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "benchmark_protocol_sha256": benchmark_sha, "training_protocol_sha256": training_sha,
                "reference_protocols": {UNDEFENDED: digest(base_file), COOLED: digest(cooldown_file)},
                "reference_episodes": hashes, "panels": cases, "repeat": repeat,
                "checkpoints": {str(seed): {k: v for k, v in info.items() if k != "path"}
                                for seed, info in checkpoints.items()}}
    tables = {"episodes": episodes, "failure-agents": trips}
    if not repeat:
        contrasts, detail = summarize(episodes)
        tables.update(contrasts=contrasts, bands=detail)
    summary = {"episodes": len(episodes), "reproduced_archived_episodes": sum(r["arm"] != ESCAPE for r in episodes),
               "escape_episodes": sum(r["arm"] == ESCAPE for r in episodes)}
    finish_files(output, manifest, tables, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.previous, args.benchmark, args.output, args.workers, args.repeat)
