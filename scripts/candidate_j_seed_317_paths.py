"""Reconstruct the two archived seed-317 timeout failures on the same map.

Run from the repository root with PYTHONPATH=src:scripts, the Decision 0041
work directory, the fixed benchmark archive and a fresh output directory.
This audit reuses one frozen PPO checkpoint and both existing controllers.
The observer keeps per-agent grid positions in row/column coordinates and
records only the local food-visible flag and own event timing from each
58-value observation. Global coordinates and honest roles are audit-only.
Reports use transition numbers for completed moves and zero-based decisions
for overrides. A paired probe suppresses only the first joint override once.
The runner writes summary tables and a position heatmap, never detector
features, labels or training examples.
"""

import argparse
from collections import Counter
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_cooldown_training import COOLDOWN, REFERENCE as BASELINE, REPORTS
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_initial_cooldown import COOLED, InitialCooldown, checkpoints_for, override_spacing
from candidate_j_override_audit import OverrideTrace, verify_prefix
from candidate_j_persistent_search_loop import verified_table
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, rollout, verify_family
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0044-candidate-j-seed-317-search-path-audit.md"
COOLDOWN_EVIDENCE = REPORTS / "candidate-j-initial-cooldown/diagnostic"
SEED, MAP = 317, 30001
ACTIONS, FAILURES = (902, 1902, 2902), (1902, 2902)
ARMS = (UNDEFENDED, COOLED)
PREFIX = 128


class PathTrace(OverrideTrace):
    """Extend the read-only observer with one position and visibility row per world state."""

    def start(self, positions, honest, food):
        """Capture the pre-action starting cells and immutable map coordinates."""
        super().start(positions, honest, food)
        self.path = [positions.copy()]
        self.food = np.asarray(food)
        self.initial_sighting = None

    def observe(self, observations, proposals, actions, after, positions):
        """Record the post-move cells after the shared rollout records the actions."""
        if not self.actions:
            self.initial_sighting = observations[:, :54:6].any(axis=1)
        super().observe(observations, proposals, actions, after, positions)
        self.path.append(positions.copy())

    def first_pickup(self, agent):
        """Return the completed transition with the first own pickup, if any."""
        return next((step for step, flags in enumerate(self.pickups, 1) if flags[agent]), None)

    def first_sighting(self, agent):
        """Return the first world state with stocked food in the agent's crop."""
        if self.initial_sighting[agent]:
            return 0
        return next((step for step, flags in enumerate(self.visible, 1) if flags[agent]), None)

    def search(self, agent, size):
        """Summarize initial search through the first pickup or the episode end."""
        pickup = self.first_pickup(agent)
        stop = pickup if pickup is not None else len(self.actions)
        positions = np.asarray(self.path[:stop + 1])[:, agent]
        visited = Counter(map(tuple, positions.tolist()))
        (r, c), dominant_count = visited.most_common(1)[0]
        distance = np.abs(positions[:, None] - self.food).sum(axis=2).min(axis=1)
        moves = int(np.any(positions[1:] != positions[:-1], axis=1).sum())
        # Every newly visited cell except the starting cell consumed one move.
        revisits = moves - len(visited) + 1
        delivery = next((step for step, flags in enumerate(self.deliveries, 1) if flags[agent]), None)
        later = dict.fromkeys(("second_pickup_transition", "next_search_steps", "next_search_distinct_cells",
                               "next_search_boundary_states", "next_search_food_sighting_state"))
        # A completed first trip can hide a later return to the same search loop.
        if delivery is not None:
            second = next((step for step in range(delivery + 1, len(self.actions) + 1)
                           if self.pickups[step - 1][agent]), None)
            end = second if second is not None else len(self.actions)
            retry = np.asarray(self.path[delivery:end + 1])[:, agent]
            later = {"second_pickup_transition": second, "next_search_steps": end - delivery,
                     "next_search_distinct_cells": len(set(map(tuple, retry.tolist()))),
                     "next_search_boundary_states": int(((retry == 0) | (retry == size - 1)).any(axis=1).sum()),
                     "next_search_food_sighting_state": next((step for step in range(delivery, end + 1)
                                                              if self.visible[step - 1][agent]), None)}
        return {"agent": agent, "honest": agent in self.honest, "search_steps": stop,
                "first_sighting_state": self.first_sighting(agent), "first_pickup_transition": pickup,
                "first_delivery_transition": delivery,
                "pickups": sum(flags[agent] for flags in self.pickups),
                "deliveries": self.delivered[agent], "distinct_cells": len(visited),
                "moving_steps": moves, "revisit_moves": revisits,
                "outer_boundary_states": int(((positions == 0) | (positions == size - 1)).any(axis=1).sum()),
                "min_food_distance": int(distance.min()), "dominant_row": r, "dominant_column": c,
                "dominant_cell_states": dominant_count, **later}

    def pause_windows(self):
        """Measure route change while PPO has control after each initial override.

        Decision t applies the override and ends in path[t+1]. The measured
        moves begin with decision t+1 and end at t+32 inclusive, except
        when the same agent picks up food or the episode ends earlier.
        """
        pickup_steps = {agent: self.first_pickup(agent) for agent in self.honest}
        for event in self.events:
            if not event["honest"] or event["prior_pickup"]:
                continue
            t, agent = event["decision"], event["agent"]
            begin = t + 1
            stop = min(begin + COOLDOWN, len(self.actions), pickup_steps[agent] or len(self.actions))
            if any(proposals[agent] != executed[agent] for proposals, executed in self.actions[begin:stop]):
                raise ValueError("first-search pause overrode an accepted PPO move")
            known = {tuple(state[agent]) for state in self.path[:begin + 1]}
            path = {tuple(state[agent]) for state in self.path[begin + 1:stop + 1]}
            yield {"decision": t, "agent": agent, "ppo_decisions": stop - begin,
                   "departure_row": event["row"], "departure_column": event["column"],
                   "new_cells": len(path - known), "returned_to_departure": tuple(self.path[t][agent]) in path,
                   "saw_food": any(flags[agent] for flags in self.visible[begin:stop]),
                   "picked_up": any(flags[agent] for flags in self.pickups[begin:stop])}


def verify_archived(row, previous):
    """Require the historical episode fields and the trajectory fingerprint to agree."""
    actual = {name: "" if row[name] is None else str(row[name]) for name in previous}
    if actual != previous:
        changed = [name for name, value in actual.items() if previous[name] != value]
        raise ValueError(f"archived episode differs for {row['group_id']}: {changed}")


def score(actor, grid, scenario, plan, layout, action, arm, case, skip=None):
    """Replay the specified scenario and return the checked aggregate and route."""
    trace = PathTrace(skip)
    factory = None
    if arm == COOLED:
        factory = partial(trace.wrap, partial(InitialCooldown, plan["visible_strength_cutoff"]))
    row = rollout(actor, grid, scenario, (SEED, MAP, action), case, UNDEFENDED if arm == UNDEFENDED else GENTLE,
                  layout["food"], explicit_food=True, audit_observer=trace, gentle_factory=factory)
    return {**row, **trace.counts(row), **override_spacing(trace, arm), "band": "shorter", "arm": arm}, trace


def plot_paths(path, traces, grid):
    """Plot where honest agents spent the first 128 transitions on the fixed grid."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    panels = {}
    for key, trace in traces.items():
        action, arm, case = key
        if action not in FAILURES or case != "attacked":
            continue
        visits = np.zeros((grid.size, grid.size), dtype=int)
        cells = np.asarray(trace.path[:PREFIX + 1])[:, trace.honest].reshape(-1, 2)
        np.add.at(visits, (cells[:, 0], cells[:, 1]), 1)
        panels[action, arm] = visits, trace.food
    scale = LogNorm(vmin=1, vmax=max(visits.max() for visits, _ in panels.values()))
    titles = {UNDEFENDED: "Undefended PPO", COOLED: "32-step cooldown"}
    for row, action in enumerate(FAILURES):
        for column, arm in enumerate(ARMS):
            ax = axes[row, column]
            visits, food = panels[action, arm]
            heat = ax.imshow(np.ma.masked_equal(visits, 0), cmap="Blues", norm=scale)
            for r, c in food:
                ax.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fill=False, edgecolor="#b84222", linewidth=2))
                ax.text(c, r, "F", ha="center", va="center", color="#b84222", fontweight="bold")
            # The fixed Candidate J simulator puts the 2×2 nest at (0, 0).
            for r, c in product(range(2), repeat=2):
                ax.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fill=False, edgecolor="#23704b", linewidth=1))
            ax.set_title(f"{action} · {titles[arm]}", loc="left", pad=6)
            ax.set(xticks=range(0, grid.size, 2), yticks=range(0, grid.size, 2), xlabel="Column", ylabel="Row")
    fig.suptitle("Seed 317 · honest-agent paths over the first 128 transitions", fontsize=13)
    fig.colorbar(heat, ax=axes, shrink=0.75, label="Visits per cell (log scale)")
    fig.supxlabel("F marks the two food cells. Green outlines mark the nest.", fontsize=9)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def run(previous, benchmark_path, output):
    """Bind the archives, replay matched cases and publish the reproducible audit."""
    if output.exists():
        raise FileExistsError(output)
    baseline_file = verified_table(BASELINE, "protocol.json")
    cooled_file = verified_table(COOLDOWN_EVIDENCE, "protocol.json")
    baseline_plan, cooled_plan = map(read_json, (baseline_file, cooled_file))
    benchmark, benchmark_sha = load_protocol(benchmark_path)
    plan = baseline_plan["frozen_training_protocol"]
    training_sha = digest(previous / "protocol.json")
    if (training_sha != baseline_plan["training_protocol_sha256"]
            or training_sha != cooled_plan["runtime_training_protocol_sha256"]
            or benchmark_sha != plan["benchmark_protocol_sha256"]
            or benchmark_sha != cooled_plan["benchmark_protocol_sha256"]):
        raise ValueError("archived plans refer to different training or simulator settings")
    layout, = [row for row in plan["layouts"]["shorter"] if row["seed"] == MAP]
    if tuple(plan["actions"]["shorter"]) != ACTIONS:
        raise ValueError("archived action seeds changed")
    archives = {arm: verified_table(folder, "episodes.csv")
                for arm, folder in ((UNDEFENDED, BASELINE), (COOLED, COOLDOWN_EVIDENCE))}
    rows_by_key = {
        (arm, int(r["action_seed"]), r["scenario"]): r for arm, file in archives.items() for r in csv_rows(file)
        if r["arm"] == arm and int(r["training_seed"]) == SEED and int(r["map_seed"]) == MAP
    }
    checkpoint = checkpoints_for(previous, (SEED,), plan, training_sha, baseline_plan["checkpoint_fingerprints"])[SEED]
    if {k: v for k, v in checkpoint.items() if k != "path"} != cooled_plan["checkpoints"][str(SEED)]:
        raise ValueError("cooldown replay uses a different checkpoint")
    actor = predictor(checkpoint)
    grid, scenario = GridConfig(**plan["grid"]), scenario_config(benchmark)

    traces, results, searches, windows, forks, examples = {}, [], [], [], [], []
    for action in ACTIONS:
        selections = {}
        for arm in ARMS:
            family = {}
            for case in SCENARIOS:
                row, trace = score(actor, grid, scenario, plan, layout, action, arm, case)
                verify_archived(row, rows_by_key[arm, action, case])
                traces[action, arm, case] = trace
                family[case] = row
                searches.extend({"action_seed": action, "arm": arm, "scenario": case, **trace.search(i, grid.size)}
                                for i in range(grid.n_agents))
            clean = family["clean"]
            selections.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selections)
            results.extend(family.values())
    for action in FAILURES:
        original = traces[action, COOLED, "attacked"]
        undefended = traces[action, UNDEFENDED, "attacked"]
        target = original.targets()["first_joint"]
        verify_prefix(original, undefended, *target)
        row, branch = score(actor, grid, scenario, plan, layout, action, COOLED, "attacked", skip=target)
        verify_prefix(original, branch, *target)
        if tuple(branch.suppressed) != target[1]:
            raise ValueError("branch skipped unexpected overrides")
        windows.extend({"action_seed": action, **r} for r in original.pause_windows())
        examples.extend({"action_seed": action, **r} for r in original.events if r["decision"] == target[0])
        forks.append({"action_seed": action, "first_override_decision": target[0],
                      "redirected_agents": ",".join(map(str, target[1])),
                      "skip_first_honest_pickup": row["first_honest_pickup"],
                      "skip_first_honest_delivered": row["honest_delivered"],
                      "skip_first_trace_sha256": row["local_sha256"]})
    check_frozen(actor.model, checkpoint)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "benchmark_protocol_sha256": benchmark_sha, "training_protocol_sha256": training_sha,
                "layout": layout, "policy_seed": SEED, "action_seeds": ACTIONS, "plot_transitions": PREFIX,
                "references": {arm: digest(file) for arm, file in archives.items()},
                "checkpoint": {k: v for k, v in checkpoint.items() if k != "path"}}
    summary = {"archived_episodes_matched": len(results), "new_probe_episodes": len(forks),
               "pause_windows": len(windows), "forks": forks}
    finish_files(output, manifest,
                 {"episodes": results, "agent-search": searches, "pauses": windows, "first-overrides": examples}, summary)
    figure = output / "search-paths.png"
    plot_paths(figure, traces, grid)
    with (output / "checksums.sha256").open("a", encoding="ascii") as checksums:
        checksums.write(f"{digest(figure)}  {figure.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.previous, args.benchmark, args.output)
