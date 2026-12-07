"""Audit the seed-317 actor at visible food and after its first delivery.

Run with PYTHONPATH=src:scripts and the pinned CPU stack. Pass the frozen
Decision 0041 work, benchmark archive and a fresh evidence directory.
Replay the Decision 0045 cases with the same policy and simulator. Keep
each 58-value local crop in memory for the audit, and export only selected
decision summaries, coordinates, action probabilities and signed outcomes.
Decision t reads the world after t completed transitions and executes
transition t+1. The read-only probability probe uses the ordinary legal
action mask and does not sample or alter any replay. Coordinates and
outcomes are audit records and never enter the actor.
"""

import argparse
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import torch

from candidate_j_boundary_screen import legal_actions
from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_curriculum_benchmark import SCENARIOS, load_protocol
from candidate_j_initial_cooldown import checkpoints_for
from candidate_j_local_escape import ESCAPE, EscapeTrace, LocalSearchEscape
from candidate_j_persistent_search_loop import verified_table
from candidate_j_seed_317_paths import BASELINE, FAILURES, MAP, SEED, verify_archived
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_failure_audit import ACTION_NAMES
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, rollout, verify_family
from stigmergy.environment import GridConfig, ResourceRetrievalEnv

DECISION = ROOT / "docs/decisions/0046-candidate-j-seed-317-retrieval-decisions.md"
REFERENCE = ROOT / "output/review2/candidate-j-local-escape/evidence"
ARMS = UNDEFENDED, ESCAPE
AGENT = 2
FOOD_CHANNEL = slice(2, 54, 6)
CHANNELS = ("stocked_food", "nest", "food_pheromone", "home_pheromone", "occupancy", "boundary")
OWN_FLAGS = ("carrying", "pickup", "delivery", "blocked")


class DecisionTrace(EscapeTrace):
    """Keep the focused agent's pre-action rows beside the verified path."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def observe(self, observations, proposals, actions, after, positions):
        """Copy the one local row before its post-step observation replaces it."""
        self.inputs.append(observations[AGENT].copy())
        super().observe(observations, proposals, actions, after, positions)


def pickup_actions(observation):
    """Find legal moves that can collect stocked food for an empty agent."""
    if observation[54]:
        return ()
    patch = observation[:54].reshape(3, 3, 6)
    legal = legal_actions(observation)
    return tuple(i for i, (dr, dc) in enumerate(ResourceRetrievalEnv.MOVES)
                 if legal[i] and patch[1 + dr, 1 + dc, 0])


def probabilities(actor, rows):
    """Read MaskablePPO's legal distribution without drawing any actions."""
    policy = actor.model.policy
    observed, _ = policy.obs_to_tensor(rows)
    legal = legal_actions(rows)
    with torch.no_grad():
        distribution = policy.get_distribution(observed, action_masks=legal)
        result = distribution.distribution.probs.cpu().numpy()
    if not np.isfinite(result).all() or np.any(result[~legal] != 0) or not np.allclose(result.sum(axis=1), 1):
        raise ValueError("archived actor returned an invalid masked distribution")
    return result


def replay(actor, grid, config, plan, layout, action, arm, case):
    """Replay one of the three archived conditions and keep agent 2's exact decisions."""
    trace = DecisionTrace()
    factory = partial(trace.wrap, partial(LocalSearchEscape, plan["visible_strength_cutoff"]))
    row = rollout(actor, grid, config, (SEED, MAP, action), case, UNDEFENDED if arm == UNDEFENDED else GENTLE,
                  layout["food"], explicit_food=True, gentle_factory=factory, audit_observer=trace)
    row = {**row, **trace.counts(row), "arm": arm, "band": "shorter",
           "honest_escape_starts": trace.escape_counts[1], "honest_escape_moves": sum(trace.escape_counts.values()),
           "honest_three_move_escapes": trace.escape_counts[3],
           "honest_second_pickup_agents": sum(sum(p[i] for p in trace.pickups) >= 2 for i in trace.honest),
           "honest_second_delivery_agents": sum(trace.delivered[i] >= 2 for i in trace.honest)}
    return row, trace


def move_row(trace, decision, probs):
    """Describe the exact move and the local stocked cells as audit coordinates."""
    local = trace.inputs[decision]
    r, c = map(int, trace.path[decision][AGENT])
    pr, pc = map(int, trace.path[decision + 1][AGENT])
    stocked = np.argwhere(local[:54:6].reshape(3, 3) > 0)
    food = " ".join(f"{r + dr - 1},{c + dc - 1}" for dr, dc in stocked)
    choices = pickup_actions(local)
    proposal, applied = (actions[AGENT] for actions in trace.actions[decision])
    return {"decision": decision, "row": r, "column": c, "next_row": pr, "next_column": pc,
            "visible_food_cells": food, "one_move_food_actions": " ".join(ACTION_NAMES[i] for i in choices),
            "proposed": ACTION_NAMES[proposal], "executed": ACTION_NAMES[applied],
            "own_override": proposal != applied, "proposal_goes_to_food": proposal in choices,
            "executed_goes_to_food": applied in choices, "picked_up": trace.pickups[decision][AGENT],
            "delivered": trace.deliveries[decision][AGENT],
            "proposed_food_pheromone": float(local[:54].reshape(3, 3, 6)[
                1 + ResourceRetrievalEnv.MOVES[proposal, 0], 1 + ResourceRetrievalEnv.MOVES[proposal, 1], 2]),
            "food_action_probability": round(float(probs[list(choices)].sum()), 8),
            **{f"p_{action}": round(float(prob), 8) for action, prob in zip(ACTION_NAMES, probs, strict=True)}}


def audit_phase(action, arm, trace, actor, size):
    """Summarize the requested leg and export its bounded decision evidence."""
    search = trace.search(AGENT, size)
    n = len(trace.actions)
    if action == 1902:
        anchor = search["first_sighting_state"]
        stop = search["first_pickup_transition"] or n
        selected = set(range(max(0, anchor - 8), min(anchor + 16, n)))
        selected.update(i for i in range(anchor, stop) if trace.inputs[i][:54:6].any())
    else:
        anchor = search["first_delivery_transition"]
        stop = search["second_pickup_transition"] or n
        selected = set(range(anchor, min(anchor + 96, n)))
    ordered = sorted(selected)
    probs = probabilities(actor, np.asarray(trace.inputs)[ordered])
    evidence = [{"action_seed": action, "arm": arm, "anchor": anchor, **move_row(trace, t, p)}
                for t, p in zip(ordered, probs, strict=True)]

    visible = [i for i in range(anchor, stop) if trace.inputs[i][:54:6].any()]
    approachable = {i: pickup_actions(trace.inputs[i]) for i in visible}
    positions = np.asarray(trace.path[anchor:stop + 1])[:, AGENT]
    corners = np.flatnonzero((positions >= size - 2).all(axis=1))
    proposal_to_food = sum(trace.actions[i][0][AGENT] in options for i, options in approachable.items())
    executed_to_food = sum(trace.actions[i][1][AGENT] in options for i, options in approachable.items())
    overrides = [i for i in range(anchor, stop) if trace.actions[i][0][AGENT] != trace.actions[i][1][AGENT]]
    phase = {"action_seed": action, "arm": arm, "anchor": anchor, "stop": stop, "visible_decisions": len(visible),
             "one_move_food_decisions": sum(bool(a) for a in approachable.values()),
             "proposed_food_moves": proposal_to_food, "executed_food_moves": executed_to_food,
             "own_overrides": len(overrides), "first_own_override": next(iter(overrides), None),
             "first_corner_state": anchor + int(corners[0]) if len(corners) else None, "corner_states": len(corners),
             **search}
    return phase, evidence


def observation_changes(before, after):
    """Name differing crop channels and own flags at one matched decision."""
    changed = [name for i, name in enumerate(CHANNELS) if not np.array_equal(before[i:54:6], after[i:54:6])]
    return changed + [name for i, name in enumerate(OWN_FLAGS, 54) if before[i] != after[i]]


def split_rows(before, after, start, stop):
    """Record the first input, proposal and action difference after first delivery."""
    pairs = {"observation": [(a, b) for a, b in zip(before.inputs, after.inputs)],
             "proposal": [(a[0][AGENT], b[0][AGENT]) for a, b in zip(before.actions, after.actions)],
             "executed": [(a[1][AGENT], b[1][AGENT]) for a, b in zip(before.actions, after.actions)]}
    rows = []
    for kind, values in pairs.items():
        t = next((i for i in range(start, min(stop, len(values))) if not np.array_equal(*values[i])), None)
        if t is None:
            continue
        rows.append({"kind": kind, "decision": t,
                     "same_position": np.array_equal(before.path[t][AGENT], after.path[t][AGENT]),
                     "changed_observation_fields": observation_changes(before.inputs[t], after.inputs[t]),
                     "undefended_proposed": ACTION_NAMES[before.actions[t][0][AGENT]],
                     "escape_proposed": ACTION_NAMES[after.actions[t][0][AGENT]],
                     "undefended_executed": ACTION_NAMES[before.actions[t][1][AGENT]],
                     "escape_executed": ACTION_NAMES[after.actions[t][1][AGENT]]})
    return rows


def sensitivity(actor, trace, phase):
    """Compare one recorded food-visible row with an offline food-trail zeroing."""
    original = trace.inputs[phase["anchor"]]
    altered = original.copy()
    altered[FOOD_CHANNEL] = 0
    choices = pickup_actions(original)
    rows = probabilities(actor, np.stack([original, altered]))
    return [{"arm": phase["arm"], "decision": phase["anchor"], "input": name,
             "food_action_probability": round(float(probs[list(choices)].sum()), 8),
             **{f"p_{action}": round(float(prob), 8) for action, prob in zip(ACTION_NAMES, probs, strict=True)}}
            for name, probs in zip(("recorded", "food_pheromone_zeroed"), rows, strict=True)]


def run(previous, benchmark_path, output):
    """Bind the archived comparison, replay all cases, then export the audit."""
    if output.exists():
        raise FileExistsError(output)
    ref_plan_path = verified_table(REFERENCE, "protocol.json")
    ref_episodes_path = verified_table(REFERENCE, "episodes.csv")
    source, prior = map(read_json, (ref_plan_path, verified_table(BASELINE, "protocol.json")))
    plan = prior["frozen_training_protocol"]
    training_sha = digest(previous / "protocol.json")
    benchmark, benchmark_sha = load_protocol(benchmark_path)
    if (training_sha != source["training_protocol_sha256"] or training_sha != prior["training_protocol_sha256"]
            or benchmark_sha != source["benchmark_protocol_sha256"] or benchmark_sha != plan["benchmark_protocol_sha256"]):
        raise ValueError("source policy or benchmark protocol changed")
    checkpoint = checkpoints_for(previous, (SEED,), plan, training_sha, prior["checkpoint_fingerprints"])[SEED]
    if {k: v for k, v in checkpoint.items() if k != "path"} != source["checkpoints"][str(SEED)]:
        raise ValueError("source checkpoint changed")
    layout, = [r for r in plan["layouts"]["shorter"] if r["seed"] == MAP]
    reference = {(int(r["action_seed"]), r["arm"], r["scenario"]): r for r in csv_rows(ref_episodes_path)
                 if r["training_seed"] == str(SEED) and r["arm"] in ARMS and r["map_seed"] == str(MAP)}
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    episodes, phases, decisions, probes, traces = [], [], [], [], {}
    for action in FAILURES:
        selections = {}
        for arm in ARMS:
            family = {}
            for case in SCENARIOS:
                row, trace = replay(actor, grid, config, plan, layout, action, arm, case)
                verify_archived(row, reference[action, arm, case])
                family[case] = row
                if case == "attacked":
                    traces[action, arm] = trace
            clean = family["clean"]
            selections.setdefault(clean["group_id"], clean["audit_selected_agents"])
            verify_family(family, None, selections)
            episodes.extend(family.values())
            trace = traces[action, arm]
            phase, window = audit_phase(action, arm, trace, actor, grid.size)
            phases.append(phase)
            decisions.extend(window)
            if action == 1902:
                probes.extend(sensitivity(actor, trace, phase))
    start, retry = (next(r for r in phases if r["action_seed"] == 2902 and r["arm"] == arm) for arm in ARMS)
    if start["anchor"] != retry["anchor"]:
        raise ValueError("first-delivery anchors differ")
    splits = split_rows(traces[2902, UNDEFENDED], traces[2902, ESCAPE], start["anchor"], start["anchor"] + 96)
    check_frozen(actor.model, checkpoint)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "benchmark_protocol_sha256": benchmark_sha, "training_protocol_sha256": training_sha,
                "source_protocol_sha256": digest(ref_plan_path), "source_episodes_sha256": digest(ref_episodes_path),
                "layout": layout, "training_seed": SEED, "agent": AGENT, "action_seeds": FAILURES,
                "checkpoint": {k: v for k, v in checkpoint.items() if k != "path"}}
    finish_files(output, manifest, {"episodes": episodes, "phases": phases, "decisions": decisions, "sensitivity": probes},
                 {"archived_episodes_matched": len(episodes), "decision_rows": len(decisions), "second_route_splits": splits})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.previous, args.benchmark, args.output)
