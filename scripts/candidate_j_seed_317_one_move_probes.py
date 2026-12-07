"""Run two exact, single-decision retrieval probes on seed 317.

Use the pinned CPU environment and PYTHONPATH=src:scripts from the repository
root. Pass the Decision 0041 training work, fixed development benchmark and
a fresh output directory. The ordinary rollout supplies identical PPO
samples and simulator state up to each fork. A wrapper changes one move of
agent 2 and corrects the controller's executed-move state and cooldown.
Reference trajectories are verified against the archived outcomes. Outputs
give the exact fork, agent milestones and episode totals. The selected
episode and decision are audit parameters, never inputs to a runtime policy.
"""

import argparse
from functools import partial
from pathlib import Path
from typing import NamedTuple

from candidate_j_boundary_screen import legal_actions
from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_curriculum_benchmark import load_protocol
from candidate_j_initial_cooldown import checkpoints_for
from candidate_j_local_escape import ESCAPE, LocalSearchEscape
from candidate_j_override_audit import RecordedTimeout
from candidate_j_persistent_search_loop import verified_table
from candidate_j_seed_317_paths import BASELINE, MAP, SEED, PathTrace, verify_archived
from candidate_j_seed_317_retrieval_audit import AGENT, pickup_actions, replay
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_failure_audit import ACTION_NAMES
from candidate_j_timeout_recovery import GENTLE, UNDEFENDED, csv_rows, rollout
from stigmergy.environment import GridConfig

DECISION = ROOT / "docs/decisions/0047-candidate-j-seed-317-one-move-probes.md"
REFERENCE = ROOT / "output/review2/candidate-j-seed-317-retrieval-audit/evidence"
SCENARIO = "attacked"


class Probe(NamedTuple):
    """Fix the case, zero-based decision and action indices in simulator order."""

    action_seed: int
    decision: int
    proposal: int
    original_action: int
    new_action: int


PROBES = (Probe(1902, 82, 4, 4, 1), Probe(2902, 51, 3, 2, 3))


class OneMoveController(RecordedTimeout):
    """Change agent 2's move once and retain the old timeout cooldown."""

    def select_action(self, observation, proposal):
        """Use the ordinary controller except at the declared probe decision."""
        probe = self.trace.probe
        at_fork = self.agent == AGENT and len(self.trace.actions) == probe.decision
        if not at_fork:
            return super().select_action(observation, proposal)

        cooldown = self.rule.last_override
        previous_events = len(self.trace.events)
        original = super().select_action(observation, proposal)
        if (proposal != probe.proposal or original != probe.original_action
                or not legal_actions(observation)[probe.new_action] or observation[54]):
            raise ValueError("probe move differs from its archived legal context")
        if probe.new_action != proposal and probe.new_action not in pickup_actions(observation):
            raise ValueError("forced move does not reach stocked food for an empty agent")

        # Remove any tentative timeout override and record the actual change.
        # The audit action is external to the timeout, so it supplies motion
        # history but does not start or reset the rule's cooldown.
        del self.trace.events[previous_events:]
        if probe.new_action != proposal:
            self.trace.events.append({"decision": probe.decision, "agent": self.agent, "audit_probe": True})
        self.rule.previous_action = probe.new_action
        self.rule.last_override = cooldown
        self.trace.applied = True
        return probe.new_action


class OneMoveTrace(PathTrace):
    """Capture normal path data while opting into exactly one forced decision."""

    def __init__(self, probe):
        super().__init__()
        self.probe = probe
        self.applied = False

    def wrap(self, factory):
        """Bind a separate controller and the stable actor slot for each agent."""
        wrapped = OneMoveController(factory(), self, self.factory_index)
        self.factory_index += 1
        return wrapped


def verify_fork(original, alternate, probe):
    """Require the same prefix and PPO proposals, with one executed action difference."""
    t = probe.decision
    if original.pre_state[:t + 1] != alternate.pre_state[:t + 1] or original.actions[:t] != alternate.actions[:t]:
        raise ValueError("probe diverged before the intended action")
    before_proposals, before_moves = original.actions[t]
    after_proposals, after_moves = alternate.actions[t]
    expected = tuple(probe.new_action if i == AGENT else move for i, move in enumerate(before_moves))
    if (before_proposals != after_proposals or before_proposals[AGENT] != probe.proposal
            or before_moves[AGENT] != probe.original_action or after_moves != expected or not alternate.applied):
        raise ValueError("unexpected proposal or executed move at the fork")


def episode_row(row, trace, variant):
    """Report first and second own milestones separately from team outcomes."""
    keys = ("action_seed", "steps", "honest_delivered", "total_delivered", "local_sha256",
            "audit_selected_agents", "first_honest_pickup", "first_honest_delivery")
    pickups = [t for t, flags in enumerate(trace.pickups, 1) if flags[AGENT]]
    deliveries = [t for t, flags in enumerate(trace.deliveries, 1) if flags[AGENT]]
    # A first carried unit and its return are separate milestones in this grid.
    first_pickup, second_pickup = (pickups + [None, None])[:2]
    first_delivery, second_delivery = (deliveries + [None, None])[:2]
    next_sighting = None if first_delivery is None else next(
        (t for t, flags in enumerate(trace.visible, 1) if t >= first_delivery and flags[AGENT]), None)
    return {"variant": variant, **{k: row[k] for k in keys},
            "agent_pickups": len(pickups), "agent_deliveries": len(deliveries),
            "agent_first_pickup": first_pickup, "agent_first_delivery": first_delivery,
            "agent_second_pickup": second_pickup, "agent_second_delivery": second_delivery,
            "agent_next_food_sighting": next_sighting}


def run_probe(actor, grid, config, plan, layout, probe, references):
    """Replay the matched references and one modified episode for one case."""
    episodes, traces = [], {}
    for arm in (UNDEFENDED, ESCAPE):
        row, trace = replay(actor, grid, config, plan, layout, probe.action_seed, arm, SCENARIO)
        verify_archived(row, references[probe.action_seed, arm])
        episodes.append(episode_row(row, trace, arm))
        traces[arm] = trace

    control = traces[ESCAPE]
    trace = OneMoveTrace(probe)
    factory = partial(trace.wrap, partial(LocalSearchEscape, plan["visible_strength_cutoff"]))
    row = rollout(actor, grid, config, (SEED, MAP, probe.action_seed), SCENARIO, GENTLE,
                  layout["food"], explicit_food=True, gentle_factory=factory, audit_observer=trace)
    trace.counts(row)
    verify_fork(control, trace, probe)
    branch = episode_row(row, trace, "one_move_probe")
    if branch["audit_selected_agents"] != episodes[-1]["audit_selected_agents"]:
        raise ValueError("probe changed the audit subset")
    episodes.append(branch)
    t = probe.decision
    later = next((record for record in trace.events if record["decision"] > t and record["agent"] == AGENT), None)
    later_keys = ("decision", "row", "column", "proposal", "override")
    fork = {"action_seed": probe.action_seed, "decision": t,
            "agent": AGENT, "position": trace.path[t][AGENT].tolist(),
            "ppo_proposed": ACTION_NAMES[probe.proposal], "original_executed": ACTION_NAMES[probe.original_action],
            "probe_executed": ACTION_NAMES[probe.new_action], "probe_position_after": trace.path[t + 1][AGENT].tolist(),
            "picked_up_on_probe_move": trace.pickups[t][AGENT], "matched_prefix_decisions": t,
            "matched_pre_action_fingerprint": trace.pre_state[t],
            "next_agent_override": {k: later[k] for k in later_keys} if later else None,
            "honest_delivery_gain": branch["honest_delivered"] - episodes[1]["honest_delivered"]}
    return episodes, fork


def run(previous, benchmark_path, output):
    """Bind the archived run, score both fixed probes and publish checked evidence."""
    if output.exists():
        raise FileExistsError(output)
    ref_plan = verified_table(REFERENCE, "protocol.json")
    ref_episodes = verified_table(REFERENCE, "episodes.csv")
    source, prior = map(read_json, (ref_plan, verified_table(BASELINE, "protocol.json")))
    plan = prior["frozen_training_protocol"]
    training_sha = digest(previous / "protocol.json")
    benchmark, benchmark_sha = load_protocol(benchmark_path)
    if (training_sha != source["training_protocol_sha256"] or training_sha != prior["training_protocol_sha256"]
            or benchmark_sha != source["benchmark_protocol_sha256"] or benchmark_sha != plan["benchmark_protocol_sha256"]):
        raise ValueError("archived policy or simulator setup changed")
    checkpoint = checkpoints_for(previous, (SEED,), plan, training_sha, prior["checkpoint_fingerprints"])[SEED]
    fingerprint = {k: v for k, v in checkpoint.items() if k != "path"}
    if fingerprint != source["checkpoint"]:
        raise ValueError("archived policy checkpoint changed")
    layout, = [r for r in plan["layouts"]["shorter"] if r["seed"] == MAP]
    if layout != source["layout"]:
        raise ValueError("archived physical layout changed")
    references = {(int(r["action_seed"]), r["arm"]): r for r in csv_rows(ref_episodes) if r["scenario"] == SCENARIO}
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    episodes, forks = [], []
    for probe in PROBES:
        rows, fork = run_probe(actor, grid, config, plan, layout, probe, references)
        episodes.extend(rows)
        forks.append(fork)
    check_frozen(actor.model, checkpoint)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "reference_protocol_sha256": digest(ref_plan), "reference_episodes_sha256": digest(ref_episodes),
                "training_protocol_sha256": training_sha, "benchmark_protocol_sha256": benchmark_sha,
                "training_seed": SEED, "layout": layout, "probes": [p._asdict() for p in PROBES],
                "checkpoint": fingerprint}
    finish_files(output, manifest, {"episodes": episodes}, {"archived_episodes_matched": 4, "probes": forks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.previous, args.benchmark, args.output)
