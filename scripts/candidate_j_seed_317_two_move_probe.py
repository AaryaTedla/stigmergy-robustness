"""Preserve the south and west PPO moves in one frozen seed-317 fixture.

Use the pinned CPU environment and PYTHONPATH=src:scripts from the repository
root. Provide the Decision 0041 work directory, fixed benchmark and a fresh
output directory. Replay the archived south-only control to reconstruct its
prefix. The new branch changes the inherited timeout's decision 74 as well,
then resumes the original controller. The fixed action numbers are diagnostic
parameters, never runtime inputs. The results report agent 2's individual
milestones and the episode's honest delivery count.
"""

import argparse
from functools import partial
from pathlib import Path

from candidate_j_confirmation import check_frozen, digest, read_json
from candidate_j_curriculum_benchmark import load_protocol
from candidate_j_direct_pickup import DECISION
from candidate_j_initial_cooldown import checkpoints_for
from candidate_j_local_escape import LocalSearchEscape
from candidate_j_persistent_search_loop import verified_table
from candidate_j_seed_317_one_move_probes import PROBES, SCENARIO, OneMoveTrace, Probe, episode_row, verify_fork
from candidate_j_seed_317_paths import BASELINE, MAP, SEED, verify_archived
from candidate_j_seed_317_retrieval_audit import AGENT
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import GENTLE, csv_rows, rollout
from stigmergy.environment import GridConfig
from candidate_j_confirmation import ROOT

REFERENCE = ROOT / "output/review2/candidate-j-seed-317-one-move-probes/evidence"
SOUTH = PROBES[1]
WEST = Probe(2902, 74, 4, 1, 4)


class SouthThenWestTrace(OneMoveTrace):
    """Schedule the second diagnostic action only after the first is verified."""

    def __init__(self):
        super().__init__(SOUTH)

    def observe(self, observations, proposals, actions, after, positions):
        """Arm the later fork when the earlier replay has executed south."""
        decision = len(self.actions)
        super().observe(observations, proposals, actions, after, positions)
        if decision == SOUTH.decision:
            if not self.applied or actions[AGENT] != SOUTH.new_action:
                raise ValueError("south probe did not apply before arming west")
            self.probe = WEST
            self.applied = False


def replay(actor, grid, config, plan, layout, trace, variant):
    """Run the same escape controller with the supplied diagnostic schedule."""
    factory = partial(trace.wrap, partial(LocalSearchEscape, plan["visible_strength_cutoff"]))
    row = rollout(actor, grid, config, (SEED, MAP, SOUTH.action_seed), SCENARIO, GENTLE,
                  layout["food"], explicit_food=True, gentle_factory=factory, audit_observer=trace)
    trace.counts(row)
    return episode_row(row, trace, variant)


def run(previous, benchmark_path, output):
    """Check the archived south-only prefix, then execute and verify the west fork."""
    if output.exists():
        raise FileExistsError(output)
    source_path = verified_table(REFERENCE, "protocol.json")
    episode_path = verified_table(REFERENCE, "episodes.csv")
    outcome_path = verified_table(REFERENCE, "summary.json")
    source, prior = map(read_json, (source_path, verified_table(BASELINE, "protocol.json")))
    plan = prior["frozen_training_protocol"]
    training_sha = digest(previous / "protocol.json")
    benchmark, benchmark_sha = load_protocol(benchmark_path)
    if (training_sha != source["training_protocol_sha256"] or training_sha != prior["training_protocol_sha256"]
            or benchmark_sha != source["benchmark_protocol_sha256"] or benchmark_sha != plan["benchmark_protocol_sha256"]):
        raise ValueError("archived training or benchmark differs")
    checkpoint = checkpoints_for(previous, (SEED,), plan, training_sha, prior["checkpoint_fingerprints"])[SEED]
    fingerprints = {k: v for k, v in checkpoint.items() if k != "path"}
    if fingerprints != source["checkpoint"]:
        raise ValueError("archived checkpoint differs")
    layout, = [r for r in plan["layouts"]["shorter"] if r["seed"] == MAP]
    if layout != source["layout"]:
        raise ValueError("archived layout differs")

    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    single = OneMoveTrace(SOUTH)
    control = replay(actor, grid, config, plan, layout, single, "one_move_probe")
    archive = {r["variant"]: r for r in csv_rows(episode_path) if r["action_seed"] == str(SOUTH.action_seed)}
    verify_archived(control, archive["one_move_probe"])
    old_fork, = [r for r in read_json(outcome_path)["probes"] if r["action_seed"] == SOUTH.action_seed]
    if (not single.applied or single.pre_state[SOUTH.decision] != old_fork["matched_pre_action_fingerprint"]
            or single.actions[SOUTH.decision][1][AGENT] != SOUTH.new_action):
        raise ValueError("south-only control differs at its archived fork")
    doubled = SouthThenWestTrace()
    result = replay(actor, grid, config, plan, layout, doubled, "south_then_west")
    verify_fork(single, doubled, WEST)
    if control["audit_selected_agents"] != result["audit_selected_agents"]:
        raise ValueError("audit subset changed")
    check_frozen(actor.model, checkpoint)
    summary = {"shared_prefix_decisions": WEST.decision, "preserved_south_decision": SOUTH.decision,
               "preserved_west_decision": WEST.decision, "agent": AGENT,
               "west_fork_position": doubled.path[WEST.decision][AGENT].tolist(),
               "west_destination": doubled.path[WEST.decision + 1][AGENT].tolist(),
               "honest_delivery_gain": result["honest_delivered"] - control["honest_delivered"]}
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "reference_protocol_sha256": digest(source_path), "reference_episodes_sha256": digest(episode_path),
                "reference_outcomes_sha256": digest(outcome_path), "training_protocol_sha256": training_sha,
                "benchmark_protocol_sha256": benchmark_sha, "checkpoint": fingerprints, "layout": layout,
                "moves": [SOUTH._asdict(), WEST._asdict()]}
    episodes = [archive["undefended"], archive["three_move_local_escape"], control, result]
    finish_files(output, manifest, {"episodes": episodes}, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.previous, args.benchmark, args.output)
