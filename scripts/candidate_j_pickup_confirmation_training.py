"""Freeze the independent direct-pickup comparison and train its PPO policies.

Use the pinned CPU environment and PYTHONPATH=src:scripts. Supply the earlier
alarm-gate and 32-step-cooldown work directories plus a fresh work directory.
The protocol binds the reviewed controller code, training settings, benchmark,
physical layout inventory and scoring keys before PPO starts. The eight
explicit food-pair layouts are reserved here for development scoring only.
Existing mixed-curriculum training handles checkpoint validation and resume.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

from candidate_j_confirmation import ROOT, digest, read_json, write_json
from candidate_j_cooldown_training import INVENTORY, fresh_layouts, read_frozen as read_cooldown
from candidate_j_mixed_curriculum import job_name, settings, train_job
from candidate_j_persistent_search_loop import verified_table

DECISION = ROOT / "docs/decisions/0049-candidate-j-direct-pickup-confirmation.md"
PICKUP_REFERENCE = ROOT / "output/review2/candidate-j-direct-pickup"
SEEDS = (407, 417, 427, 437, 447)
ACTIONS = (1013, 2013, 3013)
JOBS = tuple((seed, "mixed", "full") for seed in SEEDS)
FOOD = (((5, 7), (5, 8)), ((8, 4), (8, 5)), ((3, 9), (4, 9)), ((6, 6), (7, 6)),
        ((4, 9), (4, 10)), ((10, 3), (10, 4)), ((3, 10), (4, 10)), ((9, 4), (10, 4)))


def scoring_layouts(older, recent):
    """Apply the existing physical-exclusion logic to both prior layout panels."""
    combined = {**older, "layouts": {**older["layouts"], "recent_shorter": recent["layouts"]["shorter"]}}
    layouts = fresh_layouts(combined, read_json(INVENTORY)["layouts"])
    if tuple(tuple(map(tuple, layout["food"])) for layout in layouts) != FOOD:
        raise ValueError("unused physical layouts differ from Decision 0049")
    return [{**layout, "seed": 32000 + i} for i, layout in enumerate(layouts)]


def declaration(previous, cooldown):
    """Freeze the exact previously evaluated controllers and fresh scoring keys."""
    earlier, earlier_sha = read_cooldown(previous, cooldown)
    old_path = previous / "protocol.json"
    old = read_json(old_path)
    gate_path = verified_table(PICKUP_REFERENCE / "gate", "protocol.json")
    gate = read_json(gate_path)
    if gate["training_protocol_sha256"] != earlier_sha:
        raise ValueError("prior development gate uses a different training protocol")
    diagnostic_path = verified_table(PICKUP_REFERENCE / "diagnostic", "protocol.json")
    # Decision 0048 checks both reviewed controller versions before binding
    # the transitive local helpers used by the confirmation runner.
    scripts = Path(__file__).resolve().parent
    names = ("candidate_j_direct_pickup.py", "candidate_j_local_escape.py", "candidate_j_seed_317_retrieval_audit.py",
             "candidate_j_boundary_screen.py", "candidate_j_initial_cooldown.py", "candidate_j_timeout_phases.py",
             "candidate_j_timeout_recovery.py", "candidate_j_override_audit.py", "candidate_j_mixed_curriculum.py")
    sources = {name: digest(scripts / name) for name in names}
    if (gate["runner_sha256"] != sources["candidate_j_direct_pickup.py"]
            or read_json(diagnostic_path)["runner_sha256"] != sources["candidate_j_direct_pickup.py"]):
        raise ValueError("direct-pickup implementation differs from Decision 0048")
    prior_escape = ROOT / "output/review2/candidate-j-local-escape/evidence"
    if read_json(verified_table(prior_escape, "protocol.json"))["runner_sha256"] != sources["candidate_j_local_escape.py"]:
        raise ValueError("three-move escape differs from Decision 0045")
    training = {job_name(job): settings((job[0], 500000, "full")) for job in JOBS}
    original = earlier["training"]["seed-357_mixed_full"]
    for seed, values in zip(SEEDS, training.values(), strict=True):
        if values != {**original, "seed": seed}:
            raise ValueError("confirmation training changed beyond the policy seed")
    return {"decision_sha256": digest(DECISION), "training_runner_sha256": digest(Path(__file__)),
            "frozen_sources": sources, "previous_protocol_sha256": digest(old_path),
            "earlier_training_protocol_sha256": earlier_sha, "reference_gate_protocol_sha256": digest(gate_path),
            "layout_inventory_sha256": digest(INVENTORY), "policy_seeds": list(SEEDS), "training": training,
            **{k: earlier[k] for k in ("benchmark_protocol_sha256", "visible_strength_cutoff", "strength_model_sha256",
                                       "grid", "warmup_panels", "thresholds", "actual_agent_transitions",
                                       "mixed_reset_period", "early_target_snapshot")},
            "layouts": {"shorter": scoring_layouts(old, earlier)}, "actions": {"shorter": list(ACTIONS)}}


def read_frozen(previous, cooldown, output):
    """Reject a changed controller, training configuration or physical panel."""
    path = output / "protocol.json"
    manifest = read_json(path)
    if manifest != declaration(previous, cooldown):
        raise ValueError("confirmation protocol differs from its frozen source declaration")
    return manifest, digest(path)


def run(previous, cooldown, output, workers):
    """Freeze all settings, then train or verify the five declared policy jobs."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if not path.exists():
        write_json(path, declaration(previous, cooldown))
    plan, protocol_sha = read_frozen(previous, cooldown, output)
    print(f"Frozen {len(plan['layouts']['shorter'])} layouts and {len(JOBS)} independent training jobs", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(train_job, output, job, plan, protocol_sha): job[0] for job in JOBS}
        for future in as_completed(pending):
            future.result()
            print(f"Verified checkpoint for seed {pending[future]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("cooldown", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.previous, args.cooldown, args.output, args.workers)
