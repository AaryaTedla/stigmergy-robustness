"""Freeze and train the independent PPO seeds for the alarm-gate comparison.

Pass the prior mixed-curriculum work directory and a fresh work path.
Use the pinned CPU stack with PYTHONPATH=src:scripts. The runner binds
the earlier training plan, scenario and alarm-gated controller before
training. Its only training change is the declared policy seed. Workers
reuse the existing curriculum trainer and checkpoint checks. Outputs
stay in the work directory for the matched evaluation stage.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

from candidate_j_confirmation import ROOT, digest, read_json, write_json
from candidate_j_mixed_curriculum import job_name, settings, train_job
from candidate_j_persistent_search_loop import verified_table
from candidate_j_timeout_phases import ALARM_REPORT

DECISION = ROOT / "docs/decisions/0041-candidate-j-alarm-gate-and-multistep-trails.md"
PRIOR = ROOT / "output/review2/candidate-j-timeout-phases"
SEEDS = (307, 317, 327, 337, 347)
JOBS = tuple((seed, "mixed", "full") for seed in SEEDS)


def declaration(previous):
    """Derive the same training and evaluation settings for the frozen new seeds."""
    prior_plan = previous / "protocol.json"
    old = read_json(prior_plan)
    reference = verified_table(PRIOR / "recovery", "protocol.json")
    binding = read_json(reference)
    if (binding["training_protocol_sha256"] != digest(prior_plan)
            or binding["strength_model_sha256"] != digest(verified_table(ALARM_REPORT, "frozen-models.json"))):
        raise ValueError("prior mixed training plan or alarm model differs from Decision 0040")
    original = old["training"]["seed-257_mixed_full"]
    training = {job_name(job): settings((job[0], 500000, "full")) for job in JOBS}
    if any(record != {**original, "seed": seed} for seed, record in zip(SEEDS, training.values(), strict=True)):
        raise ValueError("new curriculum differs from the reference beyond policy seed")
    helpers = ("candidate_j_mixed_curriculum.py", "candidate_j_timeout_recovery.py", "candidate_j_timeout_phases.py")
    script = Path(__file__).resolve()
    return {"decision_sha256": digest(DECISION), "training_runner_sha256": digest(script),
            "source_sha256": {name: digest(script.with_name(name)) for name in helpers},
            "previous_training_protocol_sha256": digest(prior_plan),
            "reference_phase_protocol_sha256": digest(reference),
            "benchmark_protocol_sha256": binding["benchmark_protocol_sha256"],
            "strength_model_sha256": binding["strength_model_sha256"],
            "visible_strength_cutoff": binding["visible_strength_cutoff"],
            **{k: old[k] for k in ("grid", "warmup_panels", "thresholds", "actual_agent_transitions",
                                  "layouts", "mixed_reset_period", "early_target_snapshot")},
            "actions": {band: actions[:3] for band, actions in old["actions"].items()},
            "policy_seeds": list(SEEDS), "training": training}


def read_frozen(previous, work):
    """Reject a changed seed declaration, controller or training implementation."""
    path = work / "protocol.json"
    saved = read_json(path)
    if saved != declaration(previous):
        raise ValueError("fresh-seed comparison differs from its frozen declaration")
    return saved, digest(path)


def run(previous, work, workers):
    """Freeze settings before training, then run or verify all five jobs."""
    work.mkdir(parents=True, exist_ok=True)
    path = work / "protocol.json"
    if not path.exists():
        write_json(path, declaration(previous))
    plan, protocol_hash = read_frozen(previous, work)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(train_job, work, job, plan, protocol_hash): job[0] for job in JOBS}
        for future in as_completed(jobs):
            future.result()
            print(f"Verified fresh full-input checkpoint for seed {jobs[future]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.previous, args.work, args.workers)
