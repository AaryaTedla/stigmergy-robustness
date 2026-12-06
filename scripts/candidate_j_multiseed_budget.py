"""Train and score the preregistered five-seed Candidate J budget comparison.

Use the pinned CPU stack and PYTHONPATH=src. The freeze command checks the
physical layout allocation and writes the protocol to a new run directory.
Train creates fresh shared PPO checkpoints per training seed, requested agent
transition budget and observation mode. Score evaluates those checkpoints on
paired clean maps and action seeds. A missing action seed selects deterministic
PPO. Each episode row concerns one simulated world with four agents. Policies
consume only their 58 local inputs, with the existing 18-value mask applied
for masked PPO. Delivery counts and retrieval timing are evaluation outputs.

Train and score run up to four independent worker processes. Each training
retry writes a new attempt directory. Completed stages are checked against the
frozen protocol and artifact hashes before reuse.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
import json
import multiprocessing
from pathlib import Path
from platform import python_version

from candidate_j_confirmation import (
    GRID_PATH, ROOT, build_inventory, check_frozen, clean_episode, digest,
    read_json, training_settings, write_json,
)
from stigmergy.environment import GridConfig
from stigmergy.observations import OBSERVATION_MODES
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.trajectories import _git_provenance

DECISION = ROOT / "docs/decisions/0022-candidate-j-multi-seed-budget-comparison.md"
PREVIOUS = ROOT / "output/review2/candidate-j-confirmation"
SEEDS = (57, 67, 77, 87, 97)
MAPS = (1042, 1065, 1069, 1072, 1076, 1079, 1084, 1089, 1095, 1098, 1126, 1142)
ACTIONS = (811, 1811, 2811)
ACTUAL = {300000: 300032, 600000: 600064}
JOBS = tuple(product(SEEDS, ACTUAL, OBSERVATION_MODES))
MINIMUM_GAIN = 5.0
MINIMUM_IMPROVED_SEEDS = 4
RUNTIME_PACKAGES = ("numpy", "gymnasium", "pettingzoo", "torch", "stable-baselines3")


def job_name(job):
    """Return a stable directory name for one policy seed, budget and mode."""
    seed, budget, mode = job
    return f"seed-{seed}_{budget}_{mode}"


def settings(job):
    """Derive the original Candidate J settings with only the declared job factors."""
    seed, budget, mode = job
    return {**training_settings(seed, mode), "total_transitions": budget}


def select_layouts(grid, parent, prior_budget, parent_hash):
    """Verify the new panel against physical geometry, aliases and prior allocations."""
    inventory = build_inventory(grid)
    if (json.loads(json.dumps(inventory)) != parent["layouts"]
            or prior_budget["parent_protocol_sha256"] != parent_hash):
        raise ValueError("archived panels do not match the Candidate J geometry inventory")
    available = {row["seed"]: row for row in inventory if row["allocation"] == "available"}
    previous_budget = set(prior_budget["map_seeds"])
    if len(previous_budget) != 8 or not previous_budget <= available.keys():
        raise ValueError("invalid seed-47 archived layout allocation")

    selected = [available[m] for m in MAPS if m in available and m not in previous_budget]
    excluded_ids = {r["layout_id"] for r in inventory
                    if r["allocation"] != "available" or r["seed"] in previous_budget}
    selected_ids = {r["layout_id"] for r in selected}
    strata = Counter((r["orientation"], r["distance"] <= 13) for r in selected)
    if (len(selected_ids) != len(selected) or len(selected) != 12
            or selected_ids & excluded_ids or sorted(strata.values()) != [3, 3, 3, 3]):
        raise ValueError("the 12 planned layouts must be fresh, unique and balanced")
    return selected


def protocol():
    """Construct the reproducible portion of the pretraining declaration."""
    grid = GridConfig(**read_json(GRID_PATH))
    parent_path = PREVIOUS / "protocol.json"
    prior_budget_path = PREVIOUS / "budget-protocol.json"
    parent_hash = digest(parent_path)
    parent = read_json(parent_path)
    if parent_hash != (PREVIOUS / "protocol.sha256").read_text().strip():
        raise ValueError("archived layout protocol hash mismatch")
    return {
        "decision_sha256": digest(DECISION),
        "runner_sha256": digest(Path(__file__)),
        "clean_scoring_sha256": digest(Path(__file__).with_name("candidate_j_confirmation.py")),
        "grid_sha256": digest(GRID_PATH),
        "training_lock_sha256": digest(ROOT / "requirements-training.lock"),
        "training_dev_lock_sha256": digest(ROOT / "requirements-dev.lock"),
        "source_sha256": _source_hashes(),
        "parent_protocol_sha256": parent_hash,
        "seed_47_protocol_sha256": digest(prior_budget_path),
        "grid": asdict(grid),
        "layouts": select_layouts(grid, parent, read_json(prior_budget_path), parent_hash),
        "action_seeds": list(ACTIONS),
        "deterministic_trials_per_checkpoint_layout": 1,
        "jobs": {job_name(j): {"training": settings(j), "actual_agent_transitions": ACTUAL[j[1]]}
                 for j in JOBS},
        "primary_gate": {"minimum_mean_gain": MINIMUM_GAIN, "minimum_positive_seeds": MINIMUM_IMPROVED_SEEDS,
                         "require_positive_interval_lower_endpoint": True, "bootstrap_draws": 20000,
                         "bootstrap_seed": 20261206},
        "runtime": {"python": python_version(), **{name: version(name) for name in RUNTIME_PACKAGES}},
    }


def load_protocol(run):
    """Reject a changed frozen protocol, runtime, or relevant source before proceeding."""
    path = run / "protocol.json"
    plan = read_json(path)
    if (digest(path) != (run / "protocol.sha256").read_text().strip()
            or plan["protocol"] != json.loads(json.dumps(protocol()))):
        raise ValueError("run no longer matches its frozen experiment protocol")
    return plan["protocol"], digest(path)


def verify_training(attempt, expected, plan):
    """Validate one completed attempt and capture its immutable file and parameter evidence."""
    manifest = read_json(attempt / "manifest.json")
    result = read_json(attempt / "summary.json")
    runtime = plan["runtime"]
    if (manifest["status"] != "completed" or manifest["training_config"] != expected["training"]
            or manifest["grid_config"] != plan["grid"]
            or manifest["source_sha256"] != plan["source_sha256"]
            or manifest["python"] != runtime["python"]
            or manifest["versions"] != {k: runtime[k] for k in RUNTIME_PACKAGES}
            or result["requested_agent_transitions"] != expected["training"]["total_transitions"]
            or result["actual_agent_transitions"] != expected["actual_agent_transitions"]
            or not result["checkpoint_roundtrip"] or not result["parameters_changed"]):
        raise ValueError(f"training evidence differs from the frozen job at {attempt}")
    files = ("manifest.json", "summary.json", "initial.zip", "policy.zip")
    return {"file_hashes": {name: digest(attempt / name) for name in files},
            "parameter_sha256": result["final_parameter_sha256"],
            "initial_parameter_sha256": result["initial_parameter_sha256"],
            "elapsed_seconds": manifest["elapsed_seconds"]}


def verified_checkpoint(run, job, plan, protocol_hash):
    """Resolve an accepted attempt and verify it against its completion record."""
    folder = run / "training" / job_name(job)
    complete = read_json(folder / "complete.json")
    path = folder / complete["attempt"]
    if (not path.is_relative_to(folder) or path.parent != folder
            or not path.name.startswith("attempt-")
            or complete["protocol_sha256"] != protocol_hash
            or complete["evidence"] != verify_training(path, plan["jobs"][job_name(job)], plan)):
        raise ValueError(f"accepted checkpoint evidence changed for {job_name(job)}")
    return path / "policy.zip", complete


def train_job(run, job, plan, protocol_hash):
    """Train one policy from scratch, retaining partial attempts on failure."""
    from stigmergy.training import run_training

    folder = run / "training" / job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    if complete.exists():
        verified_checkpoint(run, job, plan, protocol_hash)
        return
    expected = plan["jobs"][job_name(job)]
    attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:02d}"
    settings_path = folder / "settings.json"
    write_json(settings_path, expected["training"])
    run_training(GRID_PATH, settings_path, attempt)
    evidence = verify_training(attempt, expected, plan)
    write_json(complete, {"attempt": attempt.name, "protocol_sha256": protocol_hash, "evidence": evidence})


def score_job(run, job, plan, protocol_hash):
    """Score a policy against every declared episode key and verify frozen policy state."""
    import torch
    from stable_baselines3 import PPO
    from stigmergy.training import policy_digest

    checkpoint, record = verified_checkpoint(run, job, plan, protocol_hash)
    evidence = record["evidence"]
    folder = run / "scoring" / job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    csv_path = folder / "episodes.csv"
    if complete.exists():
        saved = read_json(complete)
        if (saved["protocol_sha256"] != protocol_hash or saved["training"] != record
                or saved["episodes_sha256"] != digest(csv_path)):
            raise ValueError(f"accepted scoring evidence changed for {job_name(job)}")
        return
    seed, budget, mode = job
    grid = GridConfig(**plan["grid"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = PPO.load(checkpoint, device="cpu")
    model.policy.set_training_mode(False)
    if (policy_digest(model) != evidence["parameter_sha256"]
            or model.observation_space.shape != (58,) or model.action_space.n != 5
            or model.num_timesteps != ACTUAL[budget]):
        raise ValueError(f"loaded policy metadata differs for {job_name(job)}")

    rows = [{"training_seed": seed, "budget": budget, "mode": mode,
             **clean_episode(model, mode, grid, layout["seed"], action_seed)}
            for layout, action_seed in product(plan["layouts"], (*ACTIONS, None))]
    check_frozen(model, {"path": str(checkpoint), "file_sha256": evidence["file_hashes"]["policy.zip"],
                         "parameter_sha256": evidence["parameter_sha256"]})
    _write_csv(csv_path, rows)
    write_json(complete, {"protocol_sha256": protocol_hash, "training": record,
                          "episodes_sha256": digest(csv_path), "episodes": len(rows)})


def run_jobs(stage, run, plan, protocol_hash, workers):
    """Execute all frozen jobs with bounded concurrency and surface failed attempts."""
    worker = train_job if stage == "train" else score_job
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(worker, run, job, plan, protocol_hash): job for job in JOBS}
        for future in as_completed(pending):
            name = job_name(pending[future])
            try:
                future.result()
                print(f"{stage} completed {name}", flush=True)
            except Exception as error:
                failures.append(name)
                print(f"{stage} failed {name}: {error}", flush=True)
    if failures:
        raise RuntimeError(f"{stage} failed for {', '.join(failures)}")


def main():
    """Freeze or execute a complete seed/budget/mode matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "score"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    run = args.output.resolve()
    if args.stage == "freeze":
        plan = protocol()
        run.mkdir(parents=True, exist_ok=False)
        path = run / "protocol.json"
        write_json(path, {"protocol": plan, "provenance": _git_provenance()})
        (run / "protocol.sha256").write_text(digest(path) + "\n", encoding="ascii")
    else:
        plan, protocol_hash = load_protocol(run)
        if args.stage == "score":
            for job in JOBS:
                verified_checkpoint(run, job, plan, protocol_hash)
        run_jobs(args.stage, run, plan, protocol_hash, args.workers)


if __name__ == "__main__":
    main()
