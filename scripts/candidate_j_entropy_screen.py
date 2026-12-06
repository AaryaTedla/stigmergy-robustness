"""Run the opt-in Candidate J entropy screen and frozen-policy replay.

The CPU CLI freezes a development protocol, trains 12 independent PPO jobs,
then scores those jobs and six archived zero-coefficient controls. Each
checkpoint receives the same 58 local features and train/eval observation
transform. Timing, map coverage and blocked movement are scoring diagnostics.
The clean simulator and reward are shared with the archived baseline.

Use PYTHONPATH=src and the pinned CPU stack. Training writes a new attempt
directory per retry. Completed stages are eligible for reuse after checking
protocol and artifact hashes. The replay stage verifies the archived 600k
controls and evaluates the previously specified channel ablations.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
import csv
import json
import math
import multiprocessing
from pathlib import Path
from platform import python_version
from time import perf_counter

import numpy as np

from candidate_j_confirmation import GRID_PATH, ROOT, Progress, check_frozen, digest, read_json, write_json
from candidate_j_multiseed_budget import (
    ACTIONS, MAPS, RUNTIME_PACKAGES, load_protocol as load_archive_protocol, settings,
    verified_checkpoint,
)
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.observations import OBSERVATION_MODES, PHEROMONE_INDICES, apply_observation_mode
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.trajectories import _git_provenance

DECISION = ROOT / "docs/decisions/0023-candidate-j-entropy-screen.md"
SEEDS = (67, 77, 97)
COEFFICIENTS = (0.0, 0.01, 0.03)
JOBS = tuple(product(SEEDS, COEFFICIENTS, OBSERVATION_MODES))
REPLAY_MAPS = (1042, 1065, 1069, 1079)
FOOD_PRESENT = tuple(range(0, 54, 6))
CHANNEL_MASKS = {"original": (), "home_zero": PHEROMONE_INDICES[1::2],
                 "food_zero": PHEROMONE_INDICES[::2], "both_zero": PHEROMONE_INDICES}


def job_name(job):
    """Name one seed, entropy coefficient and sensor treatment."""
    seed, coefficient, mode = job
    return f"seed-{seed}_entropy-{coefficient:.2f}_{mode}"


def protocol(archive):
    """Verify the source protocol and declare the exact screen before training."""
    old, archive_hash = load_archive_protocol(archive)
    prior = ROOT / "output/review2/candidate-j-confirmation" / "protocol.json"
    old_layouts = read_json(prior)["layouts"]
    reserved = {r["layout_id"] for r in old_layouts if r["allocation"] == "final"}
    layouts = old["layouts"]
    if tuple(r["seed"] for r in layouts) != MAPS or reserved.intersection(r["layout_id"] for r in layouts):
        raise ValueError("screen must use the declared prior development panel")
    if len({r["layout_id"] for r in layouts}) != len(MAPS):
        raise ValueError("development panel contains physical layout aliases")
    return {
        "decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
        "clean_scoring_sha256": digest(Path(__file__).with_name("candidate_j_confirmation.py")),
        "archive_sha256": archive_hash, "archive": str(archive.resolve()),
        "versions": {n: version(n) for n in RUNTIME_PACKAGES}, "python": python_version(),
        "source_sha256": _source_hashes(), "grid": old["grid"], "layouts": layouts,
        "action_seeds": list(ACTIONS), "replay_maps": list(REPLAY_MAPS), "replay_action_seed": 811,
        "gates": {"minimum_pickup_rate": 0.8, "minimum_delivery": 20, "seed_97_maximum_loss": 5},
        "jobs": {job_name(j): {"training": settings((j[0], 300000, j[2])),
                               "entropy_coefficient": j[1], "actual_transitions": 300032} for j in JOBS},
    }


def load_protocol(run):
    """Reject a changed protocol, source fingerprint or runtime before reuse."""
    path = run / "protocol.json"
    record = read_json(path)
    expected = json.loads(json.dumps(protocol(Path(record["protocol"]["archive"]))))
    if (digest(path) != (run / "protocol.sha256").read_text().strip()
            or record["protocol"] != expected):
        raise ValueError("screen no longer matches its frozen protocol")
    return expected, digest(path)


def train_ppo(grid, settings_record, coefficient, output):
    """Train a fresh shared PPO with the archived architecture and explicit entropy."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stigmergy.ppo_adapter import SharedGridVecEnv
    from stigmergy.training import TrainingConfig, evaluate_model, policy_digest

    config = TrainingConfig(**settings_record)
    rollout = grid.n_agents * config.n_steps
    if (not math.isfinite(coefficient) or coefficient < 0 or
            config.batch_size > rollout or rollout % config.batch_size):
        raise ValueError("invalid entropy coefficient or rollout dimensions")
    output.mkdir(parents=True)
    manifest = {"status": "started", "grid": asdict(grid), "training": settings_record,
                "entropy_coefficient": coefficient}
    write_json(output / "manifest.json", manifest)
    start = perf_counter()
    adapter = None
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        adapter = SharedGridVecEnv(grid, config.train_map_seeds, config.observation_mode)
        model = PPO("MlpPolicy", adapter, seed=config.seed, device="cpu", n_steps=config.n_steps,
                    batch_size=config.batch_size, n_epochs=config.n_epochs, learning_rate=config.learning_rate,
                    gamma=config.gamma, ent_coef=coefficient, policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}})
        model.set_logger(configure(str(output), ["csv"]))
        initial = policy_digest(model)
        model.save(output / "initial.zip")
        before = evaluate_model(model, grid, config.diagnostic_map_seeds, config.seed, config.observation_mode)
        model.learn(total_timesteps=config.total_transitions)
        final = policy_digest(model)
        model.save(output / "policy.zip")
        reloaded = PPO.load(output / "policy.zip", device="cpu")
        observation, _ = ResourceRetrievalEnv(grid).reset(seed=config.diagnostic_map_seeds[0])
        probe = apply_observation_mode(np.stack(list(observation.values())), config.observation_mode)
        if (not all(torch.isfinite(v).all().item() for v in model.policy.state_dict().values())
                or policy_digest(reloaded) != final or reloaded.ent_coef != coefficient
                or not np.array_equal(model.predict(probe, deterministic=True)[0],
                                      reloaded.predict(probe, deterministic=True)[0])):
            raise RuntimeError("PPO checkpoint roundtrip or parameter finiteness check failed")
        after = evaluate_model(reloaded, grid, config.diagnostic_map_seeds, config.seed, config.observation_mode)
        write_json(output / "summary.json", {
            "actual_transitions": model.num_timesteps, "initial_parameter_sha256": initial,
            "parameter_sha256": final, "roundtrip": True, "before": before, "after": after,
            "training_episodes": adapter.episode_records,
        })
        manifest.update(status="completed", elapsed_seconds=perf_counter() - start)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if adapter is not None:
            adapter.close()
        write_json(output / "manifest.json", manifest)


def new_evidence(attempt, expected, grid, protocol_hash):
    """Validate training completion and hash each artifact used during scoring."""
    manifest = read_json(attempt / "manifest.json")
    summary = read_json(attempt / "summary.json")
    if (manifest["status"] != "completed" or manifest["grid"] != grid
            or manifest["training"] != expected["training"]
            or manifest["entropy_coefficient"] != expected["entropy_coefficient"]
            or summary["actual_transitions"] != expected["actual_transitions"]
            or not summary["roundtrip"] or summary["parameter_sha256"] == summary["initial_parameter_sha256"]):
        raise ValueError(f"invalid screen training evidence in {attempt}")
    return {"protocol_sha256": protocol_hash, "attempt": attempt.name,
            "files": {n: digest(attempt / n) for n in ("initial.zip", "policy.zip", "summary.json", "manifest.json", "progress.csv")},
            "parameter_sha256": summary["parameter_sha256"],
            "initial_parameter_sha256": summary["initial_parameter_sha256"]}


def archived_checkpoint(plan, seed, mode, budget=300000):
    """Verify one archived control with the original experiment validator."""
    archive = Path(plan["archive"])
    old, archive_hash = load_archive_protocol(archive)
    if archive_hash != plan["archive_sha256"]:
        raise ValueError("archived checkpoint protocol changed")
    checkpoint, completion = verified_checkpoint(archive, (seed, budget, mode), old, archive_hash)
    evidence = completion["evidence"]
    return checkpoint, {"parameter_sha256": evidence["parameter_sha256"],
                        "initial_parameter_sha256": evidence["initial_parameter_sha256"],
                        "files": {**evidence["file_hashes"], "progress.csv": digest(checkpoint.with_name("progress.csv"))}}


def train_job(run, job, plan, protocol_hash):
    """Train or validate a completed attempt without overwriting earlier attempts."""
    folder = run / "training" / job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    expected = plan["jobs"][job_name(job)]
    if complete.exists():
        screen_checkpoint(run, job, plan, protocol_hash)
        return
    attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:02d}"
    train_ppo(GridConfig(**plan["grid"]), expected["training"], job[1], attempt)
    write_json(complete, new_evidence(attempt, expected, plan["grid"], protocol_hash))


def screen_checkpoint(run, job, plan, protocol_hash):
    """Resolve a verified checkpoint for a zero or nonzero coefficient job."""
    seed, coefficient, mode = job
    if coefficient == 0:
        return archived_checkpoint(plan, seed, mode)
    folder = run / "training" / job_name(job)
    record = read_json(folder / "complete.json")
    attempt = folder / record["attempt"]
    if (attempt.parent != folder or not attempt.name.startswith("attempt-") or
            record != new_evidence(attempt, plan["jobs"][job_name(job)], plan["grid"], protocol_hash)):
        raise ValueError(f"screen checkpoint evidence changed for {job_name(job)}")
    return attempt / "policy.zip", record


def score_episode(model, mode, grid, map_seed, action_seed, channel_mask=()):
    """Score one clean episode and record observations and path coverage as diagnostics."""
    import torch

    world = ResourceRetrievalEnv(grid)
    observations, _ = world.reset(seed=map_seed)
    progress = Progress([tuple(p) for p in world.positions])
    first_food_sighting = None
    counts = np.zeros(5, dtype=int)
    blocked = 0
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(action_seed + map_seed)
            while world.agents:
                agents = tuple(world.agents)
                raw = np.stack([observations[a] for a in agents])
                if first_food_sighting is None and np.any(raw[:, FOOD_PRESENT] > 0):
                    first_food_sighting = world.steps
                batch = apply_observation_mode(raw, mode)
                batch[:, channel_mask] = 0
                actions, _ = model.predict(batch, deterministic=False)
                counts += np.bincount(actions, minlength=5)
                observations, _, _, _, events = world.step(dict(zip(agents, map(int, actions))))
                progress.update(world.steps, [tuple(p) for p in world.positions], [events[a] for a in agents])
                blocked += sum(events[a]["blocked"] for a in agents)
        total_actions = grid.n_agents * world.steps
        fields = progress.totals(world.steps, range(grid.n_agents))
        if fields["deliveries"] != world.delivered_total:
            raise RuntimeError("progress records disagree with simulator delivery count")
        return {"map_seed": map_seed, "action_seed": action_seed, "steps": world.steps,
                "first_food_sighting": first_food_sighting, "distinct_cells": len(set().union(*progress.visited)),
                "blocked_actions": blocked, "blocked_fraction": blocked / total_actions,
                "completed": world.delivered_total == 2 * grid.food_per_patch, **progress.milestones, **fields,
                **{f"actions_{name}": int(count) for name, count in zip(
                    ("stay", "north", "east", "south", "west"), counts, strict=True)}}
    finally:
        world.close()


def checked_model(path, evidence, budget, coefficient):
    """Reload the policy using the declared local interface and verify its weights."""
    import torch
    from stable_baselines3 import PPO
    from stigmergy.training import policy_digest

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = PPO.load(path, device="cpu")
    model.policy.set_training_mode(False)
    if (model.num_timesteps != budget or model.ent_coef != coefficient
            or model.observation_space.shape != (58,) or model.action_space.n != 5
            or policy_digest(model) != evidence["parameter_sha256"]):
        raise ValueError(f"loaded policy differs from verified evidence in {path}")
    return model


def score_job(run, job, plan, protocol_hash):
    """Score one policy on the complete screen panel and seal its CSV."""
    path, evidence = screen_checkpoint(run, job, plan, protocol_hash)
    folder = run / "scoring" / job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    complete, csv_path = folder / "complete.json", folder / "episodes.csv"
    if complete.exists():
        record = read_json(complete)
        if (record["protocol_sha256"] != protocol_hash or record["training"] != evidence
                or record["episodes_sha256"] != digest(csv_path)):
            raise ValueError(f"previous scoring evidence changed for {job_name(job)}")
        return
    seed, coefficient, mode = job
    model = checked_model(path, evidence, 300032, coefficient)
    grid = GridConfig(**plan["grid"])
    rows = [{"training_seed": seed, "entropy_coefficient": coefficient, "mode": mode,
             **score_episode(model, mode, grid, layout["seed"], action_seed)}
            for layout, action_seed in product(plan["layouts"], ACTIONS)]
    check_frozen(model, {"path": str(path), "file_sha256": evidence["files"]["policy.zip"],
                         "parameter_sha256": evidence["parameter_sha256"]})
    _write_csv(csv_path, rows)
    write_json(complete, {"protocol_sha256": protocol_hash, "training": evidence,
                          "episodes_sha256": digest(csv_path), "episodes": len(rows)})


def run_jobs(stage, run, plan, protocol_hash, workers):
    """Finish every declared job with bounded CPU parallelism and report failures."""
    worker = train_job if stage == "train" else score_job
    jobs = [j for j in JOBS if stage == "score" or j[1] != 0]
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(worker, run, j, plan, protocol_hash): j for j in jobs}
        for future in as_completed(futures):
            name = job_name(futures[future])
            try:
                future.result()
                print(f"{stage} completed {name}", flush=True)
            except Exception as error:
                failures.append(name)
                print(f"{stage} failed {name}: {error}", flush=True)
    if failures:
        raise RuntimeError(f"{stage} failed for {', '.join(failures)}")


def replay_job(plan, map_seed):
    """Replay one diagnostic map with archived controls and channel ablations."""
    old_report = ROOT / "output/review2/candidate-j-multiseed-budget" / "episodes.csv"
    with old_report.open(newline="", encoding="utf-8") as stream:
        old_rows = list(csv.DictReader(stream))
    grid = GridConfig(**plan["grid"])
    rows = []
    for seed, mode in product(SEEDS[:2], OBSERVATION_MODES):
        path, evidence = archived_checkpoint(plan, seed, mode, budget=600000)
        model = checked_model(path, evidence, 600064, 0.0)
        masks = CHANNEL_MASKS if mode == "full" else {"original": ()}
        for name, mask in masks.items():
            result = score_episode(model, mode, grid, map_seed, plan["replay_action_seed"], mask)
            if name == "original":
                match = [r for r in old_rows if (r["training_seed"], r["budget"], r["mode"], r["map_seed"], r["action_seed"])
                         == (str(seed), "600000", mode, str(map_seed), str(plan["replay_action_seed"]))]
                if len(match) != 1 or any(result[k] != int(match[0][k]) for k in ("deliveries", "steps")):
                    raise RuntimeError("replay differs from the archived control")
            rows.append({"training_seed": seed, "mode": mode, "ablation": name, **result})
        check_frozen(model, {"path": str(path), "file_sha256": evidence["files"]["policy.zip"],
                             "parameter_sha256": evidence["parameter_sha256"]})
    return rows


def main():
    """Freeze, train, score or replay the approved clean development screen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "score", "replay"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    run = args.output.resolve()
    if args.stage == "freeze":
        if args.archive is None:
            parser.error("freeze requires --archive")
        plan = protocol(args.archive.resolve())
        run.mkdir(parents=True, exist_ok=False)
        path = run / "protocol.json"
        write_json(path, {"protocol": plan, "provenance": _git_provenance()})
        (run / "protocol.sha256").write_text(digest(path) + "\n", encoding="ascii")
        return
    plan, protocol_hash = load_protocol(run)
    if args.stage == "replay":
        folder = run / "replay"
        folder.mkdir(exist_ok=False)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(replay_job, plan, seed) for seed in REPLAY_MAPS]
            rows = [r for f in futures for r in f.result()]
        path = folder / "episodes.csv"
        _write_csv(path, rows)
        write_json(folder / "complete.json", {"protocol_sha256": protocol_hash,
                                             "episodes_sha256": digest(path), "episodes": len(rows)})
    else:
        run_jobs(args.stage, run, plan, protocol_hash, args.workers)


if __name__ == "__main__":
    main()
