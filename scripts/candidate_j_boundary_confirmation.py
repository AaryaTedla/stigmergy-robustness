"""Confirm Candidate J's local boundary-action mask on unused development layouts.

Freeze records the passing screen, layout identities, runtime and exact
training matrix before any confirmation job. Train runs the original or
boundary-masked PPO with the same 58 local inputs and declared pheromone mode.
Score evaluates both actor types with their original action rule, plus a
boundary-legal random baseline. Output contains food delivery and progress
metrics in simulator steps. No perturbations are applied.

Use PYTHONPATH=src, the pinned CPU stack and sb3-contrib==2.7.1. Each stage
uses bounded parallel workers. Retries preserve training attempt directories
and validate completed checkpoint and scoring hashes before reuse.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import product
import json
import multiprocessing
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from candidate_j_boundary_screen import MaskedPredictor, legal_actions, load_plan as load_screen, train_boundary
from candidate_j_confirmation import ROOT, build_inventory, check_frozen, clean_episode, digest, read_json, write_json
from candidate_j_entropy_screen import checked_model, train_ppo
from candidate_j_multiseed_budget import settings
from stigmergy.environment import GridConfig
from stigmergy.observations import OBSERVATION_MODES
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.training import policy_digest
from stigmergy.trajectories import _git_provenance

DECISION = ROOT / "docs/decisions/0025-candidate-j-boundary-mask-confirmation.md"
PRIOR = ROOT / "output/review2/candidate-j-confirmation"
SEEDS = (107, 117, 127, 137, 147)
MAPS = (1087, 1092, 1113, 1120, 1134, 1146, 1213, 1258)
ACTIONS = (919, 1919, 2919)
CONDITIONS = ("control", "boundary_mask")
JOBS = tuple(product(SEEDS, CONDITIONS, OBSERVATION_MODES))


class LocalRandom:
    """Sample uniformly among the actions legal in the current local crop."""

    def predict(self, observations, deterministic=False):
        import torch

        if deterministic:
            raise ValueError("the random reference has only sampled trials")
        weights = torch.from_numpy(legal_actions(observations).astype(np.float32))
        return torch.multinomial(weights, 1).squeeze(1).numpy(), None


def tag(job):
    """Name one fixed training seed, action condition, and observation mode."""
    return f"seed-{job[0]}_{job[1]}_{job[2]}"


def fresh_layouts(grid, screen):
    """Check balanced physical layout IDs against earlier allocations and reservations."""
    old = read_json(PRIOR / "protocol.json")
    seed47 = read_json(PRIOR / "budget-protocol.json")
    inventory = build_inventory(grid)
    if (json.loads(json.dumps(inventory)) != old["layouts"] or
            seed47["parent_protocol_sha256"] != digest(PRIOR / "protocol.json")):
        raise ValueError("historical layout identities differ from the current simulator")
    screened = {r["layout_id"] for r in screen["layouts"]}
    excluded = {r["layout_id"] for r in inventory
                if r["allocation"] != "available" or r["seed"] in seed47["map_seeds"]} | screened
    lookup = {r["seed"]: r for r in inventory}
    layouts = [lookup[seed] for seed in MAPS]
    identities = {r["layout_id"] for r in layouts}
    strata = Counter((r["orientation"], r["distance"] <= 13) for r in layouts)
    if len(identities) != len(MAPS) or identities & excluded or sorted(strata.values()) != [2, 2, 2, 2]:
        raise ValueError("confirmation layouts must be distinct, unused, and balanced")
    return layouts


def protocol(screen_run, report):
    """Bind the design to verified screen results and freeze the full run matrix."""
    screen, screen_hash = load_screen(screen_run)
    verdict = read_json(report)
    if verdict["protocol_sha256"] != screen_hash or not verdict["screen_passed"]:
        raise ValueError("confirmation requires the verified passing development screen")
    return {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
            "screen_protocol_sha256": screen_hash, "screen_result_sha256": digest(report),
            "screen_run": str(screen_run), "screen_result": str(report), "grid": screen["grid"],
            "score_sha256": digest(Path(__file__).with_name("candidate_j_confirmation.py")),
            "boundary_mask_sha256": digest(Path(__file__).with_name("candidate_j_boundary_screen.py")),
            "original_trainer_sha256": digest(Path(__file__).with_name("candidate_j_entropy_screen.py")),
            "source_sha256": _source_hashes(), "sb3_contrib_version": version("sb3-contrib"),
            "layouts": fresh_layouts(GridConfig(**screen["grid"]), screen),
            "action_seeds": list(ACTIONS), "training": {tag(j): settings((j[0], 300000, j[2])) for j in JOBS},
            "agent_transitions": 300032, "bootstrap_draws": 20000, "bootstrap_seed": 20261206,
            "gate": {"minimum_gain": 5, "minimum_positive_seeds": 4, "minimum_pickup_rate": 0.8}}


def load_plan(run):
    """Verify the frozen protocol and all source identities on resume."""
    p = run / "protocol.json"
    plan = read_json(p)["protocol"]
    expected = protocol(Path(plan["screen_run"]), Path(plan["screen_result"]))
    if plan != json.loads(json.dumps(expected)) or digest(p) != (run / "protocol.sha256").read_text().strip():
        raise ValueError("confirmation protocol or source implementation changed")
    return plan, digest(p)


def training_evidence(run, job, plan, attempt):
    """Read algorithm-specific metadata and normalize verified checkpoint evidence."""
    if job[1] == "control":
        data = read_json(attempt / "summary.json")
        manifest = read_json(attempt / "manifest.json")
        if manifest["entropy_coefficient"] != 0.0:
            raise ValueError("control used a nonzero entropy coefficient")
        evidence_paths = ("summary.json", "manifest.json")
        config = manifest["training"]
        seen = data["actual_transitions"]
    else:
        data = read_json(attempt / "training.json")
        manifest = data
        evidence_paths = ("training.json",)
        config = data["training"]
        seen = data["actual_agent_transitions"]
    if (manifest["status"] != "completed" or config != plan["training"][tag(job)]
            or seen != plan["agent_transitions"] or not data["roundtrip"]
            or data["parameter_sha256"] == data["initial_parameter_sha256"]):
        raise ValueError(f"training evidence mismatch for {tag(job)}")
    path = attempt / "policy.zip"
    file_hash = digest(path)
    if job[1] == "boundary_mask" and data["file_sha256"] != file_hash:
        raise ValueError("action-mask checkpoint bytes changed")
    return {"path": str(path.relative_to(run)), "agent_transitions": seen, "file_sha256": file_hash,
            "parameter_sha256": data["parameter_sha256"],
            "initial_parameter_sha256": data["initial_parameter_sha256"],
            "file_metadata_sha256": {name: digest(attempt / name) for name in evidence_paths}}


def verified(run, job, plan, protocol_hash):
    """Require an accepted attempt with intact byte and metadata hashes."""
    parent = run / "training" / tag(job)
    complete = read_json(parent / "complete.json")
    attempt = parent / complete["attempt"]
    if attempt.parent != parent or not attempt.name.startswith("attempt-"):
        raise ValueError(f"invalid attempt path for {tag(job)}")
    evidence = training_evidence(run, job, plan, attempt)
    if complete["protocol_sha256"] != protocol_hash or complete["evidence"] != evidence:
        raise ValueError(f"accepted training evidence changed for {tag(job)}")
    return run / evidence["path"], evidence


def train_job(run, job, plan, protocol_hash):
    """Train the declared condition or validate a previously accepted checkpoint."""
    parent = run / "training" / tag(job)
    parent.mkdir(parents=True, exist_ok=True)
    marker = parent / "complete.json"
    if marker.exists():
        verified(run, job, plan, protocol_hash)
        return
    attempt = parent / f"attempt-{len(list(parent.glob('attempt-*'))) + 1:02d}"
    grid, training = GridConfig(**plan["grid"]), plan["training"][tag(job)]
    if job[1] == "control":
        train_ppo(grid, training, 0.0, attempt)
    else:
        train_boundary(grid, training, attempt)
    write_json(marker, {"protocol_sha256": protocol_hash, "attempt": attempt.name,
                        "evidence": training_evidence(run, job, plan, attempt)})


def score_job(run, job, plan, protocol_hash):
    """Score one verified checkpoint across sampled and deterministic cases."""
    import torch

    folder = run / "scores" / tag(job)
    folder.mkdir(parents=True, exist_ok=True)
    marker, episode_csv = folder / "complete.json", folder / "episodes.csv"
    path, evidence = verified(run, job, plan, protocol_hash)
    if marker.exists():
        saved = read_json(marker)
        if (saved["protocol_sha256"] != protocol_hash or saved["checkpoint"] != evidence
                or saved["episodes_sha256"] != digest(episode_csv)):
            raise ValueError(f"accepted scoring evidence changed for {tag(job)}")
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed, condition, mode = job
    if condition == "control":
        model = checked_model(path, {"parameter_sha256": evidence["parameter_sha256"]}, 300032, 0.0)
        predictor = model
    else:
        model = MaskablePPO.load(path, device="cpu")
        predictor = MaskedPredictor(model)
        if (policy_digest(model) != evidence["parameter_sha256"] or model.ent_coef != 0.0
                or model.num_timesteps != 300032 or model.observation_space.shape != (58,)
                or model.action_space.n != 5):
            raise ValueError(f"loaded masked policy differs from training for {tag(job)}")
    grid = GridConfig(**plan["grid"])
    rows = [{"training_seed": seed, "condition": condition, "mode": mode,
             **clean_episode(predictor, mode, grid, m, a)}
            for m, a in product(MAPS, (*ACTIONS, None))]
    check_frozen(model, {"path": str(path), **{k: evidence[k] for k in ("file_sha256", "parameter_sha256")}})
    _write_csv(episode_csv, rows)
    write_json(marker, {"protocol_sha256": protocol_hash, "checkpoint": evidence,
                        "episodes_sha256": digest(episode_csv)})


def execute(stage, run, plan, protocol_hash, workers):
    """Run every declared job with bounded parallelism and report failures."""
    worker = train_job if stage == "train" else score_job
    errors = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(worker, run, job, plan, protocol_hash): job for job in JOBS}
        for future in as_completed(futures):
            name = tag(futures[future])
            try:
                future.result()
                print(f"{stage} completed {name}", flush=True)
            except Exception as error:
                print(f"{stage} failed {name}: {error}", flush=True)
                errors.append(name)
    if errors:
        raise RuntimeError(f"{stage} failed for {', '.join(errors)}")


def main():
    """Freeze, train or score the confirmation without using reserved layouts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "score"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--screen-run", type=Path)
    parser.add_argument("--screen-result", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage == "freeze":
        if args.screen_run is None or args.screen_result is None:
            parser.error("freeze requires --screen-run and --screen-result")
        plan = protocol(args.screen_run.resolve(), args.screen_result.resolve())
        run.mkdir(parents=True)
        path = run / "protocol.json"
        write_json(path, {"protocol": plan, "provenance": _git_provenance()})
        (run / "protocol.sha256").write_text(digest(path) + "\n", encoding="ascii")
        return
    plan, protocol_hash = load_plan(run)
    execute(args.stage, run, plan, protocol_hash, args.workers)
    if args.stage == "score":
        random_path = run / "random_episodes.csv"
        if not random_path.exists():
            grid = GridConfig(**plan["grid"])
            _write_csv(random_path, [{"training_seed": None, "condition": "boundary_mask", "mode": "random",
                                     **clean_episode(LocalRandom(), "full", grid, m, a)}
                                    for m, a in product(MAPS, ACTIONS)])
            write_json(run / "random-complete.json", {"episodes_sha256": digest(random_path),
                                                     "protocol_sha256": protocol_hash})


if __name__ == "__main__":
    main()
