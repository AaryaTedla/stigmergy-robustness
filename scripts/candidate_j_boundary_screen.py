"""Train and evaluate Candidate J with local boundary-action masking.

The five-action Boolean mask comes from the boundary indicators in the
existing 58-feature local observation. True denotes a legal action. Both
pheromone input modes use the same rule for policy training and evaluation.
This standalone experiment preserves the archived PPO trainer, environment
and reward, and uses the pinned SB3 Contrib MaskablePPO implementation.

Use PYTHONPATH=src and the pinned CPU stack plus sb3-contrib==2.7.1.
Freeze a new run directory, then train, score, and publish. Training stages
write new attempt directories after a failure. Evaluation artifacts are
verified against the frozen stage and checkpoint hashes before reuse.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter
import csv
import json
import multiprocessing

import numpy as np
from sb3_contrib import MaskablePPO

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json, write_json
from candidate_j_entropy_screen import archived_checkpoint, checked_model, score_episode
from candidate_j_multiseed_budget import ACTIONS, MAPS, load_protocol as load_archive, settings
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.observations import OBSERVATION_MODES, apply_observation_mode
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.ppo_adapter import SharedGridVecEnv
from stigmergy.training import TrainingConfig, evaluate_model, policy_digest
from stigmergy.trajectories import _git_provenance

DECISION = ROOT / "docs/decisions/0024-candidate-j-boundary-mask-screen.md"
SEEDS = (67, 77, 97)
JOBS = tuple(product(SEEDS, OBSERVATION_MODES))
BOUNDARY_INDICES = (11, 35, 47, 23)  # north, east, south, west neighbor in a row-major 3×3 crop


def legal_actions(observations):
    """Map one local row or a batch of rows to stay/north/east/south/west legality."""
    rows = np.asarray(observations)
    bits = rows[..., BOUNDARY_INDICES]
    if rows.shape[-1] != 58 or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("expected 58-value local observations with binary boundary indicators")
    return np.concatenate((np.ones((*rows.shape[:-1], 1), dtype=bool), bits == 0), axis=-1)


class BoundaryGridVecEnv(SharedGridVecEnv):
    """Expose one local action mask per shared-policy agent slot."""

    def _batch(self, observations):
        batch = super()._batch(observations)
        self._current_action_masks = legal_actions(batch)
        return batch

    def has_attr(self, attr_name):
        """Advertise mask availability to MaskablePPO's VecEnv discovery."""
        return attr_name == "action_masks" or super().has_attr(attr_name)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        """Return a separate legal-action row for each requested slot."""
        if method_name != "action_masks" or args or kwargs:
            return super().env_method(method_name, *args, indices=indices, **kwargs)
        return [self._current_action_masks[i].copy() for i in self._get_indices(indices)]

    def step_async(self, actions):
        """Reject anything sampled outside the current local mask."""
        values = np.asarray(actions)
        valid_shape = (values.shape == (self.num_envs,) and values.dtype.kind in "iu"
                       and np.all((values >= 0) & (values < 5)))
        if valid_shape and not self._current_action_masks[np.arange(self.num_envs), values].all():
            raise ValueError("boundary-masked policy proposed an out-of-grid move")
        super().step_async(actions)


class MaskedPredictor:
    """Apply the training legality rule through the existing scorer interface."""

    def __init__(self, model):
        self.model = model

    def predict(self, observations, deterministic=False):
        """Score a local batch with its corresponding Boolean legal actions."""
        allowed = legal_actions(observations)
        actions, state = self.model.predict(observations, deterministic=deterministic, action_masks=allowed)
        if not np.take_along_axis(allowed, np.expand_dims(actions, axis=-1), axis=-1).all():
            raise RuntimeError("masked inference returned an out-of-grid move")
        return actions, state


def tag(job):
    """Name one verified seed and sensor mode."""
    return f"seed-{job[0]}_{job[1]}"


def protocol(archive):
    """Derive the clean screen from the already frozen development panel."""
    old, old_hash = load_archive(archive)
    layouts = old["layouts"]
    if tuple(r["seed"] for r in layouts) != MAPS or len({r["layout_id"] for r in layouts}) != 12:
        raise ValueError("boundary screen requires the 12 archived development layouts")
    return {"archive": str(archive.resolve()), "archive_sha256": old_hash,
            "decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
            "score_sha256": digest(Path(__file__).with_name("candidate_j_entropy_screen.py")),
            "source_sha256": _source_hashes(), "sb3_contrib_version": version("sb3-contrib"),
            "grid": old["grid"], "layouts": layouts, "action_seeds": list(ACTIONS),
            "training": {tag(job): settings((job[0], 300000, job[1])) for job in JOBS},
            "entropy_coefficient": 0.0, "actual_agent_transitions": 300032,
            "gate": {"pickup_rate": 0.8, "mean_deliveries": 20.0, "maximum_seed97_loss": 5.0}}


def load_plan(run):
    """Refuse a changed decision, runtime, simulator or stage definition."""
    path = run / "protocol.json"
    recorded = read_json(path)["protocol"]
    if (digest(path) != (run / "protocol.sha256").read_text().strip()
            or recorded != json.loads(json.dumps(protocol(Path(recorded["archive"]))))):
        raise ValueError("screen no longer matches its frozen protocol")
    return recorded, digest(path)


def train_boundary(grid, training, output):
    """Train one local-mask policy and verify its roundtrip with the same mask."""
    import torch
    from stable_baselines3.common.logger import configure

    config = TrainingConfig(**training)
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    adapter = BoundaryGridVecEnv(grid, config.train_map_seeds, config.observation_mode)
    try:
        model = MaskablePPO("MlpPolicy", adapter, seed=config.seed, device="cpu",
                            n_steps=config.n_steps, batch_size=config.batch_size,
                            n_epochs=config.n_epochs, learning_rate=config.learning_rate,
                            gamma=config.gamma, ent_coef=0.0, policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}})
        model.set_logger(configure(str(output), ["csv"]))
        initial = policy_digest(model)
        before = evaluate_model(MaskedPredictor(model), grid, config.diagnostic_map_seeds,
                                config.seed, config.observation_mode)
        model.learn(total_timesteps=config.total_transitions)
        model.save(output / "policy.zip")
        reloaded = MaskablePPO.load(output / "policy.zip", device="cpu")
        probe_world = ResourceRetrievalEnv(grid)
        try:
            obs, _ = probe_world.reset(seed=config.diagnostic_map_seeds[0])
            rows = apply_observation_mode(np.stack(list(obs.values())), config.observation_mode)
        finally:
            probe_world.close()
        expected = MaskedPredictor(model).predict(rows, deterministic=True)[0]
        actual = MaskedPredictor(reloaded).predict(rows, deterministic=True)[0]
        if (not all(torch.isfinite(t).all().item() for t in model.policy.state_dict().values())
                or policy_digest(model) != policy_digest(reloaded) or not np.array_equal(expected, actual)):
            raise RuntimeError("masked checkpoint roundtrip failed")
        after = evaluate_model(MaskedPredictor(reloaded), grid, config.diagnostic_map_seeds,
                               config.seed, config.observation_mode)
        write_json(output / "training.json", {
            "status": "completed", "training": training, "actual_agent_transitions": model.num_timesteps,
            "initial_parameter_sha256": initial, "parameter_sha256": policy_digest(reloaded),
            "file_sha256": digest(output / "policy.zip"), "roundtrip": True,
            "elapsed_seconds": perf_counter() - start, "before": before, "after": after,
            "episode_records": adapter.episode_records,
        })
    except BaseException as error:
        write_json(output / "training.json", {"status": "failed", "error": str(error)})
        raise
    finally:
        adapter.close()


def accepted_checkpoint(run, job, plan, protocol_hash):
    """Verify the accepted checkpoint, training settings, and rounded budget."""
    folder = run / "training" / tag(job)
    marker = read_json(folder / "complete.json")
    attempt = folder / marker["attempt"]
    if attempt.parent != folder or not attempt.name.startswith("attempt-"):
        raise ValueError("invalid training attempt path")
    log = attempt / "training.json"
    data = read_json(log)
    path = attempt / "policy.zip"
    if (marker["protocol_sha256"] != protocol_hash or marker["training_sha256"] != digest(log)
            or data["status"] != "completed" or data["training"] != plan["training"][tag(job)]
            or not data["roundtrip"] or data["file_sha256"] != digest(path)
            or data["initial_parameter_sha256"] == data["parameter_sha256"]
            or data["actual_agent_transitions"] != plan["actual_agent_transitions"]):
        raise ValueError(f"training evidence mismatch for {tag(job)}")
    return path, data


def train_job(run, job, plan, protocol_hash):
    """Run a new attempt or validate an already completed job."""
    folder = run / "training" / tag(job)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    if marker.exists():
        accepted_checkpoint(run, job, plan, protocol_hash)
        return
    attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:02d}"
    train_boundary(GridConfig(**plan["grid"]), plan["training"][tag(job)], attempt)
    write_json(marker, {"attempt": attempt.name, "protocol_sha256": protocol_hash,
                        "training_sha256": digest(attempt / "training.json")})
    accepted_checkpoint(run, job, plan, protocol_hash)


def score_job(run, job, plan, protocol_hash):
    """Score one matched pair and verify no policy writes or boundary violations."""
    import torch

    seed, mode = job
    path, treated = accepted_checkpoint(run, job, plan, protocol_hash)
    archived, control = archived_checkpoint(plan, seed, mode)
    folder = run / "scores" / tag(job)
    folder.mkdir(parents=True, exist_ok=True)
    marker, csv_path = folder / "complete.json", folder / "episodes.csv"
    hashes = [control["files"]["policy.zip"], treated["file_sha256"]]
    if marker.exists():
        saved = read_json(marker)
        if (saved["protocol_sha256"] != protocol_hash or saved["checkpoint_sha256"] != hashes
                or saved["episodes_sha256"] != digest(csv_path)):
            raise ValueError(f"scoring evidence mismatch for {tag(job)}")
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    masked = MaskablePPO.load(path, device="cpu")
    if policy_digest(masked) != treated["parameter_sha256"] or masked.ent_coef != 0.0:
        raise ValueError("loaded checkpoint does not match training")
    ordinary = checked_model(archived, control, 300032, 0.0)
    grid = GridConfig(**plan["grid"])
    rows = []
    for condition, model in (("control", ordinary), ("boundary_mask", MaskedPredictor(masked))):
        for m, action_seed in product(MAPS, ACTIONS):
            episode = score_episode(model, mode, grid, m, action_seed)
            if condition == "boundary_mask" and episode["blocked_actions"]:
                raise RuntimeError("boundary mask allowed an out-of-grid move")
            rows.append({"training_seed": seed, "mode": mode, "condition": condition, **episode})
    for model, path, file_hash, parameter_hash in (
        (ordinary, archived, hashes[0], control["parameter_sha256"]),
        (masked, path, hashes[1], treated["parameter_sha256"]),
    ):
        check_frozen(model, {"path": str(path), "file_sha256": file_hash, "parameter_sha256": parameter_hash})
    _write_csv(csv_path, rows)
    write_json(marker, {"protocol_sha256": protocol_hash, "checkpoint_sha256": hashes,
                        "episodes_sha256": digest(csv_path)})


def execute(stage, run, plan, protocol_hash, workers):
    """Run all six matched jobs in bounded worker processes."""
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
    """Freeze the screen or run its training and scoring stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "score"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage == "freeze":
        if args.archive is None:
            parser.error("freeze requires --archive")
        plan = protocol(args.archive.resolve())
        run.mkdir(parents=True)
        path = run / "protocol.json"
        write_json(path, {"protocol": plan, "provenance": _git_provenance()})
        (run / "protocol.sha256").write_text(digest(path) + "\n", encoding="ascii")
    else:
        plan, protocol_hash = load_plan(run)
        execute(args.stage, run, plan, protocol_hash, args.workers)


if __name__ == "__main__":
    main()
