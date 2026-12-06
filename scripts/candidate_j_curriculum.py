"""Train and score Candidate J's short-distance curriculum.

The two training schedules share the 58-value local observation, delivery
reward, five actions, legal boundary mask, and optimizer. The curriculum
only changes the location of the two adjacent food cells at episode reset.
Agent transitions are counted in groups of four, and phase thresholds are
applied at episode boundaries to avoid cutting trips short. Development
scores include search milestones and pickup-to-delivery conversion.

Use the pinned CPU stack and sb3-contrib==2.7.1 with PYTHONPATH=src. Freeze
the run in a new directory, then train and score. Worker retries preserve
prior attempts and check manifest and checkpoint hashes before reusing work.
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
from time import perf_counter

import numpy as np
from sb3_contrib import MaskablePPO

from candidate_j_boundary_confirmation import LocalRandom
from candidate_j_boundary_screen import BoundaryGridVecEnv, MaskedPredictor
from candidate_j_confirmation import GRID_PATH, ROOT, Progress, build_inventory, check_frozen, digest, read_json, write_json
from candidate_j_multiseed_budget import settings
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.observations import OBSERVATION_MODES, apply_observation_mode
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.training import TrainingConfig, evaluate_model, policy_digest
from stigmergy.trajectories import _git_provenance

DECISION = ROOT / "docs/decisions/0026-candidate-j-short-distance-curriculum.md"
ARCHIVE = ROOT / "output/review2"
SEEDS = (157, 167, 177, 187, 197)
SCHEDULES = ("direct", "curriculum")
JOBS = tuple(product(SEEDS, SCHEDULES, OBSERVATION_MODES))
MAPS = (1132, 1187, 1188, 1296, 1329)
ACTIONS = (801, 1801, 2801, 3801)
PHASES = ("near", "medium", "target")
THRESHOLDS = (100352, 200704)
TOTAL = 500224
FOOD_INDICES = tuple(range(0, 54, 6))


def tag(job):
    """Name one seed, training schedule and observation mode."""
    return f"seed-{job[0]}_{job[1]}_{job[2]}"


def training_panels(size):
    """Select fixed adjacent food coordinates with balanced orientations."""
    rng = np.random.default_rng(20261226)
    cells = {(r, c) for r in range(size) for c in range(size) if r >= 2 or c >= 2}
    panels = {}
    for phase, lower, upper, base_seed in (("near", 2, 4, 20000), ("medium", 6, 9, 21000)):
        chosen = []
        for dr, dc in ((0, 1), (1, 0)):
            candidates = []
            for r, c in sorted(cells):
                neighbour = (r + dr, c + dc)
                if neighbour in cells:
                    pair = ((r, c), neighbour)
                    distance = min(max(rr - 1, 0) + max(cc - 1, 0) for rr, cc in pair)
                    if lower <= distance <= upper:
                        candidates.append(pair)
            for i in sorted(rng.choice(len(candidates), size=8, replace=False)):
                chosen.append(candidates[i])
        panels[phase] = [{"seed": base_seed + i, "food": [list(p) for p in pair]}
                         for i, pair in enumerate(chosen)]
    return panels


def fresh_layouts(grid):
    """Verify the five remaining test coordinates against all reserved and used identities."""
    first = read_json(ARCHIVE / "candidate-j-confirmation/protocol.json")
    pilot = read_json(ARCHIVE / "candidate-j-confirmation/budget-protocol.json")
    budget = read_json(ARCHIVE / "candidate-j-multiseed-budget/protocol.json")["protocol"]
    boundary = read_json(ARCHIVE / "candidate-j-boundary-confirmation/protocol.json")["protocol"]
    inventory = build_inventory(grid)
    if json.loads(json.dumps(inventory)) != first["layouts"]:
        raise ValueError("the original physical layout inventory has changed")
    used = {r["layout_id"] for panel in (budget, boundary) for r in panel["layouts"]}
    used.update(r["layout_id"] for r in inventory if r["allocation"] != "available" or r["seed"] in pilot["map_seeds"])
    remaining = [r for r in inventory if r["layout_id"] not in used]
    if len(remaining) != len(MAPS) or sorted(r["seed"] for r in remaining) != list(MAPS):
        raise ValueError("the declared five development layouts are not exactly the unused panel")
    return sorted(remaining, key=lambda r: r["seed"])


def protocol():
    """Freeze all training settings and layout assignments before scoring."""
    grid = GridConfig(**read_json(GRID_PATH))
    sources = ("candidate_j_boundary_screen.py", "candidate_j_boundary_confirmation.py",
               "candidate_j_confirmation.py", "candidate_j_multiseed_budget.py")
    return {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
            "source_sha256": _source_hashes(),
            "helper_sha256": {name: digest(Path(__file__).with_name(name)) for name in sources},
            "versions": {name: version(name) for name in ("torch", "numpy", "stable-baselines3", "sb3-contrib")},
            "grid": asdict(grid), "warmup_panels": training_panels(grid.size), "thresholds": list(THRESHOLDS),
            "actual_agent_transitions": TOTAL, "layouts": fresh_layouts(grid), "action_seeds": list(ACTIONS),
            "training": {tag(j): settings((j[0], 500000, j[2])) for j in JOBS},
            "gate": {"gain": 5, "positive_seeds": 4, "pickup_rate": 0.8, "episode_return_rate": 0.8},
            "bootstrap_draws": 20000, "bootstrap_seed": 20261206}


def load_plan(run):
    """Reject changed evidence, inputs or implementation before continuing."""
    path = run / "protocol.json"
    archived = read_json(path)["protocol"]
    if digest(path) != (run / "protocol.sha256").read_text().strip() or archived != json.loads(json.dumps(protocol())):
        raise ValueError("curriculum run differs from its frozen protocol")
    return archived, digest(path)


class ScheduledGrid(BoundaryGridVecEnv):
    """Apply the declared food placement schedule at complete episode boundaries."""

    def __init__(self, grid, config, schedule, panels, thresholds):
        self.transitions = 0
        self.phase_totals = dict.fromkeys(PHASES, 0)
        self.schedule = schedule
        self.panels = panels
        self.thresholds = dict(zip(("medium", "target"), thresholds, strict=True))
        self.phase_cursors = {name: config.seed % len(panel) for name, panel in panels.items()}
        self.phase = "target"
        self.episode_pickups = 0
        super().__init__(grid, config.train_map_seeds, config.observation_mode)

    def reset(self):
        """Change only food placement, without ending an in-progress trip."""
        if self.schedule == "direct" or self.transitions >= self.thresholds["target"]:
            self.phase = "target"
            return super().reset()
        if any(self._options):
            raise ValueError("curriculum owns the training reset options")
        self.phase = "medium" if self.transitions >= self.thresholds["medium"] else "near"
        panel = self.panels[self.phase]
        position = self.phase_cursors[self.phase] % len(panel)
        self.phase_cursors[self.phase] += 1
        layout = panel[position]
        self.current_map_seed = layout["seed"]
        self.pending_actions = None
        observations, infos = self.world.reset(seed=layout["seed"], options={"food_positions": layout["food"]})
        self.reset_infos = [infos[a] for a in self.agent_order]
        self._reset_seeds()
        self._reset_options()
        return self._batch(observations)

    def step_wait(self):
        """Account for the ending transition before the parent automatically resets."""
        if self.pending_actions is None:
            raise ValueError("curriculum requires a queued action batch")
        phase = self.phase
        self.transitions += self.num_envs
        self.phase_totals[phase] += self.num_envs
        observation, reward, done, info = super().step_wait()
        self.episode_pickups += sum(row["picked_up"] for row in info)
        if done.all():
            self.episode_records[-1].update(phase=phase, pickups=self.episode_pickups,
                                            agent_transitions_end=self.transitions)
            self.episode_pickups = 0
        return observation, reward, done, info


def train_policy(grid, training, schedule, panels, thresholds, output):
    """Train one policy with an uninterrupted optimizer and verify its saved state."""
    import torch
    from stable_baselines3.common.logger import configure

    output.mkdir(parents=True)
    config = TrainingConfig(**training)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    write_json(output / "training.json", {"status": "started", "schedule": schedule, "training": training})
    start = perf_counter()
    adapter = ScheduledGrid(grid, config, schedule, panels, thresholds)
    try:
        model = MaskablePPO("MlpPolicy", adapter, seed=config.seed, device="cpu",
                            n_steps=config.n_steps, batch_size=config.batch_size, n_epochs=config.n_epochs,
                            learning_rate=config.learning_rate, gamma=config.gamma, ent_coef=0.0,
                            policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}})
        model.set_logger(configure(str(output), ["csv"]))
        initial = policy_digest(model)
        model.learn(total_timesteps=config.total_transitions)
        path = output / "policy.zip"
        model.save(path)
        reloaded = MaskablePPO.load(path, device="cpu")
        probe_world = ResourceRetrievalEnv(grid)
        try:
            obs, _ = probe_world.reset(seed=config.diagnostic_map_seeds[0])
            probe = apply_observation_mode(np.stack(list(obs.values())), config.observation_mode)
        finally:
            probe_world.close()
        final = policy_digest(reloaded)
        if (not all(torch.isfinite(v).all().item() for v in model.policy.state_dict().values())
                or policy_digest(model) != final or model.num_timesteps != adapter.transitions
                or not np.array_equal(MaskedPredictor(model).predict(probe, deterministic=True)[0],
                                      MaskedPredictor(reloaded).predict(probe, deterministic=True)[0])):
            raise RuntimeError("curriculum checkpoint or transition accounting failed")
        write_json(output / "training.json", {
            "status": "completed", "schedule": schedule, "training": training,
            "actual_agent_transitions": model.num_timesteps, "stage_transitions": adapter.phase_totals,
            "initial_parameter_sha256": initial, "parameter_sha256": final, "file_sha256": digest(path),
            "roundtrip": True, "elapsed_seconds": perf_counter() - start,
            "episode_records": adapter.episode_records, "last_partial_pickups": adapter.episode_pickups,
        })
    except BaseException as error:
        write_json(output / "training.json", {"status": "failed", "error": str(error)})
        raise
    finally:
        adapter.close()


def verified_checkpoint(run, job, plan, protocol_hash):
    """Verify the accepted checkpoint and its realized distance schedule."""
    folder = run / "training" / tag(job)
    marker = read_json(folder / "complete.json")
    attempt = folder / marker["attempt"]
    if attempt.parent != folder or not attempt.name.startswith("attempt-"):
        raise ValueError(f"invalid training attempt path for {tag(job)}")
    path, summary_path = attempt / "policy.zip", attempt / "training.json"
    doc = read_json(summary_path)
    transitions = doc["stage_transitions"]
    if (marker["protocol_sha256"] != protocol_hash or marker["training_sha256"] != digest(summary_path)
            or doc["status"] != "completed" or doc["training"] != plan["training"][tag(job)]
            or doc["schedule"] != job[1] or doc["actual_agent_transitions"] != plan["actual_agent_transitions"]
            or sum(transitions.values()) != plan["actual_agent_transitions"] or not doc["roundtrip"]
            or doc["file_sha256"] != digest(path) or doc["initial_parameter_sha256"] == doc["parameter_sha256"]):
        raise ValueError(f"training evidence differs from the declaration for {tag(job)}")
    if job[1] == "direct":
        expected = transitions == {"near": 0, "medium": 0, "target": TOTAL}
    else:
        tolerance = plan["grid"]["n_agents"] * plan["grid"]["horizon"]
        medium_start = transitions["near"]
        target_start = transitions["near"] + transitions["medium"]
        expected = (THRESHOLDS[0] <= medium_start < THRESHOLDS[0] + tolerance
                    and THRESHOLDS[1] <= target_start < THRESHOLDS[1] + tolerance
                    and transitions["target"] > 0)
    if not expected:
        raise ValueError(f"realized stage boundaries differ from the protocol for {tag(job)}")
    return path, doc


def train_job(run, job, plan, protocol_hash):
    """Start one fresh training attempt or validate completed evidence."""
    folder = run / "training" / tag(job)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    if marker.exists():
        verified_checkpoint(run, job, plan, protocol_hash)
        return
    attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:02d}"
    train_policy(GridConfig(**plan["grid"]), plan["training"][tag(job)], job[1],
                 plan["warmup_panels"], plan["thresholds"], attempt)
    write_json(marker, {"attempt": attempt.name, "protocol_sha256": protocol_hash,
                        "training_sha256": digest(attempt / "training.json")})
    verified_checkpoint(run, job, plan, protocol_hash)


def score_episode(predictor, mode, grid, map_seed, action_seed):
    """Measure first sighting, pickup, and return on an original Candidate J layout."""
    import torch

    world = ResourceRetrievalEnv(grid)
    observations, _ = world.reset(seed=map_seed)
    progress = Progress([tuple(p) for p in world.positions])
    first_sighting, pickups, carry_steps = None, 0, 0
    try:
        with torch.random.fork_rng(devices=[]):
            if action_seed is not None:
                torch.manual_seed(map_seed + action_seed)
            while world.agents:
                agents = tuple(world.agents)
                raw = np.stack([observations[a] for a in agents])
                if first_sighting is None and np.any(raw[:, FOOD_INDICES] > 0):
                    first_sighting = world.steps
                batch = apply_observation_mode(raw, mode)
                actions, _ = predictor.predict(batch, deterministic=action_seed is None)
                observations, _, _, _, events = world.step(dict(zip(agents, map(int, actions))))
                if any(events[a]["blocked"] for a in agents):
                    raise RuntimeError("clean boundary-aware scorer executed a blocked move")
                progress.update(world.steps, [tuple(p) for p in world.positions], [events[a] for a in agents])
                pickups += sum(events[a]["picked_up"] for a in agents)
                carry_steps += int(world.carrying.sum())
        return {"map_seed": map_seed, "action_seed": action_seed, "steps": world.steps,
                "first_food_sighting": first_sighting, "pickups": pickups,
                "carrying_agent_steps": carry_steps, "deliveries": world.delivered_total,
                "final_carrying": int(world.carrying.sum()), **progress.milestones,
                "completed": world.delivered_total == 2 * grid.food_per_patch}
    finally:
        world.close()


def score_job(run, job, plan, protocol_hash):
    """Score the frozen policy on each sampled and deterministic evaluation key."""
    import torch

    path, training = verified_checkpoint(run, job, plan, protocol_hash)
    folder = run / "scores" / tag(job)
    folder.mkdir(parents=True, exist_ok=True)
    marker, csv_path = folder / "complete.json", folder / "episodes.csv"
    if marker.exists():
        record = read_json(marker)
        if (record["protocol_sha256"] != protocol_hash or record["checkpoint_sha256"] != training["file_sha256"]
                or record["episodes_sha256"] != digest(csv_path)):
            raise ValueError(f"completed score evidence changed for {tag(job)}")
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = MaskablePPO.load(path, device="cpu")
    if (model.observation_space.shape != (58,) or model.action_space.n != 5 or model.num_timesteps != TOTAL
            or model.ent_coef != 0.0 or policy_digest(model) != training["parameter_sha256"]):
        raise ValueError(f"checkpoint metadata differs for {tag(job)}")
    seed, schedule, mode = job
    grid = GridConfig(**plan["grid"])
    predictor = MaskedPredictor(model)
    rows = [{"training_seed": seed, "schedule": schedule, "mode": mode,
             **score_episode(predictor, mode, grid, m, a)} for m, a in product(MAPS, (*ACTIONS, None))]
    check_frozen(model, {"path": str(path), **{k: training[k] for k in ("file_sha256", "parameter_sha256")}})
    _write_csv(csv_path, rows)
    write_json(marker, {"protocol_sha256": protocol_hash, "checkpoint_sha256": training["file_sha256"],
                        "episodes_sha256": digest(csv_path)})


def execute(stage, run, plan, protocol_hash, workers):
    """Run each declared job using bounded CPU workers and retain errors."""
    worker = train_job if stage == "train" else score_job
    errors = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(worker, run, j, plan, protocol_hash): j for j in JOBS}
        for future in as_completed(pending):
            name = tag(pending[future])
            try:
                future.result()
                print(f"{stage} completed {name}", flush=True)
            except Exception as error:
                print(f"{stage} failed {name}: {error}", flush=True)
                errors.append(name)
    if errors:
        raise RuntimeError(f"{stage} failed for {', '.join(errors)}")


def main():
    """Freeze the protocol, train the full matrix, or score frozen policies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "score"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage == "freeze":
        plan = protocol()
        run.mkdir(parents=True)
        path = run / "protocol.json"
        write_json(path, {"protocol": plan, "provenance": _git_provenance()})
        (run / "protocol.sha256").write_text(digest(path) + "\n", encoding="ascii")
        return
    plan, protocol_hash = load_plan(run)
    execute(args.stage, run, plan, protocol_hash, args.workers)
    if args.stage == "score":
        path, marker = run / "random.csv", run / "random-complete.json"
        if marker.exists():
            if read_json(marker) != {"protocol_sha256": protocol_hash, "episodes_sha256": digest(path)}:
                raise ValueError("completed random reference evidence changed")
        else:
            grid = GridConfig(**plan["grid"])
            _write_csv(path, [{"training_seed": None, "schedule": "random", "mode": "random",
                              **score_episode(LocalRandom(), "full", grid, m, a)}
                             for m, a in product(MAPS, ACTIONS)])
            write_json(marker, {"protocol_sha256": protocol_hash, "episodes_sha256": digest(path)})


if __name__ == "__main__":
    main()
