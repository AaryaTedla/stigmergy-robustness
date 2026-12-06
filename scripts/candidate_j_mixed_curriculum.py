"""Train and score a fixed clean Candidate J curriculum comparison.

Run with the pinned CPU environment and PYTHONPATH=src:scripts. The
screen repeats the old schedule and tests one medium-layout reset per
four late-stage episodes. Each job uses one MaskablePPO optimizer,
delivery reward and a local boundary mask. Snapshots capture phase
transitions without evaluating during training or consuming PPO's RNG.
The later clean confirmation uses the same mixed schedule with full
and masked inputs on five fresh policy seeds. Outputs include verified
checkpoints, training outcomes, clean episode metrics and gate decisions.
All reserve layouts and simulator perturbation configurations are out
of scope for this clean experiment.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch

from candidate_j_boundary_screen import MaskedPredictor
from candidate_j_confirmation import ROOT, check_frozen, digest, read_json, write_json
from candidate_j_curriculum import ACTIONS as DISTANT_ACTIONS, ScheduledGrid, load_plan, settings, verified_checkpoint
from candidate_j_timeout_confirmation import finish_files
from candidate_j_timeout_confirmation_training import ACTIONS as SHORT_ACTIONS, read_frozen
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.observations import apply_observation_mode
from stigmergy.training import TrainingConfig, policy_digest

DECISION = ROOT / "docs/decisions/0036-candidate-j-mixed-curriculum-screen.md"
SCREEN = tuple(product((207, 217), ("original", "mixed"), ("full",)))
CONFIRM = tuple(product((257, 267, 277, 287, 297), ("mixed",), ("full", "no_pheromone")))
SNAPSHOTS = ("medium_entry", "late_entry", "early_target", "final")
EARLY_TARGET = 250368
PICKUP_AND_RETURN = 0.80
GUARD_COST = 5


class MixedGrid(ScheduledGrid):
    """Reuse curriculum mechanics and insert a medium map at every fourth late reset.

    Both schedules share the same medium-stage cursor. The subclass
    records late episode starts and charges each transition to the map
    type that generated it, including the last partial episode.
    """

    def __init__(self, grid, config, schedule, panels, thresholds):
        self.mixed = schedule == "mixed"
        self.late_resets = 0
        self.late_medium_resets = 0
        super().__init__(grid, config, "curriculum", panels, thresholds)
        self.phase_totals["late_medium"] = 0

    def reset(self):
        """Choose the next declared layout at the existing episode boundary."""
        if self.transitions < self.thresholds["target"]:
            return super().reset()
        medium_slot = self.late_resets % 4 == 0
        self.late_resets += 1
        if not self.mixed or not medium_slot:
            return super().reset()
        if any(self._options):
            raise ValueError("curriculum owns the training reset options")
        self.late_medium_resets += 1
        self.phase = "late_medium"
        panel = self.panels["medium"]
        layout = panel[self.phase_cursors["medium"] % len(panel)]
        self.phase_cursors["medium"] += 1
        self.current_map_seed = layout["seed"]
        self.pending_actions = None
        observations, infos = self.world.reset(seed=layout["seed"], options={"food_positions": layout["food"]})
        self.reset_infos = [infos[a] for a in self.agent_order]
        self._reset_seeds()
        self._reset_options()
        return self._batch(observations)


class StageSnapshots(BaseCallback):
    """Save the first updated checkpoint at each declared training milestone."""

    def __init__(self, adapter, folder):
        super().__init__()
        self.adapter = adapter
        self.folder = folder
        self.records = {}

    def _on_step(self):
        """Keep the PPO learning loop running."""
        return True

    def _on_rollout_start(self):
        """The prior update is complete when SB3 starts a new rollout."""
        reached = (self.adapter.phase_totals["medium"] > 0,
                   self.adapter.phase_totals["target"] + self.adapter.phase_totals["late_medium"] > 0,
                   self.num_timesteps >= EARLY_TARGET)
        for name, ready in zip(SNAPSHOTS[:-1], reached, strict=True):
            if ready and name not in self.records:
                self.capture(name)

    def capture(self, name):
        """Bind saved checkpoint bytes and tensors to realized phase counts."""
        path = self.folder / f"{name}.zip"
        self.model.save(path)
        self.records[name] = {"transitions": self.model.num_timesteps,
                              "phase_transitions": self.adapter.phase_totals.copy(),
                              "parameter_sha256": policy_digest(self.model), "file_sha256": digest(path)}


def job_name(job):
    """Build the work directory name for one seed, schedule and observation mode."""
    return f"seed-{job[0]}_{job[1]}_{job[2]}"


def declaration(curriculum, original):
    """Freeze evaluation coordinates, original references and both clean job panels."""
    parent, parent_hash = load_plan(curriculum)
    previous, previous_hash = read_frozen(curriculum, original)
    grid = GridConfig(**parent["grid"])
    world = ResourceRetrievalEnv(grid)
    try:
        target = []
        for seed in settings((207, 500000, "full"))["train_map_seeds"]:
            world.reset(seed=seed)
            target.append(tuple(map(tuple, np.argwhere(world.food > 0).tolist())))
    finally:
        world.close()
    used = set(target)
    used.update(tuple(map(tuple, row["food"])) for panel in parent["warmup_panels"].values() for row in panel)
    layouts = {name: [{**row, "band": name} for row in rows] for name, rows in
               (("distant", parent["layouts"]), ("shorter", previous["layouts"]))}
    score_food = [tuple(map(tuple, row["food"])) for panel in layouts.values() for row in panel]
    if len(set(score_food)) != 13 or used.intersection(score_food):
        raise ValueError("train and development geometry overlap")
    references = {}
    for seed in (207, 217):
        _, record = verified_checkpoint(original, (seed, "curriculum", "full"), previous, previous_hash)
        references[str(seed)] = record["parameter_sha256"]
    return {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
            "curriculum_protocol_sha256": parent_hash, "previous_training_protocol_sha256": previous_hash,
            "original_parameter_sha256": references, "grid": parent["grid"], "warmup_panels": parent["warmup_panels"],
            "thresholds": parent["thresholds"], "actual_agent_transitions": parent["actual_agent_transitions"],
            "layouts": layouts, "actions": {"distant": list(DISTANT_ACTIONS), "shorter": list(SHORT_ACTIONS)},
            "training": {job_name(job): settings((job[0], 500000, job[2])) for job in (*SCREEN, *CONFIRM)},
            "mixed_reset_period": 4, "early_target_snapshot": EARLY_TARGET, "pickup_and_return_gate": PICKUP_AND_RETURN,
            "seed_217_max_clean_cost": GUARD_COST}


def verified(run, job, plan, protocol_hash):
    """Validate a completed job, every checkpoint and the target reset accounting."""
    folder = run / "training" / job_name(job)
    marker = read_json(folder / "complete.json")
    attempt = folder / marker["attempt"]
    path = attempt / "training.json"
    if (attempt.parent != folder or not attempt.name.startswith("attempt-")
            or marker["protocol_sha256"] != protocol_hash or marker["training_sha256"] != digest(path)):
        raise ValueError(f"training marker differs for {job_name(job)}")
    result = read_json(path)
    states = result["snapshots"]
    final = states["final"]
    expected_medium = (result["late_resets"] + 3) // 4 if job[1] == "mixed" else 0
    early, near_to_medium, medium_to_late = (states[name] for name in
                                            ("early_target", "medium_entry", "late_entry"))
    if (result["status"] != "completed" or result["training"] != plan["training"][job_name(job)]
            or tuple(states) != SNAPSHOTS or result["late_medium_resets"] != expected_medium
            or final["transitions"] != plan["actual_agent_transitions"]
            or early["transitions"] != EARLY_TARGET
            or near_to_medium["phase_transitions"]["medium"] not in range(1, 513)
            or sum(medium_to_late["phase_transitions"][k] for k in ("target", "late_medium")) not in range(1, 513)
            or not result["roundtrips"]
            or any(sum(state["phase_transitions"].values()) != state["transitions"]
                   or digest(attempt / f"{name}.zip") != state["file_sha256"]
                   for name, state in states.items())):
        raise ValueError(f"invalid completed curriculum job {job_name(job)}")
    if job[1] == "original" and final["parameter_sha256"] != plan["original_parameter_sha256"][str(job[0])]:
        raise ValueError(f"original curriculum failed to reproduce seed {job[0]}")
    return attempt, result


def train_job(run, job, plan, protocol_hash):
    """Run PPO once or resume from a verified completed training job."""
    folder = run / "training" / job_name(job)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    if marker.exists():
        verified(run, job, plan, protocol_hash)
        return
    attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:02d}"
    attempt.mkdir()
    path = attempt / "training.json"
    training = plan["training"][job_name(job)]
    write_json(path, {"status": "started", "training": training})
    config = TrainingConfig(**training)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    adapter = MixedGrid(GridConfig(**plan["grid"]), config, job[1], plan["warmup_panels"], plan["thresholds"])
    try:
        model = MaskablePPO("MlpPolicy", adapter, seed=config.seed, device="cpu",
                            n_steps=config.n_steps, batch_size=config.batch_size, n_epochs=config.n_epochs,
                            learning_rate=config.learning_rate, gamma=config.gamma, ent_coef=0.0,
                            policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}})
        model.set_logger(configure(str(attempt), ["csv"]))
        snapshots = StageSnapshots(adapter, attempt)
        model.learn(total_timesteps=config.total_transitions, callback=snapshots)
        snapshots.capture("final")
        for name, state in snapshots.records.items():
            checkpoint = {"path": str(attempt / f"{name}.zip"), **state}
            loaded = MaskablePPO.load(checkpoint["path"], device="cpu")
            check_frozen(loaded, checkpoint)
            if (loaded.num_timesteps != state["transitions"]
                    or not all(torch.isfinite(t).all().item() for t in loaded.policy.state_dict().values())):
                raise RuntimeError("invalid checkpoint during roundtrip verification")
        write_json(path, {"status": "completed", "training": training, "roundtrips": True,
                         "late_resets": adapter.late_resets, "late_medium_resets": adapter.late_medium_resets,
                         "snapshots": snapshots.records, "episode_records": adapter.episode_records,
                         "partial_episode_pickups": adapter.episode_pickups})
    except BaseException as error:
        write_json(path, {"status": "failed", "error": str(error)})
        raise
    finally:
        adapter.close()
    write_json(marker, {"attempt": attempt.name, "training_sha256": digest(path), "protocol_sha256": protocol_hash})
    verified(run, job, plan, protocol_hash)


def clean_episode(actor, grid, layout, action_seed, mode):
    """Score clean search and return with the declared observation mask and seeded RNG."""
    world = ResourceRetrievalEnv(grid)
    try:
        map_seed = layout["seed"]
        options = {"food_positions": layout["food"]} if layout["band"] == "shorter" else None
        obs, _ = world.reset(seed=map_seed, options=options)
        if np.argwhere(world.food > 0).tolist() != layout["food"]:
            raise ValueError("clean layout changed")
        agents = tuple(world.agents)
        first_sighting = first_pickup = first_delivery = None
        has_pickup = np.zeros(grid.n_agents, dtype=bool)
        pickups = deliveries = nest_decisions = search_decisions = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(map_seed + action_seed)
            while world.agents:
                raw = np.stack([obs[a] for a in agents])
                if first_sighting is None and raw[:, :54:6].any():
                    first_sighting = world.steps
                search_decisions += int((~has_pickup).sum())
                nest_decisions += int(((world.positions < 2).all(axis=1) & ~has_pickup).sum())
                actions, _ = actor.predict(apply_observation_mode(raw, mode))
                obs, _, _, _, info = world.step(dict(zip(agents, actions.tolist(), strict=True)))
                picked = np.array([info[a]["picked_up"] for a in agents], dtype=bool)
                has_pickup |= picked
                pickups += int(picked.sum())
                delivered = sum(info[a]["delivered"] for a in agents)
                deliveries += delivered
                if first_pickup is None and picked.any():
                    first_pickup = world.steps
                if first_delivery is None and delivered:
                    first_delivery = world.steps
        if deliveries != world.delivered_total or pickups != deliveries + int(world.carrying.sum()):
            raise RuntimeError("clean pickup and delivery accounting disagrees")
        return {"band": layout["band"], "map_seed": map_seed, "action_seed": action_seed, "steps": world.steps,
                "first_food_sighting": first_sighting, "first_pickup": first_pickup,
                "first_delivery": first_delivery, "pickups": pickups, "deliveries": deliveries,
                "pre_pickup_search_decisions": search_decisions, "pre_pickup_nest_decisions": nest_decisions}
    finally:
        world.close()


def score_job(run, job, plan, protocol_hash, stage):
    """Score the final policy on all keys and screen snapshots on the fixed subset."""
    attempt, state = verified(run, job, plan, protocol_hash)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    grid = GridConfig(**plan["grid"])
    rows = []
    names = SNAPSHOTS if stage == "screen" else ("final",)
    for name in names:
        snapshot = state["snapshots"][name]
        evidence = {"path": str(attempt / f"{name}.zip"), **snapshot}
        model = MaskablePPO.load(evidence["path"], device="cpu")
        check_frozen(model, evidence)
        actor = MaskedPredictor(model)
        for band, layouts in plan["layouts"].items():
            actions = plan["actions"][band] if name == "final" else plan["actions"][band][:1]
            for layout, action in product(layouts, actions):
                rows.append({"training_seed": job[0], "schedule": job[1], "mode": job[2], "snapshot": name,
                             "transitions": snapshot["transitions"], **clean_episode(actor, grid, layout, action, job[2])})
        check_frozen(model, evidence)
    return rows, state


def summarize(rows):
    """Calculate per-checkpoint and per-band reach, return and delivery metrics."""
    fields = ("training_seed", "schedule", "mode", "snapshot", "band")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in fields), []).append(row)
    result = []
    for key, group in groups.items():
        pickups = sum(r["pickups"] > 0 for r in group)
        returns = sum(r["deliveries"] > 0 for r in group)
        result.append({**dict(zip(fields, key, strict=True)), "episodes": len(group),
                       "sighting_episodes": sum(r["first_food_sighting"] is not None for r in group),
                       "pickup_episodes": pickups, "return_episodes": returns,
                       "pickup_rate": pickups / len(group), "return_given_pickup": returns / pickups if pickups else 0.0,
                       "mean_deliveries": fmean(r["deliveries"] for r in group),
                       "pre_pickup_nest_fraction": sum(r["pre_pickup_nest_decisions"] for r in group)
                       / sum(r["pre_pickup_search_decisions"] for r in group)})
    return result


def gate(results, stage):
    """Evaluate all declared clean constraints without dropping any seed."""
    rows = {(r["training_seed"], r["schedule"], r["mode"], r["band"]): r
            for r in results if r["snapshot"] == "final"}
    seeds = (207, 217) if stage == "screen" else (257, 267, 277, 287, 297)
    bands = ("distant", "shorter")
    seed_pass = {}
    for seed in seeds:
        full = [rows[seed, "mixed", "full", band] for band in bands]
        adequate = all(min(r["pickup_rate"], r["return_given_pickup"]) >= PICKUP_AND_RETURN for r in full)
        if stage == "screen":
            safeguard = seed != 217 or all(rows[seed, "original", "full", band]["mean_deliveries"]
                                           - r["mean_deliveries"] <= GUARD_COST
                                           for band, r in zip(bands, full, strict=True))
        else:
            safeguard = fmean(r["mean_deliveries"] for r in full) > fmean(
                rows[seed, "mixed", "no_pheromone", band]["mean_deliveries"] for band in bands)
        seed_pass[str(seed)] = bool(adequate and safeguard)
    return {"cleared_gate": all(seed_pass.values()), "seed_pass": seed_pass}


def run(curriculum, original, work, stage, output, workers, score_only):
    """Freeze protocol, train reproducible jobs, then publish clean evidence."""
    if output.exists():
        raise FileExistsError(output)
    work.mkdir(parents=True, exist_ok=True)
    protocol = work / "protocol.json"
    before = declaration(curriculum, original)
    if not protocol.exists():
        write_json(protocol, before)
    if read_json(protocol) != before:
        raise ValueError("existing work directory has a different frozen protocol")
    protocol_hash = digest(protocol)
    if stage == "confirm":
        earlier = read_json(work / "screen-pass.json")
        if earlier != {"protocol_sha256": protocol_hash, "cleared_gate": True}:
            raise ValueError("clean screen has not qualified for confirmation")
    jobs = SCREEN if stage == "screen" else CONFIRM
    scored, states = {}, {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        if not score_only:
            for future in as_completed({pool.submit(train_job, work, job, before, protocol_hash): job for job in jobs}):
                future.result()
        pending = {pool.submit(score_job, work, job, before, protocol_hash, stage): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            scored[job], states[job] = future.result()
            print(f"Verified trained checkpoints and clean episodes for {job_name(job)}", flush=True)
    episodes = [r for job in jobs for r in scored[job]]
    sizes = {name: len(layouts) for name, layouts in before["layouts"].items()}
    keys = {(r["training_seed"], r["schedule"], r["mode"], r["snapshot"], r["map_seed"], r["action_seed"])
            for r in episodes}
    snapshots = SNAPSHOTS if stage == "screen" else ("final",)
    expected = {(*job, snapshot, layout["seed"], action)
                for job, snapshot in product(jobs, snapshots)
                for band, layouts in before["layouts"].items() for layout in layouts
                for action in (before["actions"][band] if snapshot == "final" else before["actions"][band][:1])}
    if keys != expected or len(keys) != len(episodes):
        raise ValueError("missing or duplicate clean episode keys")
    training_rows = []
    for job in jobs:
        for phase, group in sorted(Counter(r["phase"] for r in states[job]["episode_records"]).items()):
            records = [r for r in states[job]["episode_records"] if r["phase"] == phase]
            training_rows.append({"job": job_name(job), "phase": phase, "completed_episodes": group,
                                  "episodes_with_pickups": sum(r["pickups"] > 0 for r in records),
                                  "mean_deliveries": fmean(r["delivered"] for r in records)})
    results = summarize(episodes)
    decision = gate(results, stage)
    evidence = {"training_protocol_sha256": protocol_hash, "stage": stage, "layouts": sizes,
                "checkpoints": {job_name(job): {k: states[job][k] for k in (
                    "snapshots", "late_resets", "late_medium_resets")} for job in jobs}}
    finish_files(output, {"training_protocol": before, **evidence},
                 {"episodes": episodes, "clean-summary": results, "training-phases": training_rows}, decision)
    if stage == "screen" and decision["cleared_gate"]:
        write_json(work / "screen-pass.json", {"protocol_sha256": protocol_hash, "cleared_gate": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "confirm"))
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    run(args.curriculum, args.original, args.work, args.stage, args.output, args.workers, args.score_only)
