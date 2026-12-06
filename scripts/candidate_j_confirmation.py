"""Run the preregistered Candidate J fresh-layout confirmation (decision 0020).

The CLI freezes physical layouts, evaluates saved full/masked PPO policies,
trains the two additional clean policy pairs, and evaluates the existing
fixed perturbation in matched simulator triplets. Supply a new output
directory for the freeze stage and reuse it for later stages. Each run stage
writes to its own subdirectory and preserves partial output on failure.
Use PYTHONPATH=src with the repository's pinned CPU training environment.

The policies receive only their 58 local observation values with the declared
input mask. World positions, timing, accumulated deliveries, and simulator
diagnostics are evaluation data. Confirmation outputs are not detector inputs.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np

from stigmergy.attack_diagnostics import SCENARIOS, paired_effect, run_episode
from stigmergy.attacks import AttackConfig
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.observations import OBSERVATION_MODES, apply_observation_mode
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.trajectories import _git_provenance

ROOT = Path(__file__).resolve().parents[1]
DECISION = ROOT / "docs/decisions/0020-candidate-j-fresh-layout-confirmation.md"
CANDIDATE = "candidate_j_12x12_scout_follow_capacity"
GRID_PATH = ROOT / f"configs/phase2a/env/{CANDIDATE}.json"
HISTORICAL_SEEDS = (7, 17, 27)
NEW_SEEDS = (37, 47)
POLICY_SEEDS = HISTORICAL_SEEDS + NEW_SEEDS
ACTION_SEEDS = (701, 1701, 2701)
PREVIOUS_MAPS = (*range(16), *range(100, 104))
HISTORICAL_ENV = "9088f942728bba415acd4078c193726eef3a3e5edfda83298684203e1d0ef41e"
AUDIT_ENV = "062be6253e336b04892ae7b540d770719fd9694ab4d83be52e2f4ee3dfd7fdb9"
MINIMUM_LOSS = 5.0


def read_json(path):
    """Load a run's explicit JSON configuration or evidence record."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    """Atomically replace a stage manifest or finished result."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    """Return a file's SHA-256 fingerprint."""
    return sha256(path.read_bytes()).hexdigest()


def build_inventory(grid):
    """Identify all 72 legal physical layouts and assign disjoint panels."""
    world = ResourceRetrievalEnv(grid)
    nest = ((0, 0), (0, 1), (1, 0), (1, 1))

    def positions(seed):
        world.reset(seed=seed)
        return tuple(tuple(map(int, row)) for row in np.argwhere(world.food > 0))

    try:
        known = {}
        for seed in PREVIOUS_MAPS:
            known.setdefault(positions(seed), []).append(seed)

        seen = {}
        for seed in range(1000, 10000):
            seen.setdefault(positions(seed), seed)
            if len(seen) == 72:
                break
    finally:
        world.close()
    if len(seen) != 72 or not known.keys() <= seen.keys():
        raise RuntimeError("unexpected Candidate J layout inventory")
    stratum_counts = Counter()
    layouts = []
    for food, seed in seen.items():
        distance = min(abs(r - nr) + abs(c - nc) for r, c in food for nr, nc in nest)
        orientation = "horizontal" if food[0][0] == food[1][0] else "vertical"
        stratum = (orientation, "12–13" if distance <= 13 else "14+")
        allocation = "previously_used"
        if food not in known:
            index = stratum_counts[stratum]
            allocation = "confirmation" if index < 2 else "final" if index < 5 else "available"
            stratum_counts[stratum] += 1
        identity = f"{grid.size}x{grid.size}|nest={nest}|food={food}"
        layouts.append({"layout_id": identity, "seed": seed, "food": food, "distance": distance,
                        "orientation": orientation, "previous_seeds": known.get(food, []),
                        "allocation": allocation})
    if len(stratum_counts) != 4 or min(stratum_counts.values()) < 5:
        raise RuntimeError("insufficient unused layouts to populate the declared strata")
    return layouts


def protocol(grid):
    """Create the canonical split and evaluation declaration from checked-in sources."""
    attack_plan = read_json(ROOT / "configs/phase2b/attack-signal-diagnostics.json")
    profile = next(item for item in attack_plan["profiles"] if item["id"] == "sustained_3")
    final = next(item for item in attack_plan["profiles"] if item["id"] == "sustained_1")
    layouts = build_inventory(grid)
    return {"decision_sha256": digest(DECISION), "grid_sha256": digest(GRID_PATH),
            "environment_sha256": digest(ROOT / "src/stigmergy/environment.py"),
            "grid": asdict(grid), "layouts": layouts,
            "confirmation_seeds": [r["seed"] for r in layouts if r["allocation"] == "confirmation"],
            "final_seeds": [r["seed"] for r in layouts if r["allocation"] == "final"],
            "training_seeds": POLICY_SEEDS, "action_seeds": ACTION_SEEDS, "profile": profile,
            "final_profile_reservation": {**final, "id": "heldout_delayed_sustained_1", "start_step": 200},
            "minimum_mean_loss": MINIMUM_LOSS}


def freeze(output, grid):
    """Persist a new allocation and its SHA-256 before evaluating policies."""
    output.mkdir(parents=True, exist_ok=False)
    path = output / "protocol.json"
    write_json(path, protocol(grid))
    (output / "protocol.sha256").write_text(digest(path) + "\n", encoding="ascii")


def load_protocol(output, grid):
    """Verify the frozen file and its full agreement with the preregistration."""
    path = output / "protocol.json"
    plan = read_json(path)
    current = json.loads(json.dumps(protocol(grid)))
    if digest(path) != (output / "protocol.sha256").read_text().strip() or plan != current:
        raise ValueError("frozen protocol differs from its hash or the preregistered map allocation")
    return plan


def training_settings(seed, mode):
    """Derive only a different training seed and input mode from Candidate J."""
    return {**read_json(ROOT / "configs/phase2a/policy/full_seed_7.json"),
            "seed": seed, "observation_mode": mode}


def load_checkpoint(directory, grid, seed, mode):
    """Verify a trusted local checkpoint against its training and parameter records."""
    import torch
    from stable_baselines3 import PPO

    from stigmergy.training import policy_digest

    manifest = read_json(directory / "manifest.json")
    summary = read_json(directory / "summary.json")
    sources = _source_hashes()
    saved_sources = manifest["source_sha256"]
    env_pair = (saved_sources["environment.py"], sources["environment.py"])
    allowed_audit_delta = seed in HISTORICAL_SEEDS and env_pair == (HISTORICAL_ENV, AUDIT_ENV)
    if (manifest["status"] != "completed" or manifest["grid_config"] != asdict(grid)
            or manifest["training_config"] != training_settings(seed, mode)
            or (env_pair[0] != env_pair[1] and not allowed_audit_delta)
            or any(saved_sources[name] != sources[name]
                   for name in ("observations.py", "ppo_adapter.py", "training.py"))
            or not summary["checkpoint_roundtrip"]
            or summary["requested_agent_transitions"] != 300000
            or summary["actual_agent_transitions"] != 300032):
        raise ValueError(f"incompatible completed Candidate J evidence in {directory}")
    path = directory / "policy.zip"
    file_hash = digest(path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = PPO.load(path, device="cpu")
    model.policy.set_training_mode(False)
    parameter_hash = policy_digest(model)
    if (model.observation_space.shape != (58,) or model.action_space.n != 5
            or parameter_hash != summary["final_parameter_sha256"]):
        raise ValueError(f"checkpoint does not match the declared 58-input policy in {directory}")
    return model, {"path": str(path), "file_sha256": file_hash, "parameter_sha256": parameter_hash}


def check_frozen(model, evidence):
    """Check both ZIP bytes and in-memory PPO tensors after a stage."""
    from stigmergy.training import policy_digest

    if (digest(Path(evidence["path"])) != evidence["file_sha256"]
            or policy_digest(model) != evidence["parameter_sha256"]):
        raise RuntimeError("checkpoint changed during evaluation")


class Progress:
    """Track retrieval milestones and loop indicators from completed transitions.

    A revisit is a successful move to a cell previously occupied by that
    agent in this episode. Own progress is a pickup or a delivery. The longest
    interval without either includes the unfinished tail at episode end.
    """

    def __init__(self, positions):
        self.positions = list(positions)
        self.visited = [{cell} for cell in positions]
        self.last_progress = [0] * len(positions)
        self.longest_gap = [0] * len(positions)
        self.revisits = [0] * len(positions)
        self.moves = [0] * len(positions)
        self.delivery_count = [0] * len(positions)
        self.pickup_time = [None] * len(positions)
        self.trip_steps = [[] for _ in positions]
        self.milestones = dict.fromkeys(("first_pickup", "first_delivery", "delivery_50", "delivery_100"))

    def update(self, step, positions, events):
        """Consume own event flags aligned with the positions after one transition."""
        for index, (cell, event) in enumerate(zip(positions, events, strict=True)):
            if cell != self.positions[index]:
                self.moves[index] += 1
                self.revisits[index] += cell in self.visited[index]
                self.visited[index].add(cell)
                self.positions[index] = cell
            if event["picked_up"]:
                if self.milestones["first_pickup"] is None:
                    self.milestones["first_pickup"] = step
                self.pickup_time[index] = step
            if event["delivered"]:
                self.delivery_count[index] += 1
                if self.pickup_time[index] is not None:
                    self.trip_steps[index].append(step - self.pickup_time[index])
                    self.pickup_time[index] = None
            if event["picked_up"] or event["delivered"]:
                self.longest_gap[index] = max(self.longest_gap[index], step - self.last_progress[index] - 1)
                self.last_progress[index] = step
        for key, count in (("first_delivery", 1), ("delivery_50", 50), ("delivery_100", 100)):
            if self.milestones[key] is None and sum(self.delivery_count) >= count:
                self.milestones[key] = step

    def totals(self, step, indices):
        """Summarize a declared subset of agents, keeping incomplete milestones null."""
        trips = [value for i in indices for value in self.trip_steps[i]]
        moves = sum(self.moves[i] for i in indices)
        revisits = sum(self.revisits[i] for i in indices)
        return {"deliveries": sum(self.delivery_count[i] for i in indices),
                "successful_moves": moves, "revisits": revisits,
                "revisit_fraction": revisits / moves if moves else 0.0,
                "max_steps_without_progress": max(max(self.longest_gap[i], step - self.last_progress[i])
                                                  for i in indices),
                "finished_trips": len(trips), "mean_pickup_to_delivery": fmean(trips) if trips else None}


def clean_episode(model, mode, grid, map_seed, action_seed):
    """Play one clean episode using frozen PPO or a seeded uniform reference."""
    import torch

    world = ResourceRetrievalEnv(grid)
    observations, _ = world.reset(seed=map_seed)
    progress = Progress([tuple(p) for p in world.positions])
    deterministic = action_seed is None
    try:
        with torch.random.fork_rng(devices=[]):
            if not deterministic:
                torch.manual_seed(action_seed + map_seed)
                rng = np.random.default_rng(action_seed + map_seed)
            while world.agents:
                agents = tuple(world.agents)
                if model is None:
                    actions = rng.integers(0, 5, size=len(agents))
                else:
                    batch = apply_observation_mode(np.stack(list(observations.values())), mode)
                    actions, _ = model.predict(batch, deterministic=deterministic)
                observations, _, _, _, events = world.step(dict(zip(agents, map(int, actions))))
                progress.update(world.steps, [tuple(p) for p in world.positions],
                                [events[a] for a in agents])
        return {"map_seed": map_seed, "action_seed": action_seed, "steps": world.steps,
                "completed": world.delivered_total == 2 * grid.food_per_patch,
                **progress.milestones, **progress.totals(world.steps, range(grid.n_agents))}
    finally:
        world.close()


def checkpoints(output, archive, seed, mode):
    """Resolve archived checkpoints without copying or modifying them."""
    if seed in HISTORICAL_SEEDS:
        return archive / CANDIDATE / f"{mode}-seed-{seed}"
    return output / "training" / f"{mode}-seed-{seed}"


def evaluate_clean(output, archive, grid, seeds, maps, include_random=False):
    """Save one cohort's clean metrics, including time-to-delivery misses."""
    folder = output / ("clean-existing" if include_random else "clean-new")
    folder.mkdir()
    rows, provenance = [], {}
    for seed, mode in product(seeds, OBSERVATION_MODES):
        model, evidence = load_checkpoint(checkpoints(output, archive, seed, mode), grid, seed, mode)
        provenance[f"{mode}-{seed}"] = evidence
        for map_seed, action_seed in product(maps, (*ACTION_SEEDS, None)):
            rows.append({"training_seed": seed, "mode": mode,
                         **clean_episode(model, mode, grid, map_seed, action_seed)})
        check_frozen(model, evidence)
        _write_csv(folder / "episodes.csv", rows)
    if include_random:
        for map_seed, action_seed in product(maps, ACTION_SEEDS):
            rows.append({"training_seed": None, "mode": "random",
                         **clean_episode(None, "random", grid, map_seed, action_seed)})
        _write_csv(folder / "episodes.csv", rows)
    write_json(folder / "complete.json", {"checkpoints": provenance, "episodes": len(rows),
                                         "protocol_sha256": digest(output / "protocol.json")})


def matched_shard(output, archive, grid, plan, seed):
    """Run one policy's declared triplets using the existing diagnostic runner."""
    profile = plan["profile"]
    attack = AttackConfig(requested_deposit=profile["requested_deposit"],
                          per_step_budget=profile["requested_deposit"],
                          episode_budget=profile["episode_budget"], start_step=profile["start_step"])
    model, evidence = load_checkpoint(checkpoints(output, archive, seed, "full"), grid, seed, "full")
    folder = output / f"matched-{seed}"
    folder.mkdir()
    pairs, rows = [], []
    for map_seed, action_seed in product(plan["confirmation_seeds"], ACTION_SEEDS):
        group = f"policy-{seed}_map-{map_seed}_action-{action_seed}"
        results, traces = {}, {}
        for scenario in SCENARIOS:
            path = folder / group / scenario
            row, trace = run_episode(model, grid, attack, scenario, map_seed, action_seed, path)
            results[scenario], traces[scenario] = row, trace
            rows.append({"training_seed": seed, "group_id": group, **row})
        selected = read_json(folder / group / "attacked" / "episode.json")["audit"]["selected_agents"]
        honest = np.array([f"agent_{i}" not in selected for i in range(grid.n_agents)])
        effect = paired_effect(*(results[s] for s in SCENARIOS),
                               traces["injection_disabled"], traces["attacked"], honest)
        pairs.append({"training_seed": seed, "map_seed": map_seed, "action_seed": action_seed,
                      "group_id": group, **effect})
        _write_csv(folder / "episodes.csv", rows)
        _write_csv(folder / "contrasts.csv", pairs)
    check_frozen(model, evidence)
    write_json(folder / "complete.json", {"checkpoint": evidence, "groups": len(pairs),
                                         "protocol_sha256": digest(output / "protocol.json")})


def crossed_interval(loss):
    """Compute a paired 95% interval for policy × layout × action loss values."""
    rng = np.random.default_rng(20261206)
    shape = (20000, *loss.shape)
    policies = rng.integers(loss.shape[0], size=(shape[0], shape[1], 1, 1))
    layouts = rng.integers(loss.shape[1], size=(shape[0], 1, shape[2], 1))
    actions = rng.integers(loss.shape[2], size=shape)
    draws = loss[policies, layouts, actions].mean(axis=(1, 2, 3))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def main():
    """Dispatch independently reproducible stages against one frozen manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "clean-existing", "train", "clean-new", "matched"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    grid = GridConfig(**read_json(GRID_PATH))
    if args.stage == "freeze":
        freeze(output, grid)
        return
    plan = load_protocol(output, grid)
    if args.stage == "train":
        from stigmergy.training import run_training

        if args.seed not in NEW_SEEDS or not (output / "clean-existing/complete.json").is_file():
            parser.error("training requires completed archived clean scoring and seed 37 or 47")
        for mode in OBSERVATION_MODES:
            settings = output / f"train-{mode}-{args.seed}.json"
            with settings.open("x", encoding="utf-8") as stream:
                json.dump(training_settings(args.seed, mode), stream, indent=2)
            run_training(GRID_PATH, settings, checkpoints(output, None, args.seed, mode))
        return
    if args.archive is None and args.stage in ("clean-existing", "matched"):
        parser.error("--archive must point to the November 6 clean recheck")
    if args.stage == "matched":
        if args.seed not in POLICY_SEEDS or not (output / "clean-existing/complete.json").is_file():
            parser.error("matched evaluation requires completed archived clean scoring and a declared seed")
        matched_shard(output, args.archive, grid, plan, args.seed)
        return
    existing = args.stage == "clean-existing"
    evaluate_clean(output, args.archive, grid, HISTORICAL_SEEDS if existing else NEW_SEEDS,
                   plan["confirmation_seeds"], include_random=existing)


if __name__ == "__main__":
    main()
