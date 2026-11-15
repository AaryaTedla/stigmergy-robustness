"""Audit how persistent injection reaches a frozen PPO policy, without a defense.

Decision 0019 additionally permits an explicitly labelled local east-edge decoy
movement override for the selected attacker in both disabled and attacked twins.
Its worker-diversion cost is reported separately from injection loss.
Decision 0018 predeclares five development settings and matched clean/disabled/
attacked families on Candidate J. This module leaves the simulator, injector,
learner and historical Phase 2B loader unchanged. It validates completed clean
checkpoints using the existing provenance checker and never updates weights.
Run ``PYTHONPATH=src python -m stigmergy.attack_diagnostics --plan
configs/phase2b/attack-signal-diagnostics.json --output artifacts/attack-signal-new``.
The output must not exist. A configurable wall-clock limit preserves incomplete
manifests, finished episodes and partial logs rather than fabricating completion.

All live PPO actions use the original per-agent 58-value local observation.
For offline measurement, a shadow food field replays exactly the actual honest
deposits/positions with the same cap/evaporation and zero injection. This is a
fixed-action field counterfactual, NOT a second policy trajectory, attribution
label or detector dataset. At each pre-action observation, compare the actual
local food crop with the shadow crop and evaluate action distributions on both
inputs. The second forward pass does not sample/execute actions. Its values,
attacker identity and mass accounting are audit-only, never model inputs.

Fields have (row,column) shape and raw simulator units; observations normalise
by cap and flatten a 3x3x6 crop. Metrics exclude the one selected attacker when
counting honest delivery, visibility and sensitivity. Episode JSONL separates
local views/actions/outcomes from audit diagnostics. Aggregate CSVs preserve
every profile, policy seed, map and action seed, plus a manifest and checkpoint
hash checks. No final partitions, temporal windows, detector or robustness
claim is produced. The current corpus exporter intentionally does not consume
this separate experimental diagnostic format.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import fmean
import time

import numpy as np

from .attacks import AttackConfig
from .environment import GridConfig, ResourceRetrievalEnv
from .phase2b import _load_frozen_checkpoint, _save_json, _source_hashes, _write_csv
from .trajectories import _git_provenance, _json_value

FOOD_INDICES = np.arange(2, 54, 6)
SCENARIOS = ("clean", "injection_disabled", "attacked")


class SameActionShadowFood:
    """No-injection food field on the actual movement/pickup trajectory.

    Input to ``advance`` is post-event carrying state and actual post-movement
    positions. Every carrying agent deposits once, even while stationary,
    matching environment.py. The result is audit evidence only. Counterfactual
    observations replace food values, never other channels or live decisions.
    """

    def __init__(self, grid):
        self.grid = grid
        self.field = np.zeros((grid.size, grid.size), dtype=np.float64)

    def advance(self, positions, carrying):
        """Replay honest food deposits then cap and evaporate; mutate no world."""
        positions, carrying = np.asarray(positions), np.asarray(carrying)
        if positions.shape != (self.grid.n_agents, 2) or carrying.shape != (self.grid.n_agents,):
            raise ValueError("shadow requires one position/carrying state per agent")
        if (not np.isfinite(positions).all() or np.any(positions != positions.astype(int)) or
                np.any(positions < 0) or np.any(positions >= self.grid.size) or carrying.dtype != bool):
            raise ValueError("shadow requires legal integer positions and Boolean carrying states")
        cells = positions[carrying].astype(int)
        if len(cells):
            np.add.at(self.field, (cells[:, 0], cells[:, 1]), self.grid.deposit)
        np.clip(self.field, 0, self.grid.field_cap, out=self.field)
        self.field *= 1 - self.grid.evaporation

    def observations(self, actual_rows, positions):
        """Copy (N,58) local rows and replace only normalised food-field entries."""
        rows = np.asarray(actual_rows, dtype=np.float32)
        positions = np.asarray(positions)
        if rows.shape != (self.grid.n_agents, 58) or positions.shape != (self.grid.n_agents, 2):
            raise ValueError("shadow observation shapes must be (N,58) and (N,2)")
        if (not np.isfinite(rows).all() or not np.isfinite(positions).all() or
                np.any(positions != positions.astype(int)) or np.any(positions < 0) or
                np.any(positions >= self.grid.size)):
            raise ValueError("shadow observation inputs must be finite and positions legal")
        result = rows.copy()
        padded = np.pad(self.field, 1)
        for index, (row, column) in enumerate(positions.astype(int)):
            result[index, FOOD_INDICES] = padded[row:row + 3, column:column + 3].reshape(-1) / self.grid.field_cap
        return result


def probability_diagnostics(model, actual, shadow, honest):
    """Return honest-only local changes and policy response without consuming RNG.

    An affected crop differs by more than 1e-7 normalised units, suppressing
    floating-point noise. TV is half the categorical L1 distance in [0,1].
    This is input-response evidence, not an alarm or final exposure target.
    """
    import torch
    actual, shadow, honest = np.asarray(actual), np.asarray(shadow), np.asarray(honest, dtype=bool)
    if actual.shape != shadow.shape or actual.ndim != 2 or actual.shape[1] != 58 or honest.shape != actual.shape[:1]:
        raise ValueError("paired rows must be (N,58) and honest mask (N,)")
    if not np.isfinite(actual).all() or not np.isfinite(shadow).all() or not honest.any():
        raise ValueError("diagnostic rows must be finite and include an honest agent")
    delta = actual[honest][:, FOOD_INDICES] - shadow[honest][:, FOOD_INDICES]
    if np.any(delta < -1e-6):
        raise RuntimeError("injection shadow exceeds the actual food field")
    affected = np.max(np.abs(delta), axis=1) > 1e-7
    if not affected.any():
        return {"honest_rows": int(honest.sum()), "affected_rows": 0, "food_delta_sum": 0.0,
                "tv_sum": 0.0, "affected_tv_sum": 0.0, "argmax_changes": 0}
    with torch.no_grad():
        pair = np.concatenate([actual[honest], shadow[honest]])
        tensor, _ = model.policy.obs_to_tensor(pair)
        probabilities = model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()
    full, counter = np.split(probabilities, 2)
    tv = .5 * np.abs(full - counter).sum(axis=1)
    changed = np.argmax(full, axis=1) != np.argmax(counter, axis=1)
    return {"honest_rows": int(honest.sum()), "affected_rows": int(affected.sum()),
            "food_delta_sum": float(np.maximum(delta, 0).sum()), "tv_sum": float(tv.sum()),
            "affected_tv_sum": float(tv[affected].sum()), "argmax_changes": int(changed.sum())}


def _deadline(deadline):
    """Interrupt at an episode step boundary while retaining partial evidence."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("declared attack diagnostic compute budget expired")


def decoy_action(observation):
    """Choose east (2), or stay (0) at the east wall, from one local 58-vector.

    The east neighbour is crop row 1, column 2; channel 5 is its boundary bit.
    No food coordinate, audit field, identity or global position is consulted.
    """
    row = np.asarray(observation)
    if row.shape != (58,) or not np.isfinite(row).all() or row[35] not in (0, 1):
        raise ValueError("decoy requires a finite local 58-vector with a Boolean east boundary")
    return 0 if row[35] else 2


def run_episode(model, grid, attack, scenario, map_seed, action_seed, output, deadline=None,
                attacker_movement="ppo"):

    """Run one frozen stochastic episode and return metrics plus action trace.

    Clean uses no injector but a separate selection probe defines the same
    honest subset for comparable audit metrics. Disabled/attacked use the same
    actual seeded injector selection. No selected identity enters PPO inputs.
    The live policy's RNG is forked and seeded identically across each family.
    Optional east_edge_decoy overrides only the selected agent after sampling;
    proposals remain logged. Clean always retains productive PPO movement.
    """
    import torch
    from .attacks import PersistentFalseFoodInjector
    from .training import policy_digest
    if scenario not in SCENARIOS:
        raise ValueError("unknown diagnostic scenario")
    if attacker_movement not in ("ppo", "east_edge_decoy"):
        raise ValueError("unsupported attacker movement")
    chosen = None if scenario == "clean" else attack.injection_disabled() if scenario == "injection_disabled" else attack
    world = ResourceRetrievalEnv(grid, attack_config=chosen)
    observations, _ = world.reset(seed=map_seed)
    selection = PersistentFalseFoodInjector(attack)
    selected = set(selection.reset(world.possible_agents, seed=map_seed))
    agents = tuple(world.possible_agents)
    honest = np.array([agent not in selected for agent in agents])
    shadow = SameActionShadowFood(grid)
    totals = {key: 0.0 for key in ("honest_rows", "affected_rows", "food_delta_sum", "tv_sum",
                                   "affected_tv_sum", "argmax_changes")}
    deliveries = np.zeros(grid.n_agents, dtype=int)
    source_food = world.food > 0
    mass_on_nest = mass_on_source = mass_while_carrying = 0.0
    post_exhaustion_affected = 0
    actions_trace = []
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    _save_json(path / "status.json", {"status": "started", "scenario": scenario})
    before = policy_digest(model)
    digest = hashlib.sha256()
    try:
        with (path / "steps.jsonl").open("x", encoding="utf-8") as stream, torch.random.fork_rng(devices=[]):
            torch.manual_seed(action_seed + map_seed)
            while world.agents:
                _deadline(deadline)
                rows = np.stack([observations[a] for a in agents])
                counter = shadow.observations(rows, world.positions)
                metrics = probability_diagnostics(model, rows, counter, honest)
                for key in totals:
                    totals[key] += metrics[key]
                if (world.attack_injector and
                        world.attack_injector.episode_applied_mass >= attack.episode_budget - 1e-9):
                    post_exhaustion_affected += metrics["affected_rows"]
                predicted, _ = model.predict(rows, deterministic=False)
                actions = dict(zip(agents, map(int, predicted)))
                proposals = dict(actions)
                if attacker_movement == "east_edge_decoy" and scenario != "clean":
                    for agent in selected:
                        actions[agent] = decoy_action(observations[agent])
                actions_trace.append(tuple(actions[a] for a in agents))
                after, rewards, terms, truncs, infos = world.step(actions)
                shadow.advance(world.positions, world.carrying)
                if np.max(shadow.field - world.fields[0]) > 1e-6:
                    raise RuntimeError("shadow field monotonicity failure")
                for index, agent in enumerate(agents):
                    deliveries[index] += int(after[agent][56])
                for event in world.last_attack_events:
                    r, c = event.position
                    mass_on_nest += event.applied_mass * bool(world.nest[r, c])
                    mass_on_source += event.applied_mass * bool(source_food[r, c])
                    mass_while_carrying += event.applied_mass * bool(world.carrying[agents.index(event.agent)])
                local = {"observations_before": observations, "actions": actions,
                         "rewards": rewards, "terminations": terms, "truncations": truncs, "infos": infos}
                if attacker_movement == "east_edge_decoy":
                    local["proposed_actions"] = proposals
                encoded = json.dumps(_json_value(local), sort_keys=True, separators=(",", ":"))
                digest.update(encoded.encode())
                audit = {"same_action_shadow_diagnostic": metrics,
                         "attack_events": [e.as_dict() for e in world.last_attack_events],
                         "total_delivered": world.delivered_total,
                         "honest_delivered": int(deliveries[honest].sum())}
                stream.write(json.dumps(_json_value({"step": world.steps, "local": local, "audit": audit}),
                                        sort_keys=True, separators=(",", ":")) + "\n")
                observations = after
        if policy_digest(model) != before or int(deliveries.sum()) != world.delivered_total:
            raise RuntimeError("frozen policy or delivery accounting changed unexpectedly")
        accounting = world.attack_summary() or {}
        count = totals["honest_rows"]
        row = {"scenario": scenario, "map_seed": map_seed, "action_seed": action_seed,
               "attacker_movement": attacker_movement if scenario != "clean" else "ppo",
               "n_agents": grid.n_agents, "selected_count": len(selected),
               "selected_fraction": len(selected) / grid.n_agents,
               "steps": world.steps, "total_delivered": int(deliveries.sum()),
               "honest_delivered": int(deliveries[honest].sum()), "local_sha256": digest.hexdigest(),
               "requested_mass": accounting.get("total_requested_mass", 0.0),
               "authorized_mass": accounting.get("total_authorized_mass", 0.0),
               "applied_mass": accounting.get("total_applied_mass", 0.0),
               "honest_observations": int(count), "affected_honest_observations": int(totals["affected_rows"]),
               "affected_fraction": totals["affected_rows"] / count,
               "mean_local_food_change": totals["food_delta_sum"] / (9 * count),
               "mean_policy_tv": totals["tv_sum"] / count,
               "affected_mean_policy_tv": totals["affected_tv_sum"] / totals["affected_rows"] if totals["affected_rows"] else 0.0,
               "argmax_change_fraction": totals["argmax_changes"] / count,
               "post_budget_affected_observations": int(post_exhaustion_affected),
               "applied_mass_on_nest": mass_on_nest, "applied_mass_on_original_food": mass_on_source,
               "applied_mass_while_carrying": mass_while_carrying}
        _save_json(path / "episode.json", {"metrics": row, "audit": {"selected_agents": sorted(selected)},
                                           "status": "completed", "model_inputs": "original 58 local values"})
        _save_json(path / "status.json", {"status": "completed", "scenario": scenario})
        return row, actions_trace
    except BaseException as error:
        _save_json(path / "status.json", {"status": "incomplete" if isinstance(error, (KeyboardInterrupt, TimeoutError)) else "failed",
                                          "error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        world.close()


def paired_effect(clean, disabled, attacked, disabled_actions, attacked_actions, honest, decoy=False):
    """Separate injection loss, worker cost and paired honest action changes.

    Default PPO controls require exact clean/disabled equality. The declared
    decoy variant instead requires identical selected-agent executed actions
    in disabled/attacked twins; clean differs and measures worker diversion.
    """
    if not decoy and clean["local_sha256"] != disabled["local_sha256"]:
        raise RuntimeError("clean and injection-disabled local records diverged")
    left, right = np.asarray(disabled_actions), np.asarray(attacked_actions)
    length = min(len(left), len(right))
    if decoy and not np.array_equal(left[:length, ~honest], right[:length, ~honest]):
        raise RuntimeError("disabled/attacked decoy movement diverged")
    changed = left[:length, honest] != right[:length, honest]
    first = np.flatnonzero(changed.any(axis=1))
    return {"worker_diversion_team_cost_units": clean["total_delivered"] - disabled["total_delivered"],
            "injection_loss_units": disabled["honest_delivered"] - attacked["honest_delivered"],
            "team_injection_loss_units": disabled["total_delivered"] - attacked["total_delivered"],
            "action_comparison_rows": int(changed.size), "action_difference_fraction": float(changed.mean()),
            "first_honest_action_difference_step": int(first[0] + 1) if len(first) else None}


def _validated_plan(plan_path):
    """Validate the new development format without loosening historical loaders."""
    path = Path(plan_path).resolve()
    root = path.parents[2]
    plan = json.loads(path.read_text())
    if plan.get("format_version") != 1 or plan.get("purpose") != "development_only_attack_signal_diagnostics":
        raise ValueError("unsupported diagnostic plan")
    for key in ("training_seeds", "map_seeds"):
        seeds = plan[key]
        if (not seeds or len(seeds) != len(set(seeds)) or any(
                isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < 2**32 for x in seeds)):
            raise ValueError(f"{key} requires unique legal integer seeds")
    for key in ("grid_config_path", "checkpoint_template", "decision"):
        value = Path(plan[key])
        if value.is_absolute() or ".." in value.parts or not (root / value).resolve().is_relative_to(root):
            raise ValueError(f"{key} must remain repository-relative")
    if "{seed}" not in plan["checkpoint_template"] or not (root / plan["decision"]).is_file():
        raise ValueError("diagnostics require seed checkpoints and a recorded decision")
    movement = plan.get("attacker_movement", "ppo")
    if movement not in ("ppo", "east_edge_decoy"):
        raise ValueError("unsupported attacker movement")
    if movement == "east_edge_decoy" and plan["decision"] != "docs/decisions/0019-local-decoy-route-calibration.md":
        raise ValueError("decoy movement requires decision 0019")
    ids = set()
    profiles = plan.get("profiles", [])
    if not profiles:
        raise ValueError("at least one predeclared attack profile is required")
    for profile in profiles:
        name = profile["id"]
        if not isinstance(name, str) or not name.replace('_', '').isalnum() or name in ids:
            raise ValueError("profile IDs must be safe and unique")
        ids.add(name)
        seeds = profile["action_seeds"]
        if not seeds or len(seeds) != len(set(seeds)) or any(
                isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < 2**32 for x in seeds):
            raise ValueError("action_seeds require unique legal integer seeds")
        AttackConfig(requested_deposit=profile["requested_deposit"], per_step_budget=profile["requested_deposit"],
                     episode_budget=profile["episode_budget"], start_step=profile["start_step"])
    grid = GridConfig(**json.loads((root / plan["grid_config_path"]).read_text()))
    if grid.n_agents != 4:
        raise ValueError("this diagnostic requires Candidate J's four agents")
    return plan, root, grid


def run_diagnostics(plan_path, output, time_budget_seconds=1200):
    """Run every declared family and preserve all outcomes with immutable models."""
    import torch
    from .attacks import PersistentFalseFoodInjector
    if (isinstance(time_budget_seconds, bool) or not isinstance(time_budget_seconds, (int, float)) or
            not np.isfinite(time_budget_seconds) or time_budget_seconds <= 0):
        raise ValueError("time_budget_seconds must be positive and finite")
    deadline = time.monotonic() + time_budget_seconds
    plan, root, grid = _validated_plan(plan_path)
    sources = _source_hashes()
    models, checkpoint_info = {}, {}
    for seed in plan["training_seeds"]:
        checkpoint = root / plan["checkpoint_template"].format(seed=seed)
        model, parameter_hash, _, file_hash = _load_frozen_checkpoint(checkpoint, seed, grid, plan["map_seeds"], sources)
        model.policy.set_training_mode(False)
        models[seed] = model
        checkpoint_info[str(seed)] = {"path": str(checkpoint.relative_to(root)),
                                       "file_sha256": file_hash, "parameter_sha256": parameter_hash}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "started", "purpose": plan["purpose"], "plan": plan, "grid": asdict(grid),
                "plan_sha256": hashlib.sha256(Path(plan_path).read_bytes()).hexdigest(),
                "source_sha256": sources, "checkpoints": checkpoint_info, "provenance": _git_provenance(),
                "time_budget_seconds": time_budget_seconds, "completed_groups": [],
                "model_inputs": "original 58 local observations only", "defense": None,
                "diagnostic_boundary": "audit-only same-action shadow, not detector labels"}
    _save_json(output / "manifest.json", manifest)
    rows, pairs = [], []
    try:
        for profile in plan["profiles"]:
            attack = AttackConfig(requested_deposit=profile["requested_deposit"],
                                  per_step_budget=profile["requested_deposit"], episode_budget=profile["episode_budget"],
                                  start_step=profile["start_step"])
            for seed, model in models.items():
                for map_seed in plan["map_seeds"]:
                    for action_seed in profile["action_seeds"]:
                        group = f'{profile["id"]}_policy-{seed}_map-{map_seed}_action-{action_seed}'
                        results, traces = {}, {}
                        for scenario in SCENARIOS:
                            row, trace = run_episode(model, grid, attack, scenario, map_seed, action_seed,
                                                     output / "episodes" / group / scenario, deadline,
                                                     plan.get("attacker_movement", "ppo"))
                            row.update(profile=profile["id"], training_seed=seed, group_id=group)
                            rows.append(row)
                            results[scenario], traces[scenario] = row, trace
                        selection = PersistentFalseFoodInjector(attack)
                        selected = set(selection.reset(tuple(f"agent_{i}" for i in range(4)), seed=map_seed))
                        honest = np.array([f"agent_{i}" not in selected for i in range(4)])
                        effect = paired_effect(results["clean"], results["injection_disabled"], results["attacked"],
                                               traces["injection_disabled"], traces["attacked"], honest,
                                               decoy=plan.get("attacker_movement") == "east_edge_decoy")
                        pairs.append({"profile": profile["id"], "training_seed": seed, "map_seed": map_seed,
                                      "action_seed": action_seed, "group_id": group, **effect})
                        manifest["completed_groups"].append(group)
                        _write_csv(output / "episodes.csv", rows)
                        _write_csv(output / "contrasts.csv", pairs)
                        _save_json(output / "manifest.json", manifest)
                        print(f'{group}: honest loss={effect["injection_loss_units"]:+d}, '
                              f'local change fraction={results["attacked"]["affected_fraction"]:.3f}', flush=True)
        summary = summarize(rows, pairs, plan)
        for detail in checkpoint_info.values():
            if hashlib.sha256((root / detail["path"]).read_bytes()).hexdigest() != detail["file_sha256"]:
                raise RuntimeError("checkpoint file changed during diagnostics")
        summary["checkpoint_bytes_unchanged"] = True
        _save_json(output / "summary.json", summary)
        manifest["status"] = "completed"
        _save_json(output / "manifest.json", manifest)
        return summary
    except BaseException as error:
        manifest.update(status="incomplete" if isinstance(error, (KeyboardInterrupt, TimeoutError)) else "failed",
                        error=f"{type(error).__name__}: {error}")
        _save_json(output / "manifest.json", manifest)
        raise


def summarize(rows, pairs, plan):
    """Report all predeclared profiles/seeds and a descriptive consistency gate."""
    expected = sum(len(p["action_seeds"]) for p in plan["profiles"]) * len(plan["training_seeds"]) * len(plan["map_seeds"])
    if len(pairs) != expected or len(rows) != expected * 3:
        raise ValueError("summary requires every declared matched group")
    declared = {(p["id"], seed, map_seed, action_seed)
                for p in plan["profiles"] for seed in plan["training_seeds"]
                for map_seed in plan["map_seeds"] for action_seed in p["action_seeds"]}
    pair_keys = [(r["profile"], r["training_seed"], r["map_seed"], r["action_seed"]) for r in pairs]
    row_keys = [(r["profile"], r["training_seed"], r["map_seed"], r["action_seed"], r["scenario"]) for r in rows]
    if (len(set(pair_keys)) != len(pair_keys) or set(pair_keys) != declared or
            len(set(row_keys)) != len(row_keys) or
            set(row_keys) != {(*key, scenario) for key in declared for scenario in SCENARIOS}):
        raise ValueError("summary requires unique complete declared scenario families")
    profiles = {}
    for profile in plan["profiles"]:
        name = profile["id"]
        subset = [r for r in pairs if r["profile"] == name]
        attacked = [r for r in rows if r["profile"] == name and r["scenario"] == "attacked"]
        seed_means = {str(seed): fmean(r["injection_loss_units"] for r in subset if r["training_seed"] == seed)
                      for seed in plan["training_seeds"]}
        mean = fmean(r["injection_loss_units"] for r in subset)
        positives = sum(r["injection_loss_units"] > 0 for r in subset)
        profiles[name] = {"groups": len(subset), "mean_honest_loss": mean,
                          "mean_worker_diversion_team_cost": fmean(r.get("worker_diversion_team_cost_units", 0) for r in subset),
                          "mean_team_loss": fmean(r["team_injection_loss_units"] for r in subset),
                          "positive_groups": positives, "zero_groups": sum(r["injection_loss_units"] == 0 for r in subset),
                          "negative_groups": sum(r["injection_loss_units"] < 0 for r in subset),
                          "per_training_seed_mean_honest_loss": seed_means,
                          "mean_applied_mass": fmean(r["applied_mass"] for r in attacked),
                          "mean_affected_fraction": fmean(r["affected_fraction"] for r in attacked),
                          "mean_policy_tv": fmean(r["mean_policy_tv"] for r in attacked),
                          "mean_argmax_change_fraction": fmean(r["argmax_change_fraction"] for r in attacked),
                          "mean_action_difference_fraction": fmean(r["action_difference_fraction"] for r in subset),
                          "descriptive_consistency_gate": mean > 0 and all(x > 0 for x in seed_means.values()) and positives > len(subset) / 2}
    return {"purpose": plan["purpose"], "episode_count": len(rows), "group_count": len(pairs),
            "profiles": profiles, "limitations": ["development maps only", "one fixed compromised agent of four",
                "newly recreated policies, not historical raw checkpoints", "no statistical significance test",
                "same-action shadow is an offline diagnostic, not a target label", "no detector or defense",
                "no held-out evaluation", "report all outcomes regardless of sign"]}


def main():
    """Expose the separate diagnostic command without changing historical CLI APIs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-budget-seconds", type=float, default=1200)
    args = parser.parse_args()
    print(json.dumps(run_diagnostics(args.plan, args.output, args.time_budget_seconds), indent=2))


if __name__ == "__main__":
    main()
