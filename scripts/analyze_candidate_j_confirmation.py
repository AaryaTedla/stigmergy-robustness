"""Summarize Candidate J confirmation and reconstruct archived progress.

Use PYTHONPATH=src and the pinned CPU environment. The archive command reads
November 6 JSONL records, reconstructs positions using saved actions, and
checks delivery totals against the audit counts. The summarize command
requires every predeclared confirmation policy/layout/action family and
keeps those results apart from the earlier, exploratory archive. All
world-level statistics here are for research auditing, never policy inputs.
"""

import argparse
import csv
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
from platform import python_version
from statistics import fmean, median

import numpy as np

from candidate_j_confirmation import (
    ACTION_SEEDS, GRID_PATH, POLICY_SEEDS, MINIMUM_LOSS, Progress,
    check_frozen, checkpoints, crossed_interval, digest, load_checkpoint, load_protocol,
    read_json, write_json,
)
from stigmergy.attack_diagnostics import SCENARIOS
from stigmergy.attacks import AttackConfig
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.observations import OBSERVATION_MODES
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.trajectories import _git_provenance


def csv_rows(path):
    """Read a CSV whose small rows describe episodes or complete pairs."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def archived_progress(path, grid):
    """Reconstruct own movement and progress from consecutive saved transitions."""
    episode = read_json(path / "episode.json")
    if episode["status"] != "completed":
        raise ValueError(f"incomplete archive episode at {path}")
    selected = set(episode["audit"]["selected_agents"])
    agents = tuple(f"agent_{i}" for i in range(grid.n_agents))
    honest = [i for i, name in enumerate(agents) if name not in selected]
    positions = np.array([(i // 2 % 2, i % 2) for i in range(grid.n_agents)])
    progress = Progress([tuple(p) for p in positions])
    first_honest = None
    shadow_affected = shadow_total = 0
    tv_sum = 0.0
    step = delivered = 0
    with (path / "steps.jsonl").open(encoding="utf-8") as stream:
        for step, line in enumerate(stream, start=1):
            record = json.loads(line)
            if record["step"] != step:
                raise ValueError(f"nonconsecutive archived transitions at {path}")
            local, audit = record["local"], record["audit"]
            action = [local["actions"][name] for name in agents]
            target = positions + ResourceRetrievalEnv.MOVES[action]
            valid = np.all((target >= 0) & (target < grid.size), axis=1)
            positions[valid] = target[valid]
            events = [local["infos"][name] for name in agents]
            progress.update(step, [tuple(p) for p in positions], events)
            delivered = sum(progress.delivery_count[i] for i in honest)
            if delivered and first_honest is None:
                first_honest = step
            if delivered != audit["honest_delivered"] or sum(progress.delivery_count) != audit["total_delivered"]:
                raise ValueError(f"archive delivery mismatch at {path}, transition {step}")
            shadow = audit["same_action_shadow_diagnostic"]
            shadow_affected += shadow["affected_rows"]
            shadow_total += shadow["honest_rows"]
            tv_sum += shadow["tv_sum"]
    metrics = episode["metrics"]
    if not shadow_total or step != metrics["steps"] or delivered != metrics["honest_delivered"]:
        raise ValueError(f"archive summary disagrees with steps at {path}")
    return {"steps": step, "first_honest_delivery": first_honest, **progress.milestones,
            **progress.totals(step, honest), "affected_fraction": shadow_affected / shadow_total,
            "mean_policy_tv": tv_sum / shadow_total}


def audit_archive(output, archive, grid):
    """Summarize every sustained-three historical scenario across all policies."""
    pairs = [r for r in csv_rows(archive / "contrasts.csv") if r["profile"] == "sustained_3"]
    if len(pairs) != 36 or len({r["group_id"] for r in pairs}) != 36:
        raise ValueError("expected all 36 unique historical sustained-three families")
    rows = []
    for pair in pairs:
        family = archive / "episodes" / pair["group_id"]
        family_rows = {scenario: archived_progress(family / scenario, grid) for scenario in SCENARIOS}
        loss = int(pair["injection_loss_units"])
        if family_rows["injection_disabled"]["deliveries"] - family_rows["attacked"]["deliveries"] != loss:
            raise ValueError(f"historical signed loss disagrees with archived steps for {family}")
        for scenario, progress in family_rows.items():
            rows.append({"training_seed": int(pair["training_seed"]), "map_seed": int(pair["map_seed"]),
                         "action_seed": int(pair["action_seed"]), "group_id": pair["group_id"],
                         "paired_loss": loss, "scenario": scenario, **progress})
    _write_csv(output / "historical-progress.csv", rows)


def summarize_clean(rows, maps):
    """Validate the clean Cartesian product before comparing each policy pair."""
    expected = {(str(seed), mode, str(map_seed), str(action) if action is not None else "")
                for seed, mode, map_seed, action in product(POLICY_SEEDS, OBSERVATION_MODES, maps,
                                                            (*ACTION_SEEDS, None))}
    expected.update(("", "random", str(m), str(a)) for m, a in product(maps, ACTION_SEEDS))
    keys = [(r["training_seed"], r["mode"], r["map_seed"], r["action_seed"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("clean evidence does not cover every declared policy/layout/action key")
    random_mean = fmean(int(r["deliveries"]) for r in rows if r["mode"] == "random")
    summaries = {}
    for seed in POLICY_SEEDS:
        metrics = {}
        for mode in OBSERVATION_MODES:
            current = [r for r in rows if r["training_seed"] == str(seed) and r["mode"] == mode]
            for label, stochastic in (("stochastic", True), ("deterministic", False)):
                selected = [r for r in current if bool(r["action_seed"]) == stochastic]
                metrics[f"{mode}_{label}"] = fmean(int(r["deliveries"]) for r in selected)
        metrics["gain_over_masked"] = metrics["full_stochastic"] - metrics["no_pheromone_stochastic"]
        metrics["gain_over_random"] = metrics["full_stochastic"] - random_mean
        summaries[str(seed)] = metrics
    return {"episodes": len(rows), "random_stochastic_mean": random_mean,
            "by_policy_seed": summaries, "pass": all(s["gain_over_masked"] > 0 and s["gain_over_random"] > 0
                                                    for s in summaries.values())}


def summarize_matched(pairs, episodes, maps):
    """Verify pairing and calculate policy/layout effects and the interval."""
    keys = tuple(product(POLICY_SEEDS, maps, ACTION_SEEDS))
    by_pair = {(int(r["training_seed"]), int(r["map_seed"]), int(r["action_seed"])): r for r in pairs}
    by_episode = {(int(r["training_seed"]), int(r["map_seed"]), int(r["action_seed"]), r["scenario"]): r
                  for r in episodes}
    if (len(by_pair) != len(pairs) or set(by_pair) != set(keys) or len(by_episode) != len(episodes)
            or set(by_episode) != {(*k, s) for k in keys for s in SCENARIOS}):
        raise ValueError("matched evidence does not cover every declared triplet exactly once")
    data = []
    for key in keys:
        clean, disabled, attacked = (by_episode[(*key, s)] for s in SCENARIOS)
        value = int(disabled["honest_delivered"]) - int(attacked["honest_delivered"])
        team_loss = int(disabled["total_delivered"]) - int(attacked["total_delivered"])
        if (clean["local_sha256"] != disabled["local_sha256"] or
                any(r["group_id"] != by_pair[key]["group_id"] for r in (clean, disabled, attacked)) or
                value != int(by_pair[key]["injection_loss_units"]) or
                team_loss != int(by_pair[key]["team_injection_loss_units"])):
            raise ValueError(f"matched control or loss mismatch for {key}")
        data.append(value)
    loss = np.array(data).reshape(len(POLICY_SEEDS), len(maps), len(ACTION_SEEDS))
    seed_means = loss.mean(axis=(1, 2))
    average = float(loss.mean())
    harmed = sum(v > 0 for v in data)
    interval = crossed_interval(loss)
    descriptive = average > 0 and min(seed_means) > 0 and harmed > len(data) / 2
    delivery = {scenario: {field: fmean(int(by_episode[(*key, scenario)][field]) for key in keys)
                           for field in ("honest_delivered", "total_delivered")}
                for scenario in SCENARIOS}
    return {"episodes": len(episodes), "groups": len(data), "mean_loss": average,
            "mean_delivery_by_scenario": delivery,
            "median_loss": median(data), "range_loss": [min(data), max(data)],
            "harmed": harmed, "tied": data.count(0), "improved": sum(v < 0 for v in data),
            "mean_by_policy_seed": dict(zip(map(str, POLICY_SEEDS), seed_means.tolist())),
            "mean_by_map_seed": dict(zip(map(str, maps), loss.mean(axis=(0, 2)).tolist())),
            "mean_without_policy_seed": {str(s): float(np.delete(loss, i, axis=0).mean())
                                         for i, s in enumerate(POLICY_SEEDS)},
            "crossed_bootstrap_95_percent": interval, "descriptive_pass": bool(descriptive),
            "practical_threshold": MINIMUM_LOSS,
            "practical_pass": bool(descriptive and average >= MINIMUM_LOSS and interval[0] > 0)}


def exposure_fixture(grid):
    """Verify audit exposure timing and residual decay in a fixed tiny scenario."""
    one_deposit = AttackConfig(requested_deposit=1.0, per_step_budget=1.0, episode_budget=1.0)
    samples = {}
    for scenario, config in zip(SCENARIOS, (None, one_deposit.injection_disabled(), one_deposit)):
        world = ResourceRetrievalEnv(grid, attack_config=config)
        observations, _ = world.reset(seed=0)
        agent = world.possible_agents[0]
        crops = []
        for _ in range(130):
            # Before the action: the audit label must align with this policy observation.
            crop = world.audit_attack_food_component_views()[agent]
            visible = observations[agent][:54].reshape(3, 3, 6)[:, :, 2]
            if np.any(crop > visible + 1e-7):
                raise RuntimeError("audit component exceeds the visible food field")
            crops.append(float(crop.max()))
            observations, _, _, _, _ = world.step(dict.fromkeys(world.agents, 0))
        samples[scenario] = crops
        world.close()
    attacked = samples["attacked"]
    if (any(samples[s][i] for s in SCENARIOS[:2] for i in range(130)) or
            attacked[0] != 0 or attacked[1] <= 0 or not np.isclose(attacked[2], attacked[1] * 0.98)):
        raise RuntimeError("unexpected pre-action alignment or residual decay")
    times = [i for i, value in enumerate(attacked) if value >= 0.01]
    if not times or max(times) >= len(attacked) - 1:
        raise RuntimeError("fixture did not cross its illustrative threshold")
    return {"illustrative_normalized_threshold": 0.01, "first_exposed_decision": min(times),
            "first_unexposed_decision_after_exposure": max(times) + 1,
            "values": {k: [v[i] for i in (0, 1, 2, max(times), max(times) + 1)]
                       for k, v in samples.items()}}


def audit_deterministic(output, archive, grid, maps):
    """Trace how the archived seed-17 greedy policy fails to deliver."""
    model, evidence = load_checkpoint(checkpoints(output, archive, 17, "full"), grid, 17, "full")
    rows = []
    for map_seed in maps:
        world = ResourceRetrievalEnv(grid)
        observations, _ = world.reset(seed=map_seed)
        pickups = 0
        tail_positions = set()
        try:
            while world.agents:
                agents = tuple(world.agents)
                actions, _ = model.predict(np.stack(list(observations.values())), deterministic=True)
                observations, _, _, _, events = world.step(dict(zip(agents, map(int, actions))))
                pickups += sum(events[a]["picked_up"] for a in agents)
                if world.steps > grid.horizon - 100:
                    tail_positions.add(tuple(map(tuple, world.positions)))
            rows.append({"map_seed": map_seed, "deliveries": world.delivered_total, "pickups": pickups,
                         "carried_at_timeout": int(world.carrying.sum()),
                         "distinct_joint_position_states_in_last_100_steps": len(tail_positions)})
        finally:
            world.close()
    check_frozen(model, evidence)
    write_json(output / "seed-17-deterministic-audit.json", {"checkpoint": evidence, "rows": rows})


def verify_stages(clean_folders, matched_folders, protocol_hash):
    """Verify every stage used the same protocol and preserve checkpoint hashes."""
    clean_evidence = {}
    for folder in clean_folders:
        record = read_json(folder / "complete.json")
        if record["protocol_sha256"] != protocol_hash:
            raise ValueError(f"stage completed under a different protocol: {folder}")
        clean_evidence.update(record["checkpoints"])
    for seed, folder in zip(POLICY_SEEDS, matched_folders, strict=True):
        record = read_json(folder / "complete.json")
        if (record["protocol_sha256"] != protocol_hash or
                record["checkpoint"] != clean_evidence[f"full-{seed}"]):
            raise ValueError(f"matched run changed the protocol or frozen policy: {folder}")
    for name, evidence in clean_evidence.items():
        if digest(Path(evidence["path"])) != evidence["file_sha256"]:
            raise ValueError(f"checkpoint bytes changed after scoring: {name}")
    return clean_evidence


def main():
    """Run the requested analysis in a frozen confirmation directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("archive", "deterministic", "summary"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    grid = GridConfig(**read_json(GRID_PATH))
    protocol = load_protocol(args.output, grid)
    if args.stage == "deterministic":
        if args.archive is None:
            parser.error("--archive must locate the November 6 clean recheck")
        audit_deterministic(args.output, args.archive, grid, protocol["confirmation_seeds"])
        return
    if args.stage == "archive":
        if args.archive is None:
            parser.error("--archive must locate the November 6 signal diagnostics")
        audit_archive(args.output, args.archive, grid)
        write_json(args.output / "exposure-fixture.json", exposure_fixture(grid))
        return
    folders = [args.output / mode for mode in ("clean-existing", "clean-new")]
    matched = [args.output / f"matched-{seed}" for seed in POLICY_SEEDS]
    protocol_hash = digest(args.output / "protocol.json")
    evidence = verify_stages(folders, matched, protocol_hash)
    clean = summarize_clean([r for f in folders for r in csv_rows(f / "episodes.csv")],
                            protocol["confirmation_seeds"])
    loss = summarize_matched([r for f in matched for r in csv_rows(f / "contrasts.csv")],
                             [r for f in matched for r in csv_rows(f / "episodes.csv")],
                             protocol["confirmation_seeds"])
    summary = {"protocol_sha256": protocol_hash, "provenance": _git_provenance(),
               "python": python_version(),
               "versions": {name: version(name) for name in ("numpy", "torch", "stable-baselines3")},
               "source_sha256": _source_hashes(),
               "runner_sha256": digest(Path(__file__).with_name("candidate_j_confirmation.py")),
               "analysis_sha256": digest(Path(__file__)),
               "checkpoints": evidence, "clean": clean, "matched": loss,
               "exposure_fixture": read_json(args.output / "exposure-fixture.json"),
               "advance_to_label_protocol": clean["pass"] and loss["practical_pass"]}
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
