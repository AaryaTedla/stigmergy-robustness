"""Build a small Candidate J exposure pilot under Decision 0029.

Run with PYTHONPATH=src:scripts and the pinned Python training environment.
The CLI takes the existing curriculum benchmark, a fresh raw-trace directory,
and a fresh report directory. It checks the frozen artifacts, collects
matched validation cases with the existing simulator profile, replays all
twelve complete episodes, and publishes only the first 128 pre-action
decisions in fixed eight-decision windows. No final layout is evaluated.

Each model array has shape (windows, 8, 70) in float32. A row combines the
58 agent observations and 12 causal local history features. The uint8
targets, trace evidence and per-window provenance are independent artifacts.
Simulator-only source attribution provides targets and never enters the
feature vector. This is a small label and split check, not detector training.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze_candidate_j_confirmation import csv_rows, exposure_fixture
from candidate_j_confirmation import ROOT, check_frozen, digest, read_json, write_json
from candidate_j_curriculum_benchmark import FrozenBenchmarkActor, accepted, load_protocol
from candidate_j_exposure_preflight import assign_groups
from stigmergy.attack_diagnostics import SCENARIOS, run_episode
from stigmergy.attacks import AttackConfig
from stigmergy.defense import LocalHistoryFeatures
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv
from stigmergy.phase2b_dataset import HISTORY_COLUMNS, OBSERVATION_COLUMNS

DECISION = ROOT / "docs/decisions/0029-candidate-j-labelled-pilot.md"
REPORTS = ROOT / "output/review2"
PREFLIGHT = REPORTS / "candidate-j-exposure-preflight"
POLICY = 157
ACTION_SEED = 801
MAPS = {"train": (1132, 1187), "validation": (1000, 1001)}
CUTOFF = 0.01
PREFIX = 128
WINDOW = 8
FEATURES = OBSERVATION_COLUMNS + HISTORY_COLUMNS


@dataclass(frozen=True)
class Window:
    """One agent's chronological input tensor with an isolated binary target."""

    provenance: dict
    inputs: np.ndarray
    target: int

    @property
    def fingerprint(self):
        """Hash just the canonical input bytes, independent of provenance and label."""
        return sha256(self.inputs.astype("<f4", copy=False).tobytes()).hexdigest()

    @property
    def matched_anchor(self):
        """Identify the equivalent agent/decision in the three scenario twins."""
        return tuple(self.provenance[k] for k in ("group_id", "agent_id", "decision_end"))


def exposure_label(observation, component):
    """Return the thresholded pre-action source crop, rejecting invalid attribution."""
    visible = observation[:54].reshape(3, 3, 6)[:, :, 2]
    if (component.shape != (3, 3) or not np.isfinite(component).all()
            or np.any(component < 0) or np.any(component > visible + 1e-7)):
        raise ValueError("invalid visible exposure attribution")
    return int(float(component.max()) >= CUTOFF)


def windows_for_episode(group, scenario, layout, log, result, grid, config):
    """Replay one complete episode and window each eligible agent's causal prefix."""
    treatment = {"clean": None, "injection_disabled": config.injection_disabled(), "attacked": config}
    world = ResourceRetrievalEnv(grid, attack_config=treatment[scenario])
    try:
        seed = layout["seed"]
        observations, _ = world.reset(seed=seed)
        if np.argwhere(world.food > 0).tolist() != layout["food"]:
            raise ValueError(f"physical layout mismatch for {group}")
        saved = read_json(log / "episode.json")
        selected = saved["audit"]["selected_agents"]
        agents = tuple(world.agents)
        honest = tuple(a for a in agents if a not in selected)
        if saved["status"] != "completed" or len(honest) != 3 or len(selected) != 1:
            raise ValueError(f"invalid completed trace or eligible agents for {group}/{scenario}")

        history = {a: LocalHistoryFeatures() for a in honest}
        previous = dict.fromkeys(agents)
        frames = {a: [] for a in honest}
        windows = []
        deliveries = Counter()
        positive_decisions = 0
        initial_window_rows = 0
        file_hash = sha256()
        local_hash = sha256()
        steps = 0
        with (log / "steps.jsonl").open("rb") as stream:
            for decision, line in enumerate(stream):
                file_hash.update(line)
                record = json.loads(line)
                local, audit = record["local"], record["audit"]
                local_hash.update(json.dumps(local, sort_keys=True, separators=(",", ":")).encode())
                if (not world.agents or record["step"] != decision + 1
                        or any(not np.array_equal(observations[a], np.array(local["observations_before"][a],
                                                                           dtype=np.float32)) for a in agents)):
                    raise ValueError(f"pre-action replay mismatch for {group}/{scenario} at {decision}")
                crops = world.audit_attack_food_component_views()
                if scenario != "attacked" and any(np.any(crop) for crop in crops.values()):
                    raise ValueError(f"attributed exposure in control {group}/{scenario}")
                for a in honest:
                    label = exposure_label(observations[a], crops[a])
                    positive_decisions += label
                    if decision < PREFIX:
                        inputs = np.concatenate((observations[a], history[a].update(observations[a], previous[a])))
                        frames[a].append(inputs)
                        initial_window_rows += 1
                        if len(frames[a]) == WINDOW:
                            windows.append(Window({"partition": layout["partition"], "group_id": group,
                                                   "layout_id": layout["layout_id"], "map_seed": seed,
                                                   "scenario": scenario, "agent_id": a,
                                                   "decision_start": decision - WINDOW + 1,
                                                   "decision_end": decision}, np.stack(frames[a]), label))
                            frames[a].clear()
                # The current action is read only after this decision's inputs
                # and label have been captured. It can enter history at t + 1.
                previous = local["actions"]
                observations, _, _, _, _ = world.step(previous)
                deliveries.update({a: int(observations[a][56]) for a in agents})
                if (audit["total_delivered"] != world.delivered_total
                        or audit["honest_delivered"] != sum(deliveries[a] for a in honest)):
                    raise ValueError(f"delivery replay mismatch for {group}/{scenario} at {decision}")
                steps = decision + 1

        if (world.agents or steps != int(result["steps"]) or steps < PREFIX
                or initial_window_rows != PREFIX * len(honest)
                or world.delivered_total != int(result["total_delivered"])
                or sum(deliveries[a] for a in honest) != int(result["honest_delivered"])
                or local_hash.hexdigest() != result["local_sha256"]
                or (scenario == "attacked" and positive_decisions == 0)):
            raise ValueError(f"invalid terminal replay for {group}/{scenario}")
        return windows, {"group_id": group, "partition": layout["partition"], "map_seed": seed,
                         "scenario": scenario, "steps": steps, "eligible_agents": ",".join(honest),
                         "total_delivered": world.delivered_total,
                         "honest_delivered": sum(deliveries[a] for a in honest),
                         "positive_decisions": positive_decisions, "local_sha256": local_hash.hexdigest(),
                         "trace_sha256": file_hash.hexdigest()}
    finally:
        world.close()


def benign_control(grid, layout):
    """Check legitimate deposition, congestion and depletion on the same geometry."""
    world = ResourceRetrievalEnv(replace(grid, food_per_patch=1))
    try:
        observations, _ = world.reset(seed=layout["seed"], options={"food_positions": layout["food"]})
        agents = tuple(world.agents)
        max_food = max_occupancy = max_source = 0.0
        checked = positives = 0

        def observe():
            nonlocal max_food, max_occupancy, max_source, checked, positives
            for agent, crop in world.audit_attack_food_component_views().items():
                local = observations[agent][:54].reshape(3, 3, 6)
                max_food = max(max_food, float(local[:, :, 2].max()))
                max_occupancy = max(max_occupancy, float(local[:, :, 4].max()))
                max_source = max(max_source, float(crop.max()))
                positives += exposure_label(observations[agent], crop)
                checked += 1

        def step(index=0, move=0):
            nonlocal observations
            observe()
            actions = dict.fromkeys(agents, 0)
            actions[agents[index]] = move
            observations, _, _, _, _ = world.step(actions)

        def walk(index, target):
            row, col = world.positions[index]
            for _ in range(abs(target[1] - col)):
                step(index, 2 if target[1] > col else 4)
            for _ in range(abs(target[0] - row)):
                step(index, 3 if target[0] > row else 1)

        for index in range(len(agents)):
            walk(index, (1, 1))
        walk(0, layout["food"][0])
        for _ in range(36):
            step()
        second_food = np.argwhere(world.food > 0)
        if second_food.shape != (1, 2) or not world.carrying[0]:
            raise ValueError(f"benign fixture did not pick up first food on map {layout['seed']}")
        walk(1, second_food[0])
        observe()
        depleted = not world.food.any()
        if max_food < 0.9 or max_occupancy != 1 or not depleted or max_source != 0 or positives:
            raise ValueError(f"benign fixture failed on map {layout['seed']}")
        return {"map_seed": layout["seed"], "partition": layout["partition"], "checked_crops": checked,
                "max_legitimate_food": max_food, "max_local_occupancy": max_occupancy,
                "food_depleted": depleted, "max_normalized_source": max_source, "positive_crops": positives}
    finally:
        world.close()


def partition_windows(windows):
    """Check layout isolation and retain full scenario twins when purging duplicates."""
    partitions = {name: [w for w in windows if w.provenance["partition"] == name] for name in MAPS}
    if sum(map(len, partitions.values())) != len(windows):
        raise ValueError("unexpected window partition")
    layouts = {name: {w.provenance["layout_id"] for w in rows} for name, rows in partitions.items()}
    if layouts["train"] & layouts["validation"]:
        raise ValueError("physical layout crosses the train/validation boundary")
    val_hashes = {w.fingerprint for w in partitions["validation"]}
    overlaps = {w.fingerprint for w in partitions["train"]} & val_hashes
    excluded = {w.matched_anchor for w in partitions["train"] if w.fingerprint in overlaps}
    previous = len(partitions["train"])
    partitions["train"] = [w for w in partitions["train"] if w.matched_anchor not in excluded]

    for name, rows in partitions.items():
        keys = {(w.matched_anchor, w.provenance["scenario"]) for w in rows}
        if (len(keys) != len(rows) or any((anchor, scenario) not in keys
                                        for anchor, _ in keys for scenario in SCENARIOS)
                or {w.target for w in rows} != {0, 1}
                or {w.provenance["layout_id"] for w in rows} != layouts[name]):
            raise ValueError(f"incomplete or single-class {name} windows")
    if {w.fingerprint for w in partitions["train"]} & val_hashes:
        raise ValueError("exact cross-partition duplicate survived exclusion")
    return partitions, {"cross_partition_hashes_before_exclusion": len(overlaps),
                        "training_windows_removed": previous - len(partitions["train"]),
                        "cross_partition_hashes_after_exclusion": 0, "cross_partition_layouts": 0}


def verified_inputs(benchmark):
    """Resolve the protocol, accepted trace hashes and complete physical split."""
    plan, benchmark_hash = load_protocol(benchmark)
    bench_report = read_json(REPORTS / "candidate-j-curriculum-benchmark" / "summary.json")
    preflight = read_json(PREFLIGHT / "summary.json")
    if (bench_report["protocol_sha256"] != benchmark_hash or not bench_report["harm_gate_passed"]
            or preflight["benchmark_protocol_sha256"] != benchmark_hash
            or not read_json(Path(plan["clean_result"]))["clean_confirmation_passed"]):
        raise ValueError("pilot requires verified clean and harm gates plus their exposure preflight")
    for line in (PREFLIGHT / "checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(PREFLIGHT / name) != expected:
            raise ValueError(f"preflight evidence changed: {name}")
    grid = GridConfig(**plan["grid"])
    layouts = read_json(PREFLIGHT / "proposed-layout-groups.json")["layouts"]
    if layouts != json.loads(json.dumps(assign_groups(grid))):
        raise ValueError("frozen physical split differs from inventory")
    profile = plan["fixed_profile"]
    config = AttackConfig(requested_deposit=profile["requested_deposit"],
                          per_step_budget=profile["requested_deposit"],
                          episode_budget=profile["episode_budget"], start_step=profile["start_step"])
    return plan, benchmark_hash, grid, config, layouts


def collect(benchmark, raw, report):
    """Execute the four declared families and publish inputs, labels and evidence."""
    from sb3_contrib import MaskablePPO
    import torch

    plan, benchmark_hash, grid, config, layouts = verified_inputs(benchmark)
    selected = {m: next(r for r in layouts if r["seed"] == m and r["partition"] == split)
                for split, seeds in MAPS.items() for m in seeds}
    rows, _ = accepted(benchmark, POLICY, benchmark_hash)
    archived = {(r["group_id"], r["scenario"]): r for r in rows}
    audit = {(r["group_id"], r["scenario"]): r["trace_sha256"]
             for r in csv_rows(PREFLIGHT / "exposure-audit-episodes.csv")}
    source = benchmark / f"seed-{POLICY}"
    source /= read_json(source / "complete.json")["attempt"]
    checkpoint = plan["checkpoints"][str(POLICY)]

    if report.exists():
        raise FileExistsError(report)
    raw.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = MaskablePPO.load(checkpoint["path"], device="cpu")
    check_frozen(model, checkpoint)
    actor = FrozenBenchmarkActor(model)

    all_windows, episode_rows = [], []
    for m, layout in selected.items():
        group = f"policy-{POLICY}_map-{m}_action-{ACTION_SEED}"
        family = []
        for scenario in SCENARIOS:
            key = (group, scenario)
            if layout["partition"] == "train":
                log, result = source / group / scenario, archived[key]
            else:
                log = raw / group / scenario
                result, _ = run_episode(actor, grid, config, scenario, m, ACTION_SEED, log)
            windows, evidence = windows_for_episode(group, scenario, layout, log, result, grid, config)
            if layout["partition"] == "train" and evidence["trace_sha256"] != audit[key]:
                raise ValueError(f"archived trace changed for {group}/{scenario}")
            all_windows.extend(windows)
            family.append(evidence)
        if (len({r["eligible_agents"] for r in family}) != 1
                or family[0]["local_sha256"] != family[1]["local_sha256"]):
            raise ValueError(f"matched control or agent selection mismatch for {group}")
        episode_rows.extend(family)
        print(f"Verified all three matched traces for {layout['partition']} map {m}", flush=True)

    check_frozen(model, checkpoint)
    benign = [benign_control(grid, layout) for layout in selected.values()]
    timing = exposure_fixture(grid)
    if timing["illustrative_normalized_threshold"] != CUTOFF or timing["first_exposed_decision"] != 1:
        raise ValueError("label onset fixture disagrees with Decision 0029")
    partitions, leakage = partition_windows(all_windows)
    report.mkdir(parents=True)
    summary = {"protocol_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
               "benchmark_protocol_sha256": benchmark_hash,
               "checkpoint_file_sha256": checkpoint["file_sha256"],
               "checkpoint_parameter_sha256": checkpoint["parameter_sha256"],
               "partition_layout_counts": dict(Counter(r["partition"] for r in layouts)),
               "pilot_maps": MAPS, "policy_seed": POLICY, "action_seed": ACTION_SEED, "threshold": CUTOFF,
               "prefix_decisions": PREFIX, "window_length": WINDOW, "window_stride": WINDOW,
               "matched_groups": len(selected), "episodes": len(episode_rows), "leakage_checks": leakage,
               "benign_crops": sum(r["checked_crops"] for r in benign),
               "benign_positive_crops": sum(r["positive_crops"] for r in benign),
               "timing_fixture": timing, "ready_for_full_collection": True, "partitions": {}}
    provenance = []
    for name, rows in partitions.items():
        x = np.stack([w.inputs for w in rows])
        y = np.array([w.target for w in rows], dtype=np.uint8)
        if x.shape != (len(rows), WINDOW, len(FEATURES)) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"invalid model inputs for {name}")
        np.savez_compressed(report / f"{name}-features.npz", X=x)
        np.save(report / f"{name}-labels.npy", y, allow_pickle=False)
        provenance.extend({"row_index": i, **w.provenance} for i, w in enumerate(rows))
        summary["partitions"][name] = {"windows": len(rows), "positive": int(y.sum()),
                                       "negative": int(len(y) - y.sum())}
    _write_csv(report / "windows.csv", provenance)
    _write_csv(report / "trace-audit.csv", episode_rows)
    _write_csv(report / "benign-audit.csv", benign)
    write_json(report / "layout-groups.json", {"status": "frozen", "layouts": layouts})
    write_json(report / "feature-schema.json", {"inputs": list(FEATURES), "dtype": "float32",
               "axes": ["partition row_index", "decision within window", "feature"],
               "target": "uint8 exposure at the last pre-action decision"})
    write_json(report / "summary.json", summary)
    (report / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(report.iterdir())), encoding="ascii")


def main():
    """Run the frozen pilot with explicit artifact paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    collect(args.benchmark.resolve(), args.raw.resolve(), args.report.resolve())


if __name__ == "__main__":
    main()
