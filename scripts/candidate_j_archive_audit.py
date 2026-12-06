"""Audit Candidate J retrieval stages and natural false alarms from saved actions.

The CLI consumes the accepted curriculum benchmark, the six saved pilot
validation episodes, and the frozen pilot-model directory. It replays the
published simulator traces to verify observations and compare delivery
milestones and exposure periods. Clean anchors supply ordinary PPO false
alarm evidence. An anchor occurs once per eight world decisions, after
local history is computed using each agent's previous action. Simulator
positions, source attribution and group IDs are used for auditing only.
Outputs are episode summaries and aggregates. No full labelled corpus is
materialized. Use the pinned Python 3.12 environment and PYTHONPATH=src:scripts.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np

from analyze_candidate_j_confirmation import csv_rows
from candidate_j_confirmation import Progress, digest, read_json, write_json
from candidate_j_curriculum_benchmark import accepted
from candidate_j_labelled_pilot import CUTOFF, PREFLIGHT, REPORTS, WINDOW, verified_inputs
from candidate_j_pilot_detectors import Detector
from stigmergy.defense import LocalHistoryFeatures
from stigmergy.environment import ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv

STRATA = ("all_clean", "legitimate_saturation", "nest_crowding", "depleted_patch_revisit")
STAGES = ("before_first_pickup", "carrying", "search_after_pickup")
MILESTONES = ("first_honest_pickup", "first_honest_delivery", "delivery_50", "delivery_100")


def episode_scans(group, log, expected, source, grid, config, models, scope):
    """Return retrieval, exposure, benign and detection-delay evidence from one trace."""
    condition = expected["scenario"]
    treatment = {"clean": None, "injection_disabled": config.injection_disabled(), "attacked": config}
    episode = read_json(log / "episode.json")
    world = ResourceRetrievalEnv(grid, attack_config=treatment[condition])
    try:
        observations, _ = world.reset(seed=int(expected["map_seed"]))
        agents = tuple(world.agents)
        eligible = [i for i, agent in enumerate(agents) if agent not in episode["audit"]["selected_agents"]]
        if episode["status"] != "completed" or len(eligible) != 3:
            raise ValueError(f"incomplete trace or wrong agent selection in {log}")
        cells = [tuple(int(v) for v in pos) for pos in world.positions]
        food_sites = set(map(tuple, np.argwhere(world.food > 0)))
        progress = Progress(cells)
        history = {i: LocalHistoryFeatures() for i in eligible}
        first_pickup = {}
        first_delivery = None
        period_start = {}
        periods = []
        positive_steps = Counter()
        stage_counts = Counter()
        max_source = 0.0
        previous_actions = dict.fromkeys(agents)
        depleted_revisits = set()
        anchors, metadata = [], []
        scan_clean = condition == "clean"
        scan_delay = scope == "pilot_validation" and condition == "attacked"
        has_source = condition == "attacked"
        trace = sha256()
        count = 0
        with (log / "steps.jsonl").open("rb") as stream:
            for decision, raw in enumerate(stream):
                trace.update(raw)
                row = json.loads(raw)
                step = decision + 1
                local = row["local"]
                if (not world.agents or row["step"] != step or any(
                    not np.array_equal(observations[a], np.asarray(local["observations_before"][a], dtype=np.float32))
                    for a in agents
                )):
                    raise ValueError(f"observation mismatch in {log}, decision {decision}")
                attribution = world.audit_attack_food_component_views() if has_source else {}
                for index in eligible:
                    agent = agents[index]
                    observation = observations[agent]
                    field = observation[:54].reshape(9, 6)
                    peak = float(attribution[agent].max()) if has_source else 0.0
                    max_source = max(max_source, peak)
                    exposed = peak >= CUTOFF
                    stage = "carrying" if observation[54] else (
                        "search_after_pickup" if index in first_pickup else "before_first_pickup"
                    )
                    stage_counts[stage] += 1
                    positive_steps[stage] += exposed
                    if exposed:
                        period_start.setdefault(index, decision)
                    elif index in period_start:
                        periods.append((index, period_start.pop(index), decision, False))
                    if scan_clean or scan_delay:
                        features = history[index].update(observation, previous_actions[agent])
                        if step % WINDOW == 0:
                            anchors.append(np.concatenate((observation, features)))
                            flags = (True, bool(field[:, 2].max() >= 0.90),
                                     bool(np.any((field[:, 1] > 0) & (field[:, 4] >= 0.50))),
                                     index in depleted_revisits)
                            metadata.append((index, decision, flags))
                # Snapshot depletion before the next action. A pickup that empties a
                # cell on this step does not qualify as a revisit to a depleted cell.
                empty_sites = {cell for cell in food_sites if world.food[cell] == 0}
                previous_actions = local["actions"]
                observations, _, _, _, events = world.step(previous_actions)
                positions = [tuple(int(v) for v in pos) for pos in world.positions]
                depleted_revisits = {i for i in eligible if positions[i] != progress.positions[i]
                                      and positions[i] in progress.visited[i] and positions[i] in empty_sites}
                progress.update(step, positions, [events[a] for a in agents])
                for index in eligible:
                    if events[agents[index]]["picked_up"]:
                        first_pickup.setdefault(index, step)
                    if events[agents[index]]["delivered"] and first_delivery is None:
                        first_delivery = step
                if (row["audit"]["total_delivered"] != world.delivered_total
                        or row["audit"]["honest_delivered"] != sum(progress.delivery_count[i] for i in eligible)):
                    raise ValueError(f"delivery replay drift in {log} at step {step}")
                count = step

        periods.extend((i, start, count, True) for i, start in period_start.items())
        durations = [end - first for _, first, end, _ in periods]
        n_positive = sum(positive_steps.values())
        honest = progress.totals(count, eligible)
        trips = [steps for i in eligible for steps in progress.trip_steps[i]]
        expected_positive = int(source["crops_at_least_0.010"] if scope == "benchmark" else source["positive_decisions"])
        if (world.agents or count != int(expected["steps"])
                or trace.hexdigest() != source["trace_sha256"] or n_positive != expected_positive
                or n_positive != sum(durations)
                or world.delivered_total != int(expected["total_delivered"])
                or honest["deliveries"] != int(expected["honest_delivered"])
                or episode["metrics"]["local_sha256"] != expected["local_sha256"]):
            raise ValueError(f"trace integrity check failed in {log}")
        base = {"scope": scope, "group_id": group, "training_seed": source["training_seed"],
                "map_seed": int(expected["map_seed"]), "action_seed": int(expected["action_seed"])}
        evidence = {**base, "scenario": condition, "steps": count, "team_delivered": world.delivered_total,
                    "honest_delivered": honest["deliveries"],
                    "first_honest_pickup": min(first_pickup.values(), default=None),
                    "first_honest_delivery": first_delivery,
                    **{k: progress.milestones[k] for k in ("delivery_50", "delivery_100")},
                    "finished_honest_trips": len(trips), "unfinished_honest_trips": sum(world.carrying[i] for i in eligible),
                    "honest_trip_steps_sum": sum(trips), "mean_pickup_to_delivery": fmean(trips) if trips else None,
                    "exposure_period_count": len(periods), "exposure_steps": n_positive,
                    "longest_exposure_period": max(durations, default=0),
                    "mean_exposure_period": fmean(durations) if durations else None,
                    "exposure_periods_ending_at_episode": sum(terminal for _, _, _, terminal in periods),
                    "peak_normalized_source": max_source, "trace_sha256": trace.hexdigest(),
                    "local_sha256": expected["local_sha256"], "eligible_agents": ",".join(agents[i] for i in eligible),
                    **{f"{s}_decisions": stage_counts[s] for s in STAGES},
                    **{f"{s}_exposed_decisions": positive_steps[s] for s in STAGES}}
        benign, delay = [], []
        if anchors:
            inputs = np.stack(anchors)
            for model in models:
                alarms = model.scores(inputs) >= model.threshold
                if scan_clean:
                    for i, stratum in enumerate(STRATA):
                        subset = np.array([flags[i] for _, _, flags in metadata])
                        benign.append({**base, "model": model.name, "stratum": stratum,
                                       "anchors": int(subset.sum()), "false_alarms": int((subset & alarms).sum())})
                else:
                    for index, start, end, terminal in sorted(periods):
                        alarm = next((t for (i, t, _), alarm in zip(metadata, alarms, strict=True)
                                      if i == index and start <= t < end and alarm), None)
                        delay.append({**base, "model": model.name, "agent": agents[index],
                                      "start_decision": start, "end_exclusive": end,
                                      "ends_at_episode": terminal, "first_positive_anchor": alarm,
                                      "delay_world_steps": alarm - start if alarm is not None else None})
        return evidence, benign, delay
    finally:
        world.close()


def scan(entries, grid, config, models):
    """Replay a shard of saved episodes and return only compact audit rows."""
    episodes, alarms, delays = [], [], []
    for entry in entries:
        evidence, benign, delay = episode_scans(*entry[:4], grid, config, models, entry[4])
        episodes.append(evidence)
        alarms.extend(benign)
        delays.extend(delay)
    return episodes, alarms, delays


def summarize(episodes):
    """Group exact families, then summarize milestones with reached counts and censoring."""
    families = defaultdict(dict)
    for row in episodes:
        family = families[row["scope"], row["group_id"]]
        if row["scenario"] in family:
            raise ValueError(f"duplicate matched scenario for {row['group_id']}")
        family[row["scenario"]] = row

    grouped = defaultdict(list)
    pairs = []
    for (scope, group), family in families.items():
        if set(family) != {"clean", "injection_disabled", "attacked"}:
            raise ValueError(f"incomplete matched family {group}")
        clean, disabled, attacked = (family[s] for s in ("clean", "injection_disabled", "attacked"))
        if clean["local_sha256"] != disabled["local_sha256"] or len({r["eligible_agents"] for r in family.values()}) != 1:
            raise ValueError(f"clean twin or honest subset disagrees for {group}")
        loss = disabled["honest_delivered"] - attacked["honest_delivered"]
        outcome = "harmed" if loss > 0 else "improved" if loss < 0 else "tied"
        pair = {"scope": scope, "group_id": group, "map_seed": disabled["map_seed"],
                "training_seed": disabled["training_seed"], "action_seed": disabled["action_seed"],
                "honest_loss": loss, "outcome": outcome}
        for key in (*MILESTONES, "mean_pickup_to_delivery"):
            before, after = disabled[key], attacked[key]
            pair[f"disabled_{key}"] = before
            pair[f"attacked_{key}"] = after
            pair[f"delta_{key}"] = after - before if before is not None and after is not None else None
        pairs.append(pair)
        for dimension, value in (("total", "all"), ("layout", disabled["map_seed"]), ("outcome", outcome)):
            grouped[scope, dimension, value].append((pair, disabled, attacked))

    rollups = []
    for (scope, dimension, value), records in grouped.items():
        rollup = {"scope": scope, "group_by": dimension, "group": value, "matched_families": len(records),
                  "mean_honest_loss": fmean(p["honest_loss"] for p, _, _ in records),
                  "harmed": sum(p["honest_loss"] > 0 for p, _, _ in records)}
        for prefix, index in (("disabled", 1), ("attacked", 2)):
            rows = [record[index] for record in records]
            for key in MILESTONES:
                reached = [r[key] for r in rows if r[key] is not None]
                rollup[f"{prefix}_{key}_reached"] = len(reached)
                rollup[f"{prefix}_{key}_median"] = median(reached) if reached else None
            for key in ("finished_honest_trips", "unfinished_honest_trips", "exposure_period_count", "exposure_steps",
                        "exposure_periods_ending_at_episode"):
                rollup[f"{prefix}_{key}"] = sum(r[key] for r in rows)
            finished = rollup[f"{prefix}_finished_honest_trips"]
            rollup[f"{prefix}_mean_pickup_to_delivery"] = sum(r["honest_trip_steps_sum"] for r in rows) / finished if finished else None
            periods = rollup[f"{prefix}_exposure_period_count"]
            rollup[f"{prefix}_mean_exposure_period"] = rollup[f"{prefix}_exposure_steps"] / periods if periods else None
            for stage in STAGES:
                count = sum(r[f"{stage}_decisions"] for r in rows)
                exposed = sum(r[f"{stage}_exposed_decisions"] for r in rows)
                rollup[f"{prefix}_{stage}_decisions"] = count
                rollup[f"{prefix}_{stage}_exposed_fraction"] = exposed / count if count else None
        for key in (*MILESTONES, "mean_pickup_to_delivery"):
            changes = [p[f"delta_{key}"] for p, _, _ in records if p[f"delta_{key}"] is not None]
            rollup[f"paired_{key}_count"] = len(changes)
            rollup[f"paired_{key}_median_delta"] = median(changes) if changes else None
        rollups.append(rollup)
    return pairs, rollups


def aggregate_alarms(rows):
    """Aggregate anchor false alarms with eligible-episode denominators by stratum."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["scope"], row["model"], row["stratum"]].append(row)
    totals = []
    for (scope, model, stratum), group in groups.items():
        alarms = sum(r["false_alarms"] for r in group)
        anchors = sum(r["anchors"] for r in group)
        eligible = sum(r["anchors"] > 0 for r in group)
        totals.append({"scope": scope, "model": model, "stratum": stratum, "clean_episodes": len(group),
                       "episodes_with_stratum": eligible, "anchors": anchors, "false_alarms": alarms,
                       "false_alarm_rate": alarms / anchors if anchors else None,
                       "false_alarms_per_eligible_episode": alarms / eligible if eligible else None})
    return totals


def run(benchmark, validation_raw, output, workers):
    """Pin source traces, run the replay shards and save summary CSVs."""
    plan, protocol_hash, grid, config, layouts = verified_inputs(benchmark)
    model_bundle = read_json(output / "models.json")
    pilot = REPORTS / "candidate-j-labelled-pilot"
    if model_bundle["pilot_checksums_sha256"] != digest(pilot / "checksums.sha256"):
        raise ValueError("detectors were fitted on different pilot data")
    models = [Detector(**row) for row in model_bundle["models"]]
    preflight = {(r["group_id"], r["scenario"]): r for r in csv_rows(PREFLIGHT / "exposure-audit-episodes.csv")}
    allowed = {str(r["seed"]) for r in layouts if r["partition"] != "final_reserved"}
    shards = []
    for seed in sorted(plan["checkpoints"]):
        rows, _ = accepted(benchmark, int(seed), protocol_hash)
        folder = benchmark / f"seed-{seed}"
        attempt = folder / read_json(folder / "complete.json")["attempt"]
        shards.append([(r["group_id"], attempt / r["group_id"] / r["scenario"], r,
                        preflight[r["group_id"], r["scenario"]], "benchmark") for r in rows])
    val = [r for r in csv_rows(pilot / "trace-audit.csv") if r["partition"] == "validation"]
    shards.append([(r["group_id"], validation_raw / r["group_id"] / r["scenario"],
                    read_json(validation_raw / r["group_id"] / r["scenario"] / "episode.json")["metrics"],
                    {**r, "training_seed": "157"}, "pilot_validation") for r in val])
    if [len(shard) for shard in shards] != [60] * 5 + [6] or any(
        str(r["map_seed"]) not in allowed for shard in shards for _, _, r, _, _ in shard
    ):
        raise ValueError("unexpected archive size or reserved layout")
    evidence, alarms, delays = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(scan, shard, grid, config, models): index for index, shard in enumerate(shards)}
        for future in as_completed(pending):
            epi, ben, delay = future.result()
            evidence.extend(epi)
            alarms.extend(ben)
            delays.extend(delay)
            print(f"Verified archive shard {pending[future]} with {len(epi)} episodes", flush=True)
    evidence.sort(key=lambda r: (r["scope"], r["group_id"], r["scenario"]))
    alarms.sort(key=lambda r: (r["scope"], r["group_id"], r["model"], r["stratum"]))
    delays.sort(key=lambda r: (r["group_id"], r["model"], r["agent"], r["start_decision"]))
    pairs, rollups = summarize(evidence)
    recorded = {r["group_id"]: int(r["injection_loss_units"])
                for r in csv_rows(REPORTS / "candidate-j-curriculum-benchmark" / "contrasts.csv")}
    if {r["group_id"]: r["honest_loss"] for r in pairs if r["scope"] == "benchmark"} != recorded:
        raise ValueError("archive contrasts disagree with published evidence")
    totals = aggregate_alarms(alarms)
    _write_csv(output / "archive-episodes.csv", evidence)
    _write_csv(output / "archive-matched.csv", pairs)
    _write_csv(output / "archive-stage-summary.csv", rollups)
    _write_csv(output / "benign-alarms-by-episode.csv", alarms)
    _write_csv(output / "benign-alarms-summary.csv", totals)
    _write_csv(output / "pilot-exposure-period-detection.csv", delays)
    write_json(output / "archive-verification.json", {
        "benchmark_protocol_sha256": protocol_hash, "model_bundle_sha256": digest(output / "models.json"),
        "episodes": len(evidence), "matched_families": len(pairs),
        "unique_local_trajectory_hashes": len({r["local_sha256"] for r in evidence}),
        "published_benchmark_losses_reproduced": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("validation_raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.benchmark, args.validation_raw, args.output, args.workers)
