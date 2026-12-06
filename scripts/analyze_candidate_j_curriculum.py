"""Verify clean curriculum scoring, recheck archived evidence, and publish a report.

The analysis pairs each schedule by training seed, layout, and action seed.
Pickup reach measures search success. Episode return success conditions on
episodes containing a pickup, while unit return measures the share of picked-up
food delivered by the time an episode stops. The existing perturbation audit
reads saved results, rechecks the paired delivery gate, and exercises the
repository's fixed residual-exposure fixture. It produces no detector rows.
"""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import fmean, median

import numpy as np

from analyze_candidate_j_confirmation import exposure_fixture, summarize_matched
from analyze_candidate_j_entropy_screen import csv_rows
from candidate_j_confirmation import crossed_interval, digest, read_json, write_json
from candidate_j_curriculum import ACTIONS, ARCHIVE, JOBS, MAPS, SEEDS, GridConfig, load_plan, tag, verified_checkpoint
from stigmergy.environment import ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv
from stigmergy.phase2b_dataset import HISTORY_COLUMNS, OBSERVATION_COLUMNS, OUTCOME_COLUMNS, PROVENANCE_COLUMNS

MILESTONES = ("first_food_sighting", "first_pickup", "first_delivery", "delivery_50", "delivery_100")


def collect(run, plan, protocol_hash):
    """Check traceability from each score file back to its accepted checkpoint."""
    rows, evidence, training = [], {}, []
    for j in JOBS:
        checkpoint, trained = verified_checkpoint(run, j, plan, protocol_hash)
        folder = run / "scores" / tag(j)
        path = folder / "episodes.csv"
        marker = read_json(folder / "complete.json")
        if (marker["protocol_sha256"] != protocol_hash or marker["checkpoint_sha256"] != trained["file_sha256"]
                or marker["episodes_sha256"] != digest(path)):
            raise ValueError(f"score evidence differs for {tag(j)}")
        scores = csv_rows(path)
        if any((int(r["training_seed"]), r["schedule"], r["mode"]) != j for r in scores):
            raise ValueError(f"unexpected episode provenance for {tag(j)}")
        rows.extend(scores)
        evidence[tag(j)] = {k: trained[k] for k in ("stage_transitions", "actual_agent_transitions", "file_sha256",
                                                   "initial_parameter_sha256", "parameter_sha256", "elapsed_seconds")}
        evidence[tag(j)].update(path=str(checkpoint.relative_to(run)), episodes_sha256=digest(path))
        training.extend({"training_seed": j[0], "schedule": j[1], "mode": j[2], **e}
                        for e in trained["episode_records"])
    for seed in SEEDS:
        if len({evidence[tag(j)]["initial_parameter_sha256"] for j in JOBS if j[0] == seed}) != 1:
            raise ValueError(f"initial policy differs within seed {seed}")
    path = run / "random.csv"
    if read_json(run / "random-complete.json") != {"protocol_sha256": protocol_hash, "episodes_sha256": digest(path)}:
        raise ValueError("random reference evidence has changed")
    rows.extend(csv_rows(path))
    return rows, evidence, training


def index_rows(rows):
    """Check the scored keys, milestone order and food conservation."""
    indexed = {}
    for row in rows:
        seed = int(row["training_seed"]) if row["training_seed"] else None
        action = int(row["action_seed"]) if row["action_seed"] else None
        key = seed, row["schedule"], row["mode"], int(row["map_seed"]), action
        if key in indexed:
            raise ValueError(f"duplicate curriculum score {key}")
        steps = int(row["steps"])
        delivered, pickups, carrying = (int(row[name]) for name in ("deliveries", "pickups", "final_carrying"))
        values = [int(row[k]) if row[k] else None for k in MILESTONES]
        observed = [v for v in values if v is not None]
        if (not 1 <= steps <= 1100 or not 0 <= delivered <= pickups <= 100
                or not 0 <= carrying <= 4 or delivered + carrying != pickups
                or row["completed"] != str(delivered == 100) or (delivered < 100 and steps != 1100)
                or values[:len(observed)] != observed or observed != sorted(observed)
                or any(not 0 <= t <= steps for t in observed)
                or any((t is not None) != (count >= minimum) for t, (count, minimum) in
                       zip(values[1:], ((pickups, 1), (delivered, 1), (delivered, 50), (delivered, 100)), strict=True))):
            raise ValueError(f"inconsistent food accounting or timing for {key}")
        indexed[key] = {**dict(zip(MILESTONES, values, strict=True)), "deliveries": delivered, "pickups": pickups,
                        "completed": delivered == 100, "carrying_agent_steps": int(row["carrying_agent_steps"])}
    expected = {(*j, m, a) for j, m, a in product(JOBS, MAPS, (*ACTIONS, None))}
    expected.update((None, "random", "random", m, a) for m, a in product(MAPS, ACTIONS))
    if indexed.keys() != expected:
        raise ValueError("curriculum episode matrix incomplete or contains an unexpected case")
    return indexed


def batch_metrics(rows):
    """Report pickup and return denominators explicitly, including empty cases."""
    n = len(rows)
    picked_episodes = sum(r["pickups"] > 0 for r in rows)
    delivered_episodes = sum(r["deliveries"] > 0 for r in rows)
    pickups = sum(r["pickups"] for r in rows)
    deliveries = sum(r["deliveries"] for r in rows)

    def midpoint(key):
        observed = [r[key] for r in rows if r[key] is not None]
        return median(observed) if observed else None

    return {"episodes": n, "mean_deliveries": deliveries / n,
            "completion_episodes": sum(r["completed"] for r in rows),
            "pickup_episodes": picked_episodes, "episodes_with_delivery": delivered_episodes,
            "pickup_rate": picked_episodes / n, "episode_return_rate": delivered_episodes / picked_episodes if picked_episodes else None,
            "pickups": pickups, "unit_return_rate": deliveries / pickups if pickups else None,
            "median_first_sighting": midpoint("first_food_sighting"),
            "median_first_pickup": midpoint("first_pickup"), "median_first_delivery": midpoint("first_delivery")}


def summarize(indexed, gate):
    """Apply the full-panel clean gates using sampled paired outcomes only."""
    def metrics(job, actions):
        return batch_metrics([indexed[(*job, m, a)] for m, a in product(MAPS, actions)])

    sampled = {tag(j): metrics(j, ACTIONS) for j in JOBS}
    random = metrics((None, "random", "random"), ACTIONS)
    differences = np.array([
        indexed[s, "curriculum", "full", m, a]["deliveries"] - indexed[s, "direct", "full", m, a]["deliveries"]
        for s, m, a in product(SEEDS, MAPS, ACTIONS)
    ]).reshape(len(SEEDS), len(MAPS), len(ACTIONS))
    gain = float(differences.mean())
    interval = crossed_interval(differences)
    per_seed = differences.mean(axis=(1, 2))
    positives = int((per_seed > 0).sum())
    treatment = {s: sampled[tag((s, "curriculum", "full"))] for s in SEEDS}
    gates = {
        "delivery_gain": gain >= gate["gain"] and positives >= gate["positive_seeds"] and interval[0] > 0,
        "beat_masked": all(treatment[s]["mean_deliveries"] > sampled[tag((s, "curriculum", "no_pheromone"))]["mean_deliveries"] for s in SEEDS),
        "beat_random": all(data["mean_deliveries"] > random["mean_deliveries"] for data in treatment.values()),
        "pickup": all(data["pickup_rate"] >= gate["pickup_rate"] for data in treatment.values()),
        "return": all(data["episode_return_rate"] is not None and data["episode_return_rate"] >= gate["episode_return_rate"]
                      for data in treatment.values()),
    }
    return {"clean_confirmation_passed": all(gates.values()), "gates": gates, "sampled": sampled,
            "deterministic": {tag(j): metrics(j, (None,)) for j in JOBS}, "random": random,
            "paired_gain": gain, "paired_95_percent_interval": interval, "positive_seed_count": positives,
            "per_seed_gain": dict(zip(map(str, SEEDS), per_seed.tolist(), strict=True)), "episodes": len(indexed)}


def benign_exposure_fixture(grid):
    """Exercise benign food saturation, co-location and depletion without audit exposure.

    The scripted fixture uses two single-unit cells and waits while carrying
    food. It is only a label-boundary check, separate from PPO evaluation.
    """
    world = ResourceRetrievalEnv(replace(grid, food_per_patch=1))
    observations, _ = world.reset(seed=0, options={"food_positions": [(3, 1), (3, 2)]})
    agents = tuple(world.agents)
    max_legitimate_food = max_local_occupancy = max_audit_component = 0.0

    def observe():
        nonlocal max_legitimate_food, max_local_occupancy, max_audit_component
        crops = np.stack(list(observations.values()))[:, :54].reshape(4, 9, 6)
        max_legitimate_food = max(max_legitimate_food, float(crops[:, :, 2].max()))
        max_local_occupancy = max(max_local_occupancy, float(crops[:, :, 4].max()))
        max_audit_component = max(max_audit_component,
                                  max(float(crop.max()) for crop in world.audit_attack_food_component_views().values()))

    def step(actions):
        nonlocal observations
        observe()
        observations, _, _, _, _ = world.step(dict(zip(agents, actions, strict=True)))

    try:
        step((2, 0, 2, 0))
        step((3, 3, 0, 0))
        step((3,) * 4)
        step((3,) * 4)
        for _ in range(grid.horizon // 30):
            step((0,) * 4)
        second_picker = next(i for i, carrying in enumerate(world.carrying) if not carrying)
        step(tuple(2 if i == second_picker else 0 for i in range(4)))
        observe()
        depleted = not world.food.any()
        if max_legitimate_food < 0.9 or max_local_occupancy != 1.0 or not depleted or max_audit_component != 0:
            raise ValueError("benign exposure fixture failed to realize its declared conditions")
        return {"max_normalized_food": max_legitimate_food, "max_local_occupancy": max_local_occupancy,
                "food_depleted_by_pickup": depleted, "max_audit_exposure": max_audit_component}
    finally:
        world.close()


def audit_archive(grid):
    """Recheck archived matched controls and the existing label-timing fixture."""
    folder = ARCHIVE / "candidate-j-confirmation"
    recorded = read_json(folder / "protocol.json")
    for line in (folder / "checksums.sha256").read_text().splitlines():
        expected, file = line.split("  ", 1)
        if digest(folder / file) != expected:
            raise ValueError(f"archived evidence hash mismatch: {file}")
    rows = csv_rows(folder / "matched-episodes.csv")
    report = summarize_matched(csv_rows(folder / "matched-contrasts.csv"), rows, recorded["confirmation_seeds"])
    attacked = [r for r in rows if r["scenario"] == "attacked"]
    controls = [r for r in rows if r["scenario"] != "attacked"]
    if (any(not 0 < float(r["applied_mass"]) <= float(r["authorized_mass"]) + 1e-8 <= float(r["requested_mass"]) + 1e-8 for r in attacked)
            or any(float(r["applied_mass"]) != 0 for r in controls)):
        raise ValueError("archived applied exposure violates the recorded scenario contract")
    fixture = exposure_fixture(grid)
    if fixture != read_json(folder / "exposure-fixture.json"):
        raise ValueError("the audit-only exposure timing fixture was not reproduced")
    inputs = OBSERVATION_COLUMNS + HISTORY_COLUMNS
    if len(inputs) != 70 or len(set(inputs)) != 70 or set(inputs) & set(PROVENANCE_COLUMNS + OUTCOME_COLUMNS):
        raise ValueError("detector input contract overlaps provenance or post-action outcomes")
    return {"previous_policies": report, "episodes_with_applied_mass": len(attacked),
            "control_episodes_with_applied_mass": 0,
            "mean_affected_local_fraction": fmean(float(r["affected_fraction"]) for r in attacked),
            "exposure_timing_fixture": fixture, "benign_exposure_fixture": benign_exposure_fixture(grid),
            "local_input_column_count": len(inputs),
            "curriculum_policy_delivery_harm": "pending", "label_corpus": "pending",
            "detector_dataset_ready": False}


def percent(value):
    """Format an observed fraction and keep undefined denominators visible."""
    return f"{value:.0%}" if value is not None else "—"


def phase_metrics(training):
    """Describe completed training episodes at each realized difficulty."""
    groups = {}
    for row in training:
        key = (row["training_seed"], row["schedule"], row["mode"], row["phase"])
        groups.setdefault(key, []).append(row)
    return {f"{tag(key[:3])}_{key[3]}": {
        "completed_training_episodes": len(rows),
        "pickup_episodes": sum(r["pickups"] > 0 for r in rows),
        "delivery_episodes": sum(r["delivered"] > 0 for r in rows),
        "mean_deliveries": fmean(r["delivered"] for r in rows),
    } for key, rows in groups.items()}


def report(summary, audit):
    """Render the actual clean result and the independent dataset gates."""
    lines = ["# Candidate J short-distance curriculum", ""]
    lines.append("**The curriculum passed the clean development gates.**" if summary["clean_confirmation_passed"]
                 else "**The curriculum fell short of clean confirmation.**")
    lines.extend([
        "", "All policies used the same local boundary mask and delivery-only reward. The curriculum "
        "started with shorter routes and switched layouts between episodes. The 12 reserved layouts "
        "stayed outside the 5-layout distant development panel.", "",
        "| Seed | Full direct | Full curriculum | Masked direct | Masked curriculum | Curriculum full pickups | Curriculum full return rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for seed in SEEDS:
        sample = summary["sampled"]
        measures = [sample[tag((seed, s, m))]["mean_deliveries"]
                    for m, s in product(("full", "no_pheromone"), ("direct", "curriculum"))]
        selected = sample[tag((seed, "curriculum", "full"))]
        lines.append(f"| {seed} | " + " | ".join(f"{x:.2f}" for x in measures) +
                     f" | {selected['pickup_episodes']}/20 | {percent(selected['episode_return_rate'])} |")
    low, high = summary["paired_95_percent_interval"]
    lines.extend(["", f"Paired gain **{summary['paired_gain']:+.2f}** deliveries. Exploratory 95% interval "
                  f"**[{low:+.2f}, {high:+.2f}]**. **{summary['positive_seed_count']}/5** positive seeds. "
                  f"Boundary-legal random averaged **{summary['random']['mean_deliveries']:.2f}** deliveries. "
                  "The return rate is the share of pickup episodes with at least one delivery.", ""])
    for field, name in (("delivery_gain", "Repeatable gain"), ("beat_masked", "Full above masked on every seed"),
                        ("beat_random", "Full above random on every seed"),
                        ("pickup", "Pickup reach on every seed"), ("return", "Episode return on every seed")):
        lines.append(f"- {name} **{'passed' if summary['gates'][field] else 'fell short'}**.")
    lines.extend(["", "## Dataset readiness", ""])
    historical = audit["previous_policies"]
    lines.extend([
        f"- **Existing benchmark**. Applied perturbation was present in {audit['episodes_with_applied_mass']} "
        f"episodes and in {audit['control_episodes_with_applied_mass']} control episodes. "
        f"On average {audit['mean_affected_local_fraction']:.1%} of local food-field observations changed. "
        f"The earlier paired mean loss was {historical['mean_loss']:.2f}, with median "
        f"{historical['median_loss']:.2f}. The archived delivery-harm gate fell short.",
        "- **Policy readiness**. Require a passing clean policy first. Verify the separate matched "
        "delivery-harm gate for the frozen policy using the existing benchmark protocol.",
        "- **Label readiness**. The audit fixtures reproduced decision-time alignment and residual exposure. "
        "Benign food saturation, co-location and depletion left the audit exposure at zero in a scripted fixture. "
        "Validate these cases in the future label corpus, then group complete episode families by physical layout "
        "before creating windows. Keep the 70 declared local inputs separate from metadata and future outcomes.",
        "", "Detector dataset readiness remains pending.", "",
        "[Protocol](protocol.json) · [Evaluation episodes](episodes.csv) · [Training phases](training-episodes.csv) "
        "· [Summary](summary.json) · [Archived evidence audit](dataset-readiness.json)", "",
        "## Reproduce", "",
        "Use the pinned CPU stack with the optional `sb3-contrib==2.7.1` package.", "",
        "```bash",
        "export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "RUN=artifacts/candidate-j-curriculum-repeat",
        "python scripts/candidate_j_curriculum.py freeze \"$RUN\"",
        "python scripts/candidate_j_curriculum.py train \"$RUN\"",
        "python scripts/candidate_j_curriculum.py score \"$RUN\"",
        "python scripts/analyze_candidate_j_curriculum.py \"$RUN\" output/review2/candidate-j-curriculum-repeat",
        "```", "",
    ])
    return "\n".join(lines)


def main():
    """Validate the experiment and publish an evidence bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    plan, protocol_hash = load_plan(run)
    rows, checkpoints, training = collect(run, plan, protocol_hash)
    summary = summarize(index_rows(rows), plan["gate"])
    audit = audit_archive(GridConfig(**plan["grid"]))
    audit["curriculum_clean_gate_passed"] = summary["clean_confirmation_passed"]
    summary.update(protocol_sha256=protocol_hash, analyzer_sha256=digest(Path(__file__)),
                   checkpoints=checkpoints, training_phase_metrics=phase_metrics(training))
    args.report.mkdir(parents=True)
    (args.report / "protocol.json").write_bytes((run / "protocol.json").read_bytes())
    _write_csv(args.report / "episodes.csv", rows)
    _write_csv(args.report / "training-episodes.csv", training)
    write_json(args.report / "summary.json", summary)
    write_json(args.report / "dataset-readiness.json", audit)
    (args.report / "README.md").write_text(report(summary, audit), encoding="utf-8")
    (args.report / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(args.report.iterdir())), encoding="ascii")


if __name__ == "__main__":
    main()
