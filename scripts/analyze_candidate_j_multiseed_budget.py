"""Validate and publish the five-seed Candidate J PPO budget comparison.

This script reads completed training/scoring evidence, requires a complete
matrix of seed/budget/mode/map/action keys, and applies the preregistered
sampled-action decision rules. Deterministic trials have a blank action seed
and are summarized separately. Timing is in simulator transitions and a null
milestone means the episode ended before reaching it. Checkpoint ZIPs and
run manifests stay in the local run directory. The report directory contains
the compact protocol, artifact hashes, scores and a readable Markdown summary.

Run with PYTHONPATH=src and the same CPU environment used to freeze the run.
"""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import fmean, median

import numpy as np

from candidate_j_confirmation import crossed_interval, digest, read_json, write_json
from candidate_j_multiseed_budget import (
    ACTIONS, ACTUAL, DECISION, JOBS, MAPS, MINIMUM_GAIN, MINIMUM_IMPROVED_SEEDS, ROOT,
    OBSERVATION_MODES, SEEDS, job_name, load_protocol, verified_checkpoint,
)
from stigmergy.phase2b import _write_csv

MILESTONES = ("first_pickup", "first_delivery", "delivery_50", "delivery_100")


def read_scores(run, plan, protocol_hash):
    """Collect only completed checkpoint and episode evidence from the frozen run."""
    rows, checks = [], {}
    for job in JOBS:
        name = job_name(job)
        checkpoint, training = verified_checkpoint(run, job, plan, protocol_hash)
        folder = run / "scoring" / name
        scoring = read_json(folder / "complete.json")
        episodes = folder / "episodes.csv"
        if (scoring["protocol_sha256"] != protocol_hash or scoring["training"] != training
                or scoring["episodes"] != len(MAPS) * (len(ACTIONS) + 1)
                or scoring["episodes_sha256"] != digest(episodes)):
            raise ValueError(f"scoring evidence changed for {name}")
        with episodes.open(newline="", encoding="utf-8") as stream:
            policy_rows = list(csv.DictReader(stream))
        if len(policy_rows) != scoring["episodes"] or any(
            (int(row["training_seed"]), int(row["budget"]), row["mode"]) != job
            for row in policy_rows
        ):
            raise ValueError(f"episode provenance does not match {name}")
        rows.extend(policy_rows)
        checks[name] = {"checkpoint": str(checkpoint.relative_to(run)), **training["evidence"],
                        "episodes_sha256": scoring["episodes_sha256"]}
    for seed in SEEDS:
        initial = {checks[job_name(j)]["initial_parameter_sha256"] for j in JOBS if j[0] == seed}
        if len(initial) != 1:
            raise ValueError(f"seed {seed} starts from different policy tensors across conditions")
    return rows, checks


def index_episodes(rows, food_capacity, horizon):
    """Require each declared episode exactly once and validate observable outcomes."""
    indexed = {}
    for row in rows:
        action = int(row["action_seed"]) if row["action_seed"] else None
        key = (int(row["training_seed"]), int(row["budget"]), row["mode"], int(row["map_seed"]), action)
        if key in indexed:
            raise ValueError(f"duplicate episode key {key}")
        steps, delivery = int(row["steps"]), int(row["deliveries"])
        times = [int(row[k]) if row[k] else None for k in MILESTONES]
        hits = [t for t in times if t is not None]
        if (not 0 <= delivery <= food_capacity or not 1 <= steps <= horizon
                or row["completed"] != str(delivery == food_capacity)
                or (delivery < food_capacity and steps != horizon)
                or any(not 1 <= t <= steps for t in hits) or hits != sorted(hits)
                or hits != times[:len(hits)]
                or any((time is not None) != (delivery >= threshold)
                       for time, threshold in zip(times[1:], (1, 50, 100), strict=True))):
            raise ValueError(f"invalid delivery or timing evidence for {key}")
        indexed[key] = {"deliveries": delivery, "completed": row["completed"] == "True",
                        **dict(zip(MILESTONES, times, strict=True))}
    declared = {(*j, m, a) for j in JOBS for m, a in product(MAPS, (*ACTIONS, None))}
    if indexed.keys() != declared:
        missing, extra = declared - indexed.keys(), indexed.keys() - declared
        raise ValueError(f"incomplete scoring matrix: {len(missing)} missing, {len(extra)} unexpected episode keys")
    return indexed


def delivery_stats(episodes):
    """Summarize delivery and report milestone reach alongside median times."""
    result = {"episodes": len(episodes), "mean_deliveries": fmean(e["deliveries"] for e in episodes),
              "completed": sum(e["completed"] for e in episodes)}
    for metric in MILESTONES:
        reached = [e[metric] for e in episodes if e[metric] is not None]
        result[metric] = {"reached": len(reached), "median_step_if_reached": median(reached) if reached else None}
    return result


def summarize(indexed):
    """Calculate paired contrasts and both gates from the complete sampled matrix."""
    results = {
        execution: {job_name(j): delivery_stats([indexed[(*j, m, a)] for m, a in product(MAPS, action_seeds)])
                    for j in JOBS}
        for execution, action_seeds in (("sampled", ACTIONS), ("deterministic", (None,)))
    }

    def scores(budget, mode):
        return np.array([indexed[(s, budget, mode, m, a)]["deliveries"]
                         for s, m, a in product(SEEDS, MAPS, ACTIONS)]).reshape(len(SEEDS), len(MAPS), len(ACTIONS))

    full_gain = scores(600000, "full") - scores(300000, "full")
    masked_gain = scores(600000, "no_pheromone") - scores(300000, "no_pheromone")
    gap = scores(600000, "full") - scores(600000, "no_pheromone")
    gap_change = full_gain - masked_gain
    seed_gain = full_gain.mean(axis=(1, 2))
    seed_gap = gap.mean(axis=(1, 2))
    interval = crossed_interval(full_gain)
    positives = int((seed_gain > 0).sum())
    mean = float(full_gain.mean())
    return {
        **results,
        "full_gain_mean": mean,
        "full_gain_95_percent_interval": interval,
        "full_gain_positive_seeds": positives,
        "masked_gain_mean": float(masked_gain.mean()),
        "gap_change_mean": float(gap_change.mean()),
        "by_seed": {str(s): {"full_gain": float(seed_gain[i]), "masked_gain": float(masked_gain[i].mean()),
                             "full_minus_masked_600k": float(seed_gap[i]),
                             "gap_change": float(gap_change[i].mean())}
                    for i, s in enumerate(SEEDS)},
        "by_layout_full_gain": dict(zip(map(str, MAPS), full_gain.mean(axis=(0, 2)).tolist(), strict=True)),
        "repeatable_full_gain": bool(mean >= MINIMUM_GAIN and positives >= MINIMUM_IMPROVED_SEEDS
                                     and interval[0] > 0),
        "all_seed_600k_clean_gate": bool((seed_gap > 0).all()),
    }


def markdown(summary, run):
    """Produce the team report and commands, including failed decision criteria."""
    lower, upper = summary["full_gain_95_percent_interval"]
    both = summary["repeatable_full_gain"] and summary["all_seed_600k_clean_gate"]
    if both:
        verdict = "The results support adopting 600k for clean Candidate J training."
    elif summary["repeatable_full_gain"]:
        verdict = ("The longer budget improves full PPO on this panel. "
                   "The all-seed comparison against masked PPO still falls short.")
    else:
        verdict = "The results fall short of the preregistered standard for adopting 600k."
    lines = [
        "# Candidate J multi-seed training-budget comparison", "", verdict, "",
        "## Sampled actions", "",
        f"Full PPO gained **{summary['full_gain_mean']:+.2f} deliveries** on average. "
        f"The paired 95% bootstrap interval was **[{lower:+.2f}, {upper:+.2f}]**. "
        f"**{summary['full_gain_positive_seeds']}/5** training seeds improved. "
        f"Masked PPO changed by **{summary['masked_gain_mean']:+.2f}**, and the full-minus-masked "
        f"gap changed by **{summary['gap_change_mean']:+.2f}**.", "",
        "| Seed | Full 300k | Full 600k | Masked 300k | Masked 600k | Full gain | Masked gain | 600k gap | Gap change |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    combinations = tuple(product(OBSERVATION_MODES, ACTUAL))
    for seed in SEEDS:
        means = [summary["sampled"][job_name((seed, budget, mode))]["mean_deliveries"]
                 for mode, budget in combinations]
        changes = summary["by_seed"][str(seed)]
        values = [*map(lambda x: f"{x:.2f}", means),
                  *(f"{changes[k]:+.2f}" for k in ("full_gain", "masked_gain", "full_minus_masked_600k", "gap_change"))]
        lines.append(f"| {seed} | " + " | ".join(values) + " |")
    lines.extend([
        "", "Each cell averages 36 episodes. The improvement gate requires a mean gain of at least "
        "five deliveries, four or more positive training seeds and an interval wholly above zero. "
        f"**Improvement gate {'passed' if summary['repeatable_full_gain'] else 'failed'}.** "
        f"**600k all-seed clean gate {'passed' if summary['all_seed_600k_clean_gate'] else 'failed'}.**", "",
    ])
    sampled = summary["sampled"]
    for seed in SEEDS:
        full = [sampled[job_name((seed, budget, "full"))] for budget in ACTUAL]
        if all(row["mean_deliveries"] == 0 for row in full):
            pickups = " and ".join(f"{row['first_pickup']['reached']}/{row['episodes']}" for row in full)
            lines.append(f"Full-input seed {seed} delivered zero at both budgets. "
                         f"First-pickup reach at 300k and 600k was {pickups}, respectively.")
    lines.extend([
        "", "## Deterministic actions", "",
        "| Seed | Full 300k | Full 600k | Masked 300k | Masked 600k |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for seed in SEEDS:
        means = [summary["deterministic"][job_name((seed, budget, mode))]["mean_deliveries"]
                 for mode, budget in combinations]
        lines.append(f"| {seed} | " + " | ".join(f"{value:.2f}" for value in means) + " |")
    lines.extend([
        "", "Each deterministic cell averages one episode on each of the 12 layouts. "
        "The JSON summary includes completion counts, milestone reach and median first-pickup "
        "and delivery times among episodes that reached each milestone.", "",
        "## Verification and scope", "",
        "Verified 20 checkpoint roundtrips, matching initial policy tensors within each seed, checkpoint "
        "hashes during evaluation, layout disjointness and 960 unique episode keys. The paired interval describes uncertainty across this development "
        "panel and the five policy seeds. The separate delivery-harm requirement for detector data "
        "remains pending. The final layouts stay reserved.", "",
        "[Frozen protocol](protocol.json) · [Episode scores](episodes.csv) · [Summary and checkpoint hashes](summary.json) "
        "· [Decision 0022](../../../docs/decisions/0022-candidate-j-multi-seed-budget-comparison.md)", "",
        "## Reproduce", "",
        f"The original local run is `{run.relative_to(ROOT) if run.is_relative_to(ROOT) else run}`. Use the pinned CPU stack and "
        "choose a fresh run and report directory. If a worker fails, rerun the same stage against its "
        "existing run directory. Completed jobs are verified before reuse and a training retry gets a new attempt.", "",
        "```bash",
        "export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "RUN=artifacts/candidate-j-multiseed-budget-repeat",
        "python scripts/candidate_j_multiseed_budget.py freeze \"$RUN\"",
        "python scripts/candidate_j_multiseed_budget.py train \"$RUN\" --workers 4",
        "python scripts/candidate_j_multiseed_budget.py score \"$RUN\" --workers 4",
        "python scripts/analyze_candidate_j_multiseed_budget.py \"$RUN\" output/review2/candidate-j-multiseed-budget-repeat",
        "```", "",
    ])
    return "\n".join(lines)


def main():
    """Verify the finished experiment and publish portable evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    plan, protocol_hash = load_protocol(run)
    rows, checks = read_scores(run, plan, protocol_hash)
    food_capacity = 2 * plan["grid"]["food_per_patch"]
    result = summarize(index_episodes(rows, food_capacity, plan["grid"]["horizon"]))
    result.update(protocol_sha256=protocol_hash, decision_sha256=digest(DECISION),
                  analyzer_sha256=digest(Path(__file__)), checkpoints=checks,
                  sampled_episodes=len(SEEDS) * len(MAPS) * len(ACTIONS) * len(ACTUAL) * len(OBSERVATION_MODES),
                  deterministic_episodes=len(SEEDS) * len(MAPS) * len(ACTUAL) * len(OBSERVATION_MODES))
    args.report.mkdir(parents=True, exist_ok=False)
    (args.report / "protocol.json").write_bytes((run / "protocol.json").read_bytes())
    _write_csv(args.report / "episodes.csv", rows)
    write_json(args.report / "summary.json", result)
    (args.report / "README.md").write_text(markdown(result, run), encoding="utf-8")
    files = ("protocol.json", "episodes.csv", "summary.json", "README.md")
    (args.report / "checksums.sha256").write_text(
        "".join(f"{digest(args.report / name)}  {name}\n" for name in files), encoding="ascii")


if __name__ == "__main__":
    main()
