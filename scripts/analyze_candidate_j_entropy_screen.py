"""Validate and publish Candidate J's clean entropy screen.

The analyzer verifies the frozen protocols and checkpoint files, checks
every declared episode key, confirms that zero-coefficient results reproduce
the earlier evaluation, and applies the advancement rule to sampled episodes.
Timing fields count world transitions, with blanks for unreached milestones.
Entropy values are the sign-reversed PPO entropy loss recorded in the training
logs. The output contains compact evidence and reproduction commands.
"""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import fmean, median

from candidate_j_confirmation import digest, read_json, write_json
from candidate_j_entropy_screen import (
    ACTIONS, CHANNEL_MASKS, COEFFICIENTS, JOBS, MAPS, OBSERVATION_MODES, REPLAY_MAPS,
    ROOT, SEEDS, job_name, load_protocol, screen_checkpoint,
)
from stigmergy.phase2b import _write_csv

MILESTONES = ("first_food_sighting", "first_pickup", "first_delivery", "delivery_50", "delivery_100")


def csv_rows(path):
    """Read a compact episode or training metrics log."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def training_curve(checkpoint):
    """Return observed PPO entropy at completed rollout-reporting boundaries."""
    rows = csv_rows(checkpoint.with_name("progress.csv"))
    result = [{"agent_transitions": int(row["time/total_timesteps"]),
               "action_entropy": -float(row["train/entropy_loss"])}
              for row in rows if row.get("train/entropy_loss")]
    if not result:
        raise ValueError(f"missing entropy curve for {checkpoint}")
    return result


def collect_scores(run, plan, protocol_hash):
    """Read checkpoint evidence, each complete CSV, and archived baseline scores."""
    scores, checkpoints, curves = [], {}, []
    for job in JOBS:
        name = job_name(job)
        checkpoint, evidence = screen_checkpoint(run, job, plan, protocol_hash)
        directory = run / "scoring" / name
        csv_path = directory / "episodes.csv"
        record = read_json(directory / "complete.json")
        if (record["protocol_sha256"] != protocol_hash or record["training"] != evidence
                or record["episodes_sha256"] != digest(csv_path) or record["episodes"] != len(MAPS) * len(ACTIONS)):
            raise ValueError(f"scored evidence differs from the frozen policy for {name}")
        seed, coefficient, mode = job
        rows = csv_rows(csv_path)
        if len(rows) != record["episodes"] or any(
            (int(r["training_seed"]), float(r["entropy_coefficient"]), r["mode"]) != job for r in rows
        ):
            raise ValueError(f"score rows have unexpected policy keys for {name}")
        scores.extend(rows)
        curve = training_curve(checkpoint)
        curves.extend({"training_seed": seed, "entropy_coefficient": coefficient, "mode": mode, **entry}
                      for entry in curve)
        checkpoints[name] = {"policy_sha256": evidence["files"]["policy.zip"],
                             "parameter_sha256": evidence["parameter_sha256"],
                             "initial_parameter_sha256": evidence["initial_parameter_sha256"],
                             "episodes_sha256": record["episodes_sha256"],
                             "mean_last_24_rollout_entropy": fmean(row["action_entropy"] for row in curve[-24:])}
    for seed in SEEDS:
        starts = {checkpoints[job_name(job)]["initial_parameter_sha256"] for job in JOBS if job[0] == seed}
        if len(starts) != 1:
            raise ValueError(f"training conditions started from different tensors for seed {seed}")
    return scores, checkpoints, curves


def index_scores(rows):
    """Validate complete score keys and the order and presence of milestones."""
    indexed = {}
    for r in rows:
        key = (int(r["training_seed"]), float(r["entropy_coefficient"]), r["mode"],
               int(r["map_seed"]), int(r["action_seed"]))
        if key in indexed:
            raise ValueError(f"duplicate clean episode key {key}")
        steps, delivered = int(r["steps"]), int(r["deliveries"])
        sight, pickup, delivery, half, complete = [int(r[n]) if r[n] else None for n in MILESTONES]
        hits = [v for v in (sight, pickup, delivery, half, complete) if v is not None]
        if (not 1 <= steps <= 1100 or not 0 <= delivered <= 100
                or (delivered < 100 and steps != 1100)
                or r["completed"] != str(delivered == 100)
                or (pickup is not None and sight is None)
                or (delivered > 0 and pickup is None)
                or (delivery is not None) != (delivered > 0) or (half is not None) != (delivered >= 50)
                or (complete is not None) != (delivered == 100)
                or hits != sorted(hits) or any(not 0 <= step <= steps for step in hits)
                or not 1 <= int(r["distinct_cells"]) <= 144
                or not 0 <= float(r["blocked_fraction"]) <= 1):
            raise ValueError(f"inconsistent clean episode statistics for {key}")
        indexed[key] = r
    declared = {(*j, m, a) for j in JOBS for m, a in product(MAPS, ACTIONS)}
    if indexed.keys() != declared:
        raise ValueError("score matrix is missing episodes or includes undeclared episode keys")
    return indexed


def verify_zero_baseline(indexed):
    """Check all screen controls against the earlier sampled decision matrix."""
    previous = ROOT / "output/review2/candidate-j-multiseed-budget" / "episodes.csv"
    rows = {(int(r["training_seed"]), r["mode"], int(r["map_seed"]), int(r["action_seed"])): r
            for r in csv_rows(previous) if r["budget"] == "300000" and r["action_seed"]
            and int(r["training_seed"]) in SEEDS}
    keys = [(s, c, mode, m, a) for s, c, mode, m, a in indexed if c == 0]
    for s, c, mode, m, a in keys:
        previous_row = rows[(s, mode, m, a)]
        if any(indexed[(s, c, mode, m, a)][field] != previous_row[field]
               for field in ("deliveries", "steps", "first_pickup", "first_delivery", "delivery_50", "delivery_100")):
            raise ValueError(f"zero-coefficient replay mismatch for {(s, mode, m, a)}")
    return len(keys)


def episode_stats(rows):
    """Summarize delivery and show how often and when milestones were reached."""
    summary = {"episode_count": len(rows), "mean_deliveries": fmean(int(r["deliveries"]) for r in rows),
               "mean_blocked_fraction": fmean(float(r["blocked_fraction"]) for r in rows),
               "mean_distinct_cells": fmean(int(r["distinct_cells"]) for r in rows)}
    for milestone in MILESTONES:
        hits = [int(r[milestone]) for r in rows if r[milestone]]
        summary[milestone] = {"reached": len(hits), "rate": len(hits) / len(rows),
                              "median_step_if_reached": median(hits) if hits else None}
    return summary


def select_setting(metrics, gates):
    """Apply the declared thresholds and rank passing settings without hindsight."""
    zero_97 = metrics[job_name((97, 0.0, "full"))]["mean_deliveries"]
    settings = {}
    for c in COEFFICIENTS[1:]:
        seed_metrics = {s: metrics[job_name((s, c, "full"))] for s in SEEDS}
        pair = [seed_metrics[s] for s in SEEDS[:2]]
        guard_delta = seed_metrics[97]["mean_deliveries"] - zero_97
        passes = (all(m["first_pickup"]["rate"] >= gates["minimum_pickup_rate"]
                      and m["mean_deliveries"] >= gates["minimum_delivery"] for m in pair)
                  and guard_delta >= -gates["seed_97_maximum_loss"])
        settings[c] = {"passes": passes, "seed_97_delta": guard_delta,
                       "weaker_seed_mean_deliveries": min(m["mean_deliveries"] for m in pair),
                       "three_seed_mean_deliveries": fmean(m["mean_deliveries"] for m in seed_metrics.values())}
    eligible = [c for c, info in settings.items() if info["passes"]]
    selected = max(eligible, key=lambda c: (settings[c]["weaker_seed_mean_deliveries"],
                                            settings[c]["three_seed_mean_deliveries"], -c)) if eligible else None
    return selected, settings


def read_replay(run, protocol_hash):
    """Verify the 40 diagnostic keys before reporting channel ablations."""
    folder = run / "replay"
    record = read_json(folder / "complete.json")
    path = folder / "episodes.csv"
    rows = csv_rows(path)
    keys = {(int(r["training_seed"]), r["mode"], r["ablation"], int(r["map_seed"]), int(r["action_seed"]))
            for r in rows}
    expected = {(s, mode, label, m, 811) for s, mode, m in product(SEEDS[:2], OBSERVATION_MODES, REPLAY_MAPS)
                for label in (CHANNEL_MASKS if mode == "full" else ("original",))}
    if (record["protocol_sha256"] != protocol_hash or record["episodes_sha256"] != digest(path)
            or record["episodes"] != len(rows) or len(keys) != len(rows) or keys != expected):
        raise ValueError("replay evidence has changed or is incomplete")
    return rows


def replay_summary(rows):
    """Summarize dominant directions and movement coverage for each replay treatment."""
    result = {}
    for seed, mode in product(SEEDS[:2], OBSERVATION_MODES):
        for label in (CHANNEL_MASKS if mode == "full" else ("original",)):
            group = [r for r in rows if (int(r["training_seed"]), r["mode"], r["ablation"]) == (seed, mode, label)]
            counts = {action: sum(int(r[f"actions_{action}"]) for r in group)
                      for action in ("stay", "north", "east", "south", "west")}
            dominant = max(counts, key=counts.get)
            result[f"{seed}-{mode}-{label}"] = {
                **episode_stats(group), "dominant_action": dominant,
                "dominant_fraction": counts[dominant] / sum(counts.values()),
            }
    return result


def report_markdown(result):
    """Write a readable screen verdict and its complete condition table."""
    selected = result["selected_entropy_coefficient"]
    outcome = (f"**Coefficient {selected:.2f} passed the clean development screen.** "
               "The next stage is confirmation with the frozen fresh-seed and map panel."
               if selected is not None else
               "**Both coefficients fell short of the clean development screen.** "
               "The next clean experiment defined in the plan is boundary-action masking.")
    lines = [
        "# Candidate J clean entropy screen", "", outcome, "",
        "The simulator used its original delivery-only reward and Candidate J maps. "
        "Every row below covers 36 sampled clean episodes. Full and masked policies were trained separately.",
        "", "| Seed | Entropy coefficient | Inputs | Mean delivered | Episodes with a pickup | Mean cells visited | Blocked actions |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for seed, coefficient, mode in JOBS:
        r = result["screen"][job_name((seed, coefficient, mode))]
        lines.append(f"| {seed} | {coefficient:.2f} | {'Masked' if mode == 'no_pheromone' else 'Full'} | "
                     f"{r['mean_deliveries']:.2f} | {r['first_pickup']['reached']}/{r['episode_count']} | "
                     f"{r['mean_distinct_cells']:.1f} | {r['mean_blocked_fraction']:.1%} |")
    for coefficient in COEFFICIENTS[1:]:
        setting = result["coefficients"][str(coefficient)]
        label = "passed" if setting["passes"] else "fell short"
        lines.extend(["", f"Coefficient {coefficient:.2f} {label}. The weaker of seeds 67 and 77 "
                      f"averaged {setting['weaker_seed_mean_deliveries']:.2f} deliveries. Seed 97 "
                      f"changed by {setting['seed_97_delta']:+.2f} against its same-budget control."])
    lines.extend([
        "", "The gate requires at least 80% pickup reach and 20 mean deliveries on **each** of "
        "seeds 67 and 77, and a drop of at most five deliveries on seed 97.", "",
        "## Archived replay", "",
        "Replayed 40 diagnostic episodes across four earlier layouts with one fixed action seed, "
        "including 16 archived controls. Inference-time channel masks kept the learned weights frozen.",
        "", "| Seed | Inputs | Channel ablation | Mean delivered | Episodes with a pickup | Dominant action |",
        "| ---: | --- | --- | ---: | ---: | --- |",
    ])
    for key, r in result["replay"].items():
        seed, mode, ablation = key.split("-")
        lines.append(f"| {seed} | {mode} | {ablation} | {r['mean_deliveries']:.2f} | "
                     f"{r['first_pickup']['reached']}/{r['episode_count']} | {r['dominant_action']} "
                     f"({r['dominant_fraction']:.1%}) |")
    lines.extend([
        "", "## Verification and reproduction", "",
        f"Verified all {result['screen_episodes']} screen keys and reproduced all "
        f"{result['zero_baseline_episodes_verified']} zero-coefficient episode outcomes. "
        "All checkpoints matched their frozen file and tensor hashes during scoring. "
        "Detector data remains pending the clean confirmation and separate delivery-harm decision.", "",
        "[Frozen protocol](protocol.json) · [Screen episodes](episodes.csv) · [Entropy curves](training-entropy.csv)"
        " · [Replay episodes](replay-episodes.csv) · [Summary and hashes](summary.json)", "",
        "Use the pinned CPU stack and choose a new run directory. Retrying the same training stage "
        "preserves the earlier attempt and reuses only hash-verified completions.", "",
        "```bash",
        "export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "RUN=artifacts/candidate-j-entropy-screen-repeat",
        "ARCHIVE=artifacts/candidate-j-multiseed-budget-20261206",
        "python scripts/candidate_j_entropy_screen.py freeze \"$RUN\" --archive \"$ARCHIVE\"",
        "python scripts/candidate_j_entropy_screen.py train \"$RUN\" --workers 4",
        "python scripts/candidate_j_entropy_screen.py score \"$RUN\" --workers 4",
        "python scripts/candidate_j_entropy_screen.py replay \"$RUN\" --workers 4",
        "python scripts/analyze_candidate_j_entropy_screen.py \"$RUN\" output/review2/candidate-j-entropy-screen-repeat",
        "```", "",
    ])
    return "\n".join(lines)


def main():
    """Analyze a complete screen and publish the reproducibility bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    plan, protocol_hash = load_protocol(run)
    rows, checkpoints, curves = collect_scores(run, plan, protocol_hash)
    indexed = index_scores(rows)
    zero_count = verify_zero_baseline(indexed)
    metrics = {job_name(j): episode_stats([indexed[(*j, m, a)] for m, a in product(MAPS, ACTIONS)]) for j in JOBS}
    selected, settings = select_setting(metrics, plan["gates"])
    replay = read_replay(run, protocol_hash)
    result = {"protocol_sha256": protocol_hash, "analyzer_sha256": digest(Path(__file__)),
              "selected_entropy_coefficient": selected, "coefficients": {str(c): v for c, v in settings.items()},
              "screen_episodes": len(rows), "zero_baseline_episodes_verified": zero_count,
              "replay_episodes": len(replay), "screen": metrics, "replay": replay_summary(replay),
              "checkpoints": checkpoints}
    args.report.mkdir(parents=True, exist_ok=False)
    (args.report / "protocol.json").write_bytes((run / "protocol.json").read_bytes())
    _write_csv(args.report / "episodes.csv", rows)
    _write_csv(args.report / "training-entropy.csv", curves)
    _write_csv(args.report / "replay-episodes.csv", replay)
    write_json(args.report / "summary.json", result)
    (args.report / "README.md").write_text(report_markdown(result), encoding="utf-8")
    (args.report / "checksums.sha256").write_text(
        "".join(f"{digest(path)}  {path.name}\n" for path in sorted(args.report.iterdir())), encoding="ascii")


if __name__ == "__main__":
    main()
