"""Validate the fresh-layout Candidate J confirmation and publish the clean decision.

The scorer groups one episode per seed, condition, observation mode, layout
and action seed. A blank action seed marks a deterministic policy check.
Sampled cases drive the gates, with the same action RNG used across paired
conditions. The interval resamples policy seeds, layouts and action repeats
from signed paired delivery differences. Published evidence contains compact
scores, the frozen protocol and checkpoint hashes.
"""

import argparse
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from analyze_candidate_j_entropy_screen import csv_rows
from candidate_j_boundary_confirmation import ACTIONS, JOBS, MAPS, SEEDS, load_plan, tag, verified
from candidate_j_confirmation import crossed_interval, digest, read_json, write_json
from stigmergy.phase2b import _write_csv

MILESTONES = ("first_pickup", "first_delivery", "delivery_50", "delivery_100")


def collect(run, plan, protocol_hash):
    """Verify every checkpoint/score pair before loading episode records."""
    rows, checkpoints = [], {}
    for j in JOBS:
        _, evidence = verified(run, j, plan, protocol_hash)
        folder = run / "scores" / tag(j)
        path = folder / "episodes.csv"
        complete = read_json(folder / "complete.json")
        if (complete["protocol_sha256"] != protocol_hash or complete["checkpoint"] != evidence
                or complete["episodes_sha256"] != digest(path)):
            raise ValueError(f"score evidence changed for {tag(j)}")
        job_rows = csv_rows(path)
        if any((int(r["training_seed"]), r["condition"], r["mode"]) != j for r in job_rows):
            raise ValueError(f"unexpected episode keys in {path}")
        rows.extend(job_rows)
        checkpoints[tag(j)] = {**evidence, "episodes_sha256": complete["episodes_sha256"]}
    for seed in SEEDS:
        if len({checkpoints[tag(j)]["initial_parameter_sha256"] for j in JOBS if j[0] == seed}) != 1:
            raise ValueError(f"checkpoint initialization changed across conditions for seed {seed}")
    random_path = run / "random_episodes.csv"
    record = read_json(run / "random-complete.json")
    if record["protocol_sha256"] != protocol_hash or record["episodes_sha256"] != digest(random_path):
        raise ValueError("random reference differs from recorded evidence")
    rows.extend(csv_rows(random_path))
    return rows, checkpoints


def index_rows(rows):
    """Validate each score and require exactly the predeclared episode lattice."""
    indexed = {}
    for r in rows:
        seed = int(r["training_seed"]) if r["training_seed"] else None
        action = int(r["action_seed"]) if r["action_seed"] else None
        key = seed, r["condition"], r["mode"], int(r["map_seed"]), action
        if key in indexed:
            raise ValueError(f"duplicate score {key}")
        steps, count = int(r["steps"]), int(r["deliveries"])
        points = [int(r[n]) if r[n] else None for n in MILESTONES]
        hits = [x for x in points if x is not None]
        if (not 1 <= steps <= 1100 or not 0 <= count <= 100
                or (count < 100 and steps != 1100) or r["completed"] != str(count == 100)
                or points[:len(hits)] != hits or hits != sorted(hits)
                or any(not 1 <= x <= steps for x in hits)
                or any((p is not None) != (count >= t) for p, t in zip(points[1:], (1, 50, 100), strict=True))):
            raise ValueError(f"inconsistent progress evidence {key}")
        indexed[key] = {"deliveries": count, "completed": count == 100, "pickup": points[0] is not None}
    expected = {(*j, m, a) for j, m, a in product(JOBS, MAPS, (*ACTIONS, None))}
    expected.update((None, "boundary_mask", "random", m, a) for m, a in product(MAPS, ACTIONS))
    if indexed.keys() != expected:
        raise ValueError("confirmation is missing episodes or contains undeclared episode keys")
    return indexed


def summarize(indexed, gate):
    """Compute all clean gates from paired sampled returns."""
    def outcome(job, actions):
        entries = [indexed[(*job, m, a)] for m, a in product(MAPS, actions)]
        return {"episodes": len(entries), "mean_deliveries": fmean(r["deliveries"] for r in entries),
                "completions": sum(r["completed"] for r in entries), "pickups": sum(r["pickup"] for r in entries)}

    def sampled_returns(condition, mode):
        return np.array([indexed[s, condition, mode, m, a]["deliveries"]
                         for s, m, a in product(SEEDS, MAPS, ACTIONS)]).reshape(len(SEEDS), len(MAPS), len(ACTIONS))

    sampled = {tag(j): outcome(j, ACTIONS) for j in JOBS}
    random = outcome((None, "boundary_mask", "random"), ACTIONS)
    full = sampled_returns("boundary_mask", "full")
    gains = full - sampled_returns("control", "full")
    lo, hi = crossed_interval(gains)
    per_seed = gains.mean(axis=(1, 2))
    mean = float(gains.mean())
    improves = int((per_seed > 0).sum())
    full_beats_masked = bool(((full - sampled_returns("boundary_mask", "no_pheromone")).mean(axis=(1, 2)) > 0).all())
    full_beats_random = bool((full.mean(axis=(1, 2)) > random["mean_deliveries"]).all())
    pickup_gate = all(sampled[tag((seed, "boundary_mask", "full"))]["pickups"] / (len(MAPS) * len(ACTIONS))
                      >= gate["minimum_pickup_rate"] for seed in SEEDS)
    gain_gate = mean >= gate["minimum_gain"] and improves >= gate["minimum_positive_seeds"] and lo > 0
    return {"sampled": sampled, "deterministic": {tag(j): outcome(j, (None,)) for j in JOBS},
            "random": random, "paired_mean_gain": mean, "paired_gain_95_percent_interval": [lo, hi],
            "per_seed_gain": dict(zip(map(str, SEEDS), per_seed.tolist(), strict=True)),
            "positive_gain_seeds": improves, "gain_gate": bool(gain_gate), "pickup_gate": pickup_gate,
            "full_beats_masked": full_beats_masked, "full_beats_random": full_beats_random,
            "confirmation_passed": bool(gain_gate and pickup_gate and full_beats_masked and full_beats_random),
            "episodes": len(indexed)}


def report(result):
    """Render a concise report with the individual decision outcomes."""
    lines = ["# Candidate J boundary-action confirmation", ""]
    if result["confirmation_passed"]:
        lines.append("**The boundary-action mask cleared the clean confirmation gates.**")
    else:
        lines.append("**The boundary-action mask fell short of clean confirmation.**")
    lines.extend(["", "Each sampled policy cell contains 24 episodes. The random reference samples only "
                  "boundary-legal moves using the same layouts and action seeds.", "",
                  "| Seed | Full control | Full boundary | Masked control | Masked boundary | Full gain | Full boundary pickups |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    sampled = result["sampled"]
    for seed in SEEDS:
        measures = [sampled[tag((seed, c, m))]["mean_deliveries"]
                    for m, c in product(("full", "no_pheromone"), ("control", "boundary_mask"))]
        pickups = sampled[tag((seed, "boundary_mask", "full"))]["pickups"]
        lines.append(f"| {seed} | " + " | ".join(f"{v:.2f}" for v in measures) +
                     f" | {result['per_seed_gain'][str(seed)]:+.2f} | {pickups}/24 |")
    lower, upper = result["paired_gain_95_percent_interval"]
    lines.extend(["", f"The paired mean delivery gain was **{result['paired_mean_gain']:+.2f}** "
                  f"with an exploratory 95% interval of **[{lower:+.2f}, {upper:+.2f}]**. "
                  f"**{result['positive_gain_seeds']}/5** training seeds improved. "
                  f"Boundary-legal random averaged **{result['random']['mean_deliveries']:.2f}** deliveries.", ""])
    for field, label in (("gain_gate", "Repeatable delivery gain"), ("pickup_gate", "Pickup reach for every seed"),
                         ("full_beats_masked", "Full above masked for every seed"),
                         ("full_beats_random", "Full above random for every seed")):
        lines.append(f"- {label} **{'passed' if result[field] else 'fell short'}**.")
    lines.extend(["", "## Deterministic diagnostics", "",
                  "| Seed | Full control | Full boundary | Masked control | Masked boundary |",
                  "| ---: | ---: | ---: | ---: | ---: |"])
    for seed in SEEDS:
        means = [result["deterministic"][tag((seed, c, m))]["mean_deliveries"]
                 for m, c in product(("full", "no_pheromone"), ("control", "boundary_mask"))]
        lines.append(f"| {seed} | " + " | ".join(f"{v:.2f}" for v in means) + " |")
    lines.extend(["", "## Verification and reproduction", "",
                  "Verified all 20 checkpoint roundtrips and identical initialization across each seed, "
                  "480 sampled and 160 deterministic policy episodes, and 24 sampled random episodes. "
                  "The 12 final layouts remain reserved. Dataset collection still requires the separate "
                  "delivery-harm result and validated exposure labels.", "",
                  "[Frozen protocol](protocol.json) · [Episode scores](episodes.csv) · [Summary and checkpoint hashes](summary.json)", "",
                  "Use the pinned CPU stack with the optional `sb3-contrib==2.7.1` package and a fresh directory.", "",
                  "```bash",
                  "export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
                  "RUN=artifacts/candidate-j-boundary-confirmation-repeat",
                  "SCREEN=artifacts/candidate-j-boundary-screen-20261206",
                  "SCREEN_RESULT=output/review2/candidate-j-boundary-screen/summary.json",
                  "python scripts/candidate_j_boundary_confirmation.py freeze \"$RUN\" --screen-run \"$SCREEN\" --screen-result \"$SCREEN_RESULT\"",
                  "python scripts/candidate_j_boundary_confirmation.py train \"$RUN\"",
                  "python scripts/candidate_j_boundary_confirmation.py score \"$RUN\"",
                  "python scripts/analyze_candidate_j_boundary_confirmation.py \"$RUN\" output/review2/candidate-j-boundary-confirmation-repeat",
                  "```", ""])
    return "\n".join(lines)


def main():
    """Verify the confirmation and save compact evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    plan, protocol_hash = load_plan(run)
    rows, checkpoints = collect(run, plan, protocol_hash)
    summary = summarize(index_rows(rows), plan["gate"])
    summary.update(protocol_sha256=protocol_hash, analyzer_sha256=digest(Path(__file__)),
                   checkpoints=checkpoints)
    args.report.mkdir(parents=True)
    (args.report / "protocol.json").write_bytes((run / "protocol.json").read_bytes())
    _write_csv(args.report / "episodes.csv", rows)
    write_json(args.report / "summary.json", summary)
    (args.report / "README.md").write_text(report(summary), encoding="utf-8")
    (args.report / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(args.report.iterdir())), encoding="ascii")


if __name__ == "__main__":
    main()
