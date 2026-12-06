"""Validate and report the clean Candidate J boundary-action screen.

The analysis pairs each boundary-masked policy with its archived 300k
control on the same map and action seeds. It validates checkpoint evidence,
checks all 432 episode keys and archived outcomes, and applies the
preregistered pickup, delivery and healthy-seed criteria. Full and masked
pheromone inputs are reported separately. The output is a compact report
and evidence bundle for this clean development experiment.
"""

import argparse
from itertools import product
from pathlib import Path

from analyze_candidate_j_entropy_screen import csv_rows, episode_stats
from candidate_j_boundary_screen import ACTIONS, JOBS, MAPS, ROOT, accepted_checkpoint, load_plan, tag
from candidate_j_confirmation import digest, read_json, write_json
from candidate_j_entropy_screen import archived_checkpoint
from stigmergy.phase2b import _write_csv

CONDITIONS = ("control", "boundary_mask")


def collect(run, plan, protocol_hash):
    """Verify and read the scored matched pairs and their checkpoint evidence."""
    rows, evidence = [], {}
    for job in JOBS:
        path, trained = accepted_checkpoint(run, job, plan, protocol_hash)
        archive_path, control = archived_checkpoint(plan, *job)
        folder = run / "scores" / tag(job)
        marker = read_json(folder / "complete.json")
        csv_path = folder / "episodes.csv"
        if (marker["protocol_sha256"] != protocol_hash or marker["episodes_sha256"] != digest(csv_path)
                or marker["checkpoint_sha256"] != [control["files"]["policy.zip"], trained["file_sha256"]]):
            raise ValueError(f"accepted scoring evidence changed for {tag(job)}")
        job_rows = csv_rows(csv_path)
        if any((int(r["training_seed"]), r["mode"]) != job for r in job_rows):
            raise ValueError(f"unexpected episode provenance in {csv_path}")
        rows.extend(job_rows)
        evidence[tag(job)] = {"trained": {"path": str(path.relative_to(run)), **trained},
                              "archived": {"file": archive_path.name, **control},
                              "episodes_sha256": marker["episodes_sha256"]}
    return rows, evidence


def analyze(rows, gate):
    """Apply the development decision to a complete, validated episode matrix."""
    indexed = {}
    for r in rows:
        key = int(r["training_seed"]), r["mode"], r["condition"], int(r["map_seed"]), int(r["action_seed"])
        if key in indexed:
            raise ValueError(f"duplicate episode {key}")
        if r["condition"] == "boundary_mask" and (int(r["blocked_actions"]) or float(r["blocked_fraction"])):
            raise ValueError(f"masked episode executed a boundary violation {key}")
        indexed[key] = r
    expected = {(*j, c, m, a) for j, c, m, a in product(JOBS, CONDITIONS, MAPS, ACTIONS)}
    if indexed.keys() != expected:
        raise ValueError("episode matrix has missing or undeclared keys")

    controls = ROOT / "output/review2/candidate-j-multiseed-budget" / "episodes.csv"
    previous = {(int(r["training_seed"]), r["mode"], int(r["map_seed"]), int(r["action_seed"])): r
                for r in csv_rows(controls) if r["budget"] == "300000" and r["action_seed"]}
    for seed, mode in JOBS:
        for m, a in product(MAPS, ACTIONS):
            old = previous[seed, mode, m, a]
            new = indexed[seed, mode, "control", m, a]
            if any(old[k] != new[k] for k in ("steps", "deliveries", "first_pickup", "first_delivery")):
                raise ValueError(f"archived comparison did not reproduce for {(seed, mode, m, a)}")

    metrics = {tag(j): {c: episode_stats([indexed[(*j, c, m, a)] for m, a in product(MAPS, ACTIONS)])
                        for c in CONDITIONS} for j in JOBS}
    failed_seeds = [s for s in (67, 77) if
                    metrics[tag((s, "full"))]["boundary_mask"]["first_pickup"]["rate"] < gate["pickup_rate"]
                    or metrics[tag((s, "full"))]["boundary_mask"]["mean_deliveries"] < gate["mean_deliveries"]]
    guard = metrics[tag((97, "full"))]
    delta = guard["boundary_mask"]["mean_deliveries"] - guard["control"]["mean_deliveries"]
    return {"screen_passed": not failed_seeds and delta >= -gate["maximum_seed97_loss"],
            "failed_recovery_seeds": failed_seeds, "seed_97_delivery_change": delta, "metrics": metrics,
            "episodes": len(indexed), "verified_control_episodes": len(indexed) // 2}


def markdown(result):
    """Report the passed or failed screen, movement measures, and reproduction."""
    if result["screen_passed"]:
        verdict = "**The boundary mask passed the clean screen.**"
    else:
        verdict = "**The boundary mask fell short of the clean screen.** The next development experiment is the short-distance training curriculum."
    lines = [
        "# Candidate J boundary-action mask screen", "", verdict, "",
        "Each policy was scored on the same 36 sampled clean episodes. Masked inputs refer to "
        "retraining with both pheromone channels zeroed. Boundary masking is a separate treatment.", "",
        "| Seed | Pheromone inputs | Action mask | Mean deliveries | Food sighting | Food pickup | Blocked actions | Mean distinct cells |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seed, mode in JOBS:
        for condition in CONDITIONS:
            data = result["metrics"][tag((seed, mode))][condition]
            lines.append(f"| {seed} | {'Full' if mode == 'full' else 'Masked'} | "
                         f"{'Local boundary' if condition == 'boundary_mask' else 'Original'} | "
                         f"{data['mean_deliveries']:.2f} | {data['first_food_sighting']['reached']}/36 | "
                         f"{data['first_pickup']['reached']}/36 | {data['mean_blocked_fraction']:.1%} | "
                         f"{data['mean_distinct_cells']:.1f} |")
    lines.extend(["", f"Seed 97 changed by **{result['seed_97_delivery_change']:+.2f}** mean deliveries. "
                  "The screen requires at least 80% pickup reach and 20 mean deliveries on both "
                  "seeds 67 and 77, plus a loss of at most five deliveries on seed 97.", ""])
    if result["failed_recovery_seeds"]:
        lines.append("The recovery criteria fell short on seed(s) "
                     + ", ".join(map(str, result["failed_recovery_seeds"])) + ".")
    lines.extend(["", "## Validation and reproducibility", "",
                  "Verified six new checkpoint roundtrips and 432 unique episode keys. All 216 archived "
                  "control episodes reproduced, and the boundary-masked policies executed zero "
                  "out-of-grid moves. The clean confirmation and separate delivery-harm decision "
                  "govern dataset readiness.", "",
                  "[Protocol](protocol.json) · [Episode scores](episodes.csv) · [Summary and hashes](summary.json)", "",
                  "Use the pinned CPU training stack and install the opt-in package "
                  "`sb3-contrib==2.7.1`. Start with a new run directory. A retry reuses "
                  "only hash-verified completions and writes new attempt directories when needed.", "",
                  "```bash",
                  "export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
                  "RUN=artifacts/candidate-j-boundary-screen-repeat",
                  "ARCHIVE=artifacts/candidate-j-multiseed-budget-20261206",
                  "python scripts/candidate_j_boundary_screen.py freeze \"$RUN\" --archive \"$ARCHIVE\"",
                  "python scripts/candidate_j_boundary_screen.py train \"$RUN\"",
                  "python scripts/candidate_j_boundary_screen.py score \"$RUN\"",
                  "python scripts/analyze_candidate_j_boundary_screen.py \"$RUN\" output/review2/candidate-j-boundary-screen-repeat",
                  "```", ""])
    return "\n".join(lines)


def main():
    """Verify the finished screen and publish its report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    plan, protocol_hash = load_plan(run)
    rows, checkpoints = collect(run, plan, protocol_hash)
    result = analyze(rows, plan["gate"])
    result.update(protocol_sha256=protocol_hash, analyzer_sha256=digest(Path(__file__)),
                  checkpoints=checkpoints)
    args.report.mkdir(parents=True)
    (args.report / "protocol.json").write_bytes((run / "protocol.json").read_bytes())
    _write_csv(args.report / "episodes.csv", rows)
    write_json(args.report / "summary.json", result)
    (args.report / "README.md").write_text(markdown(result), encoding="utf-8")
    (args.report / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(args.report.iterdir())), encoding="ascii")


if __name__ == "__main__":
    main()
