"""Run the five-seed independent clean comparison from Decision 0037.

Pass the frozen mixed-curriculum work directory, its verified screen
results and a fresh report directory. Use PYTHONPATH=src:scripts and
the pinned CPU stack. The script verifies the screen evidence and
reuses the existing matched train/score workers. It preserves the
original screen verdict and reports its own pass/fail for clean
pickup, return and full-versus-masked delivery.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

from candidate_j_confirmation import ROOT, digest, read_json
from candidate_j_mixed_curriculum import (
    CONFIRM, PICKUP_AND_RETURN, finish_files, gate, job_name, score_job, summarize, train_job,
)

DECISION = ROOT / "docs/decisions/0037-candidate-j-mixed-clean-confirmation.md"


def run(work, screen, output, workers, score_only):
    """Verify the historical screen, then train and score the independent pairs."""
    if output.exists():
        raise FileExistsError(output)
    for line in (screen / "checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(screen / name) != expected:
            raise ValueError(f"corrupt screen evidence: {name}")
    path = work / "protocol.json"
    plan, protocol_hash = read_json(path), digest(path)
    screen_protocol = read_json(screen / "protocol.json")
    source = Path(__file__).resolve()
    if (screen_protocol["training_protocol_sha256"] != protocol_hash
            or screen_protocol["training_protocol"] != plan
            or plan["runner_sha256"] != digest(source.with_name("candidate_j_mixed_curriculum.py"))):
        raise ValueError("screen protocol differs from the frozen training work")
    # Confirm all four requested search/return checks passed even though
    # the original screen separately rejected seed 217's delivery cost.
    with (screen / "clean-summary.csv").open(newline="", encoding="utf-8") as stream:
        survivors = [r for r in csv.DictReader(stream) if r["schedule"] == "mixed" and r["snapshot"] == "final"]
    if len(survivors) != 4 or any(
        min(float(r["pickup_rate"]), float(r["return_given_pickup"])) < PICKUP_AND_RETURN for r in survivors
    ):
        raise ValueError("both mixed screen policies must meet the requested search and return checks")
    scored, states = {}, {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        if not score_only:
            pending = {pool.submit(train_job, work, job, plan, protocol_hash): job for job in CONFIRM}
            for future in as_completed(pending):
                future.result()
                print(f"Verified curriculum checkpoints for {job_name(pending[future])}", flush=True)
        pending = {pool.submit(score_job, work, job, plan, protocol_hash, "confirm"): job for job in CONFIRM}
        for future in as_completed(pending):
            job = pending[future]
            scored[job], states[job] = future.result()
            print(f"Verified clean evaluation for {job_name(job)}", flush=True)
    episodes = [row for job in CONFIRM for row in scored[job]]
    expected = {(*job, layout["seed"], action) for job, band in product(CONFIRM, plan["layouts"])
                for layout, action in product(plan["layouts"][band], plan["actions"][band])}
    keys = {(r["training_seed"], r["schedule"], r["mode"], r["map_seed"], r["action_seed"]) for r in episodes}
    if keys != expected or len(keys) != len(episodes):
        raise ValueError("clean confirmation did not produce all expected episode keys")

    results = summarize(episodes)
    verdict = gate(results, "confirm")
    by_seed = []
    for seed, _, _ in CONFIRM[::2]:
        full = [r for r in results if r["training_seed"] == seed and r["mode"] == "full"]
        masked = [r for r in results if r["training_seed"] == seed and r["mode"] == "no_pheromone"]
        full_mean, masked_mean = (fmean(r["mean_deliveries"] for r in panel) for panel in (full, masked))
        by_seed.append({"training_seed": seed, "full_equal_band_mean": full_mean, "masked_equal_band_mean": masked_mean,
                        "full_minus_masked": full_mean - masked_mean,
                        "cleared_gate": verdict["seed_pass"][str(seed)]})
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(source),
                "training_protocol_sha256": protocol_hash,
                "screen_checksums_sha256": digest(screen / "checksums.sha256"),
                "screen_verdict": read_json(screen / "summary.json"),
                "checkpoints": {job_name(job): {k: states[job][k] for k in
                                ("snapshots", "late_resets", "late_medium_resets")} for job in CONFIRM}}
    finish_files(output, manifest, {"episodes": episodes, "clean-summary": results, "per-seed": by_seed}, verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    run(args.work, args.screen, args.output, args.workers, args.score_only)
