"""Calibrate search/carry thresholds at frozen exposure coverage.

Run under the pinned CPU stack with PYTHONPATH=src:scripts. Recreate
Decision 0032's training-layout fold scores, then select thresholds
using only training labels, local carrying state and episode grouping.
Freeze and transfer the pair to the original validation cohort.
A retrospective validation-only search describes the available
trade-off. No rule changes actions and no per-step dataset is saved.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from candidate_j_aligned_detector import burden_by_episode, detection_summary
from candidate_j_confirmation import digest, read_json
from candidate_j_multiseed_detector import STRATA, Panel, archive_jobs, extract_shard, operating_point
from candidate_j_persistent_search_loop import verified_table
from candidate_j_pilot_detectors import Detector, FOOD, fit_values
from candidate_j_timeout_confirmation import finish_files
from candidate_j_timeout_phases import ALARM_REPORT, DECISION
from candidate_j_timeout_recovery import csv_rows

GRID_POINTS = 101
NEVER_ALARM = float(np.nextafter(1.0, 2.0))


def cutoff_alarms(scores, search, pair):
    """Apply the respective inclusive probability cutoff to each local decision."""
    return scores >= np.where(search, pair[0], pair[1])


def optimize_pair(panel, episodes, scores, baseline_threshold):
    """Select the lowest-burden pair in the declared coverage-matched grid.

    At each search cutoff compute the maximal carry cutoff allowed by
    both the exposed-decision count and the most restrictive baseline
    period the search stage misses. Reconstruct the full alarm stream
    before checking clean burst counts. Keep the baseline if no
    eligible candidate improves its clean burden.
    """
    search = panel.inputs[:, 54] == 0
    target_search = panel.targets & search
    target_carry = panel.targets & ~search
    search_scores = np.sort(scores[target_search])
    carry_scores = np.sort(scores[target_carry])
    base = scores >= baseline_threshold
    required_count = int((base & panel.targets).sum())
    required_periods = np.flatnonzero(np.isfinite(panel.detection_delays(base)))
    search_peaks = np.full(len(panel.starts), -np.inf)
    carry_peaks = np.full_like(search_peaks, -np.inf)
    np.maximum.at(search_peaks, panel.ids[target_search], scores[target_search])
    np.maximum.at(carry_peaks, panel.ids[target_carry], scores[target_carry])
    base_rows = burden_by_episode(episodes, base)
    base_bursts = sum(r["clean_bursts"] for r in base_rows)
    best = (baseline_threshold, baseline_threshold)
    rank = (int((base & panel.clean).sum()), base_bursts, 0.0)
    quantiles = np.quantile(search_scores, np.linspace(0, 1, GRID_POINTS))
    candidates = np.unique(np.r_[0.0, quantiles, baseline_threshold, NEVER_ALARM])
    feasible = 0
    for candidate in candidates:
        search_hits = len(search_scores) - np.searchsorted(search_scores, candidate)
        carry_needed = required_count - search_hits
        if carry_needed > len(carry_scores):
            continue
        bound = carry_scores[-carry_needed] if carry_needed > 0 else NEVER_ALARM
        missing = required_periods[search_peaks[required_periods] < candidate]
        carry_cutoff = min(bound, carry_peaks[missing].min()) if len(missing) else bound
        if not np.isfinite(carry_cutoff):
            continue
        feasible += 1
        pair = (float(candidate), float(carry_cutoff))
        alarms = cutoff_alarms(scores, search, pair)
        steps = int((alarms & panel.clean).sum())
        if steps > rank[0]:
            continue
        bursts = sum(r["clean_bursts"] for r in burden_by_episode(episodes, alarms))
        distance = sum(abs(t - baseline_threshold) for t in pair)
        candidate_rank = (steps, bursts, distance)
        if bursts <= base_bursts and candidate_rank < rank:
            rank, best = candidate_rank, pair
    return best, {"search_cutoffs_checked": len(candidates), "coverage_feasible_cutoffs": feasible}


def score_pair(name, cohort, panel, episodes, scores, pair, base_threshold):
    """Measure clean alarm burden, time-to-detection and baseline coverage retention."""
    alarms = cutoff_alarms(scores, panel.inputs[:, 54] == 0, pair)
    base = scores >= base_threshold
    lost = np.isfinite(panel.detection_delays(base)) & ~np.isfinite(panel.detection_delays(alarms))
    summary = {"cohort": cohort, "rule": name, "search_threshold": pair[0], "carry_threshold": pair[1],
               **detection_summary(panel, alarms, burden_by_episode(episodes, alarms), np.ones_like(panel.targets)),
               "exposed_decisions_caught": int((panel.targets & alarms).sum()),
               "baseline_periods_lost": int(lost.sum())}
    strata = []
    for i, stratum in enumerate(STRATA):
        mask = panel.clean & panel.strata[:, i]
        strata.append({"cohort": cohort, "rule": name, "stratum": stratum,
                       "decisions": int(mask.sum()), "alarms": int((mask & alarms).sum())})
    return summary, strata


def run(benchmark, confirmation, output, workers):
    """Verify archived trajectories, fit on training layouts and score frozen on validation."""
    if output.exists():
        raise FileExistsError(output)
    jobs, grid, config, bindings = archive_jobs(benchmark, confirmation)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {name: [pool.submit(extract_shard, shard, grid, config, interval=1) for shard in shards]
                   for name, shards in jobs.items()}
        episodes = {name: [episode for future in pending for episode in future.result()]
                    for name, pending in futures.items()}
    training = Panel(episodes["fit"], interval=1)
    validation = Panel(episodes["validation"], interval=1)
    frozen_models = verified_table(ALARM_REPORT, "frozen-models.json")
    model_record = read_json(frozen_models)["strength"]
    values = training.inputs[:, FOOD].max(axis=1, keepdims=True)
    out_of_fold = np.empty(len(values))
    for layout in np.unique(training.layouts):
        held = training.layouts == layout
        fit = fit_values("strength", values[~held], training.targets[~held])
        out_of_fold[held] = fit.score_values(values[held])
    baseline, feasible = operating_point(out_of_fold, training)
    model = fit_values("strength", values, training.targets, baseline)
    if not feasible or vars(model) != {k: model_record[k] for k in vars(model)}:
        raise ValueError("archived Decision 0032 strength calibration did not reproduce")
    test_scores = model.score_values(validation.inputs[:, FOOD].max(axis=1, keepdims=True))
    trained, fit_search = optimize_pair(training, episodes["fit"], out_of_fold, baseline)
    diagnostic, validation_search = optimize_pair(validation, episodes["validation"], test_scores, baseline)
    results, strata = [], []
    for cohort, panel, scores, candidates in (
        ("fit", training, out_of_fold, (("pooled", (baseline, baseline)), ("phase_fit", trained))),
        ("validation", validation, test_scores, (("pooled", (baseline, baseline)), ("phase_fit", trained),
                                                  ("matched_validation_diagnostic", diagnostic))),
    ):
        for name, pair in candidates:
            row, categories = score_pair(name, cohort, panel, episodes[cohort], scores, pair, baseline)
            results.append(row)
            strata.extend(categories)

    ref, selected = results[2:4]
    original = next(r for r in csv_rows(verified_table(ALARM_REPORT, "cadence.csv"))
                    if r["model"] == "strength" and r["cadence"] == "1")
    if any(str(ref[k]) != original[k] for k in ("clean_alarm_steps", "decision_recall", "detected_periods")):
        raise ValueError("frozen validation baseline did not reproduce")
    saturation = {r["rule"]: r["alarms"] for r in strata
                  if r["cohort"] == "validation" and r["stratum"] == "legitimate_saturation"}
    qualifies = (selected["exposed_decisions_caught"] >= ref["exposed_decisions_caught"]
                 and selected["baseline_periods_lost"] == 0
                 and saturation["phase_fit"] < saturation["pooled"]
                 and selected["clean_alarm_steps"] < ref["clean_alarm_steps"]
                 and selected["clean_bursts"] <= ref["clean_bursts"])
    protocol = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "frozen_models_sha256": digest(frozen_models), "fit_episodes": len(episodes["fit"]),
                "validation_episodes": len(episodes["validation"]), "search_quantiles": GRID_POINTS,
                "pooled_threshold": baseline, "trained_thresholds": trained, **bindings}
    finish_files(output, protocol, {"coverage": results, "benign-strata": strata},
                 {"phase_thresholds_qualified": qualifies, "training_grid": fit_search,
                  "held_out_diagnostic_grid": validation_search})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.benchmark, args.confirmation, args.output, args.workers)
