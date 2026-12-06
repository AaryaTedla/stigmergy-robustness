"""Test multi-step same-cell trail changes at matched exposure coverage.

Run with the pinned CPU stack and PYTHONPATH=src:scripts. Reuse the archival
Decision 0032 training and validation episodes. For each agent, align the
current crop with valid cells seen one, two, four and eight decisions ago.
Only the agent's own prior action and blocked bit determine displacement.
Fit trailing-change scores on layout folds, freeze a matched-coverage
threshold and evaluate on the existing validation cohort. Save aggregate
measurements and model coefficients only. Simulator attribution supplies
the audit label and never enters the score inputs.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from candidate_j_alarm_gate_fresh_training import DECISION
from candidate_j_aligned_detector import (
    FEATURES, PROGRESS, STRENGTH, burden_by_episode, detection_summary, model_values,
)
from candidate_j_confirmation import digest, read_json
from candidate_j_multiseed_detector import STRATA, Panel, archive_jobs, extract_shard, operating_point
from candidate_j_persistent_search_loop import verified_table
from candidate_j_pilot_detectors import FOOD, fit_values
from candidate_j_timeout_confirmation import finish_files
from candidate_j_timeout_phases import ALARM_REPORT
from candidate_j_timeout_recovery import csv_rows
from stigmergy.environment import ResourceRetrievalEnv

LAGS = (1, 2, 4, 8)
MULTISTEP = "multistep_change_progress"
NAMES = (*FEATURES[PROGRESS], *(
    f"lag_{lag}_{term}" for lag in LAGS[1:] for term in
    ("residual_max", "residual_mean", "strength_times_max", "stale_times_max", "revisit_times_max")
))


class MultiStepFoodChange:
    """Cache local crops and an origin-relative location for each previous decision."""

    def __init__(self, evaporation):
        self.retention = tuple((1 - evaporation) ** lag for lag in LAGS)
        self.history = deque(maxlen=max(LAGS))
        self.row = self.column = 0

    def update(self, observation, previous_action):
        """Return max and mean positive food residual in normalized field units per lag."""
        if previous_action is not None and not observation[57]:
            dr, dc = ResourceRetrievalEnv.MOVES[previous_action]
            self.row += int(dr)
            self.column += int(dc)
        current = observation[:54].reshape(3, 3, 6)
        summaries = np.zeros(2 * len(LAGS), dtype=np.float32)
        for index, (lag, retention) in enumerate(zip(LAGS, self.retention, strict=True)):
            if len(self.history) < lag:
                continue
            row, column, earlier = self.history[-lag]
            dr, dc = self.row - row, self.column - column
            if abs(dr) >= 3 or abs(dc) >= 3:
                continue
            # A cell's index in the newer crop is its earlier index minus
            # the relative displacement. Padding is never treated as field.
            old = earlier[max(dr, 0):3 + min(dr, 0), max(dc, 0):3 + min(dc, 0)]
            new = current[max(-dr, 0):3 + min(-dr, 0), max(-dc, 0):3 + min(-dc, 0)]
            valid = (old[:, :, 5] == 0) & (new[:, :, 5] == 0)
            residual = np.maximum(0, new[:, :, 2][valid] - retention * old[:, :, 2][valid])
            if residual.size:
                summaries[2 * index:2 * index + 2] = residual.max(), residual.mean()
        self.history.append((self.row, self.column, current.copy()))
        return summaries


def design(inputs):
    """Build nested feature matrices in one-step and extended multi-step order."""
    old = model_values(inputs)
    strength = old[STRENGTH][:, 0]
    stale, revisit = inputs[:, 68:70].T
    extra = []
    for index in range(1, len(LAGS)):
        start = 70 + 2 * index
        maximum, mean = inputs[:, start:start + 2].T
        extra.extend((maximum, mean, strength * maximum, stale * maximum, revisit * maximum))
    return {STRENGTH: old[STRENGTH], PROGRESS: old[PROGRESS],
            MULTISTEP: np.column_stack((old[PROGRESS], *extra))}


def matched_cutoff(panel, scores, baseline):
    """Choose the highest inclusive threshold retaining counts and baseline periods."""
    target_count = int((baseline & panel.targets).sum())
    periods = np.flatnonzero(np.isfinite(panel.detection_delays(baseline)))
    if not target_count or not len(periods):
        raise ValueError("expected nonempty baseline exposure coverage")
    positives = scores[panel.targets]
    index = len(positives) - target_count
    count_cutoff = np.partition(positives, index)[index]
    peaks = np.full(len(panel.starts), -np.inf)
    np.maximum.at(peaks, panel.ids[panel.targets], positives)
    return float(min(count_cutoff, peaks[periods].min()))


def fold_scores(panel, values, name):
    """Get scores for each training layout from a fit on the other layouts."""
    scores = np.empty(len(values))
    for layout in np.unique(panel.layouts):
        held = panel.layouts == layout
        model = fit_values(name, values[~held], panel.targets[~held])
        scores[held] = model.score_values(values[held])
    return scores


def score_row(name, study, panel, episodes, probabilities, threshold, baseline):
    """Measure clean burden and exact retention of the baseline exposure periods."""
    alarms = probabilities >= threshold
    base_hits = np.isfinite(panel.detection_delays(baseline))
    hits = np.isfinite(panel.detection_delays(alarms))
    row = {"study": study, "model": name, "threshold": threshold,
           **detection_summary(panel, alarms, burden_by_episode(episodes, alarms), np.ones_like(panel.targets)),
           "exposed_decisions_caught": int((alarms & panel.targets).sum()),
           "baseline_periods_lost": int((base_hits & ~hits).sum()),
           "additional_periods_detected": int((hits & ~base_hits).sum())}
    strata = []
    for index, stratum in enumerate(STRATA):
        selected = panel.clean & panel.strata[:, index]
        strata.append({"study": study, "model": name, "stratum": stratum,
                       "decisions": int(selected.sum()), "alarms": int((alarms & selected).sum())})
    return row, strata


def compare(episodes, reference_models):
    """Fit and freeze both candidate models before measuring validation behavior."""
    training = Panel(episodes["fit"], interval=1)
    validation = Panel(episodes["validation"], interval=1)
    train_values, val_values = (design(panel.inputs) for panel in (training, validation))
    base_oof = fold_scores(training, train_values[STRENGTH], STRENGTH)
    threshold, feasible = operating_point(base_oof, training)
    reference = fit_values(STRENGTH, train_values[STRENGTH], training.targets, threshold)
    if not feasible or vars(reference) != {k: reference_models[STRENGTH][k] for k in vars(reference)}:
        raise ValueError("frozen strength calibration failed parity")
    base_validation = reference.score_values(val_values[STRENGTH])
    training_base, validation_base = base_oof >= threshold, base_validation >= threshold
    models = {}
    candidates = [("validation", STRENGTH, validation, base_validation, threshold, validation_base)]
    for name in (PROGRESS, MULTISTEP):
        oof = fold_scores(training, train_values[name], name)
        cutoff = matched_cutoff(training, oof, training_base)
        model = fit_values(name, train_values[name], training.targets, cutoff)
        if name == PROGRESS:
            old = reference_models[PROGRESS]
            if any(getattr(model, k) != old[k] for k in ("mean", "scale", "weights")):
                raise ValueError("one-step change and progress features differ from the original model")
        models[name] = {**vars(model), "feature_order": NAMES if name == MULTISTEP else FEATURES[PROGRESS]}
        scores = model.score_values(val_values[name])
        candidates.extend((("fit", name, training, oof, cutoff, training_base),
                           ("validation", name, validation, scores, cutoff, validation_base),
                           ("matched_validation_diagnostic", name, validation, scores,
                            matched_cutoff(validation, scores, validation_base), validation_base)))
    rows, strata = [], []
    for study, name, panel, scores, cutoff, baseline in candidates:
        group = "fit" if study == "fit" else "validation"
        row, categories = score_row(name, study, panel, episodes[group], scores, cutoff, baseline)
        rows.append(row)
        strata.extend(categories)
    reference = rows[0]
    saturation = {r["model"]: r["alarms"] for r in strata
                  if r["study"] == "validation" and r["stratum"] == "legitimate_saturation"}
    verdict = {}
    for r in rows:
        if r["study"] != "validation" or r["model"] == STRENGTH:
            continue
        verdict[r["model"]] = (r["exposed_decisions_caught"] >= reference["exposed_decisions_caught"]
                               and r["baseline_periods_lost"] == 0
                               and saturation[r["model"]] < saturation[STRENGTH]
                               and r["clean_alarm_steps"] < reference["clean_alarm_steps"]
                               and r["clean_bursts"] <= reference["clean_bursts"])
    return rows, strata, models, verdict


def run(benchmark, confirmation, output, workers):
    """Replay the unchanged archives and publish reproducible aggregate evidence."""
    if output.exists():
        raise FileExistsError(output)
    jobs, grid, config, bindings = archive_jobs(benchmark, confirmation)
    factory = partial(MultiStepFoodChange, grid.evaporation)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {name: [pool.submit(extract_shard, shard, grid, config, interval=1, feature_factory=factory)
                          for shard in shards] for name, shards in jobs.items()}
        episodes = {}
        for cohort, tasks in pending.items():
            episodes[cohort] = [e for task in tasks for e in task.result()]
            print(f"Verified {len(episodes[cohort])} {cohort} archived episodes", flush=True)
    provenance_path = verified_table(ALARM_REPORT, "episode-provenance.csv")
    records = [{"cohort": name, **e.evidence} for name, values in episodes.items() for e in values]
    if [{k: str(v) for k, v in r.items()} for r in records] != csv_rows(provenance_path):
        raise ValueError("archived episode/setup evidence differs from Decision 0032")
    reference_path = verified_table(ALARM_REPORT, "frozen-models.json")
    results, strata, models, verdict = compare(episodes, read_json(reference_path))
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "reference_model_sha256": digest(reference_path), "episode_provenance_sha256": digest(provenance_path),
                "history_lags": LAGS, "fit_episodes": len(episodes["fit"]),
                "validation_episodes": len(episodes["validation"]), **bindings}
    finish_files(output, manifest, {"coverage": results, "benign-strata": strata},
                 {"qualified": verdict, "frozen_models": models})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.benchmark, args.confirmation, args.output, args.workers)
