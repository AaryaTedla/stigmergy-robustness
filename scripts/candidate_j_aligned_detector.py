"""Evaluate motion-aligned local food-trail features on saved Candidate J episodes.

Use the pinned Python environment with PYTHONPATH=src:scripts. Pass the
curriculum archive, confirmation archive and a fresh output directory.
Decision 0032 specifies the fit and validation layouts, thresholds and
comparisons. This runner replays archived actions. Temporary per-decision
arrays use the original 58 local observations and 12 history values plus
two aligned-change summaries. Inputs describe what an agent knows before
choosing an action. Source attribution and other audit arrays are used
only for labels and evaluation. The output directory contains only
aggregate comparisons, episode provenance and frozen model parameters.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from candidate_j_confirmation import ROOT, digest, write_json
from candidate_j_multiseed_detector import (
    FIT, PERIOD_TARGET, RECALL_TARGET, STRATA, VALIDATION, WINDOW, Panel,
    archive_jobs, extract_shard, operating_point, recall_cutoff,
)
from candidate_j_pilot_detectors import FOOD, RIDGE, fit_values, metrics
from stigmergy.environment import ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv

DECISION = ROOT / "docs/decisions/0032-candidate-j-motion-aligned-detector.md"
PRIOR = ROOT / "output/review2/candidate-j-multiseed-detector"
STRENGTH = "strength"
ALIGNED = "aligned_change"
PROGRESS = "aligned_change_progress"
FEATURES = {
    STRENGTH: ("visible_max",),
    ALIGNED: ("visible_max", "residual_max", "residual_mean", "visible_max_times_residual_max"),
}
FEATURES[PROGRESS] = FEATURES[ALIGNED] + (
    "steps_without_progress", "revisit_fraction",
    "visible_max_times_steps_without_progress", "visible_max_times_revisit_fraction",
    "residual_max_times_steps_without_progress", "residual_max_times_revisit_fraction",
)
CADENCES = (1, 2, 4, 8)
MATCHED_RECALL = (0.95, 0.98, 0.99, 1.0)
MAX_MEDIAN_DELAY = 8


class AlignedFoodChange:
    """Track a single agent's preceding crop and estimate local reinforcement.

    Use the known per-step evaporation fraction and the last executed move,
    including a zero displacement when that move was blocked. Return the
    maximum and mean nonnegative residual in normalized food-field units.
    Give the first decision zeros. Create a fresh instance per agent episode.
    """

    def __init__(self, evaporation):
        self.retention = 1 - evaporation
        self.previous = None

    def update(self, observation, previous_action):
        """Match valid overlapping cells and subtract passive evaporation."""
        current = observation[:54].reshape(3, 3, 6)
        previous, self.previous = self.previous, current.copy()
        if previous is None:
            return np.zeros(2, dtype=np.float32)
        dr, dc = ResourceRetrievalEnv.MOVES[0 if observation[57] else previous_action]
        # In the new crop, a world cell's index is its old index minus
        # the displacement. Slicing avoids wraparound at the crop edges.
        old = previous[max(dr, 0):3 + min(dr, 0), max(dc, 0):3 + min(dc, 0)]
        new = current[max(-dr, 0):3 + min(-dr, 0), max(-dc, 0):3 + min(-dc, 0)]
        valid = (old[:, :, 5] == 0) & (new[:, :, 5] == 0)
        residual = np.maximum(0, new[:, :, 2][valid] - self.retention * old[:, :, 2][valid])
        return np.array((residual.max(), residual.mean()), dtype=np.float32)


def model_values(inputs):
    """Return the three nested design matrices using local observations only."""
    strength = inputs[:, FOOD].max(axis=1)
    maximum, mean = inputs[:, 70:72].T
    stale, revisit = inputs[:, 68:70].T
    aligned = np.column_stack((strength, maximum, mean, strength * maximum))
    progress = np.column_stack((aligned, stale, revisit, strength * stale, strength * revisit,
                                maximum * stale, maximum * revisit))
    return {STRENGTH: strength[:, None], ALIGNED: aligned, PROGRESS: progress}


def calibrate(training, validation):
    """Fit on layout-blocked folds, freeze thresholds and then score validation."""
    train_values = model_values(training.inputs)
    val_values = model_values(validation.inputs)
    models, scores = {}, {}
    for name, values in train_values.items():
        oof = np.empty(len(training.targets))
        for layout in np.unique(training.layouts):
            held = training.layouts == layout
            model = fit_values(name, values[~held], training.targets[~held])
            oof[held] = model.score_values(values[held])
        threshold, feasible = operating_point(oof, training)
        alarms = oof >= threshold
        periods = training.detection_delays(alarms)[training.observable]
        frozen = fit_values(name, values, training.targets, threshold)
        models[name] = {
            **vars(frozen), "feature_order": FEATURES[name], "fit_feasible": feasible,
            "fit_decision_recall": float(alarms[training.targets].mean()),
            "fit_period_recall": float(np.isfinite(periods).mean()),
        }
        scores[name] = frozen.score_values(val_values[name])
    return models, scores


def alarm_burden(series, cadence):
    """Count queries, alarm starts and held alarm steps in one clean episode.

    The matrix has one row per decision and one column per honest agent.
    Each query holds until the next query or the episode's end. Zero steps
    preceding the first query count toward the clean duration denominator.
    """
    times = np.arange(cadence - 1, len(series), cadence)
    active = series[times]
    prior = np.concatenate((np.zeros_like(active[:1]), active[:-1]))
    durations = np.minimum(len(series) - times, cadence)
    return int(active.sum()), int((active & ~prior).sum()), int((active * durations[:, None]).sum())


def burden_by_episode(episodes, alarms, cadence=1):
    """Measure clean alarm burden before pooling across agents and episodes."""
    rows, start = [], 0
    for episode in episodes:
        decisions = episode.truth.size
        series = alarms[start:start + decisions].reshape(episode.truth.shape)
        start += decisions
        if episode.evidence["scenario"] != "clean":
            continue
        queries, bursts, duration = alarm_burden(series, cadence)
        rows.append({"group_id": episode.evidence["group_id"],
                     "policy_seed": int(episode.evidence["training_seed"]), "clean_decisions": decisions,
                     "clean_alarm_queries": queries, "clean_bursts": bursts, "clean_alarm_steps": duration})
    return rows


def detection_summary(panel, alarms, rows, scope):
    """Summarize detection delays, class recall and clean alarm burden for a cohort."""
    delays = panel.detection_delays(alarms)
    detected = np.isfinite(delays)
    period_ids = np.unique(panel.ids[scope & panel.targets])
    clean_steps = sum(r["clean_alarm_steps"] for r in rows)
    clean_decisions = sum(r["clean_decisions"] for r in rows)
    bursts = sum(r["clean_bursts"] for r in rows)
    hits = delays[period_ids[detected[period_ids]]]
    return {
        "exposed_decisions": int((scope & panel.targets).sum()),
        "decision_recall": float(alarms[scope & panel.targets].mean()),
        "exposure_periods": len(period_ids), "detected_periods": len(hits),
        "period_recall": len(hits) / len(period_ids),
        "median_delay_steps": float(np.median(hits)) if len(hits) else None,
        "p90_delay_steps": float(np.quantile(hits, 0.9)) if len(hits) else None,
        "clean_episodes": len(rows), "clean_decisions": clean_decisions,
        "clean_alarm_queries": sum(r["clean_alarm_queries"] for r in rows),
        "clean_alarm_steps": clean_steps, "clean_alarm_fraction": clean_steps / clean_decisions,
        "clean_bursts": bursts, "clean_bursts_per_episode": bursts / len(rows),
    }


def matched_strength(strength, clean, exposed, scores):
    """Compare score ordering within exactly equal visible maximum strengths.

    Keep only clean-episode and exposed decisions. Give each strength
    weight equal to the smaller class count. Compute tie-adjusted rank
    probabilities using binary search over the clean scores at that value.
    """
    clean_order = np.flatnonzero(clean)
    clean_order = clean_order[np.argsort(strength[clean_order])]
    exposed_order = np.flatnonzero(exposed)
    exposed_order = exposed_order[np.argsort(strength[exposed_order])]
    common = np.intersect1d(strength[clean_order], strength[exposed_order])
    clean_bounds = np.searchsorted(strength[clean_order], common, side="left")
    clean_ends = np.searchsorted(strength[clean_order], common, side="right")
    exposed_bounds = np.searchsorted(strength[exposed_order], common, side="left")
    exposed_ends = np.searchsorted(strength[exposed_order], common, side="right")
    weights = np.minimum(clean_ends - clean_bounds, exposed_ends - exposed_bounds)
    total = int(weights.sum())
    combined = dict.fromkeys(scores, 0.0)
    for c0, c1, p0, p1, weight in zip(clean_bounds, clean_ends, exposed_bounds, exposed_ends, weights, strict=True):
        for name, values in scores.items():
            negatives = np.sort(values[clean_order[c0:c1]])
            positives = values[exposed_order[p0:p1]]
            lower = np.searchsorted(negatives, positives, side="left")
            upper = np.searchsorted(negatives, positives, side="right")
            combined[name] += weight * (lower + upper).mean() / (2 * len(negatives))
    return [{"model": name, "shared_strength_values": len(common), "clean_decisions": len(clean_order),
             "exposed_decisions": len(exposed_order), "clean_on_shared_strength": int(
                 (clean_ends - clean_bounds).sum()), "exposed_on_shared_strength": int(
                 (exposed_ends - exposed_bounds).sum()), "matched_count_per_class": total,
             "weighted_within_strength_auc": rank / total if total else None}
            for name, rank in combined.items()]


def evaluate(panel, episodes, models, scores):
    """Build the frozen-threshold, matched-recall and cadence comparisons."""
    scope = np.ones_like(panel.targets)
    baseline = scores[STRENGTH] >= models[STRENGTH]["threshold"]
    baseline_delays = panel.detection_delays(baseline)
    baseline_rows = burden_by_episode(episodes, baseline)
    baseline_summary = detection_summary(panel, baseline, baseline_rows, scope)
    fresh = np.concatenate([e.visible_deposits.ravel() for e in episodes])
    summary, policies, strata, matched, cadence_rows = [], [], [], [], []
    for name, values in scores.items():
        model = models[name]
        alarms = values >= model["threshold"]
        delays = panel.detection_delays(alarms)
        overlap = np.isfinite(delays) & np.isfinite(baseline_delays)
        extra_delay = float(np.median(delays[overlap] - baseline_delays[overlap])) if overlap.any() else None
        lost = int((~np.isfinite(delays) & np.isfinite(baseline_delays)).sum())
        gained = int((np.isfinite(delays) & ~np.isfinite(baseline_delays)).sum())
        rows = burden_by_episode(episodes, alarms)
        result = detection_summary(panel, alarms, rows, scope)
        advances = (model["fit_feasible"] and result["decision_recall"] >= baseline_summary["decision_recall"]
                    and lost == 0 and extra_delay is not None and extra_delay <= MAX_MEDIAN_DELAY
                    and result["clean_alarm_steps"] < baseline_summary["clean_alarm_steps"]
                    and result["clean_bursts"] <= baseline_summary["clean_bursts"])
        summary.append({"model": name, "threshold": model["threshold"], **result,
                        "average_precision": metrics(panel.targets, values, model["threshold"])["average_precision"],
                        "newly_missed_periods": lost, "newly_detected_periods": gained,
                        "median_added_delay_steps": extra_delay, "cleared_gate": advances})
        for seed in np.unique(panel.policies):
            per_seed = [r for r in rows if r["policy_seed"] == seed]
            policies.append({"model": name, "policy_seed": int(seed),
                             **detection_summary(panel, alarms, per_seed, panel.policies == seed)})
        clean_strata = [(name, panel.clean & panel.strata[:, i]) for i, name in enumerate(STRATA)]
        exposure_strata = [("exposed_with_fresh_local_deposit", panel.targets & fresh),
                           ("exposed_without_fresh_local_deposit", panel.targets & ~fresh)]
        for stratum, mask in (*clean_strata, *exposure_strata):
            strata.append({"model": name, "stratum": stratum, "decisions": int(mask.sum()),
                           "alarms": int((alarms & mask).sum()),
                           "alarm_rate": float(alarms[mask].mean()) if mask.any() else None})
        for target in MATCHED_RECALL:
            cutoff = recall_cutoff(values[panel.targets], target)
            chosen = values >= cutoff
            alternate_rows = burden_by_episode(episodes, chosen)
            matched.append({"model": name, "target_recall": target, "threshold": cutoff,
                            **detection_summary(panel, chosen, alternate_rows, scope)})
    strength = panel.inputs[:, FOOD].max(axis=1)
    for name, all_alarms in ((STRENGTH, baseline), ("fixed_1pct_strength", strength >= 0.01)):
        for cadence in CADENCES:
            query = (panel.decisions + 1) % cadence == 0
            observed = len(np.unique(panel.ids[query & panel.targets]))
            rows = burden_by_episode(episodes, all_alarms, cadence)
            result = detection_summary(panel, query & all_alarms, rows, scope)
            cadence_rows.append({"model": name, "cadence": cadence, **result,
                                 "observable_periods": observed, "unobservable_periods": result["exposure_periods"] - observed,
                                 "queried_exposure_recall": float(all_alarms[query & panel.targets].mean())})
    return {
        "comparison": summary, "per-policy": policies, "alarm-strata": strata, "matched-recall": matched,
        "cadence": cadence_rows, "matched-strength": matched_strength(strength, panel.clean, panel.targets, scores),
    }


def run(benchmark, confirmation, output, workers):
    """Verify, fit and publish only aggregate evidence in a fresh directory."""
    if output.exists():
        raise FileExistsError(output)
    jobs, grid, config, provenance = archive_jobs(benchmark, confirmation)
    feature_factory = partial(AlignedFoodChange, grid.evaporation)
    panels = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {cohort: [pool.submit(extract_shard, shard, grid, config, interval=1,
                                      feature_factory=feature_factory, track_visible_deposits=True)
                            for shard in shards] for cohort, shards in jobs.items()}
        for cohort, futures in pending.items():
            panels[cohort] = [episode for future in futures for episode in future.result()]
            print(f"Verified {len(panels[cohort])} archived {cohort} episodes at every decision", flush=True)
    episode_rows = [{"cohort": cohort, **e.evidence} for cohort, episodes in panels.items() for e in episodes]
    # Require exact parity with the previously published episode evidence,
    # including trace hashes, layout IDs, archived outcomes and label counts.
    output.mkdir(parents=True)
    episode_file = output / "episode-provenance.csv"
    _write_csv(episode_file, episode_rows)
    if digest(episode_file) != digest(PRIOR / episode_file.name):
        raise ValueError("archive provenance differs from Decision 0031")
    training = Panel(panels["fit"], interval=1)
    validation = Panel(panels["validation"], interval=1)
    models, scores = calibrate(training, validation)
    results = evaluate(validation, panels["validation"], models, scores)
    write_json(output / "protocol.json", {"decision_sha256": digest(DECISION),
               "source_sha256": {path.name: digest(path) for path in (Path(__file__),
                                  Path(__file__).with_name("candidate_j_multiseed_detector.py"),
                                  Path(__file__).with_name("candidate_j_pilot_detectors.py"))},
               "previous_episode_provenance_sha256": digest(PRIOR / episode_file.name), **provenance,
               "fit_keys": FIT, "validation_keys": VALIDATION, "cadences": CADENCES, "ridge": RIDGE,
               "evaporation": grid.evaporation, "target_decision_recall": RECALL_TARGET,
               "target_observable_period_recall": PERIOD_TARGET, "maximum_median_added_delay": MAX_MEDIAN_DELAY})
    write_json(output / "frozen-models.json", models)
    for name, rows in results.items():
        _write_csv(output / f"{name}.csv", rows)
    (output / "checksums.sha256").write_text(
        "".join(f"{digest(path)}  {path.name}\n" for path in sorted(output.iterdir())), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.benchmark, args.confirmation, args.output, args.workers)
