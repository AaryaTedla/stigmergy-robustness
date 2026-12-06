"""Compare local exposure detectors on two small panels of archived Candidate J runs.

The CLI takes the Decision 0027 curriculum archive, the Decision 0020
confirmation archive and a fresh output directory. It checks matched
families and replays the saved decisions. At every eighth decision it builds
a 70-value local feature vector (58 observations plus 12 history features).
Follow-up pilots may query at a different cadence and append features built
from each agent's observations and executed actions. Audit strata are
stored alongside the resulting features, outside the model input matrix.
The simulator's 1% pre-action source label is an audit target. Only local
features enter the logistic model. The archive and labels stay in memory.
Published outputs are fitted parameters, metrics and source provenance.

Fit and select thresholds using layout-blocked curriculum folds. Carry the
thresholds into a different policy and map cohort. The validation-only
matched-recall points are descriptive. No new simulator scenarios run.
Use the repository's pinned Python environment with PYTHONPATH=src:scripts.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from analyze_candidate_j_confirmation import csv_rows
from candidate_j_confirmation import ROOT, digest, read_json, write_json
from candidate_j_curriculum_benchmark import accepted
from candidate_j_labelled_pilot import CUTOFF, PREFLIGHT, REPORTS, WINDOW, exposure_label, verified_inputs
from candidate_j_pilot_detectors import Detector, fit, metrics
from stigmergy.defense import LocalHistoryFeatures
from stigmergy.environment import ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv

DECISION = ROOT / "docs/decisions/0031-candidate-j-multiseed-detector-pilot.md"
FIT = ((157, 167, 177, 187, 197), (1132, 1187, 1188, 1296, 1329), (801, 1801))
VALIDATION = ((7, 17, 27, 37, 47), (1002, 1006, 1007, 1008, 1011, 1012), (701, 1701))
BASELINE = "strength"
HISTORY = "observation_history"
WEIGHTED = "history_benign_weighted"
PERSISTENCE = "history_two_anchors"
MODEL_NAMES = ("fixed_strength_rule", BASELINE, "observation", HISTORY, WEIGHTED, PERSISTENCE)
STRATA = ("legitimate_saturation", "nest_crowding", "depleted_patch_revisit")
RECALL_TARGET = 0.98
PERIOD_TARGET = 0.95


@dataclass
class Episode:
    """Temporary replay arrays ordered by anchor then honest agent."""

    evidence: dict
    inputs: np.ndarray
    truth: np.ndarray
    strata: np.ndarray
    visible_deposits: np.ndarray | None = None


def verify_family(rows, archive, layout, actions, expected, contrast):
    """Verify a matched episode triplet and return the two unique scoring jobs."""
    scenarios = {r["scenario"]: r for r in rows}
    if set(scenarios) != {"clean", "injection_disabled", "attacked"} or len(rows) != 3:
        raise ValueError("expected one complete matched family")
    clean, disabled, exposed = (scenarios[s] for s in ("clean", "injection_disabled", "attacked"))
    if (clean["local_sha256"] != disabled["local_sha256"]
            or any(r["attacker_movement"] != "ppo" for r in rows)
            or int(clean["map_seed"]) != layout["seed"] or int(clean["action_seed"]) not in actions):
        raise ValueError("matched family provenance drifted")
    for metric, difference in (("honest_delivered", "injection_loss_units"),
                               ("total_delivered", "team_injection_loss_units")):
        if (clean[metric] != disabled[metric]
                or int(disabled[metric]) - int(exposed[metric]) != int(contrast[difference])):
            raise ValueError(f"published contrast disagrees for {clean['group_id']}")
    folders = [archive / r["group_id"] / r["scenario"] for r in (clean, disabled, exposed)]
    summaries = [read_json(folder / "episode.json") for folder in folders]
    if (any(s["status"] != "completed" for s in summaries)
            or any(s["metrics"]["local_sha256"] != r["local_sha256"]
                   for s, r in zip(summaries, (clean, disabled, exposed), strict=True))
            or len({tuple(s["audit"]["selected_agents"]) for s in summaries}) != 1):
        raise ValueError(f"saved matched family disagrees for {clean['group_id']}")
    return [(folder, row, layout, summaries[0]["audit"]["selected_agents"], expected.get((row["group_id"], row["scenario"])))
            for folder, row in zip((folders[0], folders[2]), (clean, exposed), strict=True)]


def archive_jobs(benchmark, confirmation):
    """Resolve checked-in provenance and guard the declared layout and policy split."""
    plan, bench_hash, grid, config, layouts = verified_inputs(benchmark)
    current = {r["seed"]: r for r in layouts}
    old_dir = REPORTS / "candidate-j-confirmation"
    old_plan = read_json(old_dir / "protocol.json")
    old_hash = digest(old_dir / "protocol.json")
    if (digest(confirmation / "protocol.json") != old_hash
            or old_hash != (old_dir / "protocol.sha256").read_text().strip()
            or old_plan["grid"] != plan["grid"] or old_plan["profile"] != plan["fixed_profile"]):
        raise ValueError("confirmation archive or fixed profile differs from curriculum")
    if (any(current[m]["partition"] != "train" for m in FIT[1])
            or any(current[m]["partition"] != "validation" for m in VALIDATION[1])):
        raise ValueError("pilot cohorts cross the frozen partition")
    if len({current[m]["layout_id"] for m in (*FIT[1], *VALIDATION[1])}) != len(FIT[1]) + len(VALIDATION[1]):
        raise ValueError("pilot cohorts overlap physically")
    old_map_rows = {r["seed"]: r for r in old_plan["layouts"]}
    if any(current[m]["food"] != old_map_rows[m]["food"] for m in VALIDATION[1]):
        raise ValueError("historical validation coordinates drifted")
    old_rows = csv_rows(old_dir / "matched-episodes.csv")
    old_pairs = csv_rows(old_dir / "matched-contrasts.csv")
    for line in (old_dir / "checksums.sha256").read_text().splitlines():
        expected_hash, name = line.split("  ", 1)
        if name in {"matched-episodes.csv", "matched-contrasts.csv"} and digest(old_dir / name) != expected_hash:
            raise ValueError("published confirmation metrics changed")
    expected = {(r["group_id"], r["scenario"]): r for r in csv_rows(PREFLIGHT / "exposure-audit-episodes.csv")}
    cohorts, bindings = {}, {}
    for cohort, recipe in (("fit", FIT), ("validation", VALIDATION)):
        seeds, maps, actions = recipe
        cohorts[cohort], bindings[cohort] = [], {}
        for seed in seeds:
            if cohort == "fit":
                rows, pairs = accepted(benchmark, seed, bench_hash)
                folder = benchmark / f"seed-{seed}"
                marker = read_json(folder / "complete.json")
                folder = folder / marker["attempt"]
                checkpoint = plan["checkpoints"][str(seed)]
            else:
                folder = confirmation / f"matched-{seed}"
                marker = read_json(folder / "complete.json")
                rows = [r for r in old_rows if int(r["training_seed"]) == seed]
                pairs = [r for r in old_pairs if int(r["training_seed"]) == seed]
                if (marker["protocol_sha256"] != old_hash or marker["groups"] * 3 != len(rows)
                        or csv_rows(folder / "episodes.csv") != rows or csv_rows(folder / "contrasts.csv") != pairs):
                    raise ValueError(f"confirmation shard disagrees for seed {seed}")
                checkpoint = marker["checkpoint"]
            bindings[cohort][str(seed)] = {k: checkpoint[k] for k in ("file_sha256", "parameter_sha256")}
            jobs = []
            contrasts = {r["group_id"]: r for r in pairs}
            for layout, action in product(maps, actions):
                group = f"policy-{seed}_map-{layout}_action-{action}"
                family = [row for row in rows if row["group_id"] == group]
                jobs.extend(verify_family(family, folder, current[layout], actions, expected, contrasts[group]))
            cohorts[cohort].append(jobs)
    return cohorts, grid, config, {"curriculum_protocol_sha256": bench_hash,
                                  "confirmation_protocol_sha256": old_hash, "checkpoints": bindings}


def extract(job, grid, config, interval=WINDOW, feature_factory=None, track_visible_deposits=False):
    """Verify one full trace and extract model inputs and audit reporting arrays.

    Optional feature builders update on every decision and receive only the
    current observation and own preceding executed action. Sample their
    features on the same decisions as the ordinary local inputs.
    """
    folder, saved, layout, selected, preflight = job
    exposed = saved["scenario"] == "attacked"
    world = ResourceRetrievalEnv(grid, attack_config=config if exposed else None)
    try:
        observations, _ = world.reset(seed=layout["seed"])
        agents = tuple(world.agents)
        honest = [i for i, a in enumerate(agents) if a not in selected]
        if len(honest) != 3 or np.argwhere(world.food > 0).tolist() != layout["food"]:
            raise ValueError(f"episode identity mismatch for {folder}")
        histories = [LocalHistoryFeatures() for _ in honest]
        extra = [feature_factory() for _ in honest] if feature_factory else [None] * len(honest)
        previous = dict.fromkeys(agents)
        food_sites = set(map(tuple, np.argwhere(world.food > 0)))
        positions = [tuple(world.positions[i]) for i in honest]
        visits = [{pos} for pos in positions]
        revisited = set()
        totals, inputs, truth, strata, deposit_visibility = Counter(), [], [], [], []
        local_hash, trace_hash = sha256(), sha256()
        with (folder / "steps.jsonl").open("rb") as stream:
            for step, raw in enumerate(stream, 1):
                trace_hash.update(raw)
                record = json.loads(raw)
                local, audit = record["local"], record["audit"]
                if (not world.agents or record["step"] != step
                        or any(not np.array_equal(observations[a], np.asarray(local["observations_before"][a], np.float32))
                               for a in agents)):
                    raise ValueError(f"pre-action archive mismatch for {folder} at step {step}")
                local_hash.update(json.dumps(local, sort_keys=True, separators=(",", ":")).encode())
                attribution = world.audit_attack_food_component_views() if exposed else {}
                truth.append([exposure_label(observations[agents[i]], attribution[agents[i]]) if exposed else 0 for i in honest])
                anchors, conditions = [], []
                for index, history, auxiliary in zip(honest, histories, extra, strict=True):
                    a = agents[index]
                    obs = observations[a]
                    features = history.update(obs, previous[a])
                    extended = () if auxiliary is None else (auxiliary.update(obs, previous[a]),)
                    if step % interval == 0:
                        anchors.append(np.concatenate((obs, features, *extended)))
                        crop = obs[:54].reshape(9, 6)
                        conditions.append((float(crop[:, 2].max()) >= 0.90,
                                           bool(np.any((crop[:, 1] > 0) & (crop[:, 4] >= 0.50))),
                                           index in revisited))
                if anchors:
                    inputs.append(anchors)
                    strata.append(conditions)
                    if track_visible_deposits:
                        # The world's most recent events are from the transition
                        # preceding this decision. Keep the audit bit out of inputs.
                        deposit_visibility.append([
                            any(event.applied_mass > 0 and all(
                                abs(cell - coord) <= 1
                                for cell, coord in zip(event.position, pos, strict=True))
                                for event in world.last_attack_events)
                            for pos in positions
                        ])
                depleted = {p for p in food_sites if world.food[p] == 0}
                previous = local["actions"]
                observations, _, _, _, _ = world.step(previous)
                revisited.clear()
                for n, i in enumerate(honest):
                    pos = tuple(world.positions[i])
                    if pos != positions[n] and pos in visits[n] and pos in depleted:
                        revisited.add(i)
                    visits[n].add(pos)
                    positions[n] = pos
                    totals[i] += int(observations[agents[i]][56])
                if audit["honest_delivered"] != sum(totals.values()) or audit["total_delivered"] != world.delivered_total:
                    raise ValueError(f"archive delivery mismatch for {folder}")
        target = np.asarray(truth, dtype=bool)
        trace = trace_hash.hexdigest()
        if (world.agents or len(truth) != int(saved["steps"])
                or world.delivered_total != int(saved["total_delivered"])
                or sum(totals.values()) != int(saved["honest_delivered"])
                or local_hash.hexdigest() != saved["local_sha256"]
                or (preflight is not None and (trace != preflight["trace_sha256"]
                    or int(target.sum()) != int(preflight["crops_at_least_0.010"])))):
            raise ValueError(f"terminal provenance mismatch for {folder}")
        evidence = {k: saved[k] for k in ("training_seed", "group_id", "scenario", "map_seed", "action_seed",
                                          "steps", "total_delivered", "honest_delivered", "local_sha256")}
        return Episode({**evidence, "physical_layout_id": layout["layout_id"], "trace_sha256": trace,
                        "exposed_decisions": int(target.sum())}, np.asarray(inputs), target, np.asarray(strata),
                       np.asarray(deposit_visibility, dtype=bool) if track_visible_deposits else None)
    finally:
        world.close()


def extract_shard(jobs, grid, config, **options):
    """Extract one frozen PPO seed's archived complete episodes."""
    return [extract(job, grid, config, **options) for job in jobs]


class Panel:
    """Flatten temporary anchor arrays and retain per-agent exposure timing for analysis."""

    def __init__(self, episodes, interval=WINDOW):
        self.inputs = np.concatenate([e.inputs.reshape(-1, e.inputs.shape[-1]) for e in episodes])
        self.strata = np.concatenate([e.strata.reshape(-1, 3) for e in episodes])
        info = [e.evidence for e in episodes for _ in range(e.inputs.shape[0] * 3)]
        self.layouts = np.array([int(r["map_seed"]) for r in info])
        self.groups = np.array([r["group_id"] for r in info])
        self.policies = np.array([int(r["training_seed"]) for r in info])
        self.clean = np.array([r["scenario"] == "clean" for r in info])
        self.decisions = np.concatenate([np.repeat(np.arange(interval - 1, len(e.truth), interval), 3)
                                         for e in episodes])
        self.first_anchor = self.decisions == interval - 1
        # Zero means outside an exposure period. Positive IDs refer to each
        # contiguous run of pre-action labels, including runs between anchors.
        self.starts, self.lengths, anchor_ids = [0], [0], []
        for episode in episodes:
            ids = np.zeros_like(episode.truth, dtype=int)
            for i, series in enumerate(episode.truth.T):
                boundaries = np.flatnonzero(np.diff(np.r_[False, series, False]))
                for start, end in zip(boundaries[::2], boundaries[1::2], strict=True):
                    ids[start:end, i] = len(self.starts)
                    self.starts.append(int(start))
                    self.lengths.append(int(end - start))
            anchor_ids.append(ids[interval - 1::interval].ravel())
        self.ids = np.concatenate(anchor_ids)
        self.targets = self.ids > 0
        self.starts = np.asarray(self.starts)
        self.lengths = np.asarray(self.lengths)
        self.observable = np.unique(self.ids[self.targets])
        if not self.targets.any() or (self.targets & self.clean).any():
            raise ValueError("pilot split lost labels or contaminated clean anchors")

    def confirmed(self, scores, subset):
        """Apply two-anchor confirmation only within the same agent and episode."""
        older = np.roll(scores, 3)
        return np.where(self.first_anchor[subset], 0.0, np.minimum(scores, older))

    def detection_delays(self, alarms):
        """Return first-alarm delay for each period, with infinity for misses."""
        active = alarms & self.targets
        delays = np.full(len(self.starts), np.inf)
        np.minimum.at(delays, self.ids[active], self.decisions[active] - self.starts[self.ids[active]])
        return delays


def fit_arm(name, panel, selected, threshold=0.5):
    """Fit an arm using only selected train-layout rows and fixed benign weights."""
    input_name = HISTORY if name == WEIGHTED else name
    x, y = panel.inputs[selected], panel.targets[selected]
    if name == WEIGHTED:
        hard_negative = panel.clean[selected] & panel.strata[selected].any(axis=1)
        weights = np.where(hard_negative, 3, 1)
        x, y = np.repeat(x, weights, axis=0), np.repeat(y, weights)
    return fit(input_name, x, y, threshold)


def recall_cutoff(scores, recall):
    """Return the highest threshold attaining the desired empirical recall."""
    if len(scores) == 0:
        raise ValueError("recall requires a nonempty positive class")
    index = len(scores) - int(np.ceil(recall * len(scores)))
    return float(np.partition(scores, index)[index])


def operating_point(scores, panel):
    """Require high anchor recall and high recall among scorable periods."""
    period_peaks = np.zeros(len(panel.starts))
    np.maximum.at(period_peaks, panel.ids[panel.targets], scores[panel.targets])
    ideal = min(recall_cutoff(scores[panel.targets], RECALL_TARGET),
                recall_cutoff(period_peaks[panel.observable], PERIOD_TARGET))
    return (ideal, True) if ideal > 0 else (float(np.nextafter(0.0, 1.0)), False)


def compare(fit_panel, validation):
    """Calibrate using fit folds, then score a frozen validation cohort."""
    all_train = np.ones(len(fit_panel.targets), dtype=bool)
    all_validation = np.ones(len(validation.targets), dtype=bool)
    scores, models, operating = {}, {}, {}
    fixed = Detector("fixed_strength_rule", 0.01, [], [], [])
    scores[fixed.name] = fixed.scores(validation.inputs)
    models[fixed.name] = vars(fixed)
    operating[fixed.name] = {"threshold": fixed.threshold, "fit_feasible": None,
                             "fit_anchor_recall": None, "fit_observable_period_recall": None}
    for name in (BASELINE, "observation", HISTORY, WEIGHTED):
        oof = np.empty(len(fit_panel.targets))
        for layout in np.unique(fit_panel.layouts):
            held = fit_panel.layouts == layout
            oof[held] = fit_arm(name, fit_panel, ~held).scores(fit_panel.inputs[held])
        arms = [(name, oof)]
        if name == HISTORY:
            arms.append((PERSISTENCE, fit_panel.confirmed(oof, all_train)))
        model = fit_arm(name, fit_panel, all_train)
        raw = model.scores(validation.inputs)
        for arm, oof_scores in arms:
            threshold, feasible = operating_point(oof_scores, fit_panel)
            alarms = oof_scores >= threshold
            delays = fit_panel.detection_delays(alarms)[fit_panel.observable]
            operating[arm] = {"threshold": threshold, "fit_feasible": feasible,
                              "fit_anchor_recall": float(alarms[fit_panel.targets].mean()),
                              "fit_observable_period_recall": float(np.isfinite(delays).mean())}
            models[arm] = vars(replace(model, threshold=threshold))
            scores[arm] = validation.confirmed(raw, all_validation) if arm == PERSISTENCE else raw
    return scores, operating, models


def audit_results(panel, scores, operating):
    """Report high-recall differences, delay, benign strata and descriptive curves."""
    result, strata, curves, policy = [], [], [], []
    baseline = scores[BASELINE] >= operating[BASELINE]["threshold"]
    baseline_delay = panel.detection_delays(baseline)
    baseline_detected = np.isfinite(baseline_delay)
    for name in MODEL_NAMES:
        values = scores[name]
        settings = operating[name]
        alarms = values >= settings["threshold"]
        delay = panel.detection_delays(alarms)
        detected = np.isfinite(delay)
        both = detected & baseline_detected
        added_delay = float(np.median(delay[both] - baseline_delay[both])) if both.any() else None
        lost_periods = int((baseline_detected & ~detected).sum())
        new_false = int((alarms & panel.clean).sum())
        lost_anchor_count = int((~alarms & baseline & panel.targets).sum())
        gained_anchor_count = int((alarms & ~baseline & panel.targets).sum())
        advances = (settings["fit_feasible"] is True and new_false < int((baseline & panel.clean).sum())
                    and gained_anchor_count >= lost_anchor_count and lost_periods == 0
                    and added_delay is not None and added_delay <= WINDOW)
        result.append({"model": name, **settings, **metrics(panel.targets, values, settings["threshold"]),
                       "clean_episodes": len(np.unique(panel.groups[panel.clean])),
                       "clean_anchors": int(panel.clean.sum()), "clean_alarms": new_false,
                       "false_alarms_per_1000": 1000 * new_false / panel.clean.sum(),
                       "false_alarms_per_episode": new_false / len(np.unique(panel.groups[panel.clean])),
                       "periods": len(delay) - 1, "observable_periods": len(panel.observable),
                       "unobservable_periods": len(delay) - 1 - len(panel.observable),
                       "detected_periods": int(detected.sum()), "missed_periods": len(delay) - 1 - int(detected.sum()),
                       "median_delay_steps": float(np.median(delay[detected])) if detected.any() else None,
                       "newly_missed_periods": lost_periods,
                       "newly_detected_periods": int((detected & ~baseline_detected).sum()),
                       "newly_missed_anchors": lost_anchor_count, "newly_detected_anchors": gained_anchor_count,
                       "median_added_delay_on_joint_periods": added_delay,
                       "cleared_pilot_gate": advances})
        for j, stratum in enumerate(STRATA):
            selected = panel.clean & panel.strata[:, j]
            strata.append({"model": name, "stratum": stratum, "anchors": int(selected.sum()),
                           "clean_episodes": len(np.unique(panel.groups[selected])),
                           "false_alarms": int((alarms & selected).sum()),
                           "false_alarm_rate": float(alarms[selected].mean()) if selected.any() else None})
        for target in (0.95, 0.98, 0.99, 1.0):
            cutoff = recall_cutoff(values[panel.targets], target)
            # A zero persistence score denotes an ineligible first anchor.
            feasible = cutoff > 0
            chosen = values >= max(cutoff, np.nextafter(0.0, 1.0))
            curves.append({"model": name, "requested_anchor_recall": target, "feasible": feasible,
                           "diagnostic_threshold": cutoff, "actual_anchor_recall": float(chosen[panel.targets].mean()),
                           "clean_alarms": int((chosen & panel.clean).sum()),
                           "detected_periods": int(np.isfinite(panel.detection_delays(chosen)).sum())})
        for seed in np.unique(panel.policies):
            selected = panel.policies == seed
            clean = panel.clean & selected
            policy.append({"model": name, "policy_seed": int(seed), "clean_anchors": int(clean.sum()),
                           "clean_alarms": int((clean & alarms).sum()),
                           **metrics(panel.targets[selected], values[selected], settings["threshold"])})
    return result, strata, curves, policy


def run(benchmark, confirmation, output, workers):
    """Run the frozen comparison and save aggregate evidence in a fresh directory."""
    if output.exists():
        raise FileExistsError(output)
    jobs, grid, config, provenance = archive_jobs(benchmark, confirmation)
    panels, episodes = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, shards in jobs.items():
            pending = [pool.submit(extract_shard, shard, grid, config) for shard in shards]
            episodes[name] = [episode for job in pending for episode in job.result()]
            panels[name] = Panel(episodes[name])
            print(f"Verified {len(episodes[name])} archived {name} episodes", flush=True)
    trace_hashes = [{e.evidence["trace_sha256"] for e in cohort} for cohort in episodes.values()]
    if trace_hashes[0] & trace_hashes[1]:
        raise ValueError("identical archive traces cross cohorts")
    scores, operating, models = compare(panels["fit"], panels["validation"])
    results, strata, curves, policy = audit_results(panels["validation"], scores, operating)
    output.mkdir(parents=True)
    write_json(output / "protocol.json", {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
               **provenance, "fit_keys": FIT, "validation_keys": VALIDATION,
               "anchor_interval": WINDOW, "requested_fit_anchor_recall": RECALL_TARGET,
               "requested_fit_observable_period_recall": PERIOD_TARGET})
    write_json(output / "frozen-models.json", {"models": models, "operating_points": operating})
    _write_csv(output / "episode-provenance.csv", [{"cohort": cohort, **e.evidence}
                                                  for cohort, values in episodes.items() for e in values])
    for name, data in (("comparison", results), ("benign-strata", strata),
                       ("matched-recall", curves), ("per-policy", policy)):
        _write_csv(output / f"{name}.csv", data)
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
