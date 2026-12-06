"""Fit reproducible local exposure baselines on the checked-in Candidate J pilot.

Run as a CLI with the pinned Python environment and NumPy. The loader reads
each partition's (windows, 8, 70) feature array, its paired binary exposure
targets, and a separate index for grouping and reporting. Models receive
only the last frame's declared local inputs. Leave-one-training-layout-out
predictions set thresholds, then refit on the full train partition. One
member of each identical control twin enters fitting and headline scoring.
The output freezes coefficients and metrics for use on archived traces.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analyze_candidate_j_confirmation import csv_rows
from candidate_j_confirmation import digest, read_json, write_json
from candidate_j_labelled_pilot import FEATURES, WINDOW
from stigmergy.phase2b import _write_csv

MODEL_NAMES = ("fixed_strength_rule", "strength", "observation", "observation_history")
FOOD = slice(2, 54, 6)
RIDGE = 0.1


def load_pilot(path, partition):
    """Load verified arrays with split-local row IDs and the published column order."""
    if partition not in {"train", "validation"}:
        raise ValueError("unknown pilot partition")
    for line in (path / "checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(path / name) != expected:
            raise ValueError(f"pilot checksum mismatch for {name}")
    if read_json(path / "feature-schema.json")["inputs"] != list(FEATURES):
        raise ValueError("unknown pilot feature order")
    groups = {row["layout_id"]: row["partition"]
              for row in read_json(path / "layout-groups.json")["layouts"]}
    provenance = [row for row in csv_rows(path / "windows.csv") if row["partition"] == partition]
    with np.load(path / f"{partition}-features.npz", allow_pickle=False) as data:
        if data.files != ["X"]:
            raise ValueError("unexpected feature array keys")
        inputs = data["X"]
    targets = np.load(path / f"{partition}-labels.npy", allow_pickle=False)
    if (inputs.shape != (len(provenance), WINDOW, len(FEATURES))
            or inputs.dtype != np.float32 or not np.isfinite(inputs).all()
            or targets.shape != (len(provenance),) or targets.dtype != np.uint8
            or set(targets) != {0, 1}
            or any(int(r["row_index"]) != i or groups[r["layout_id"]] != partition
                   for i, r in enumerate(provenance))):
        raise ValueError(f"invalid {partition} tensors, targets or provenance")
    controls = {}
    for index, row in enumerate(provenance):
        if row["scenario"] in {"clean", "injection_disabled"}:
            key = (row["group_id"], row["agent_id"], row["decision_end"])
            family = controls.setdefault(key, {})
            if row["scenario"] in family:
                raise ValueError("duplicate control anchor")
            family[row["scenario"]] = index
    for family in controls.values():
        if set(family) != {"clean", "injection_disabled"}:
            raise ValueError("incomplete control twin")
        clean, disabled = family["clean"], family["injection_disabled"]
        if targets[clean] or targets[disabled] or not np.array_equal(inputs[clean], inputs[disabled]):
            raise ValueError("clean and disabled control inputs or targets differ")
    return inputs, targets, provenance


def model_inputs(anchors, name):
    """Select the declared local feature family from an (n, 70) matrix."""
    if name in {"strength", "fixed_strength_rule"}:
        return anchors[:, FOOD].max(axis=1, keepdims=True)
    if name == "observation":
        return anchors[:, :58]
    if name == "observation_history":
        return anchors
    raise ValueError(f"unknown pilot model {name}")


def sigmoid(logits):
    """Convert finite logits to probabilities with stable extreme tails."""
    return np.exp(-np.logaddexp(0, -logits))


@dataclass(frozen=True)
class Detector:
    """Numerical transform and frozen decision threshold for one feature arm."""

    name: str
    threshold: float
    mean: list
    scale: list
    weights: list

    def scores(self, anchors):
        """Return total-field strength for the rule or logistic probabilities."""
        values = model_inputs(anchors, self.name)
        if self.name == "fixed_strength_rule":
            return values[:, 0].astype(np.float64)
        return self.score_values(values)

    def score_values(self, values):
        """Score a matrix already in the fitted local feature order."""
        standardized = (values - self.mean) / self.scale
        coefficients = np.asarray(self.weights)
        return sigmoid(standardized @ coefficients[1:] + coefficients[0])


def fit(name, anchors, targets, threshold=0.5):
    """Fit one of the original pilot's declared feature families."""
    return fit_values(name, model_inputs(anchors, name), targets, threshold)


def fit_values(name, values, targets, threshold=0.5):
    """Fit a preselected local feature matrix by damped Newton iteration."""
    values = values.astype(np.float64)
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-10] = 1.0
    design = np.column_stack((np.ones(len(values)), (values - center) / scale))
    penalty = np.r_[0.0, np.full(values.shape[1], RIDGE)]  # Leave the intercept unpenalized.
    weights = np.zeros(design.shape[1])

    def objective(beta):
        logits = design @ beta
        return np.mean(np.logaddexp(0, logits) - targets * logits) + 0.5 * (penalty * beta) @ beta

    if set(targets) != {0, 1}:
        raise ValueError("each training fold must contain both classes")
    for _ in range(50):
        probability = sigmoid(design @ weights)
        gradient = design.T @ (probability - targets) / len(targets) + penalty * weights
        if np.linalg.norm(gradient, np.inf) < 1e-8:
            return Detector(name, threshold, center.tolist(), scale.tolist(), weights.tolist())
        curvature = probability * (1 - probability)
        hessian = (design.T * curvature) @ design / len(targets) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        factor = 1.0
        baseline = objective(weights)
        while objective(weights - factor * step) > baseline:
            factor *= 0.5
        weights -= factor * step
    raise RuntimeError(f"logistic fit did not converge for {name}")


def metrics(targets, scores, threshold):
    """Summarize decisions and score ranking, grouping equal scores for AP."""
    alarms = scores >= threshold
    positives = int(targets.sum())
    true_positives = int(np.sum(alarms & (targets == 1)))
    alarms_count = int(alarms.sum())
    precision = true_positives / alarms_count if alarms_count else 0.0
    recall = true_positives / positives if positives else 0.0
    order = np.argsort(-scores)
    ends = np.r_[np.flatnonzero(np.diff(scores[order])) + 1, len(targets)]
    cumulative = np.cumsum(targets[order])[ends - 1]
    average_precision = float(np.diff(np.r_[0, cumulative]) @ (cumulative / ends) / positives) if positives else None
    return {"windows": len(targets), "positives": positives, "prevalence": positives / len(targets),
            "true_positives": true_positives, "false_positives": alarms_count - true_positives,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "average_precision": average_precision}


def tune(name, anchors, targets, layouts):
    """Tune using only out-of-fold scores from the two pilot training layouts."""
    if len(np.unique(layouts)) != 2:
        raise ValueError("expected two training layouts")
    scores = np.empty(len(targets))
    for held in np.unique(layouts):
        fit_rows = layouts != held
        model = fit(name, anchors[fit_rows], targets[fit_rows])
        scores[~fit_rows] = model.scores(anchors[~fit_rows])

    def rank(threshold):
        measure = metrics(targets, scores, threshold)
        return measure["f1"], measure["precision"], threshold

    threshold = float(max(np.unique(scores), key=rank))
    return fit(name, anchors, targets, threshold), metrics(targets, scores, threshold)


def paired_rows(provenance):
    """Keep clean as the reporting representative of each identical control twin."""
    return np.array([r["scenario"] != "injection_disabled" for r in provenance])


def compare(pilot, output):
    """Fit local models and write validation scores, provenance and frozen weights."""
    train, labels, train_rows = load_pilot(pilot, "train")
    validation, targets, val_rows = load_pilot(pilot, "validation")
    train_layouts = np.array([r["layout_id"] for r in train_rows])
    if set(train_layouts) & {r["layout_id"] for r in val_rows}:
        raise ValueError("pilot splits overlap by layout")
    train_mask = paired_rows(train_rows)
    val_mask = paired_rows(val_rows)
    feature_fit = train[train_mask, -1]
    output.mkdir(parents=True)
    detector_rows, prediction_rows, per_layout, models = [], [], [], []
    for name in MODEL_NAMES:
        if name == "fixed_strength_rule":
            detector = Detector(name, 0.01, [], [], [])
            train_oof = None
        else:
            detector, train_oof = tune(name, feature_fit, labels[train_mask], train_layouts[train_mask])
        models.append(vars(detector))
        scores = detector.scores(validation[:, -1])
        for scope, mask in (("one_control_per_family", val_mask), ("all_published_windows", np.ones(len(targets), bool))):
            result = metrics(targets[mask], scores[mask], detector.threshold)
            clean = np.array([r["scenario"] == "clean" for r in val_rows]) & mask
            clean_episodes = len({val_rows[i]["group_id"] for i in np.flatnonzero(clean)})
            alarms = int(np.sum(scores[clean] >= detector.threshold))
            detector_rows.append({"model": name, "scope": scope, "threshold": detector.threshold,
                                  "train_oof_f1": train_oof["f1"] if train_oof else None, **result,
                                  "clean_episodes": clean_episodes, "clean_windows": int(sum(clean)),
                                  "clean_alarms": alarms, "false_alarms_per_clean_episode": alarms / clean_episodes})
        for layout in sorted({r["map_seed"] for r in val_rows}):
            mask = np.array([r["map_seed"] == layout for r in val_rows]) & val_mask
            per_layout.append({"model": name, "map_seed": layout, **metrics(targets[mask], scores[mask], detector.threshold)})
        for row, target, score in zip(val_rows, targets.tolist(), scores.tolist(), strict=True):
            prediction_rows.append({"model": name, **row, "target": target,
                                    "score": score, "alarm": int(score >= detector.threshold)})

    write_json(output / "models.json", {"pilot_checksums_sha256": digest(pilot / "checksums.sha256"),
               "fit_windows": len(feature_fit), "fit_positive": int(labels[train_mask].sum()),
               "train_layouts": sorted(set(train_layouts)), "models": models})
    _write_csv(output / "detector-comparison.csv", detector_rows)
    _write_csv(output / "detector-per-layout.csv", per_layout)
    _write_csv(output / "pilot-validation-predictions.csv", prediction_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.pilot, args.output)
