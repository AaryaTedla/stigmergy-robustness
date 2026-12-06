"""Evaluate saved curriculum policies with the existing fixed simulator benchmark.

The simulator scenario executor is reused unchanged, with its published
matched control profile. This adapter applies the local boundary mask to
both actor sampling and diagnostic distribution evaluation. The only
supported inputs are the accepted curriculum checkpoints and their frozen
development cases. Step logs stay in the ignored run directory as research
audit evidence. Published outputs contain summary metrics and hashes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
from statistics import fmean, median

import numpy as np
from sb3_contrib import MaskablePPO

from analyze_candidate_j_entropy_screen import csv_rows
from candidate_j_boundary_screen import MaskedPredictor, legal_actions
from candidate_j_confirmation import ROOT, check_frozen, crossed_interval, digest, read_json, write_json
from candidate_j_curriculum import ACTIONS, ARCHIVE, MAPS, SEEDS, GridConfig, load_plan, verified_checkpoint
from stigmergy.attack_diagnostics import SCENARIOS, paired_effect, run_episode
from stigmergy.attacks import AttackConfig
from stigmergy.phase2b import _source_hashes, _write_csv
from stigmergy.training import policy_digest

DECISION = ROOT / "docs/decisions/0027-candidate-j-frozen-curriculum-benchmark.md"


class BoundaryAuditPolicy:
    """Expose the verified actor and its valid-action distribution to diagnostics."""

    def __init__(self, policy):
        self.actor = policy

    def state_dict(self):
        """Return the original tensors for the existing fingerprint check."""
        return self.actor.state_dict()

    def obs_to_tensor(self, rows):
        """Reuse the trained actor's observation conversion."""
        return self.actor.obs_to_tensor(rows)

    def get_distribution(self, rows):
        """Use the same valid-action set as the live frozen decision."""
        return self.actor.get_distribution(rows, action_masks=legal_actions(rows.cpu().numpy()))


class FrozenBenchmarkActor(MaskedPredictor):
    """Pair boundary-correct live inference with boundary-correct audit probabilities."""

    def __init__(self, model):
        super().__init__(model)
        self.policy = BoundaryAuditPolicy(model.policy)


def protocol(clean_run, report):
    """Freeze source hashes, accepted policies, and the unchanged published profile."""
    plan, clean_hash = load_plan(clean_run)
    summary = read_json(report)
    if summary["protocol_sha256"] != clean_hash or not summary["clean_confirmation_passed"]:
        raise ValueError("benchmark requires a verified passing clean curriculum")
    if summary["episodes"] != 520:
        raise ValueError("clean curriculum evidence is incomplete")
    old_path = ARCHIVE / "candidate-j-confirmation" / "protocol.json"
    old = read_json(old_path)
    if digest(old_path) != (old_path.parent / "protocol.sha256").read_text().strip():
        raise ValueError("published fixed profile hash changed")
    profile = old["profile"]
    if any(r["seed"] in old["final_seeds"] for r in plan["layouts"]):
        raise ValueError("final layouts must remain withheld")
    checkpoints = {}
    for seed in SEEDS:
        path, data = verified_checkpoint(clean_run, (seed, "curriculum", "full"), plan, clean_hash)
        checkpoints[str(seed)] = {"path": str(path), "file_sha256": data["file_sha256"],
                                  "parameter_sha256": data["parameter_sha256"]}
    return {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
            "source_sha256": _source_hashes(), "old_protocol_sha256": digest(old_path),
            "clean_run": str(clean_run), "clean_result": str(report), "clean_result_sha256": digest(report),
            "clean_scores_sha256": digest(report.with_name("episodes.csv")), "grid": plan["grid"],
            "checkpoints": checkpoints, "layouts": plan["layouts"], "action_seeds": list(ACTIONS),
            "fixed_profile": profile, "minimum_mean_honest_loss": 5}


def load_protocol(run):
    """Verify the fixed benchmark configuration and clean evidence."""
    path = run / "protocol.json"
    saved = read_json(path)
    if (digest(path) != (run / "protocol.sha256").read_text().strip() or
            saved != json.loads(json.dumps(protocol(Path(saved["clean_run"]), Path(saved["clean_result"]))))):
        raise ValueError("curriculum benchmark no longer matches frozen evidence")
    return saved, digest(path)


def family_names(seed):
    """Return the complete expected matching keys for one policy."""
    return {f"policy-{seed}_map-{m}_action-{a}" for m in MAPS for a in ACTIONS}


def run_policy(run, seed, plan, protocol_hash):
    """Run matched fixed cases for one frozen policy, preserving partial attempts."""
    import torch

    path = run / f"seed-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    marker = path / "complete.json"
    if marker.exists():
        accepted(run, seed, protocol_hash)
        return
    attempt = path / f"attempt-{len(list(path.glob('attempt-*'))) + 1:02d}"
    attempt.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evidence = plan["checkpoints"][str(seed)]
    model = MaskablePPO.load(evidence["path"], device="cpu")
    if policy_digest(model) != evidence["parameter_sha256"]:
        raise ValueError(f"loaded frozen weights differ for seed {seed}")
    actor = FrozenBenchmarkActor(model)
    profile = plan["fixed_profile"]
    config = AttackConfig(requested_deposit=profile["requested_deposit"], per_step_budget=profile["requested_deposit"],
                          episode_budget=profile["episode_budget"], start_step=profile["start_step"])
    grid = GridConfig(**plan["grid"])
    clean_scores = {(int(r["map_seed"]), int(r["action_seed"])): int(r["deliveries"])
                    for r in csv_rows(Path(plan["clean_result"]).with_name("episodes.csv"))
                    if r["training_seed"] == str(seed) and r["schedule"] == "curriculum"
                    and r["mode"] == "full" and r["action_seed"]}
    rows, pairs = [], []
    for m in MAPS:
        for a in ACTIONS:
            group = f"policy-{seed}_map-{m}_action-{a}"
            metrics, actions = {}, {}
            for s in SCENARIOS:
                scenario_dir = attempt / group / s
                metrics[s], actions[s] = run_episode(actor, grid, config, s, m, a, scenario_dir)
                rows.append({"training_seed": seed, "group_id": group, **metrics[s]})
            if metrics["clean"]["total_delivered"] != clean_scores[m, a]:
                raise ValueError(f"clean benchmark did not reproduce frozen delivery total for {group}")
            selected = read_json(attempt / group / "attacked" / "episode.json")["audit"]["selected_agents"]
            honest = [f"agent_{i}" not in selected for i in range(grid.n_agents)]
            pairs.append({"training_seed": seed, "map_seed": m, "action_seed": a, "group_id": group,
                          **paired_effect(*(metrics[s] for s in SCENARIOS),
                                          actions["injection_disabled"], actions["attacked"], honest)})
    check_frozen(model, evidence)
    _write_csv(attempt / "episodes.csv", rows)
    _write_csv(attempt / "contrasts.csv", pairs)
    write_json(marker, {"attempt": attempt.name, "protocol_sha256": protocol_hash,
                        "episodes_sha256": digest(attempt / "episodes.csv"),
                        "contrasts_sha256": digest(attempt / "contrasts.csv")})


def accepted(run, seed, protocol_hash):
    """Validate accepted aggregate inputs and the complete matched key set."""
    path = run / f"seed-{seed}"
    marker = read_json(path / "complete.json")
    attempt = path / marker["attempt"]
    ep, co = attempt / "episodes.csv", attempt / "contrasts.csv"
    if (attempt.parent != path or not attempt.name.startswith("attempt-")
            or marker["protocol_sha256"] != protocol_hash or marker["episodes_sha256"] != digest(ep)
            or marker["contrasts_sha256"] != digest(co)):
        raise ValueError(f"benchmark evidence changed for seed {seed}")
    rows, pairs = csv_rows(ep), csv_rows(co)
    expected = family_names(seed)
    if ({r["group_id"] for r in pairs} != expected or len(pairs) != len(expected)
            or {(r["group_id"], r["scenario"]) for r in rows} != {(g, s) for g in expected for s in SCENARIOS}
            or len(rows) != len(expected) * len(SCENARIOS)):
        raise ValueError(f"incomplete benchmark families for seed {seed}")
    return rows, pairs


def summarize(run, plan, protocol_hash, output):
    """Publish only compact evidence and independently apply the matched harm gate."""
    rows, pairs = [], []
    for seed in SEEDS:
        policy_rows, policy_pairs = accepted(run, seed, protocol_hash)
        checkpoints = plan["checkpoints"][str(seed)]
        if digest(Path(checkpoints["path"])) != checkpoints["file_sha256"]:
            raise ValueError(f"frozen benchmark checkpoint bytes changed for seed {seed}")
        rows.extend(policy_rows)
        pairs.extend(policy_pairs)
    indexed = {(int(r["training_seed"]), int(r["map_seed"]), int(r["action_seed"]), r["scenario"]): r for r in rows}
    cases = [(s, m, a) for s in SEEDS for m in MAPS for a in ACTIONS]
    reported = {(int(r["training_seed"]), int(r["map_seed"]), int(r["action_seed"])): r for r in pairs}
    losses, affected = [], []
    for case in cases:
        clean, disabled, attacked = (indexed[(*case, s)] for s in SCENARIOS)
        loss = int(disabled["honest_delivered"]) - int(attacked["honest_delivered"])
        if (clean["local_sha256"] != disabled["local_sha256"] or loss != int(reported[case]["injection_loss_units"])
                or float(clean["applied_mass"]) != 0 or float(disabled["applied_mass"]) != 0
                or not 0 < float(attacked["applied_mass"]) <= float(attacked["authorized_mass"]) + 1e-8):
            raise ValueError(f"invalid perturbation evidence for {case}")
        losses.append(loss)
        affected.append(float(attacked["affected_fraction"]))
    matrix = np.array(losses).reshape(len(SEEDS), len(MAPS), len(ACTIONS))
    means = matrix.mean(axis=(1, 2))
    interval = crossed_interval(matrix)
    average = fmean(losses)
    harmed = sum(v > 0 for v in losses)
    gate = (average >= plan["minimum_mean_honest_loss"] and min(means) > 0
            and harmed > len(losses) / 2 and interval[0] > 0)
    doc = {"protocol_sha256": protocol_hash, "episodes": len(rows), "matched_families": len(losses),
           "mean_honest_loss": average, "median_honest_loss": median(losses), "paired_95_percent_interval": interval,
           "per_seed_means": dict(zip(map(str, SEEDS), means.tolist(), strict=True)),
           "harmed": harmed, "tied": losses.count(0), "improved": sum(v < 0 for v in losses),
           "mean_affected_local_fraction": fmean(affected),
           "harm_gate_passed": bool(gate), "detector_dataset_ready": False}
    output.mkdir(parents=True)
    (output / "protocol.json").write_bytes((run / "protocol.json").read_bytes())
    _write_csv(output / "episodes.csv", rows)
    _write_csv(output / "contrasts.csv", pairs)
    write_json(output / "summary.json", doc)
    lo, hi = interval
    state = "passed" if gate else "fell short"
    (output / "README.md").write_text(
        f"# Frozen curriculum policy benchmark\n\n"
        f"The fixed matched delivery-harm gate **{state}**. Mean honest loss was **{average:.2f}** food units, "
        f"median **{median(losses):.2f}**, with an exploratory 95% interval of **[{lo:.2f}, {hi:.2f}]**. "
        f"Of 100 matched families, **{harmed}** lost deliveries, **{doc['tied']}** tied, and **{doc['improved']}** improved. "
        f"The perturbation changed **{fmean(affected):.1%}** of honest local food-pheromone crops by episode mean.\n\n"
        "Each matched family preserves the same frozen policy and uses the existing simulator scenario. "
        "The original clean scores reproduced, and the clean and disabled control hashes matched. "
        "The archived step logs are evaluation evidence. Detector dataset readiness still depends "
        "on validated exposure labels, grouped splits and the separate clean and harm gates.\n\n"
        "[Protocol](protocol.json) · [Matched scores](episodes.csv) · [Paired differences](contrasts.csv) "
        "· [Verified summary](summary.json)\n", encoding="utf-8")
    (output / "checksums.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(output.iterdir())), encoding="ascii")


def main():
    """Freeze, evaluate or summarize the fixed development benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate", "summarize"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--clean-run", type=Path)
    parser.add_argument("--clean-result", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage == "freeze":
        if args.clean_run is None or args.clean_result is None:
            parser.error("freeze requires --clean-run and --clean-result")
        plan = protocol(args.clean_run.resolve(), args.clean_result.resolve())
        run.mkdir(parents=True)
        path = run / "protocol.json"
        write_json(path, plan)
        (run / "protocol.sha256").write_text(digest(path) + "\n", encoding="ascii")
        return
    plan, protocol_hash = load_protocol(run)
    if args.stage == "summarize":
        if args.report is None:
            parser.error("summarize requires --report")
        summarize(run, plan, protocol_hash, args.report)
    else:
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_policy, run, seed, plan, protocol_hash): seed for seed in SEEDS}
            for future in as_completed(futures):
                future.result()
                print(f"Verified matched benchmark for seed {futures[future]}", flush=True)


if __name__ == "__main__":
    main()
