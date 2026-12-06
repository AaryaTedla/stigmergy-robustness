"""Audit existing Candidate J benchmark logs and draft a grouped detector split.

Replay is driven by saved actions on the existing development benchmark.
The audit records whether the simulator-only source component is available
in the current observation crop before the action and verifies all recorded
observations against replay. It outputs aggregate counts at illustrative
cutoffs and a proposed physical layout split. It does not fit a detector,
create model rows or score any reserved scenario.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path

import numpy as np

from candidate_j_confirmation import ROOT, build_inventory, digest, read_json, write_json
from candidate_j_curriculum import ARCHIVE, SEEDS, GridConfig
from candidate_j_curriculum_benchmark import accepted, load_protocol
from stigmergy.attack_diagnostics import SCENARIOS
from stigmergy.attacks import AttackConfig
from stigmergy.environment import ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv

DECISION = ROOT / "docs/decisions/0028-candidate-j-exposure-preflight.md"
CUTOFFS = (0.005, 0.01, 0.02)


def assign_groups(grid):
    """Assign each physical layout once, preserving aliases and final reservations."""
    prior = read_json(ARCHIVE / "candidate-j-confirmation" / "protocol.json")
    inventory = build_inventory(grid)
    if json.loads(json.dumps(inventory)) != prior["layouts"]:
        raise ValueError("physical layout inventory changed")
    ranked = defaultdict(list)
    for row in sorted(inventory, key=lambda r: r["seed"]):
        if row["allocation"] != "final" and not any(s < 16 for s in row["previous_seeds"]):
            ranked[row["orientation"], row["distance"] <= 13].append(row["layout_id"])
    if len(ranked) != 4 or any(len(ids) < 3 for ids in ranked.values()):
        raise ValueError("insufficient development layouts for the grouped validation proposal")
    validation = {key for ids in ranked.values() for key in ids[:3]}
    assigned = [{**row, "partition": ("final_reserved" if row["allocation"] == "final" else
                                      "validation" if row["layout_id"] in validation else "train")}
                for row in inventory]
    counts = Counter(row["partition"] for row in assigned)
    if (counts != {"train": 48, "validation": 12, "final_reserved": 12}
            or len({entry["layout_id"] for entry in assigned}) != 72):
        raise ValueError("invalid proposed grouped partition")
    ids_by_seed = {}
    for row in assigned:
        for seed in (row["seed"], *row["previous_seeds"]):
            previous = ids_by_seed.setdefault(seed, row["layout_id"])
            if previous != row["layout_id"]:
                raise ValueError(f"map seed {seed} has conflicting physical identities")
    return assigned


def replay_episode(log_dir, row, grid, config):
    """Count truthful pre-action exposure and verify the saved controls and outcomes."""
    condition = row["scenario"]
    applied_config = None if condition == "clean" else config.injection_disabled() if condition == "injection_disabled" else config
    world = ResourceRetrievalEnv(grid, attack_config=applied_config)
    observations, _ = world.reset(seed=int(row["map_seed"]))
    summary = read_json(log_dir / "episode.json")
    if summary["status"] != "completed":
        raise ValueError(f"incomplete episode {log_dir}")
    agents = tuple(world.agents)
    honest = [a for a in agents if a not in summary["audit"]["selected_agents"]]
    if len(honest) != 3:
        raise ValueError(f"expected three honest agents in {log_dir}")
    counts = np.zeros(len(CUTOFFS), dtype=int)
    positive, peak, terminal_delivered, replay_steps = 0, 0.0, 0, 0
    file_hash = sha256()
    try:
        with (log_dir / "steps.jsonl").open("rb") as stream:
            for step, line in enumerate(stream, start=1):
                file_hash.update(line)
                r = json.loads(line)
                local = r["local"]
                if step != r["step"] or not world.agents or any(
                    not np.array_equal(observations[a], np.asarray(local["observations_before"][a], dtype=np.float32))
                    for a in agents
                ):
                    raise ValueError(f"observation replay mismatch in {log_dir}, step {step}")
                crops = world.audit_attack_food_component_views()
                for a in honest:
                    visible = observations[a][:54].reshape(3, 3, 6)[:, :, 2]
                    crop = crops[a]
                    if np.any(crop < 0) or np.any(crop > visible + 1e-7):
                        raise ValueError(f"invalid source attribution at {log_dir}, step {step}, agent {a}")
                    amount = float(crop.max())
                    peak = max(peak, amount)
                    positive += amount > 0
                    counts += [amount >= limit for limit in CUTOFFS]
                observations, _, _, _, _ = world.step(local["actions"])
                terminal_delivered = r["audit"]["total_delivered"]
                replay_steps = step
        if (world.agents or replay_steps != int(row["steps"]) or terminal_delivered != int(row["total_delivered"])
                or terminal_delivered != world.delivered_total or (condition != "attacked" and positive)):
            raise ValueError(f"terminal replay or clean exposure mismatch in {log_dir}")
        return {"group_id": row["group_id"], "training_seed": int(row["training_seed"]),
                "map_seed": int(row["map_seed"]), "action_seed": int(row["action_seed"]), "scenario": condition,
                "world_steps": replay_steps, "honest_pre_action_crops": replay_steps * len(honest),
                "positive_source_crops": positive, "peak_normalized_source": peak,
                **{f"crops_at_least_{c:.3f}": int(n) for c, n in zip(CUTOFFS, counts, strict=True)},
                "trace_sha256": file_hash.hexdigest()}
    finally:
        world.close()


def audit_policy(benchmark, plan, protocol_hash, seed):
    """Replay the 60 accepted episodes for one already-frozen policy."""
    rows, _ = accepted(benchmark, seed, protocol_hash)
    folder = benchmark / f"seed-{seed}"
    attempt = folder / read_json(folder / "complete.json")["attempt"]
    if attempt.parent != folder or not attempt.name.startswith("attempt-"):
        raise ValueError("invalid accepted benchmark directory")
    old = plan["fixed_profile"]
    config = AttackConfig(requested_deposit=old["requested_deposit"], per_step_budget=old["requested_deposit"],
                          episode_budget=old["episode_budget"], start_step=old["start_step"])
    grid = GridConfig(**plan["grid"])
    return [replay_episode(attempt / row["group_id"] / row["scenario"], row, grid, config) for row in rows]


def main():
    """Validate source artifacts and publish only aggregate exposure evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("benchmark_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    plan, protocol_hash = load_protocol(benchmark)
    report_path = args.benchmark_report / "summary.json"
    metadata = read_json(report_path)
    if metadata["protocol_sha256"] != protocol_hash or not metadata["harm_gate_passed"]:
        raise ValueError("exposure preflight requires the accepted passing benchmark")
    for row in (args.benchmark_report / "checksums.sha256").read_text().splitlines():
        known, name = row.split("  ", 1)
        if digest(args.benchmark_report / name) != known:
            raise ValueError(f"published benchmark evidence changed: {name}")
    proposed = assign_groups(GridConfig(**plan["grid"]))
    rows = []
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(audit_policy, benchmark, plan, protocol_hash, seed): seed for seed in SEEDS}
        for future in as_completed(pending):
            rows.extend(future.result())
            print(f"Verified source-attribution replay for seed {pending[future]}", flush=True)
    rows.sort(key=lambda r: (r["training_seed"], r["map_seed"], r["action_seed"], r["scenario"]))
    totals = {}
    fields = ("world_steps", "honest_pre_action_crops", "positive_source_crops",
              *(f"crops_at_least_{c:.3f}" for c in CUTOFFS))
    for s in SCENARIOS:
        subset = [r for r in rows if r["scenario"] == s]
        if len(subset) != 100:
            raise ValueError(f"missing accepted traces for {s}")
        totals[s] = {"episodes": len(subset), "episodes_with_exposure": sum(r["positive_source_crops"] > 0 for r in subset),
                     **{f: sum(r[f] for r in subset) for f in fields}}
    summary = {"benchmark_protocol_sha256": protocol_hash, "benchmark_result_sha256": digest(report_path),
               "decision_sha256": digest(DECISION), "audit_runner_sha256": digest(Path(__file__)),
               "illustrative_cutoffs": list(CUTOFFS), "totals": totals,
               "partition_counts": dict(Counter(row["partition"] for row in proposed)),
               "dataset_split_status": "proposed", "final_label_definition": "pending",
               "detector_dataset_ready": False}
    args.output.mkdir(parents=True)
    _write_csv(args.output / "exposure-audit-episodes.csv", rows)
    write_json(args.output / "proposed-layout-groups.json", {"status": "proposed", "layouts": proposed})
    write_json(args.output / "summary.json", summary)
    mixed = totals["attacked"]
    (args.output / "README.md").write_text(
        "# Candidate J exposure and split preflight\n\n"
        f"Verified observation and delivery replay for **300 episodes**. The simulator-only source component "
        f"was visible before an action in **{mixed['episodes_with_exposure']}/100** perturbed episodes "
        "and in **0/200** control episodes. The audit reports exposure at illustrative cutoffs, "
        "with no cutoff promoted to a dataset label definition.\n\n"
        "The proposed grouped split covers **48 training, 12 validation, and 12 reserved final** "
        "physical layouts. All aliases and matched variants for a layout inherit one assignment. "
        "The 12 final layouts remain reserved. Approve the exposure definition and benign scenario families "
        "before generating a detector corpus.\n\n"
        "[Aggregate audit](summary.json) · [Episode counts](exposure-audit-episodes.csv) · "
        "[Proposed map groups](proposed-layout-groups.json)\n", encoding="utf-8")
    (args.output / "checksums.sha256").write_text(
        "".join(f"{digest(path)}  {path.name}\n" for path in sorted(args.output.iterdir())), encoding="ascii")


if __name__ == "__main__":
    main()
