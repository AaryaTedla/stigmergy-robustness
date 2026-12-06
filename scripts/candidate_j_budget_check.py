"""Compare seed-47 Candidate J training budgets on a fresh development panel.

Decision 0021 triggers this clean-only follow-up after the original clean
gate fails and the learning curves show late improvement. Freeze chooses
eight unused layouts from the confirmation inventory. Each training stage
starts a fresh 600k PPO job using the original settings and one input mode.
Evaluate scores the saved 300k pair and the new 600k pair under the same
stochastic action seeds. All inputs remain the same 58 local values with
the appropriate mask. Run using PYTHONPATH=src and the pinned CPU stack.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

from stable_baselines3 import PPO

from candidate_j_confirmation import (
    ACTION_SEEDS, GRID_PATH, ROOT, check_frozen, clean_episode, digest, load_checkpoint,
    load_protocol, read_json, training_settings, write_json,
)
from stigmergy.environment import GridConfig
from stigmergy.observations import OBSERVATION_MODES
from stigmergy.phase2b import _write_csv
from stigmergy.training import policy_digest, run_training


def budget_protocol(run, grid):
    """Derive and identify the separate development panel deterministically."""
    plan = load_protocol(run, grid)
    seen = Counter()
    seeds = []
    for row in plan["layouts"]:
        if row["allocation"] == "available":
            key = (row["orientation"], row["distance"] <= 13)
            if seen[key] < 2:
                seeds.append(row["seed"])
                seen[key] += 1
    if len(seeds) != 8:
        raise ValueError("need eight additional available development layouts")
    decision = ROOT / "docs/decisions/0021-candidate-j-seed-47-budget-check.md"
    return {"decision_sha256": digest(decision), "parent_protocol_sha256": digest(run / "protocol.json"),
            "map_seeds": seeds, "training_seed": 47, "action_seeds": list(ACTION_SEEDS),
            "requested_budgets": [300000, 600000]}


def evaluate(run, target, grid, plan):
    """Evaluate both fair pairs and check saved policy bytes and tensors."""
    rows, provenance = [], {}
    for budget, mode in product(plan["requested_budgets"], OBSERVATION_MODES):
        run_name = f"{mode}-seed-47"
        if budget == 300000:
            model, evidence = load_checkpoint(run / "training" / run_name, grid, 47, mode)
        else:
            folder = target / run_name
            record = read_json(folder / "summary.json")
            manifest = read_json(folder / "manifest.json")
            path = folder / "policy.zip"
            if (manifest["status"] != "completed" or
                    manifest["training_config"] != {**training_settings(47, mode), "total_transitions": budget} or
                    not record["checkpoint_roundtrip"] or record["actual_agent_transitions"] != 600064):
                raise ValueError(f"incompatible 600k training evidence in {folder}")
            evidence = {"path": str(path), "file_sha256": digest(path),
                        "parameter_sha256": record["final_parameter_sha256"]}
            model = PPO.load(path, device="cpu")
            model.policy.set_training_mode(False)
            if policy_digest(model) != evidence["parameter_sha256"]:
                raise ValueError(f"checkpoint tensor digest mismatch in {folder}")
        for map_seed, action_seed in product(plan["map_seeds"], plan["action_seeds"]):
            rows.append({"budget": budget, "mode": mode, **clean_episode(model, mode, grid, map_seed, action_seed)})
        check_frozen(model, evidence)
        provenance[f"{budget}-{mode}"] = evidence
    _write_csv(target / "episodes.csv", rows)
    summary = {}
    for budget, mode in product(plan["requested_budgets"], OBSERVATION_MODES):
        subset = [r for r in rows if r["budget"] == budget and r["mode"] == mode]
        summary[f"{budget}-{mode}"] = {"mean_deliveries": fmean(r["deliveries"] for r in subset),
                                      "completed": sum(r["completed"] for r in subset)}
    write_json(target / "summary.json",
               {"protocol_sha256": digest(target / "protocol.json"), "runner_sha256": digest(Path(__file__)),
                "episodes": len(rows), "results": summary, "checkpoints": provenance})


def main():
    """Freeze, train one input mode, or evaluate against the recorded panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", "evaluate"))
    parser.add_argument("confirmation_run", type=Path)
    parser.add_argument("--mode", choices=OBSERVATION_MODES)
    args = parser.parse_args()
    run = args.confirmation_run.resolve()
    target = run / "budget-check"
    grid = GridConfig(**read_json(GRID_PATH))
    plan = budget_protocol(run, grid)
    if args.stage == "freeze":
        target.mkdir()
        write_json(target / "protocol.json", plan)
    elif plan != read_json(target / "protocol.json"):
        raise ValueError("budget protocol no longer agrees with the recorded panel")
    elif args.stage == "train":
        if args.mode is None:
            parser.error("--mode is required for train")
        settings = target / f"{args.mode}.json"
        with settings.open("x", encoding="utf-8") as stream:
            import json

            json.dump({**training_settings(47, args.mode), "total_transitions": 600000}, stream)
        run_training(GRID_PATH, settings, target / f"{args.mode}-seed-47")
    else:
        evaluate(run, target, grid, plan)


if __name__ == "__main__":
    main()
