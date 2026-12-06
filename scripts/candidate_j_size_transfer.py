"""Measure clean 16×16 transfer of the five existing Candidate J policies.

The CLI accepts the frozen benchmark directory and the existing audit output
directory. It chooses four distinct layouts by seed and geometry before
scoring, then uses the original PPO checkpoint, local boundary mask, 58-value
local observation, and curriculum scoring helper. The only newly executed
episodes are clean evaluation rollouts. The outputs record geometry and
episode completion and contain no labels or trajectories. Run with
PYTHONPATH=src:scripts and the benchmark's pinned Python 3.12 CPU environment.
"""

import argparse
from dataclasses import replace
from itertools import count, product
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from candidate_j_boundary_screen import MaskedPredictor
from candidate_j_confirmation import check_frozen, write_json
from candidate_j_curriculum import score_episode
from candidate_j_labelled_pilot import verified_inputs
from stigmergy.environment import ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv

ACTIONS = (801, 1801)


def transfer_layouts(grid):
    """Choose the first physical seed in each orientation and distance stratum."""
    layouts = {}
    world = ResourceRetrievalEnv(grid)
    try:
        for seed in count(16000):
            world.reset(seed=seed)
            cells = np.argwhere(world.food > 0)
            orientation = "horizontal" if cells[0, 0] == cells[1, 0] else "vertical"
            distance = int(np.maximum(cells - 1, 0).sum(axis=1).min())
            stratum = "near" if distance <= 20 else "far"
            layouts.setdefault((orientation, stratum), {
                "map_seed": seed, "food": cells.tolist(), "distance_from_nest": distance,
                "orientation": orientation, "distance_stratum": stratum,
            })
            if len(layouts) == 4:
                return list(layouts.values())
    finally:
        world.close()


def run(benchmark, audit):
    """Score all 40 transfer keys, checking original checkpoint hashes."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, benchmark_hash, original_grid, _, _ = verified_inputs(benchmark)
    grid = replace(original_grid, size=16)
    layouts = transfer_layouts(grid)
    # Write geometry before fitting or scoring any transfer outcome.
    write_json(audit / "size-transfer-protocol.json", {
        "benchmark_protocol_sha256": benchmark_hash, "grid_size": grid.size, "layouts": layouts,
        "action_seeds": list(ACTIONS), "policy_seeds": sorted(map(int, plan["checkpoints"])),
        "agent_density": grid.n_agents / grid.size ** 2, "reference_density": original_grid.n_agents / original_grid.size ** 2,
    })
    rows = []
    for seed, checkpoint in sorted(plan["checkpoints"].items()):
        model = MaskablePPO.load(checkpoint["path"], device="cpu")
        check_frozen(model, checkpoint)
        policy = MaskedPredictor(model)
        for layout, action_seed in product(layouts, ACTIONS):
            values = score_episode(policy, "full", grid, layout["map_seed"], action_seed)
            rows.append({"training_seed": int(seed), **layout, **values, "reached_deadline": values["steps"] == grid.horizon,
                         "checkpoint_file_sha256": checkpoint["file_sha256"]})
        check_frozen(model, checkpoint)
        print(f"Checked clean 16×16 transfer for frozen policy {seed}", flush=True)
    keys = {(r["training_seed"], r["map_seed"], r["action_seed"]) for r in rows}
    if len(rows) != 40 or len(keys) != 40:
        raise ValueError("incomplete transfer scoring")
    _write_csv(audit / "size-transfer-episodes.csv", rows)
    write_json(audit / "size-transfer-summary.json", {"episodes": len(rows),
        "mean_team_deliveries": fmean(r["deliveries"] for r in rows),
        "picked_up": sum(r["first_pickup"] is not None for r in rows),
        "returned_food": sum(r["first_delivery"] is not None for r in rows),
        "completed": sum(r["completed"] for r in rows),
        "reached_deadline": sum(r["reached_deadline"] for r in rows),
        "by_policy": {seed: fmean(r["deliveries"] for r in rows if r["training_seed"] == int(seed))
                      for seed in sorted(plan["checkpoints"])}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.benchmark, args.output)
