"""Freeze the new Candidate J confirmation layouts and train five clean policies.

Use the pinned CPU stack and PYTHONPATH=src:scripts. Take the Decision 0026
curriculum work directory and a new confirmation directory. Validate eight
explicit food pairs against archived geometry. Reuse Decision 0026's
full-input training settings with fresh seeds. Keep the score-only
layouts out of training. Record a protocol before invoking the existing
curriculum worker, which preserves failed attempts on restart.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import multiprocessing
from pathlib import Path

import numpy as np

from candidate_j_confirmation import PREVIOUS_MAPS, ROOT, digest, read_json, write_json
from candidate_j_curriculum import ARCHIVE, load_plan, settings, tag, train_job
from stigmergy.environment import GridConfig, ResourceRetrievalEnv

DECISION = ROOT / "docs/decisions/0034-candidate-j-timeout-confirmation.md"
SEEDS = (207, 217, 227, 237, 247)
ACTIONS = (902, 1902, 2902)
JOBS = tuple((seed, "curriculum", "full") for seed in SEEDS)
FOOD = (((4, 8), (4, 9)), ((10, 2), (10, 3)), ((2, 10), (3, 10)), ((8, 4), (9, 4)),
        ((5, 8), (5, 9)), ((9, 4), (9, 5)), ((4, 9), (5, 9)), ((8, 5), (9, 5)))


def fresh_layouts(parent, inventory):
    """Return the fixed eight short layouts after checking physical identities."""
    grid = GridConfig(**parent["grid"])
    excluded = {tuple(map(tuple, row["food"])) for row in inventory}
    excluded.update(tuple(map(tuple, row["food"])) for panel in parent["warmup_panels"].values() for row in panel)
    recorded_seeds = set(PREVIOUS_MAPS)
    for path in (ROOT / "configs").rglob("*.json"):
        for key, value in read_json(path).items():
            if "map_seeds" in key and isinstance(value, list):
                recorded_seeds.update(seed for seed in value if isinstance(seed, int))
    independent = ResourceRetrievalEnv(replace(grid, food_layout="independent"))
    try:
        for seed in sorted(recorded_seeds):
            independent.reset(seed=seed)
            excluded.add(tuple(map(tuple, np.argwhere(independent.food > 0).tolist())))
    finally:
        independent.close()
    if (len(inventory) != 72 or sum(row["allocation"] == "final" for row in inventory) != 12
            or len(set(FOOD)) != 8 or set(FOOD) & excluded):
        raise ValueError("fresh layout intersects an earlier or reserved physical layout")

    cases = []
    world = ResourceRetrievalEnv(grid)
    try:
        for seed, food in enumerate(FOOD, 30000):
            cells = [list(cell) for cell in food]
            world.reset(seed=seed, options={"food_positions": cells})
            distance = min(max(r - 1, 0) + max(c - 1, 0) for r, c in food)
            orientation = "horizontal" if food[0][0] == food[1][0] else "vertical"
            if (sum(abs(a - b) for a, b in zip(*food, strict=True)) != 1
                    or np.argwhere(world.food > 0).tolist() != cells):
                raise ValueError("expected a valid adjacent two-cell layout")
            cases.append({"seed": seed, "food": cells, "distance": distance, "orientation": orientation})
    finally:
        world.close()
    if Counter((r["distance"], r["orientation"]) for r in cases) != {
        (d, o): 2 for d in (10, 11) for o in ("vertical", "horizontal")
    }:
        raise ValueError("fresh layout panel is unbalanced")
    return cases


def declaration(curriculum):
    """Build the training and physical-layout declaration from verified sources."""
    parent, parent_hash = load_plan(curriculum)
    inventory_path = ARCHIVE / "candidate-j-confirmation" / "protocol.json"
    benchmark_path = ARCHIVE / "candidate-j-curriculum-benchmark" / "protocol.json"
    source = Path(__file__).resolve()
    return {
        "decision_sha256": digest(DECISION), "training_runner_sha256": digest(source),
        "curriculum_protocol_sha256": parent_hash, "target_inventory_sha256": digest(inventory_path),
        "benchmark_protocol_sha256": digest(benchmark_path),
        "grid": parent["grid"], "warmup_panels": parent["warmup_panels"], "thresholds": parent["thresholds"],
        "actual_agent_transitions": parent["actual_agent_transitions"],
        "training": {tag(job): settings((job[0], 500000, "full")) for job in JOBS},
        "layouts": fresh_layouts(parent, read_json(inventory_path)["layouts"]),
        "action_seeds": list(ACTIONS),
    }


def read_frozen(curriculum, output):
    """Reject changed protocol, training settings or physical layout evidence."""
    path = output / "training-protocol.json"
    saved = read_json(path)
    if saved != declaration(curriculum):
        raise ValueError("confirmation training protocol changed after freezing")
    return saved, digest(path)


def run(curriculum, output, workers):
    """Freeze the full panel, then train or verify every declared seed."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "training-protocol.json"
    if not path.exists():
        write_json(path, declaration(curriculum))
    plan, protocol_hash = read_frozen(curriculum, output)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(train_job, output, job, plan, protocol_hash): job[0] for job in JOBS}
        for future in as_completed(futures):
            future.result()
            print(f"Verified new curriculum checkpoint for policy seed {futures[future]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.curriculum, args.output, args.workers)
