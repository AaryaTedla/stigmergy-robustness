"""Freeze and train the fresh Candidate J initial-cooldown comparison panel.

With the pinned CPU environment and PYTHONPATH=src:scripts, pass the prior
alarm-gate training directory and a new work directory. Layout identity is
the sorted pair of food cells on the fixed 12×12 grid and nest. Reserve
and prior layout identities are used for exclusion only. Reuse the old
mixed curriculum with new policy seeds and keep evaluation coordinates out
of training. Completed jobs are verified against the saved declaration.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
import multiprocessing
from pathlib import Path

import numpy as np

from candidate_j_confirmation import PREVIOUS_MAPS, ROOT, digest, read_json, write_json
from candidate_j_mixed_curriculum import job_name, settings, train_job
from candidate_j_persistent_search_loop import verified_table
from stigmergy.environment import GridConfig, ResourceRetrievalEnv

DECISION = ROOT / "docs/decisions/0043-candidate-j-initial-search-cooldown.md"
REPORTS = ROOT / "output/review2"
REFERENCE = REPORTS / "candidate-j-alarm-gate-transfer/recovery"
INVENTORY = REPORTS / "candidate-j-labelled-pilot/layout-groups.json"
SEEDS = (357, 367, 377, 387, 397)
ACTIONS = (1009, 2009, 3009)
JOBS = tuple((seed, "mixed", "full") for seed in SEEDS)
COOLDOWN = 32


def food_identity(layout):
    """Return the two sorted resource coordinates for physical comparison."""
    return tuple(sorted(map(tuple, layout["food"])))


def independent_layouts(grid):
    """Recover the same legacy seed exclusion used for the earlier shorter panel."""
    seeds = set(PREVIOUS_MAPS)
    for path in sorted((ROOT / "configs").rglob("*.json")):
        for key, value in read_json(path).items():
            if "map_seeds" in key and isinstance(value, list):
                seeds.update(seed for seed in value if isinstance(seed, int))
    world = ResourceRetrievalEnv(replace(grid, food_layout="independent"))
    try:
        layouts = set()
        for seed in sorted(seeds):
            world.reset(seed=seed)
            layouts.add(tuple(map(tuple, np.argwhere(world.food > 0).tolist())))
        return layouts
    finally:
        world.close()


def fresh_layouts(prior, inventory):
    """Select two unseen pairs for each distance and orientation before scoring."""
    grid = GridConfig(**prior["grid"])
    target = {food_identity(row) for row in inventory}
    if len(target) != 72 or sum(row["allocation"] == "final" for row in inventory) != 12:
        raise ValueError("expected the frozen 72-layout physical inventory")
    excluded = target | independent_layouts(grid)
    for panels in (prior["layouts"], prior["warmup_panels"]):
        excluded.update(food_identity(row) for panel in panels.values() for row in panel)

    bins = {}
    for orientation, (dr, dc) in (("horizontal", (0, 1)), ("vertical", (1, 0))):
        for r, c in product(range(grid.size - dr), range(grid.size - dc)):
            distance = max(r - 1, 0) + max(c - 1, 0)
            pair = ((r, c), (r + dr, c + dc))
            if distance in (10, 11) and pair not in excluded:
                bins.setdefault((distance, orientation), []).append(pair)

    cases = []
    world = ResourceRetrievalEnv(grid)
    try:
        for (distance, orientation), candidates in sorted(bins.items()):
            ordered = sorted(candidates)
            n = len(ordered)
            if n < 3:
                raise ValueError("insufficient unseen layouts for a balanced panel")
            for index in (n // 3, 2 * n // 3):
                cells = [list(cell) for cell in ordered[index]]
                seed = 31000 + len(cases)
                world.reset(seed=seed, options={"food_positions": cells})
                if np.argwhere(world.food > 0).tolist() != cells:
                    raise ValueError("fresh explicit layout differs from declared resource cells")
                cases.append({"seed": seed, "food": cells, "distance": distance, "orientation": orientation})
    finally:
        world.close()
    if (Counter((r["distance"], r["orientation"]) for r in cases) != {
            (d, o): 2 for d, o in product((10, 11), ("horizontal", "vertical"))}
            or len({food_identity(r) for r in cases}) != 8
            or any(food_identity(r) in excluded for r in cases)):
        raise ValueError("fresh physical panel is incomplete or overlaps earlier layouts")
    return cases


def declaration(previous):
    """Bind earlier settings, scoring cases and the unchanged benchmark."""
    old_path = previous / "protocol.json"
    source_path = verified_table(REFERENCE, "protocol.json")
    source = read_json(source_path)
    old = read_json(old_path)
    if source["training_protocol_sha256"] != digest(old_path) or source["frozen_training_protocol"] != old:
        raise ValueError("earlier training protocol differs from Decision 0041")
    training = {job_name(job): settings((job[0], 500000, "full")) for job in JOBS}
    original = old["training"]["seed-307_mixed_full"]
    for seed, record in zip(SEEDS, training.values(), strict=True):
        if record != {**original, "seed": seed}:
            raise ValueError("settings changed beyond the training seed")
    script = Path(__file__).resolve()
    return {"decision_sha256": digest(DECISION), "training_runner_sha256": digest(script),
            "mixed_trainer_sha256": digest(script.with_name("candidate_j_mixed_curriculum.py")),
            "prior_training_protocol_sha256": digest(old_path), "reference_protocol_sha256": digest(source_path),
            "layout_inventory_sha256": digest(INVENTORY), "policy_seeds": list(SEEDS),
            "initial_search_free_decisions": COOLDOWN, "training": training,
            **{k: old[k] for k in ("benchmark_protocol_sha256", "visible_strength_cutoff", "strength_model_sha256",
                                   "grid", "warmup_panels", "thresholds", "actual_agent_transitions",
                                   "mixed_reset_period", "early_target_snapshot")},
            "layouts": {"shorter": fresh_layouts(old, read_json(INVENTORY)["layouts"])},
            "actions": {"shorter": list(ACTIONS)}}


def read_frozen(previous, work):
    """Return the accepted protocol and fail if its settings or sources drifted."""
    path = work / "protocol.json"
    plan = read_json(path)
    if plan != declaration(previous):
        raise ValueError("cooldown experiment differs from its frozen declaration")
    return plan, digest(path)


def run(previous, work, workers):
    """Freeze the protocol, then train or resume the five declared PPO jobs."""
    work.mkdir(parents=True, exist_ok=True)
    path = work / "protocol.json"
    if not path.exists():
        write_json(path, declaration(previous))
    plan, fingerprint = read_frozen(previous, work)
    print(f"Frozen fresh map seeds {[row['seed'] for row in plan['layouts']['shorter']]}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(train_job, work, job, plan, fingerprint): job[0] for job in JOBS}
        for future in as_completed(jobs):
            future.result()
            print(f"Verified checkpoint for seed {jobs[future]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.previous, args.work, args.workers)
