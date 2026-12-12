"""Freeze and train the Decision 0052 independent Candidate J panel.

Run from the repository root with PYTHONPATH=src:scripts and four paths
as in output/review2/candidate-j-progress-confirmation/README.md. Read the
three previous training protocols, excluding their physical food pairs
and all target layouts from this shorter development panel. The frozen
JSON records the 12x12 geometry, new seed keys, source hashes and training
settings before any job runs. Existing mixed PPO training checks completed
jobs and preserves failed attempts when resuming. Never score here.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

from candidate_j_confirmation import ROOT, digest, read_json, write_json
from candidate_j_cooldown_training import INVENTORY, fresh_layouts
from candidate_j_mixed_curriculum import job_name, settings, train_job
from candidate_j_persistent_search_loop import verified_table
from candidate_j_pickup_confirmation_training import read_frozen as prior_plan

DECISION = ROOT / "docs/decisions/0052-candidate-j-progress-confirmation.md"
REFERENCE = ROOT / "output/review2/candidate-j-repeat-trips/handoff"
SEEDS = (457, 467, 477, 487, 497)
ACTIONS = (1019, 2019, 3019)
JOBS = tuple((s, "mixed", "full") for s in SEEDS)
FOOD = (((3, 9), (3, 10)), ((11, 0), (11, 1)), ((1, 11), (2, 11)), ((9, 3), (10, 3)),
        ((7, 6), (7, 7)), ((11, 2), (11, 3)), ((6, 7), (7, 7)), ((10, 3), (11, 3)))


def scoring_layouts(old, middle, recent):
    """Reproduce the balanced stratum selection with all three panels excluded."""
    panels = {**old["layouts"], "cooldown": middle["layouts"]["shorter"],
              "pickup": recent["layouts"]["shorter"]}
    layouts = fresh_layouts({**old, "layouts": panels}, read_json(INVENTORY)["layouts"])
    if tuple(tuple(map(tuple, layout["food"])) for layout in layouts) != FOOD:
        raise ValueError("physical allocation differs from Decision 0052")
    return [{**row, "seed": 33000 + i} for i, row in enumerate(layouts)]


def declaration(previous, cooldown, pickup):
    """Refuse any change to the source controllers or the base training schedule."""
    parent, sha = prior_plan(previous, cooldown, pickup)
    archive = ROOT / "output/review2/candidate-j-pickup-confirmation/evidence"
    prior = read_json(verified_table(archive, "protocol.json"))
    ref_path = verified_table(REFERENCE, "protocol.json")
    ref = read_json(ref_path)
    if sha != prior["training_protocol_sha256"] or digest(archive / "protocol.json") != ref["source_protocol"]:
        raise ValueError("earlier training protocol mismatch")
    sources = dict(parent["frozen_sources"])
    for name, field in (("candidate_j_progress_handoff.py", "runner"),
                        ("candidate_j_repeat_trip_audit.py", "replay_runner")):
        if digest(ROOT / "scripts" / name) != ref[field]:
            raise ValueError("controller or rollout helper changed")
        sources[name] = ref[field]
    for name in ("candidate_j_persistent_search_loop.py", "candidate_j_timeout_confirmation.py",
                 "candidate_j_seed_317_paths.py", "candidate_j_confirmation.py"):
        sources[name] = digest(ROOT / "scripts" / name)
    training = {job_name(j): settings((j[0], 500000, "full")) for j in JOBS}
    baseline = parent["training"]["seed-407_mixed_full"]
    for job in JOBS:
        if training[job_name(job)] != {**baseline, "seed": job[0]}:
            raise ValueError("mixed PPO settings changed")
    layouts = scoring_layouts(read_json(previous / "protocol.json"), read_json(cooldown / "protocol.json"), parent)
    return {"decision_sha256": digest(DECISION), "trainer_sha256": digest(Path(__file__)),
            "prior_training_sha256": sha, "reference_sha256": digest(ref_path), "frozen_sources": sources,
            "policy_seeds": list(SEEDS), "training": training, "layouts": {"shorter": layouts},
            "actions": {"shorter": list(ACTIONS)},
            **{k: parent[k] for k in ("benchmark_protocol_sha256", "visible_strength_cutoff",
                                      "strength_model_sha256", "layout_inventory_sha256", "grid",
                                      "warmup_panels", "thresholds", "actual_agent_transitions",
                                      "mixed_reset_period", "early_target_snapshot")}}


def read_frozen(previous, cooldown, pickup, work):
    """Verify the on-disk declaration before resume or scoring."""
    path = work / "protocol.json"
    plan = read_json(path)
    if plan != declaration(previous, cooldown, pickup):
        raise ValueError("confirmation declaration changed")
    return plan, digest(path)


def run(previous, cooldown, pickup, work, workers):
    """Freeze first, then train or validate all five independent policies."""
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "protocol.json").exists():
        write_json(work / "protocol.json", declaration(previous, cooldown, pickup))
    plan, sha = read_frozen(previous, cooldown, pickup, work)
    print("Frozen", sha, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(train_job, work, job, plan, sha): job for job in JOBS}
        for future in as_completed(pending):
            future.result()
            print("Verified", job_name(pending[future]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "cooldown", "pickup", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
