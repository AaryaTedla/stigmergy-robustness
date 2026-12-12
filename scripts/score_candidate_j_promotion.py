"""Score the final shared PPO schedules from Decision 0055 on clean maps.

Pass the frozen 0052 work, benchmark, 0055 work and a new evidence folder.
Reuse the normal simulator's clean pass with no intervention. All four
agents count. Waiting ends for each individual after its first pickup.
Verify the earlier short panel against archived trajectories and rescore
the first case in each band. The output includes episode scores, sampled
training entropy diagnostics and per-band development decisions. No
detector records, perturbations or held-out evaluation are generated.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

from candidate_j_confirmation import check_frozen, digest, read_json
from candidate_j_medium_promotion import SEEDS, checked, protocol
from candidate_j_search_audit import SOURCE, bind, verified_table, csv_rows, UNDEFENDED
from candidate_j_seed_317_paths import PathTrace
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_recovery import rollout
from stigmergy.environment import GridConfig

MODES = ("mixed", "promotion")


def score(job):
    """Sample matched actions and count progress in world steps, starting at one."""
    seed, mode, layout, actions, grid, scenario, checkpoint = job
    actor = predictor(checkpoint)
    rows = []
    for a in actions:
        trace = PathTrace()
        result = rollout(actor, grid, scenario, (seed, layout["seed"], a), "clean", UNDEFENDED,
                         layout["food"], explicit_food=layout["band"] == "shorter", audit_observer=trace)
        picked = [trace.first_pickup(i) for i in range(4)]
        seen = [trace.first_sighting(i) for i in range(4)]
        times = [p or result["steps"] for p in picked]
        waits = sum(int(trace.actions[t][1][i] == 0) for i in range(4) for t in range(times[i]))
        # Pre-action occupancy distinguishes waiting from moving along
        # the same edge. Global positions are available only to this audit.
        paths = [[tuple(frame[i]) for frame in trace.path[:t]] for i, t in enumerate(times)]
        cells = sum(len(set(path)) for path in paths)
        edges = sum(int(r in (0, 11) or c in (0, 11)) for path in paths for r, c in path)
        reversals = sum(int(a == c and a != b) for path in paths
                        for a, b, c in zip(path, path[1:], path[2:]))
        closest = min(int(abs(r-x) + abs(c-y)) for path in paths for r, c in set(path)
                      for x, y in layout["food"])
        delivery = next((t for t, flags in enumerate(trace.deliveries, 1) if any(flags)), None)
        rows.append(dict(seed=seed, mode=mode, band=layout["band"], layout=layout["seed"], action=a,
                         steps=result["steps"], first_sight=min((t for t in seen if t is not None), default=None),
                         first_pickup=min(filter(None, picked), default=None), first_delivery=delivery,
                         delivered=result["total_delivered"], waits=waits, search_steps=sum(times),
                         mean_cells=cells / 4, edge_steps=edges, reversals=reversals, closest=closest,
                         local_sha256=result["local_sha256"]))
    check_frozen(actor.model, checkpoint)
    return rows


def overview(rows, entries):
    """Report both clean rates, including failed promotion and empty denominators."""
    table = []
    passes = all(entry["passed"] for entry in entries.values())
    for seed, band in product(SEEDS, ("shorter", "distant")):
        for mode in MODES:
            group = [r for r in rows if (r["seed"], r["band"], r["mode"]) == (seed, band, mode)]
            pickups = sum(r["first_pickup"] is not None for r in group)
            returns = sum(r["delivered"] > 0 for r in group)
            mean = fmean(r["delivered"] for r in group)
            if mode == "mixed":
                base = mean
            ok = pickups >= 0.8 * len(group) and returns >= 0.8 * pickups
            if mode == "promotion":
                passes &= ok and (seed != 477 or base - mean <= 5)
            table.append(dict(seed=seed, band=band, mode=mode, cases=len(group),
                              sighted=sum(r["first_sight"] is not None for r in group),
                              pickups=pickups, returns=returns, mean_delivered=mean, delta=mean-base,
                              wait_fraction=sum(r["waits"] for r in group)/sum(r["search_steps"] for r in group),
                              clean_rates_pass=ok))
    return table, passes


def run(old, benchmark, work, output, workers):
    """Verify frozen recipes and complete paired panels, then save checked evidence."""
    plan = read_json(work / "protocol.json")
    if plan != protocol(old, benchmark):
        raise ValueError("promotion protocol drift")
    _, fixture, weights = bind(old, benchmark)
    jobs, repeats, entropy, entries, hashes = [], [], [], {}, {}
    for seed in SEEDS:
        attempt, state = checked(work, plan, seed)
        entries[str(seed)] = state["entry"]
        candidate = dict(path=str(attempt / "final.zip"), **state["snapshots"]["final"])
        for mode, checkpoint in zip(MODES, [weights[seed, "final"], candidate], strict=True):
            hashes[f"{seed}-{mode}"] = checkpoint["file_sha256"]
            with Path(checkpoint["path"]).with_name("progress.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["train/entropy_loss"]:
                        entropy.append(dict(seed=seed, mode=mode, logged_at=int(r["time/total_timesteps"]),
                                            mean_entropy=-float(r["train/entropy_loss"])))
            for band, layouts in plan["layouts"].items():
                for layout in layouts:
                    args = (seed, mode, {**layout, "band": band}, plan["actions"][band],
                            GridConfig(**plan["grid"]), scenario_config(fixture), checkpoint)
                    jobs.append(args)
                    if layout == layouts[0]:
                        repeats.append((*args[:3], args[3][:1], *args[4:]))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = [row for block in pool.map(score, jobs) for row in block]
        again = [block[0] for block in pool.map(score, repeats)]
    saved = {(int(r["training_seed"]), int(r["map_seed"]), int(r["action_seed"])): r
             for r in csv_rows(verified_table(SOURCE / "evidence", "episodes.csv"))
             if r["arm"] == UNDEFENDED and r["scenario"] == "clean"}
    expected = {(s, m, l["seed"], a) for s, m, l, actions, *_ in jobs for a in actions}
    actual = {(r["seed"], r["mode"], r["layout"], r["action"]) for r in rows}
    if len(rows) != 176 or expected != actual or len(again) != 8 or any(r not in rows for r in again):
        raise ValueError("missing keys or failed independent repeat")
    for r in rows:
        if r["band"] == "shorter" and r["mode"] == "mixed":
            ref = saved[r["seed"], r["layout"], r["action"]]
            if (r["local_sha256"] != ref["local_sha256"] or r["delivered"] != int(ref["total_delivered"])):
                raise ValueError("original shorter trajectory changed")
    for seed in SEEDS:
        checked(work, plan, seed)
    table, passed = overview(rows, entries)
    finish_files(output, dict(training=digest(work / "protocol.json"), runner=digest(Path(__file__)),
                              checkpoints=hashes), {"episodes": rows, "repeat": again, "per-band": table,
                              "entropy": entropy}, dict(entries=entries, advance=passed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "benchmark", "work", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    run(**vars(parser.parse_args()))
