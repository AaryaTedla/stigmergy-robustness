"""Build portable Candidate J presentation frames without training or writing labels.

From the root, use the pinned PPO environment and PYTHONPATH=src:scripts:output/demo.
Supply the old training directory, benchmark and promotion work as positional
arguments followed by a temporary JSON destination. This presentation adapter
reruns only the illustrated development keys, verifies their local trajectory
hashes against published rows and replays the executed moves for the global
view. That second pass must match all positions and pickup/return events.
The old review scenes are read directly from the original verified replay.
Frames use four row-major cell indices, a carrying bitmask, team and honest
deliveries, two stocks and two 12x12 fields scaled to bytes for display only.
No simulator-only state goes to controllers. See README.md for reproduction.
"""

import argparse
from base64 import b64encode
from pathlib import Path

import numpy as np

import demo
from candidate_j_confirmation import ROOT, check_frozen, digest, read_json, write_json
from candidate_j_medium_promotion import checked, protocol
from candidate_j_progress_handoff import ProgressHandoff
from candidate_j_repeat_escape import RepeatEscape
from candidate_j_repeat_trip_audit import episode, PickupTrace
from candidate_j_search_audit import SOURCE, bind, verified_table, csv_rows, UNDEFENDED
from candidate_j_seed_317_paths import PathTrace
from candidate_j_timeout_confirmation import predictor, scenario_config
from candidate_j_timeout_recovery import rollout
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.trajectories import matched_attack_configs

REPORT = ROOT / "output/review2/candidate-j-promotion-and-escape"


def compact(frames, selected, fingerprint):
    """Check conservation at each step and encode the two 50-unit food cells."""
    cells = np.flatnonzero(frames[0]["food"]).tolist()
    stream = bytearray()
    for step, frame in enumerate(frames):
        food = np.asarray(frame["food"]).ravel()[cells].tolist()
        if (frame["step"] != step or len(cells) != 2 or frame["honest"] > frame["team"]
                or sum(food) + sum(frame["carrying"]) + frame["team"] != 100):
            raise ValueError("invalid frame")
        stream.extend(12*r+c for r, c in frame["positions"])
        stream.extend([sum(int(v) << i for i, v in enumerate(frame["carrying"])),
                       frame["team"], frame["honest"], *food])
        stream.extend(np.rint(np.asarray(frame["fields"])*25.5).astype(np.uint8).tobytes())
    if len(stream) != 297*len(frames) or not frames[-1]["done"]:
        raise ValueError("incomplete replay")
    return dict(food=cells, selected=selected, steps=len(frames)-1, hash=fingerprint,
                frames=b64encode(stream).decode("ascii"))


def reconstruct(grid, config, layout, case, trace, row):
    """Rebuild both fields after every verified joint move with the original simulator."""
    world = ResourceRetrievalEnv(grid, attack_config=matched_attack_configs(config)[case])
    try:
        world.reset(seed=layout["seed"], options={"food_positions": layout["food"]})
        selected = row["audit_selected_agents"].split(",")
        counts = [0]*4
        frames = [demo.snapshot(world, counts, selected)]
        for t, (_, moves) in enumerate(trace.actions):
            _, _, _, _, info = world.step(dict(zip(world.possible_agents, moves, strict=True)))
            if not np.array_equal(world.positions, trace.path[t+1]):
                raise ValueError("path mismatch")
            for i, agent in enumerate(world.possible_agents):
                if (info[agent]["picked_up"] != trace.pickups[t][i]
                        or info[agent]["delivered"] != trace.deliveries[t][i]):
                    raise ValueError("event mismatch")
                counts[i] += int(info[agent]["delivered"])
            frames.append(demo.snapshot(world, counts, selected))
        if frames[-1]["honest"] != row["honest_delivered"] or frames[-1]["team"] != row["total_delivered"]:
            raise ValueError("delivery mismatch")
        return compact(frames, int(selected[0].split("_")[1]), row["local_sha256"])
    finally:
        world.close()


def prepare(old, benchmark, work, output):
    """Bind published controls and two independent screens to fixed example keys."""
    plan, fixture, weights = bind(old, benchmark)
    spec = read_json(work / "protocol.json")
    if spec != protocol(old, benchmark) or spec != read_json(verified_table(REPORT / "training", "protocol.json")):
        raise ValueError("training protocol changed")
    folder, state = checked(work, spec, 497)
    if state != read_json(verified_table(REPORT / "training", "seed-497.json")):
        raise ValueError("promotion checkpoint mismatch")
    new = dict(path=str(folder / "final.zip"), **state["snapshots"]["final"])
    grid, config = GridConfig(**plan["grid"]), scenario_config(fixture)
    meta, history = demo.load_data()
    source = digest(demo.HERE / "replay.json.gz")
    if source != "640d5eb83bad83dfb37a68bb322230123c7f17cc636ea2f0de0a944c2112c332":
        raise ValueError("last review replay changed")
    scenes = {case: compact(history[case], 0, source) for case in ("injection_disabled", "attacked")}
    clean = list(csv_rows(verified_table(REPORT / "clean", "episodes.csv")))
    for band, m, a in (("shorter", 33001, 3019), ("distant", 1132, 801)):
        layout = next(r for r in spec["layouts"][band] if r["seed"] == m)
        for mode, weight in (("mixed", weights[497, "final"]), ("promotion", new)):
            actor, trace = predictor(weight), PathTrace()
            row = rollout(actor, grid, config, (497, m, a), "clean", UNDEFENDED, layout["food"],
                          explicit_food=band == "shorter", audit_observer=trace)
            saved, = [r for r in clean if (r["seed"], r["mode"], r["layout"], r["action"])
                      == ("497", mode, str(m), str(a))]
            if row["local_sha256"] != saved["local_sha256"] or row["total_delivered"] != int(saved["delivered"]):
                raise ValueError("clean reference changed")
            scenes[band+mode] = reconstruct(grid, config, layout, "clean", trace, row)
            check_frozen(actor.model, weight)
    weight = weights[467, "final"]
    actor = predictor(weight)
    layout = next(r for r in plan["layouts"]["shorter"] if r["seed"] == 33003)
    for name, arm, rule, case in (("control", UNDEFENDED, None, "injection_disabled"),
                                   ("ppo", UNDEFENDED, None, "attacked"),
                                   ("handoff", "progress_handoff", ProgressHandoff, "attacked"),
                                   ("escape", "repeat_escape", RepeatEscape, "attacked")):
        trace = PickupTrace() if rule else PathTrace()
        row = episode(actor, plan, fixture, (467, 33003, 3019), layout, case, rule, trace)
        directory = REPORT / "escape" if name == "escape" else SOURCE / "evidence"
        saved, = [r for r in csv_rows(verified_table(directory, "episodes.csv"))
                  if (r["group_id"], r["scenario"], r["arm"]) == (row["group_id"], case, arm)]
        if row["local_sha256"] != saved["local_sha256"] or row["honest_delivered"] != int(saved["honest_delivered"]):
            raise ValueError("paired reference changed")
        scenes[name] = reconstruct(grid, config, layout, case, trace, row)
        check_frozen(actor.model, weight)
    for k, item in scenes.items():
        print(k, item["steps"], item["food"])
    write_json(output, dict(scenes=scenes, weights=[w["file_sha256"] for w in
                           (weights[497, "final"], new, weight)], review=meta["group_id"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "benchmark", "work", "output"):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
