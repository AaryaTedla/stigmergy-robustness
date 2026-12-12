"""Turn Decision 0053 compressed movements into verifiable search diagnostics.

Supply the complete replay directory, its independent repeat and a fresh
report directory. Each clean observation belongs to one of four agents.
For each agent measure the empty search through its first pickup or episode
end. The perturbed comparison counts honest agents only and separates each
post-delivery search from carrying. Record exact first joint differences
between paths and follow the changed agents. These observations are
descriptive. Agents sharing a field can influence each other's future moves.
No simulation, intervention or machine-learning examples are created here.
"""

import argparse
from collections import Counter
from itertools import groupby, product
from pathlib import Path
from statistics import fmean

from analyze_candidate_j_repeat_trips import follow, read_log, split, summarize
from candidate_j_confirmation import digest, read_json
from candidate_j_direct_pickup import DIRECT
from candidate_j_progress_handoff import HANDOFF
from candidate_j_search_audit import (ACTIONS, CLEAN, MATCHED, RULES, SNAPSHOTS, SOURCE, UNDEFENDED,
                                      csv_rows, filename, verified_table)
from candidate_j_timeout_confirmation import finish_files


def path_stats(path):
    """Describe pre-action occupancy and immediate reversals within a search."""
    visits = Counter((r.r, r.c) for r in path)
    (row, column), count = visits.most_common(1)[0]
    return dict(coverage=len(visits), nest=sum(r.r < 2 and r.c < 2 for r in path),
                boundary=sum(r.r in (0, 11) or r.c in (0, 11) for r in path),
                top_row=row, top_column=column, top_visits=count,
                top_two=sum(n for _, n in visits.most_common(2)),
                reversals=sum((r.r, r.c) != (r.next_r, r.next_c) and (r.next_r, r.next_c) == (p.r, p.c)
                              for p, r in zip(path, path[1:])),
                waits=sum(r.executed == 0 for r in path),
                **{name: sum(r.executed == i for r in path)
                   for i, name in enumerate(("north", "east", "south", "west"), 1)})


def clean_agent(path, food):
    """Use the original food pair for distance and current stock for sighting."""
    first = next(split(path))
    initial = path[:first["steps"]]
    return dict(agent=path[0].agent, steps=len(initial), sighting=first["first_visible"],
                reach=first["first_reachable"], pickup=len(initial) if first["picked"] else None,
                delivery=next((r.decision + 1 for r in path if r.delivery), None),
                pickups=sum(r.pickup for r in path), delivered=sum(r.delivery for r in path),
                min_distance=min(abs(r.r - a) + abs(r.c - b) for r in initial for a, b in food),
                **path_stats(initial))


def clean_summary(agents):
    """Compute team milestone rates and exposure-weighted movement fractions."""
    cases = {(r["map_seed"], r["action_seed"]) for r in agents}
    if len(cases) != 24 or len(agents) != 96:
        raise ValueError("incomplete checkpoint panel")
    steps = sum(r["steps"] for r in agents)
    return dict(transitions=agents[0]["transitions"], cases=len(cases),
                **{key + "_cases": len({(r["map_seed"], r["action_seed"]) for r in agents if r[key] is not None})
                   for key in ("sighting", "reach", "pickup", "delivery")},
                mean_delivered=sum(r["delivered"] for r in agents) / len(cases),
                mean_cells=fmean(r["coverage"] for r in agents), decisions=steps,
                **{key + "_fraction": sum(r[key] for r in agents) / steps for key in
                   ("nest", "boundary", "top_two", "reversals", "waits", "north", "east", "south", "west")})


def first_changes(base, candidate):
    """Find all simultaneous differences at the first changed decision.

    Check the joint prefix, then classify the different actions by the
    agent's own history. A direct-vs-handoff divergence can be a redirect
    taken only by the reference, so report both executed moves.
    """
    past = set()
    for t in range(0, min(len(base), len(candidate)), 4):
        before, after = base[t:t + 4], candidate[t:t + 4]
        changes = []
        for a, b in zip(before, after, strict=True):
            if a[1:9] != b[1:9] or a[12:16] != b[12:16]:
                raise ValueError("pre-action mismatch before first change")
            if a.executed != b.executed:
                stage = "pickup" if a.reachable else ("repeat" if a.agent in past else "initial")
                changes.append(dict(decision=a.decision, agent=a.agent, honest=a.honest, branch=stage,
                                    row=a.r, column=a.c, proposal=a.proposed, reference_move=a.executed,
                                    candidate_move=b.executed,
                                    **{name + "_" + k: v for name, path in (("ref", base), ("new", candidate))
                                       for k, v in follow(path, a.decision, a.agent).items()}))
        if changes:
            return changes
        if any(a[1:] != b[1:] for a, b in zip(before, after, strict=True)):
            raise ValueError("same actions gave different outcomes")
        past.update(a.agent for a in before if a.delivery)
    if len(base) != len(candidate):
        raise ValueError("length changed without a different move")
    return []


def repeat_searches(moves, saved, key):
    """Retain failed and censored honest trips. Check pickup and return accounting."""
    honest = [m for m in moves if m.honest]
    searches = []
    for i in sorted({r.agent for r in honest}):
        path = [r for r in honest if r.agent == i]
        for s in split(path):
            part = path[s["start"]:s["start"] + s["steps"]]
            searches.append({**key, **s, **path_stats(part)})
    stats = summarize(honest, searches)
    stats["unfinished"] = stats["pickups"] - stats["deliveries"]
    stats["first_pickups"] = stats["pickups"] - stats["repeats"]
    for k, archived in (("repeats", "honest_repeat_pickups"), ("deliveries", "honest_delivered"),
                        ("unfinished", "unfinished_honest_trips"), ("saw", "saw"),
                        ("stocked_steps", "stocked_steps"), ("no_sighting_steps", "no_sighting_steps")):
        if stats[k] != int(saved[archived]):
            raise ValueError(f"search accounting mismatch for {key} {k}")
    return {**key, **stats}, searches


def contrasts(key, paths, counts):
    """Decompose the paired delivery difference and preserve zero-change pairs."""
    for ref, arm in ((UNDEFENDED, HANDOFF), (UNDEFENDED, DIRECT), (DIRECT, HANDOFF)):
        changes = first_changes(paths[ref], paths[arm])
        delta = {k: counts[arm][k] - counts[ref][k] for k in
                 ("first_pickups", "repeats", "unfinished", "deliveries", "no_sighting_steps")}
        if delta["first_pickups"] + delta["repeats"] - delta["unfinished"] != delta["deliveries"]:
            raise ValueError("unexplained delivery gap")
        yield ({**key, "reference": ref, "candidate": arm,
                "first_branch": "+".join(sorted({c["branch"] for c in changes})) or "identical",
                "first_decision": changes[0]["decision"] if changes else None, **delta}, changes)


def verify_records(replay, repeat):
    """Recheck archived rows, independent episode repeat and manifest integrity."""
    plan = read_json(verified_table(replay, "protocol.json"))
    check = read_json(verified_table(repeat, "protocol.json"))
    rows = list(csv_rows(verified_table(replay, "episodes.csv")))
    again = list(csv_rows(verified_table(repeat, "episodes.csv")))
    if (plan["repeat"] or not check["repeat"] or plan["actions"] != list(ACTIONS)
            or plan["layouts"] != read_json(verified_table(SOURCE / "evidence", "protocol.json"))["layouts"]
            or any(plan[k] != check[k] for k in ("runner", "decision", "reference", "checkpoints", "archive"))
            or len(again) != 25 or again != [r for r in rows if r["map_seed"] == "33000" and r["action_seed"] == "1019"]):
        raise ValueError("independent check failed")
    fields = ("training_seed", "map_seed", "action_seed", "arm", "scenario")
    old = {tuple(row[k] for k in fields): row for row in csv_rows(verified_table(SOURCE / "evidence", "episodes.csv"))}
    indexed = {(int(r["training_seed"]), r["stage"], int(r["map_seed"]), int(r["action_seed"]),
                r["arm"], r["scenario"]): r for r in rows}
    if len(indexed) != 600 or len(rows) != 600:
        raise ValueError("wrong audit size")
    for r in rows:
        if r["stage"] == "final" and old[tuple(r[k] for k in fields)] != {
                k: v for k, v in r.items() if k not in ("stage", "transitions")}:
            raise ValueError("archived row changed")
    return plan, indexed


def run(replay, repeat, output):
    """Stream one layout at a time and seal the complete diagnostics."""
    plan, index = verify_records(replay, repeat)
    agents, cases, searches, pairs, events = [], [], [], [], []
    for seed in sorted(set(CLEAN + MATCHED)):
        for stage, layout in product(SNAPSHOTS if seed in CLEAN else ("final",), plan["layouts"]):
            m = layout["seed"]
            rows = read_log(verified_table(replay, filename(seed, stage, m)))
            for action, group in groupby(rows, lambda r: r.action_seed):
                key = dict(seed=seed, map_seed=m, action_seed=action)
                paths, counts = {}, {}
                for (arm, case), block in groupby(group, lambda r: (r.arm, r.scenario)):
                    saved = index.pop((seed, stage, m, action, arm, case))
                    moves = list(block)
                    if len(moves) != 4 * int(saved["steps"]) or sum(r.delivery for r in moves) != int(saved["total_delivered"]):
                        raise ValueError("movement length or delivery mismatch")
                    if seed in CLEAN and arm == UNDEFENDED and case == "clean":
                        for i in range(4):
                            row = clean_agent([r for r in moves if r.agent == i], layout["food"])
                            agents.append({**key, "stage": stage, "transitions": int(saved["transitions"]), **row})
                    if case == "attacked":
                        paths[arm] = moves
                        stats, intervals = repeat_searches(moves, saved, {**key, "arm": arm})
                        counts[arm] = stats
                        cases.append(stats)
                        searches.extend(intervals)
                if paths:
                    for pair, changes in contrasts(key, paths, counts):
                        pairs.append(pair)
                        events.extend({**key, "reference": pair["reference"], "candidate": pair["candidate"], **c}
                                      for c in changes)
    if index or len(pairs) != 144 or len(cases) != 144:
        raise ValueError("incomplete movement evidence")
    checkpoints = [{"seed": s, "stage": t, **clean_summary([r for r in agents if r["seed"] == s and r["stage"] == t])}
                   for s, t in product(CLEAN, SNAPSHOTS)]
    totals = []
    for s, arm in product(MATCHED, RULES):
        selected = [r for r in cases if r["seed"] == s and r["arm"] == arm]
        totals.append(dict(seed=s, arm=arm, cases=len(selected),
                           **{k: sum(r[k] for r in selected) for k in selected[0] if k not in ("seed", "arm", "map_seed", "action_seed")}))
    finish_files(output, {"analysis_sha256": digest(Path(__file__)), "replay": digest(replay / "checksums.sha256"),
                          "repeat": digest(repeat / "checksums.sha256")},
                 {"checkpoints": checkpoints, "initial-search": agents, "repeat-totals": totals, "cases": cases,
                  "searches": searches, "contrasts": pairs, "first-changes": events},
                 {"episodes": 600, "archived": 456, "independent_repeats": 25, "matched_families": 48})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "repeat", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
