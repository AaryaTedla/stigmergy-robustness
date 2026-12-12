"""Partition Decision 0050 movements by an honest agent's own trip number.

Run with the verified replay directory and a fresh output directory. Each
row in searches.csv covers the empty-agent interval through pickup or the
last available action. Carry and pre-pickup decisions are mutually exclusive.
Zero-based decision t changes the world at transition t+1. Search length
includes any trailing decisions after depletion, which are also reported
separately. No policy is evaluated here. Role and global stock are audit-only.
"""

import argparse
from collections import namedtuple
import csv
import gzip
from itertools import groupby
from pathlib import Path

from candidate_j_repeat_trip_audit import (ARMS, HEADER, csv_rows, digest, read_json,
                                          verified_table)
from candidate_j_timeout_confirmation import finish_files
from candidate_j_direct_pickup import DIRECT
from candidate_j_timeout_recovery import UNDEFENDED

Move = namedtuple("Move", HEADER)


def read_log(path):
    """Stream typed movement rows in rollout order, rejecting schema drift."""
    with gzip.open(path, "rt", encoding="ascii") as handle:
        reader = csv.reader(handle)
        if next(reader) != HEADER:
            raise ValueError("unknown movement schema")
        for row in reader:
            yield Move(*row[:2], *map(int, row[2:]))


def search(rows, trip):
    """Summarize a nonempty search, counting only pre-action observations."""
    start = rows[0].decision
    changes = [r for r in rows if r.proposed != r.executed]
    return dict(agent=rows[0].agent, trip=trip, start=start, steps=len(rows),
                stocked=sum(r.stock > 0 for r in rows),
                first_visible=next((r.decision for r in rows if r.visible), None),
                first_reachable=next((r.decision for r in rows if r.reachable), None),
                picked=rows[-1].pickup, changes=len(changes),
                redirects=sum(not r.reachable for r in changes),
                first_redirect=next((r.decision for r in changes if not r.reachable), None),
                distinct=len({(r.r, r.c) for r in rows}),
                reversals=sum((r.r, r.c) != (r.next_r, r.next_c) and (r.next_r, r.next_c) == (p.r, p.c)
                              for p, r in zip(rows, rows[1:])))


def split(rows):
    """Start a new empty search after a return, preserving right-censored tails."""
    empty, trip, carrying = [], 1, False
    for t, r in enumerate(rows):
        if (r.decision != t or r.carrying != carrying or (r.pickup and carrying)
                or (r.delivery and not carrying) or (r.pickup and not r.reachable)):
            raise ValueError("bad decision or trip state")
        if not carrying:
            empty.append(r)
        if r.pickup:
            yield search(empty, trip)
            empty, carrying = [], True
        if r.delivery:
            trip += 1
            carrying = False
    if empty:
        yield search(empty, trip)


def summarize(moves, searches):
    """Separate attempts, sightings, reach and carry using the same honest subset."""
    repeat = [s for s in searches if s["trip"] > 1]
    active = [s for s in repeat if s["stocked"]]
    return dict(decisions=len(moves), pickups=sum(r.pickup for r in moves),
                deliveries=sum(r.delivery for r in moves), carry_steps=sum(r.carrying for r in moves),
                first_search_steps=sum(s["steps"] for s in searches if s["trip"] == 1),
                repeat_steps=sum(s["steps"] for s in repeat), stocked_steps=sum(s["stocked"] for s in active),
                repeat_attempts=len(active), saw=sum(s["first_visible"] is not None for s in active),
                reached=sum(s["first_reachable"] is not None for s in active),
                repeats=sum(s["picked"] for s in active), redirects=sum(s["redirects"] for s in active),
                no_sighting_steps=sum(s["stocked"] for s in active if s["first_visible"] is None),
                reversals=sum(s["reversals"] for s in active),
                before_sighting=sum(s["stocked"] if s["first_visible"] is None else s["first_visible"] - s["start"]
                                    for s in active))


def follow(rows, decision, agent):
    """Track the same agent's next empty sighting, pickup and subsequent return."""
    path = [r for r in rows if r.agent == agent and r.decision >= decision]
    pickup = next((r.decision + 1 for r in path if r.pickup), None)
    return dict(next_sighting=next((r.decision for r in path if not r.carrying and r.visible), None),
                pickup_transition=pickup,
                return_transition=next((r.decision + 1 for r in path if pickup is not None
                                        and r.decision >= pickup and r.delivery), None))


def divergence(layout, action, base, direct):
    """Trace each first joint difference and first repeat redirect, including ties.

    At a later redirect, the PPO path may already differ. The corresponding
    PPO times are descriptive, even if the same agent is at a different cell.
    """
    prior = set()
    targets = {}
    for r in direct:
        if r.proposed != r.executed:
            targets.setdefault("first", r.decision)
            if r.agent in prior and not r.reachable:
                targets.setdefault("repeat_redirect", r.decision)
        if r.delivery:
            prior.add(r.agent)
    cutoff = targets.get("first", len(base) // 4)
    if (any(a[1:] != b[1:] for a, b in zip(base[:4 * cutoff], direct[:4 * cutoff], strict=True))
            or ("first" not in targets and len(base) != len(direct))):
        raise ValueError("paths diverged before any changed move")
    if "first" in targets:
        def state(row):
            """Compare pre-action position, proposal, stock and local flags only."""
            return (row.agent, row.r, row.c, row.proposed, row.stock, row.visible, row.reachable, row.carrying)
        section = slice(4 * cutoff, 4 * cutoff + 4)
        if list(map(state, base[section])) != list(map(state, direct[section])):
            raise ValueError("pre-action state differs at the first intervention")
    for event in ("first", "repeat_redirect"):
        t = targets.get(event)
        selected = [r for r in direct if r.decision == t and r.proposed != r.executed
                    and (event == "first" or (not r.reachable and any(
                        p.agent == r.agent and p.delivery and p.decision < t for p in direct)))]
        for move in selected or [None]:
            row = dict(map_seed=layout, action_seed=action, event=event, decision=t)
            for field in ("agent", "honest", "r", "c", "proposed", "executed", "reachable"):
                row[field] = getattr(move, field, None)
            for name, path in (("ppo", base), ("direct", direct)):
                times = follow(path, t, move.agent) if move else follow([], 0, 0)
                row.update({name + "_" + k: v for k, v in times.items()})
            yield row


def run(replay, output):
    """Reconcile the movement logs to every archived total before emitting tables."""
    plan = read_json(verified_table(replay, "protocol.json"))
    episodes = {(int(r["map_seed"]), int(r["action_seed"]), r["arm"], r["scenario"]): r
                for r in csv_rows(verified_table(replay, "episodes.csv"))}
    cases, trips, events = [], [], []
    for layout in plan["layouts"]:
        m = layout["seed"]
        paths = {}
        log = read_log(verified_table(replay, f"map-{m}.csv.gz"))
        for (action, arm, scenario), group in groupby(log, lambda r: (r.action_seed, r.arm, r.scenario)):
            saved = episodes.pop((m, action, arm, scenario))
            rows = list(group)
            if scenario == "attacked" and arm in (UNDEFENDED, DIRECT):
                paths[action, arm] = rows
            moves = [r for r in rows if r.honest]
            searches = [s for i in range(4) for s in split(r for r in moves if r.agent == i)]
            stats = summarize(moves, searches)
            for key, original in (("decisions", "honest_decisions"), ("pickups", "honest_pickups"),
                                  ("deliveries", "honest_delivered"), ("repeats", "honest_repeat_pickups")):
                if stats[key] != int(saved[original]):
                    raise ValueError(f"incorrect {key}")
            if stats["first_search_steps"] + stats["carry_steps"] + stats["repeat_steps"] != len(moves):
                raise ValueError("agent decisions lost")
            key = dict(map_seed=m, action_seed=action, arm=arm, scenario=scenario)
            cases.append({**key, **stats})
            if scenario == "attacked":
                trips.extend({**key, **s} for s in searches)
        for action in plan["actions"]:
            events.extend(divergence(m, action, paths[action, UNDEFENDED], paths[action, DIRECT]))
    if episodes or len(cases) != 216:
        raise ValueError("missing episodes")
    totals = {}
    for arm in ARMS:
        subset = [r for r in cases if r["scenario"] == "attacked" and r["arm"] == arm]
        totals[arm] = {k: sum(r[k] for r in subset) for k in stats}
    finish_files(output, {"runner": digest(Path(__file__)), "replay": digest(replay / "checksums.sha256")},
                 {"cases": cases, "searches": trips, "divergence": events}, totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.replay, args.output)
