"""Run the Decision 0056 one-move repeat-search experiment.

Use the archived Decision 0052 work and benchmark folders and a fresh
output path. Each worker simulates all three matched scenarios for one
layout. Only the new controller is scored. Archived controls were replayed
under Decision 0053. Relative positions come from executed actions and
local blocked flags. Stock, simulator coordinates and role are audit-only.
Report paired delivery differences, post-move outcomes and clean cost.
This two-seed diagnostic cannot qualify a controller for final evaluation.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing
from pathlib import Path

from candidate_j_confirmation import ROOT, check_frozen, digest
from candidate_j_direct_pickup import PickupTrace, evidence_row
from candidate_j_progress_handoff import ProgressHandoff, HANDOFF
from candidate_j_repeat_trip_audit import episode
from candidate_j_search_audit import (ACTIONS, MATCHED, RULES, SCENARIOS, SOURCE, UNDEFENDED, bind,
                                      csv_rows, search_counts, verified_table, verify_family)
from candidate_j_timeout_confirmation import predictor, finish_files
from candidate_j_timeout_recovery import paired_rows, summarize

DECISION = ROOT / "docs/decisions/0056-candidate-j-repeat-escape.md"
ARM = "repeat_escape"
WINDOW, THRESHOLD = 32, 24
RECHECK = {467: 33003, 477: 33000}


class RepeatEscape(ProgressHandoff):
    """Allow one locally novel step per post-delivery search after repeated reversals."""

    def __init__(self, cutoff):
        super().__init__(cutoff)
        self.route = deque(maxlen=WINDOW + 1)
        self.used = False
        self.attempts = []

    def select_action(self, observation, proposal):
        """Count 32 completed moves from 33 positions including the current one."""
        chosen = super().select_action(observation, proposal)
        if observation[56]:
            self.used = False
            self.route.clear()
        if not self.has_delivered or self.used or observation[54] or self.food_visible:
            self.route.clear()
            return chosen
        self.route.append(self.positions[-1])
        if len(self.route) <= WINDOW:
            return chosen
        route = list(self.route)
        flips = sum(a == c and a != b for a, b, c in zip(route, route[1:], route[2:]))
        if flips < THRESHOLD:
            return chosen
        self.used = True
        options = self.novel_moves(observation)
        move = proposal if not options or proposal in options else options[0]
        self.attempts.append((self.step, flips, int(move != proposal)))
        self.previous_action = move
        return move


def check_attempts(trace):
    """Independently check past displacements and record follow-up only after rollout."""
    for i, rule in enumerate(trace.rules):
        last = -1
        for t, flips, changed in rule.attempts:
            route = [tuple(row[i]) for row in trace.path[t-WINDOW:t+1]]
            turns = sum(a == c and a != b for a, b, c in zip(route, route[1:], route[2:]))
            prior = [j+1 for j in range(t) if trace.deliveries[j][i]]
            proposed, actual = trace.actions[t]
            if (not prior or prior[-1] <= last or t - prior[-1] < WINDOW or turns != flips or flips < THRESHOLD
                    or any(trace.visible[j-1][i] for j in range(t-WINDOW, t+1))
                    or changed != (proposed[i] != actual[i])
                    or (changed and tuple(trace.path[t+1][i]) in route[-8:])):
                raise ValueError("invalid repeat escape")
            last = t
            # Follow the next 32 decisions *after* handing back to PPO.
            # Absolute cells are for this offline audit only.
            recent = set(route[-8:])
            after = [tuple(cell[i]) for cell in trace.path[t+2:t+2+WINDOW]]
            returned = next((j for j, cell in enumerate(after, 1) if cell in recent), None)
            yield dict(followup=len(after), return_to_recent=returned,
                       recent_visits=sum(cell in recent for cell in after),
                       agent=i, honest=int(i in trace.honest), decision=t, reversals=flips, changed=changed,
                       proposed=int(proposed[i]), executed=int(actual[i]),
                       sighting=next((j+1 for j in range(t, len(trace.actions)) if trace.visible[j][i]), None),
                       pickup=next((j+1 for j in range(t, len(trace.actions)) if trace.pickups[j][i]), None),
                       delivery=next((j+1 for j in range(t, len(trace.actions)) if trace.deliveries[j][i]), None))


def score(job):
    """Run a block and reject drift on every trajectory without a new redirect."""
    seed, layout, actions, plan, fixture, checkpoint, refs = job
    actor = predictor(checkpoint)
    rows, events = [], []
    for a in actions:
        key = seed, layout["seed"], a
        family = {}
        for case in SCENARIOS:
            trace = PickupTrace()
            row = episode(actor, plan, fixture, key, layout, case, RepeatEscape, trace)
            family[case] = row
            attempts = list(check_attempts(trace))
            changes = sum(e["changed"] for e in attempts)
            redirects = [e for e in trace.events if e["prior_delivery"] and not e["override_cell_has_food"]]
            if changes != len(redirects) or any(e["food_visible_before"] for e in redirects):
                raise ValueError("unexpected repeat override")
            if not changes and row["local_sha256"] != refs[key, case]["local_sha256"]:
                raise ValueError("unexpected handoff drift")
            record = evidence_row({**row, "arm": ARM}, "scored")
            record.update(search_counts(trace, ARM, case, a, row), attempts=len(attempts), redirects=changes,
                          honest_redirects=sum(e["changed"] * e["honest"] for e in attempts))
            rows.append(record)
            events.extend(dict(group_id=row["group_id"], scenario=case, **e) for e in attempts)
        verify_family(family, None, {row["group_id"]: refs[key, "clean"]["audit_selected_agents"]})
    check_frozen(actor.model, checkpoint)
    return rows, events


def run(old, benchmark, output, workers):
    """Match the archived control keys and retain a separate repeat of both focal cases."""
    plan, fixture, weights = bind(old, benchmark)
    archive = verified_table(SOURCE / "evidence", "episodes.csv")
    controls = [evidence_row(r, "archived") for r in csv_rows(archive) if int(r["training_seed"]) in MATCHED]
    layouts = plan["layouts"]["shorter"]
    maps = [m["seed"] for m in layouts]
    keys = set(product(MATCHED, maps, ACTIONS))
    refs = {((r["training_seed"], r["map_seed"], r["action_seed"]), r["scenario"]): r
            for r in controls if r["arm"] == HANDOFF}
    expected = set(product(keys, SCENARIOS))
    if len(controls) != 432 or set(refs) != expected:
        raise ValueError("missing control")
    jobs = [(s, m, ACTIONS, plan, fixture, weights[s, "final"], refs) for s, m in product(MATCHED, layouts)]
    repeats = [(s, m, (3019,), *rest) for s, m, _, *rest in jobs if m["seed"] == RECHECK[s]]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        blocks = list(pool.map(score, jobs))
        again = list(pool.map(score, repeats))
    rows = [r for block, _ in blocks for r in block]
    events = [r for _, block in blocks for r in block]
    for seed, (rerun, actions) in zip(MATCHED, again, strict=True):
        group = f"policy-{seed}_map-{RECHECK[seed]}_action-3019"
        if (len(rerun) != 3 or rerun != [r for r in rows if r["group_id"] == group]
                or actions != [r for r in events if r["group_id"] == group]):
            raise ValueError("repeat mismatch")
    if (len(rows) != 144 or bind(old, benchmark)[2] != weights
            or {((r["training_seed"], r["map_seed"], r["action_seed"]), r["scenario"]) for r in rows} != expected):
        raise ValueError("key or weight drift")
    results, contrasts = {}, []
    for arm in RULES:
        base = [r for r in controls if r["arm"] == arm]
        pairs = paired_rows(base, rows)
        results[arm] = summarize(rows, pairs, seeds=MATCHED, maps=maps, actions=ACTIONS)
        before, after = [{r["group_id"]: r for r in table if r["scenario"] == "attacked"} for table in (base, rows)]
        for pair in pairs:
            g = pair["group_id"]
            contrasts.append(dict(reference=arm, **pair, **{k: after[g][k]-before[g][k] for k in
                                 ("honest_repeat_pickups", "honest_second_delivery_agents", "honest_pickups")}))
    recovery = results[UNDEFENDED]["honest_recovery"]
    results["advance"] = (results[UNDEFENDED]["meets_mean_targets"]
                          and recovery["paired_95_percent_interval"][0] > 0
                          and all(min(results[arm]["honest_recovery"]["per_policy"].values()) > 0
                                  for arm in (UNDEFENDED, HANDOFF)))
    tables = {"episodes": rows, "contrasts": contrasts, "repeat": [r for block, _ in again for r in block]}
    if events:
        tables["attempts"] = events
    finish_files(output, dict(decision=digest(DECISION), runner=digest(Path(__file__)), archive=digest(archive),
                              original=digest(old / "protocol.json"), actions=list(ACTIONS), maps=maps,
                              checkpoints={str(s): weights[s, "final"]["file_sha256"] for s in MATCHED}),
                 tables, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "benchmark", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    run(**vars(parser.parse_args()))
