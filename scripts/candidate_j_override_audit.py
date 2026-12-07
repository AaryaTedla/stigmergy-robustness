"""Replay two archived Candidate J policies and audit exact timeout overrides.

Run from the repository root with the pinned CPU stack, PYTHONPATH=src:scripts,
the fresh-policy training work, the fixed benchmark archive and a new output
directory. Each opt-in replay tracks 58-value local observations, applied
moves, per-agent resource events and the audit-only honest subset. It checks
original rollout fingerprints, then forks selected alarm-gated decisions by
letting the affected agents execute their original PPO proposals once. Later
decisions use the same frozen controller and action RNG sequence. No audit
values enter PPO or the original timeout. The output contains paired episode
summaries and gzip-compressed intervention events, not detector inputs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import partial
import gzip
from hashlib import blake2s
from io import StringIO
from itertools import product
import multiprocessing
from pathlib import Path
from statistics import fmean

from candidate_j_alarm_gate_transfer import ARMS
from candidate_j_confirmation import ROOT, check_frozen, digest, read_json
from candidate_j_curriculum_benchmark import load_protocol
from candidate_j_mixed_curriculum import verified
from candidate_j_persistent_search_loop import STRICT, PersistentSearchLoop, verified_table
from candidate_j_timeout_confirmation import finish_files, predictor, scenario_config
from candidate_j_timeout_failure_audit import ACTION_NAMES
from candidate_j_timeout_phases import ALARMED, PhaseTimeout
from candidate_j_timeout_recovery import GENTLE, PATIENCE, UNDEFENDED, csv_rows, rollout
from stigmergy.environment import GridConfig, ResourceRetrievalEnv

DECISION = ROOT / "docs/decisions/0042-candidate-j-timeout-override-audit.md"
REFERENCE = ROOT / "output/review2/candidate-j-alarm-gate-transfer/recovery"
SEEDS = (317, 337)
LOOKBACK, FOLLOWUP = 16, 32
CASE_KEYS = ("group_id", "training_seed", "map_seed", "action_seed", "band")


class RecordedTimeout:
    """Wrap one frozen local controller and optionally skip one audited move."""

    def __init__(self, rule, trace, agent):
        self.rule, self.trace, self.agent = rule, trace, agent

    def select_action(self, observation, proposal):
        """Capture a changed move and restore its state if this branch skips it."""
        cooldown = self.rule.last_override
        chosen = self.rule.select_action(observation, proposal)
        if chosen == proposal:
            return chosen
        decision = len(self.trace.actions)
        if decision != self.rule.step or observation[54]:
            raise ValueError("override timing or carrying protection changed")
        if self.trace.skip is not None and decision == self.trace.skip[0] and self.agent in self.trace.skip[1]:
            # The refusal to override must preserve cooldown and movement history
            # as if PPO had been allowed to act on this single decision.
            self.rule.last_override = cooldown
            self.rule.previous_action = proposal
            self.trace.suppressed.append(self.agent)
            return proposal

        patch = observation[:54].reshape(3, 3, 6)
        pr, pc = ResourceRetrievalEnv.MOVES[proposal]
        cr, cc = ResourceRetrievalEnv.MOVES[chosen]
        proposed, redirected = patch[1 + pr, 1 + pc], patch[1 + cr, 1 + cc]
        recent = list(self.rule.revisits)
        row, column = self.trace.positions[self.agent]
        self.trace.events.append({
            "decision": decision, "agent": self.agent, "honest": self.agent in self.trace.honest,
            "prior_pickup": self.rule.has_picked_up, "prior_delivery": bool(self.trace.delivered[self.agent]),
            "row": int(row), "column": int(column), "proposal": ACTION_NAMES[proposal],
            "override": ACTION_NAMES[chosen], "steps_since_progress": decision - self.rule.last_progress,
            "recent_revisits": sum(recent[-PATIENCE:]), "older_revisits": sum(recent[:-PATIENCE]),
            "food_visible_before": bool(patch[:, :, 0].any()), "proposed_cell_has_food": bool(proposed[0]),
            "override_cell_has_food": bool(redirected[0]), "visible_strength": float(patch[:, :, 2].max()),
            "proposed_strength": float(proposed[2]), "override_strength": float(redirected[2]),
        })
        return chosen


class OverrideTrace:
    """Keep one episode's local action timeline in memory for matched checks."""

    def __init__(self, skip=None):
        self.skip = skip
        self.events, self.suppressed, self.actions, self.pre_state = [], [], [], []
        self.pickups, self.deliveries, self.visible = [], [], []
        self.factory_index = 0

    def start(self, positions, honest, _food):
        """Bind the audit subset and starting positions before the first decision."""
        self.positions = positions
        self.honest = tuple(honest)
        self.delivered = [0] * len(positions)

    def wrap(self, factory):
        """Construct a separate local timeout state for each agent."""
        wrapped = RecordedTimeout(factory(), self, self.factory_index)
        self.factory_index += 1
        return wrapped

    def observe(self, observations, proposals, actions, after, positions):
        """Fingerprint pre-action state and record outcomes from this transition."""
        self.pre_state.append(blake2s(observations.tobytes() + self.positions.tobytes()).hexdigest())
        self.actions.append((tuple(proposals), tuple(actions)))
        self.visible.append(tuple(after[:, :54:6].any(axis=1).tolist()))
        self.pickups.append(tuple(after[:, 55].astype(bool).tolist()))
        delivered = tuple(after[:, 56].astype(bool).tolist())
        self.deliveries.append(delivered)
        self.delivered = [prior + new for prior, new in zip(self.delivered, delivered, strict=True)]
        self.positions = positions.copy()

    def window(self, start, stop, agents):
        """Count outcomes of completed transitions in a truncated decision slice."""
        histories = {"visible_steps": self.visible, "pickups": self.pickups, "deliveries": self.deliveries}
        return {"steps": min(stop, len(self.actions)) - min(start, len(self.actions)),
                **{key: sum(sum(row[i] for i in agents) for row in values[start:stop])
                   for key, values in histories.items()}}

    def audit_events(self):
        """Attach bounded event windows without feeding outcomes back to the rule."""
        for event in self.events:
            step, agent = event["decision"], (event["agent"],)
            before = self.window(max(0, step - LOOKBACK), step, agent)
            later = self.window(step, step + FOLLOWUP, agent)
            yield {**event, **{f"before_{k}": v for k, v in before.items()},
                   **{f"after_{k}": v for k, v in later.items()}, "pickup_on_override": self.pickups[step][agent[0]]}

    def counts(self, row):
        """Separate first and later pickups and verify exact delivery conservation."""
        totals = [sum(column) for column in zip(*self.pickups, strict=True)]
        first = sum(totals[i] > 0 for i in self.honest)
        total = sum(totals[i] for i in self.honest)
        if (total - row["unfinished_honest_trips"] != row["honest_delivered"]
                or sum(self.delivered[i] for i in self.honest) != row["honest_delivered"]
                or sum(self.delivered) != row["total_delivered"]
                or len(self.events) != row["overrides"] or len(self.actions) != row["steps"]):
            raise ValueError("override, pickup or delivery conservation failed")
        return {"honest_first_pickups": first, "honest_repeat_pickups": total - first, "honest_pickups": total}

    def targets(self):
        """Return the frozen joint and repeated-search suppression targets."""
        phases = {"first_joint": self.events, "first_repeated": [r for r in self.events if r["prior_delivery"]]}
        return {name: (events[0]["decision"], tuple(r["agent"] for r in events
                                                  if r["decision"] == events[0]["decision"]))
                for name, events in phases.items() if events}


def verify_prefix(original, alternate, decision, selected):
    """Require the exact same prefix and proposals with only selected moves changed."""
    if (original.pre_state[:decision + 1] != alternate.pre_state[:decision + 1]
            or original.actions[:decision] != alternate.actions[:decision]):
        raise ValueError("replays diverged before the specified decision")
    proposed, applied = original.actions[decision]
    other_proposed, other_applied = alternate.actions[decision]
    changed = tuple(i for i, (a, b) in enumerate(zip(applied, other_applied, strict=True)) if a != b)
    if proposed != other_proposed or changed != selected or any(other_applied[i] != proposed[i] for i in changed):
        raise ValueError("decision differed beyond the audited timeout suppressions")


def replay_case(actor, grid, config, plan, job, saved):
    """Verify one matched original family and replay its predeclared diagnostic branches."""
    seed, band, layout, action_seed = job
    key = (seed, layout["seed"], action_seed)
    factories = {STRICT: PersistentSearchLoop, ALARMED: partial(PhaseTimeout, ALARMED, plan["visible_strength_cutoff"])}

    def replay(arm, skip=None):
        """Run one controller with unchanged simulator settings on the matched key."""
        trace = OverrideTrace(skip)
        factory = partial(trace.wrap, factories[arm]) if arm in factories else None
        row = rollout(actor, grid, config, key, "attacked", UNDEFENDED if arm == UNDEFENDED else GENTLE,
                      layout["food"], explicit_food=band == "shorter", audit_observer=trace, gentle_factory=factory)
        return trace, {**row, "arm": arm, "band": band, **trace.counts(row)}

    originals, episodes, events, branches = {}, [], [], []
    for arm in ARMS:
        trace, row = replay(arm)
        before = saved[row["group_id"], arm]
        if any(("" if row[name] is None else str(row[name])) != value for name, value in before.items()):
            raise ValueError(f"archived rollout differs for {row['group_id']}/{arm}")
        ids = {k: row[k] for k in CASE_KEYS}
        if trace.events:
            target = trace.targets()["first_joint"]
            verify_prefix(trace, originals[UNDEFENDED][0], *target)
        originals[arm] = trace, row
        episodes.append(row)
        events.extend({**ids, "arm": arm, **entry} for entry in trace.audit_events())

    original, kept = originals[ALARMED]
    replayed = {}
    for name, target in original.targets().items():
        if target not in replayed:
            replayed[target] = replay(ALARMED, target)
        alternate, skipped = replayed[target]
        decision, agents = target
        verify_prefix(original, alternate, decision, agents)
        if tuple(alternate.suppressed) != agents or kept["audit_selected_agents"] != skipped["audit_selected_agents"]:
            raise ValueError("branch suppression count or audit subset differs")
        affected_honest = tuple(i for i in agents if i in original.honest)
        branch = {**ids, "probe": name, "decision": decision,
                  "agents": ",".join(map(str, agents)), "honest_agents": len(affected_honest),
                  "kept_honest_deliveries": kept["honest_delivered"], "skipped_honest_deliveries": skipped["honest_delivered"],
                  "kept_honest_pickups": kept["honest_pickups"], "skipped_honest_pickups": skipped["honest_pickups"],
                  "kept_minus_skipped": kept["honest_delivered"] - skipped["honest_delivered"],
                  "skipped_trace_sha256": skipped["local_sha256"]}
        for prefix, candidate in (("kept", original), ("skipped", alternate)):
            metrics = candidate.window(decision, decision + FOLLOWUP, affected_honest)
            branch.update({f"{prefix}_window_{k}": v for k, v in metrics.items()})
        branches.append(branch)
    return episodes, events, branches, len(replayed)


def run_panel(seed, band, plan, benchmark, checkpoint, saved, repeat):
    """Replay a shard and retain only verified results for serial output."""
    actor = predictor(checkpoint)
    grid, config = GridConfig(**plan["grid"]), scenario_config(benchmark)
    layouts, actions = plan["layouts"][band], plan["actions"][band]
    cases = product(layouts[:1] if repeat else layouts, actions[:1] if repeat else actions)
    panels = [replay_case(actor, grid, config, plan, (seed, band, layout, action), saved) for layout, action in cases]
    check_frozen(actor.model, checkpoint)
    return panels


def compare_outcomes(episodes, branches):
    """Reconcile all episode differences and summarize paired probe outcomes."""
    indexed = {(r["group_id"], r["arm"]): r for r in episodes}
    if len(indexed) != len(episodes):
        raise ValueError("duplicate matched episodes")
    comparisons, summaries = [], []
    metrics = ("honest_delivered", "honest_first_pickups", "honest_repeat_pickups", "unfinished_honest_trips")
    change_keys = tuple(f"{name}_change" for name in metrics)
    for row in episodes:
        if row["arm"] == UNDEFENDED:
            continue
        for reference in (UNDEFENDED, STRICT) if row["arm"] == ALARMED else (UNDEFENDED,):
            other = indexed[row["group_id"], reference]
            change = {f"{m}_change": row[m] - other[m] for m in metrics}
            if change["honest_delivered_change"] != (change["honest_first_pickups_change"]
                                                    + change["honest_repeat_pickups_change"]
                                                    - change["unfinished_honest_trips_change"]):
                raise ValueError("pickup decomposition and delivery change disagree")
            comparisons.append({**{k: row[k] for k in CASE_KEYS}, "arm": row["arm"], "reference": reference, **change})
    for (seed, band, arm, reference) in sorted({
        (r["training_seed"], r["band"], r["arm"], r["reference"]) for r in comparisons
    }):
        cases = [r for r in comparisons if (r["training_seed"], r["band"], r["arm"], r["reference"])
                 == (seed, band, arm, reference)]
        summaries.append({"training_seed": seed, "band": band, "arm": arm, "reference": reference, "cases": len(cases),
                          **{k: sum(r[k] for r in cases) for k in change_keys}})
    probes = []
    for seed, probe in sorted({(r["training_seed"], r["probe"]) for r in branches}):
        rows = [r for r in branches if r["training_seed"] == seed and r["probe"] == probe]
        gains = [r["kept_minus_skipped"] for r in rows]
        honest_targets = [r for r in rows if r["honest_agents"]]
        probes.append({
            "training_seed": seed, "probe": probe, "cases": len(rows), "honest_target_cases": len(honest_targets),
            "kept_better": sum(value > 0 for value in gains), "ties": gains.count(0),
            "kept_worse": sum(value < 0 for value in gains), "mean_kept_minus_skipped": fmean(gains),
            "honest_pickup_change_32": sum(r["kept_window_pickups"] - r["skipped_window_pickups"]
                                           for r in honest_targets),
            "honest_visible_steps_change_32": sum(r["kept_window_visible_steps"] - r["skipped_window_visible_steps"]
                                                   for r in honest_targets),
        })
    return comparisons, summaries, probes


def run(work, benchmark_path, output, workers, repeat):
    """Bind both checkpoints and the archived comparison, then publish the exact audit."""
    if output.exists():
        raise FileExistsError(output)
    plan_path = work / "protocol.json"
    plan, training_sha = read_json(plan_path), digest(plan_path)
    source_path = verified_table(REFERENCE, "protocol.json")
    source = read_json(source_path)
    benchmark, benchmark_hash = load_protocol(benchmark_path)
    if (source["training_protocol_sha256"] != training_sha or source["frozen_training_protocol"] != plan
            or benchmark_hash != plan["benchmark_protocol_sha256"]):
        raise ValueError("training or benchmark protocol differs from the archived comparison")
    episodes_path = verified_table(REFERENCE, "episodes.csv")
    saved = {(r["group_id"], r["arm"]): r for r in csv_rows(episodes_path)
             if r["scenario"] == "attacked" and int(r["training_seed"]) in SEEDS}
    checkpoints = {}
    for seed in SEEDS:
        folder, trained = verified(work, (seed, "mixed", "full"), plan, training_sha)
        fingerprint = trained["snapshots"]["final"]
        if fingerprint != source["checkpoint_fingerprints"][str(seed)]:
            raise ValueError("checkpoint differs from the archived comparison")
        checkpoints[seed] = {"path": str(folder / "final.zip"), **fingerprint}

    keys = tuple(product(SEEDS, plan["layouts"]))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(run_panel, seed, band, plan, benchmark, checkpoints[seed], saved, repeat): (seed, band)
                for seed, band in keys}
        results = {}
        for future in as_completed(jobs):
            key = jobs[future]
            results[key] = future.result()
            print(f"Verified seed {key[0]} on {key[1]} layouts ({len(results[key])} cases)", flush=True)
    panels = [case for key in keys for case in results[key]]
    episodes, events, branches = ([entry for case in panels for entry in case[i]] for i in range(3))
    if len(episodes) != (len(keys) * len(ARMS) if repeat else 234):
        raise ValueError("missing original replay cases")
    comparisons, detail, probes = compare_outcomes(episodes, branches)
    manifest = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
                "training_protocol_sha256": training_sha, "benchmark_protocol_sha256": benchmark_hash,
                "reference_protocol_sha256": digest(source_path), "reference_episodes_sha256": digest(episodes_path),
                "checkpoint_fingerprints": source["checkpoint_fingerprints"], "seeds": SEEDS,
                "past_window": LOOKBACK, "future_window": FOLLOWUP, "repeat_subset": repeat}
    summary = {"archived_episodes_matched": len(episodes), "cases": len(panels), "override_events": len(events),
               "probe_comparisons": len(branches), "additional_probe_episodes": sum(case[3] for case in panels),
               "probe_summary": probes}
    # mtime=0 makes the compressed audit stable across independent executions.
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(events[0]))
    writer.writeheader()
    writer.writerows(events)
    compressed = gzip.compress(stream.getvalue().encode("utf-8"), mtime=0)
    finish_files(output, manifest, {"episodes": episodes, "pairs": comparisons, "stage-summary": detail,
                                    "probes": branches}, summary)
    trace_path = output / "overrides.csv.gz"
    trace_path.write_bytes(compressed)
    with (output / "checksums.sha256").open("a", encoding="ascii") as checksums:
        checksums.write(f"{digest(trace_path)}  {trace_path.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeat-subset", action="store_true")
    args = parser.parse_args()
    run(args.work, args.benchmark, args.output, args.workers, args.repeat_subset)
