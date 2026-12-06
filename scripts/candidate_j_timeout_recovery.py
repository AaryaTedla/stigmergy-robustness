"""Measure closed-loop recovery from local timeout rules on Candidate J.

Run with the pinned CPU environment and PYTHONPATH=src:scripts. Supply the
Decision 0027 benchmark archive and a work directory. Each arm runs fresh
episodes with frozen boundary-masked PPO, the published development maps
and paired action RNG. The runtime wrappers consume an agent's local
58-value observation and own actions. A separate audit counts honest and
team outcomes using simulator provenance. Only aggregate CSVs and seed
shards are written. A matching work directory can resume verified shards.
The rollout helper also supports explicit food placement and an optional
clean-only audit of the first override for the Decision 0034 follow-up.
Decision 0035 can attach a read-only observer to count search and pickup
events without feeding those audit counts into runtime decisions.

Decision 0033 freezes the original timeout, the conditional exploration
rule, all episode keys and the advancement criteria. This pilot uses
neither a learned detector nor a labelled training dataset.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
import multiprocessing
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from analyze_candidate_j_confirmation import csv_rows
from candidate_j_boundary_screen import MaskedPredictor, legal_actions
from candidate_j_confirmation import ROOT, Progress, check_frozen, crossed_interval, digest, read_json, write_json
from candidate_j_curriculum_benchmark import ACTIONS, MAPS, SCENARIOS, SEEDS, accepted, load_protocol
from stigmergy.attacks import AttackConfig, PersistentFalseFoodInjector
from stigmergy.defense import LocalTimeoutDefense
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.phase2b import _write_csv
from stigmergy.trajectories import _json_value, matched_attack_configs

DECISION = ROOT / "docs/decisions/0033-candidate-j-timeout-recovery.md"
REPORT = ROOT / "output/review2/candidate-j-curriculum-benchmark"
UNDEFENDED, TIMEOUT, GENTLE = "undefended", "timeout", "gentle_timeout"
PATIENCE = 8
REVISIT_THRESHOLD = 3
OVERRIDE_LIMIT = 0.10
MIN_RECOVERY = 5
MAX_CLEAN_COST = 5


class GentleTimeout:
    """Occasionally redirect an empty agent that is repeatedly revisiting cells.

    Track relative displacements from previous executed actions and the
    current blocked flag. Recent positions and revisit flags each span at
    most eight decisions/transitions. Pickup or delivery restarts the
    patience timer. A separate cooldown leaves eight decisions between
    overrides. Call once per decision and create a new object per episode.
    """

    def __init__(self):
        self.positions = deque([(0, 0)], maxlen=PATIENCE)
        self.revisits = deque(maxlen=PATIENCE)
        self.step = self.last_progress = 0
        self.last_override = -PATIENCE - 1
        self.previous_action = None

    def select_action(self, observation, proposed_action):
        """Return PPO's move or one locally legal move using only local inputs."""
        carrying, picked_up, delivered, blocked = observation[54:58]
        if self.previous_action is not None:
            self.step += 1
            r, c = self.positions[-1]
            dr, dc = ResourceRetrievalEnv.MOVES[0 if blocked else self.previous_action]
            cell = (r + int(dr), c + int(dc))
            self.revisits.append(cell != self.positions[-1] and cell in self.positions)
            self.positions.append(cell)
        if picked_up or delivered:
            self.last_progress = self.step

        chosen = proposed_action
        if (not carrying and self.step - self.last_progress >= PATIENCE
                and self.step - self.last_override > PATIENCE and self.has_recent_loop()):
            patch = observation[:54].reshape(3, 3, 6)
            neighbors = [(action, int(dr), int(dc))
                         for action, (dr, dc) in enumerate(ResourceRetrievalEnv.MOVES[1:], 1)
                         if not patch[1 + dr, 1 + dc, 5]]
            food = [a for a, dr, dc in neighbors if patch[1 + dr, 1 + dc, 0]]
            if food:
                chosen = proposed_action if proposed_action in food else food[0]
            else:
                r, c = self.positions[-1]
                alternatives = [(self.positions.count((r + dr, c + dc)), a)
                                for a, dr, dc in neighbors if a != proposed_action]
                if alternatives:
                    chosen = min(alternatives)[1]
            if chosen != proposed_action:
                self.last_override = self.step
        self.previous_action = chosen
        return chosen

    def has_recent_loop(self):
        """Check the existing single-window revisit threshold."""
        return sum(self.revisits) >= REVISIT_THRESHOLD


def rollout(actor, grid, config, key, scenario, arm, expected_food, *, explicit_food=False,
            audit_first_override=False, suppress_first_override=False, audit_observer=None,
            gentle_factory=GentleTimeout):
    """Sample one matched episode and record the signed accounting inputs.

    Explicit food coordinates are for the fresh development panel. The
    optional clean audit records the first intervention before stepping.
    A suppression diagnostic restores the chosen agent's PPO proposal and
    its timeout state for that decision, then resumes the ordinary rule.
    The audit's role labels and observations do not select the intervention.
    A caller's optional audit observer sees executed transitions after the
    environment advances, with no return value used by the controller.
    A development comparator can supply a different local gentle rule
    while preserving the same frozen policy and simulator rollout.
    """
    if ((audit_first_override or suppress_first_override) and scenario != "clean"
            or (suppress_first_override and (not audit_first_override or arm != GENTLE))):
        raise ValueError("first-override suppression requires a clean gentler-timeout audit")
    seed, map_seed, action_seed = key
    world = ResourceRetrievalEnv(grid, attack_config=matched_attack_configs(config)[scenario])
    try:
        options = {"food_positions": expected_food} if explicit_food else None
        observations, _ = world.reset(seed=map_seed, options=options)
        if np.argwhere(world.food > 0).tolist() != expected_food:
            raise ValueError("physical layout differs from frozen benchmark")
        agents = tuple(world.possible_agents)
        selected = PersistentFalseFoodInjector(config).reset(agents, seed=map_seed)
        if world.attack_injector and set(world.attack_injector.compromised_agents) != set(selected):
            raise ValueError("matched scenario changes the audit subset")
        honest = [i for i, a in enumerate(agents) if a not in selected]
        if audit_observer is not None:
            audit_observer.start(world.positions.copy(), honest, expected_food)
        rules = {UNDEFENDED: lambda: None, TIMEOUT: lambda: LocalTimeoutDefense(PATIENCE),
                 GENTLE: gentle_factory}
        defenses = [rules[arm]() for _ in agents]
        progress = Progress(list(map(tuple, world.positions)))
        local_hash = sha256()
        overrides = carrying_overrides = honest_overrides = honest_carrying_overrides = 0
        first_honest_pickup = first_honest_delivery = None
        honest_pickups = team_pickups = 0
        first_override = None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(action_seed + map_seed)
            while world.agents:
                rows = np.stack([observations[a] for a in agents])
                predicted, _ = actor.predict(rows)
                proposals = predicted.tolist()
                if audit_first_override and arm == GENTLE and first_override is None:
                    prior_cooldowns = [rule.last_override for rule in defenses]
                moves = [proposal if rule is None else rule.select_action(row, proposal)
                         for rule, row, proposal in zip(defenses, rows, proposals, strict=True)]
                if arm != UNDEFENDED and not legal_actions(rows)[np.arange(len(agents)), moves].all():
                    raise RuntimeError("intervention chose an out-of-grid move")
                changed = [i for i, (move, proposal) in enumerate(zip(moves, proposals, strict=True))
                           if move != proposal]
                if audit_first_override and first_override is None and changed:
                    index = changed[0]
                    food = rows[index, :54].reshape(3, 3, 6)
                    pr, pc = ResourceRetrievalEnv.MOVES[proposals[index]]
                    er, ec = ResourceRetrievalEnv.MOVES[moves[index]]
                    first_override = {
                        "decision": world.steps, "agent_id": agents[index], "honest_agent": index in honest,
                        "simultaneous_overrides": len(changed), "proposal": proposals[index], "override": moves[index],
                        "food_visible": bool(food[:, :, 0].any()),
                        "proposed_cell_pheromone": float(food[1 + pr, 1 + pc, 2]),
                        "override_cell_pheromone": float(food[1 + er, 1 + ec, 2]),
                        "pre_action_rows_sha256": sha256(rows.astype("<f4", copy=False).tobytes()).hexdigest(),
                        "prefix_sha256": local_hash.hexdigest(),
                    }
                    if suppress_first_override:
                        moves[index] = proposals[index]
                        defenses[index].previous_action = proposals[index]
                        defenses[index].last_override = prior_cooldowns[index]
                        changed.pop(0)
                overrides += len(changed)
                carrying_overrides += sum(bool(rows[i, 54]) for i in changed)
                honest_changed = [i for i in changed if i in honest]
                honest_overrides += len(honest_changed)
                honest_carrying_overrides += sum(bool(rows[i, 54]) for i in honest_changed)

                actions = dict(zip(agents, moves, strict=True))
                after, rewards, terms, truncs, infos = world.step(actions)
                if audit_observer is not None:
                    audit_observer.observe(rows, proposals, moves,
                                           np.stack([after[a] for a in agents]), world.positions)
                local = {"observations_before": observations, "actions": actions, "rewards": rewards,
                         "terminations": terms, "truncations": truncs, "infos": infos}
                local_hash.update(json.dumps(_json_value(local), sort_keys=True, separators=(",", ":")).encode())
                events = [infos[a] for a in agents]
                progress.update(world.steps, list(map(tuple, world.positions)), events)
                if audit_first_override:
                    team_pickups += sum(info["picked_up"] for info in events)
                    honest_pickups += sum(events[i]["picked_up"] for i in honest)
                if first_honest_pickup is None and any(events[i]["picked_up"] for i in honest):
                    first_honest_pickup = world.steps
                if first_honest_delivery is None and any(events[i]["delivered"] for i in honest):
                    first_honest_delivery = world.steps
                observations = after

        if sum(progress.delivery_count) != world.delivered_total:
            raise RuntimeError("delivery events disagree with simulator total")
        accounts = world.attack_summary() or {}
        row = {"training_seed": seed, "map_seed": map_seed, "action_seed": action_seed,
                "group_id": f"policy-{seed}_map-{map_seed}_action-{action_seed}",
                "arm": arm, "scenario": scenario, "steps": world.steps,
                "honest_delivered": sum(progress.delivery_count[i] for i in honest),
                "total_delivered": world.delivered_total, "local_sha256": local_hash.hexdigest(),
                "audit_selected_agents": ",".join(sorted(selected)),
                "applied_mass": accounts.get("total_applied_mass", 0.0),
                "honest_decisions": len(honest) * world.steps, "overrides": overrides,
                "carrying_overrides": carrying_overrides, "honest_overrides": honest_overrides,
                "honest_carrying_overrides": honest_carrying_overrides,
                "first_honest_pickup": first_honest_pickup, "first_honest_delivery": first_honest_delivery,
                **progress.milestones, "unfinished_honest_trips": sum(bool(world.carrying[i]) for i in honest),
                "mean_honest_completed_trip_steps": progress.totals(world.steps, honest)["mean_pickup_to_delivery"]}
        if audit_first_override:
            row.update(honest_pickups=honest_pickups, team_pickups=team_pickups, first_override=first_override)
            if honest_pickups - row["unfinished_honest_trips"] != row["honest_delivered"]:
                raise RuntimeError("pickup and unfinished-trip accounting disagrees with deliveries")
        return row
    finally:
        world.close()


def verify_family(rows, expected, selections):
    """Check control parity, audit subset and the exact undefended reference."""
    clean, disabled, attacked = (rows[scenario] for scenario in SCENARIOS)
    if (len({r["audit_selected_agents"] for r in rows.values()}) != 1
            or clean["audit_selected_agents"] != selections[clean["group_id"]]
            or clean["local_sha256"] != disabled["local_sha256"]
            or clean["honest_delivered"] != disabled["honest_delivered"]
            or clean["total_delivered"] != disabled["total_delivered"]
            or clean["applied_mass"] != 0 or disabled["applied_mass"] != 0
            or attacked["applied_mass"] <= 0):
        raise ValueError(f"invalid control, audit subset or scenario for {clean['group_id']}")
    if clean["arm"] == UNDEFENDED and expected is not None:
        for scenario, row in rows.items():
            saved = expected[row["group_id"], scenario]
            keys = ("local_sha256", "steps", "honest_delivered", "total_delivered", "applied_mass")
            if any(str(row[key]) != saved[key] for key in keys):
                raise ValueError(f"undefended trajectory mismatch for {row['group_id']}/{scenario}")
    if clean["arm"] == GENTLE and any(r["carrying_overrides"] for r in rows.values()):
        raise RuntimeError("gentler controller interrupted a carrying agent")


def run_shard(output, arm, seed, plan, freeze_hash, expected, selections):
    """Return one seed's 60 checked rows, reusing only a complete bound shard."""
    path = output / f"{arm}-{seed}.json"
    checkpoint = plan["checkpoints"][str(seed)]
    keys = [(seed, m, a) for m, a in product(MAPS, ACTIONS)]
    if path.exists():
        saved = read_json(path)
        rows = saved["episodes"]
        if (saved["protocol_sha256"] != freeze_hash or digest(Path(checkpoint["path"])) != checkpoint["file_sha256"]
                or saved["rows_sha256"] != rows_digest(rows)
                or [(r["training_seed"], r["map_seed"], r["action_seed"], r["scenario"], r["arm"])
                    for r in rows] != [(*key, scenario, arm) for key in keys for scenario in SCENARIOS]):
            raise ValueError(f"invalid saved shard {path}")
        for offset in range(0, len(rows), len(SCENARIOS)):
            verify_family({r["scenario"]: r for r in rows[offset:offset + len(SCENARIOS)]}, expected, selections)
        return rows

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = MaskablePPO.load(checkpoint["path"], device="cpu")
    check_frozen(model, checkpoint)
    actor = MaskedPredictor(model)
    grid = GridConfig(**plan["grid"])
    profile = plan["fixed_profile"]
    config = AttackConfig(requested_deposit=profile["requested_deposit"], per_step_budget=profile["requested_deposit"],
                          episode_budget=profile["episode_budget"], start_step=profile["start_step"])
    food = {r["seed"]: r["food"] for r in plan["layouts"]}
    rows = []
    for key in keys:
        family = {scenario: rollout(actor, grid, config, key, scenario, arm, food[key[1]])
                  for scenario in SCENARIOS}
        verify_family(family, expected, selections)
        rows.extend(family.values())
    check_frozen(model, checkpoint)
    write_json(path, {"protocol_sha256": freeze_hash, "rows_sha256": rows_digest(rows), "episodes": rows})
    return rows


def rows_digest(rows):
    """Fingerprint ordered numerical results for a completed worker shard."""
    return sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def paired_rows(baseline, defended):
    """Calculate signed delivery contrasts for each complete matched family."""
    raw = {(r["group_id"], r["scenario"]): r for r in baseline}
    treated = {(r["group_id"], r["scenario"]): r for r in defended}
    if len(raw) != len(baseline) or len(treated) != len(defended) or set(raw) != set(treated):
        raise ValueError("incomplete or duplicate paired episode keys")
    rows = []
    for r in baseline:
        if r["scenario"] != "clean":
            continue
        group = r["group_id"]
        clean, disabled, perturbed = (raw[group, s] for s in SCENARIOS)
        clean_d, disabled_d, perturbed_d = (treated[group, s] for s in SCENARIOS)
        delta = {}
        for label, before, after in (("clean_cost", clean_d, clean), ("disabled_gain", disabled, disabled_d),
                                      ("recovery", perturbed, perturbed_d)):
            delta[f"honest_{label}"] = after["honest_delivered"] - before["honest_delivered"]
            delta[f"team_{label}"] = after["total_delivered"] - before["total_delivered"]
        rows.append({**{k: r[k] for k in ("group_id", "training_seed", "map_seed", "action_seed")},
                     "arm": clean_d["arm"], **delta})
    return rows


def overrates(episodes):
    """Return honest clean decision override fraction and carrying counts."""
    clean = [r for r in episodes if r["scenario"] == "clean"]
    counts = {name: sum(r[name] for r in clean)
              for name in ("honest_decisions", "honest_overrides", "honest_carrying_overrides")}
    return {**counts, "honest_override_fraction": counts["honest_overrides"] / counts["honest_decisions"]}


def summarize(episodes, contrasts, *, seeds=SEEDS, maps=MAPS, actions=ACTIONS):
    """Report paired means, counts and crossed intervals over the frozen keys."""
    clean = overrates(episodes)
    result = {**clean}
    keys = tuple(product(seeds, maps, actions))
    indexed = {(r["training_seed"], r["map_seed"], r["action_seed"]): r for r in contrasts}
    if len(indexed) != len(contrasts) or set(indexed) != set(keys):
        raise ValueError("incomplete policy × layout × action matrix")
    for metric in ("honest_recovery", "honest_clean_cost", "honest_disabled_gain", "team_recovery", "team_clean_cost"):
        values = np.array([indexed[key][metric] for key in keys]).reshape(len(seeds), len(maps), len(actions))
        result[metric] = {"mean": float(values.mean()), "paired_95_percent_interval": crossed_interval(values),
                          "positive": int((values > 0).sum()), "tied": int((values == 0).sum()),
                          "negative": int((values < 0).sum()),
                          "per_policy": dict(zip(map(str, seeds), values.mean(axis=(1, 2)).tolist(), strict=True))}
    result["meets_mean_targets"] = (result["honest_recovery"]["mean"] >= MIN_RECOVERY
                                    and result["honest_clean_cost"]["mean"] <= MAX_CLEAN_COST)
    return result


def run(benchmark, output, workers):
    """Freeze inputs, run or resume the pilot, and export reproducible evidence."""
    plan, benchmark_hash = load_protocol(benchmark)
    if (digest(REPORT / "protocol.json") != benchmark_hash
            or read_json(REPORT / "summary.json")["protocol_sha256"] != benchmark_hash):
        raise ValueError("archive differs from the published benchmark")
    all_rows, selections = [], {}
    for seed in SEEDS:
        rows, _ = accepted(benchmark, seed, benchmark_hash)
        folder = benchmark / f"seed-{seed}"
        attempt = folder / read_json(folder / "complete.json")["attempt"]
        for row in rows:
            if row["scenario"] != "clean":
                continue
            audit = read_json(attempt / row["group_id"] / "clean" / "episode.json")
            selections[row["group_id"]] = ",".join(sorted(audit["audit"]["selected_agents"]))
        all_rows.extend(rows)
    if all_rows != csv_rows(REPORT / "episodes.csv"):
        raise ValueError("accepted rows differ from the published benchmark")
    expected = {(r["group_id"], r["scenario"]): r for r in all_rows}
    freeze = {"decision_sha256": digest(DECISION), "runner_sha256": digest(Path(__file__)),
              "benchmark_protocol_sha256": benchmark_hash, "benchmark_episodes_sha256": digest(REPORT / "episodes.csv"),
              "checkpoints": {seed: {k: v for k, v in record.items() if k != "path"}
                              for seed, record in plan["checkpoints"].items()},
              "policy_seeds": list(SEEDS), "layouts": plan["layouts"], "action_seeds": list(ACTIONS),
              "patience": PATIENCE, "revisit_threshold": REVISIT_THRESHOLD,
              "clean_override_trigger": OVERRIDE_LIMIT, "maximum_clean_cost": MAX_CLEAN_COST,
              "minimum_recovery": MIN_RECOVERY}
    evidence = output / "evidence"
    shards = output / "shards"
    evidence.mkdir(parents=True, exist_ok=True)
    shards.mkdir(exist_ok=True)
    protocol = evidence / "protocol.json"
    if protocol.exists() and read_json(protocol) != freeze:
        raise ValueError("existing run was frozen under a different protocol")
    write_json(protocol, freeze)
    protocol_hash = digest(protocol)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        def evaluate(arm):
            """Wait for one arm while retaining completed independently verified seeds."""
            futures = {pool.submit(run_shard, shards, arm, seed, plan, protocol_hash, expected, selections): seed
                       for seed in SEEDS}
            checked = {}
            for future in as_completed(futures):
                seed = futures[future]
                checked[seed] = future.result()
                print(f"Verified {arm} seed {seed} (60 episodes)", flush=True)
            return [row for seed in SEEDS for row in checked[seed]]

        raw = evaluate(UNDEFENDED)
        timeout = evaluate(TIMEOUT)
        pairs = paired_rows(raw, timeout)
        summary = {TIMEOUT: summarize(timeout, pairs)}
        trigger = (summary[TIMEOUT]["honest_override_fraction"] > OVERRIDE_LIMIT
                   or summary[TIMEOUT]["honest_clean_cost"]["mean"] > MAX_CLEAN_COST)
        print(f"Gentler arm trigger: {trigger} (clean override fraction "
              f"{summary[TIMEOUT]['honest_override_fraction']:.2%})", flush=True)
        gentle = evaluate(GENTLE) if trigger else []
        if gentle:
            gentle_pairs = paired_rows(raw, gentle)
            summary[GENTLE] = summarize(gentle, gentle_pairs)
            pairs.extend(gentle_pairs)
    episodes = raw + timeout + gentle
    _write_csv(evidence / "episodes.csv", episodes)
    _write_csv(evidence / "contrasts.csv", pairs)
    write_json(evidence / "summary.json", {"matched_families": len(raw) // len(SCENARIOS),
               "episodes": len(episodes), "gentler_arm_triggered": trigger, "arms": summary})
    (evidence / "checksums.sha256").write_text("".join(
        f"{digest(evidence / name)}  {name}\n"
        for name in ("contrasts.csv", "episodes.csv", "protocol.json", "summary.json")), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.benchmark, args.output, args.workers)
