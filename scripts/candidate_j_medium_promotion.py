"""Train two Decision 0055 schedule probes on the frozen shared PPO recipe.

Pass the Decision 0052 training and benchmark folders and a fresh work
directory. The only intervention is deferring entry to the existing mixed
stage at complete episode resets using training pickup counts. No validation
or simulator labels feed the actor. Four-agent steps cost four transitions.
Save full training diagnostics and reload every checkpoint. A later invocation
revalidates successful jobs and keeps failed attempts. Use the separate
promotion scoring script to compare the final weights with saved controls.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import configure

from candidate_j_confirmation import ROOT, check_frozen, digest, read_json, write_json
from candidate_j_mixed_curriculum import MixedGrid, StageSnapshots, EARLY_TARGET
from candidate_j_search_audit import bind, verified_table, SOURCE
from stigmergy.environment import GridConfig
from stigmergy.training import TrainingConfig

DECISION = ROOT / "docs/decisions/0055-candidate-j-medium-promotion.md"
SEEDS = (497, 477)
START, LIMIT = 200704, 301056
WINDOW, REQUIRED = 10, 8


def promotion(end, pickups):
    """Return a gate decision for a completed episode, or None to continue medium."""
    if end < START:
        return None
    count = sum(x > 0 for x in pickups[-WINDOW:])
    passed = len(pickups) >= WINDOW and count >= REQUIRED
    if passed or end >= LIMIT:
        return dict(end=end, successes=count, passed=passed)
    return None


class PromotionGrid(MixedGrid):
    """Delay only the target threshold, leaving the parent reset sequence intact."""

    def __init__(self, grid, config, plan):
        super().__init__(grid, config, "mixed", plan["warmup_panels"], plan["thresholds"])
        self.medium = []
        self.entry = None

    def reset(self):
        """The parent auto-resets before it logs the last step's pickup.

        Delivered plus still carried counts every actual pickup through the
        terminal step. Verify against completed training records after learn().
        """
        if self.transitions and self.phase == "medium" and self.entry is None:
            self.medium.append(int(self.world.delivered_total + self.world.carrying.sum()))
            self.entry = promotion(self.transitions, self.medium)
            self.thresholds["target"] = self.transitions + int(self.entry is None)
        return super().reset()


def protocol(old, benchmark):
    """Bind prior training parameters, held-fixed maps, budget and scoring panels."""
    parent, _, _ = bind(old, benchmark)
    distant = read_json(verified_table(SOURCE.parent / "candidate-j-mixed-curriculum/screen",
                                       "protocol.json"))["training_protocol"]
    if parent["thresholds"] != [100352, START] or parent["actual_agent_transitions"] != 500224:
        raise ValueError("unexpected schedule")
    return dict(decision=digest(DECISION), trainer=digest(Path(__file__)), original=digest(old / "protocol.json"),
                start=START, limit=LIMIT, window=WINDOW, required=REQUIRED, grid=parent["grid"],
                warmup_panels=parent["warmup_panels"], thresholds=parent["thresholds"],
                training={str(s): parent["training"][f"seed-{s}_mixed_full"] for s in SEEDS},
                layouts={**parent["layouts"], "distant": distant["layouts"]["distant"]},
                actions={**parent["actions"], "distant": distant["actions"]["distant"]})


def checked(work, plan, seed):
    """Reconstruct the first eligible reset and check every stored artifact."""
    folder = work / str(seed)
    marker = read_json(folder / "complete.json")
    attempt = folder / marker["attempt"]
    state = read_json(attempt / "training.json")
    medium = []
    entry = None
    for r in state["episodes"]:
        if r["phase"] == "medium":
            medium.append(r["pickups"])
            entry = entry or promotion(r["agent_transitions_end"], medium)
    snapshots = state["snapshots"]
    original = read_json(SOURCE / f"training/seed-{seed}.json")["snapshots"]
    if (marker["protocol"] != digest(work / "protocol.json") or marker["training"] != digest(attempt / "training.json")
            or state["progress"] != digest(attempt / "progress.csv") or state["entry"] != entry or not entry
            or state["training"] != plan["training"][str(seed)] or state["late_medium"] != (state["late"]+3)//4
            or snapshots["medium_entry"]["parameter_sha256"] != original["medium_entry"]["parameter_sha256"]
            or snapshots["final"]["transitions"] != 500224 or snapshots["budget_probe"]["transitions"] != EARLY_TARGET
            or not 0 < snapshots["late_entry"]["transitions"] - entry["end"] <= 512
            or any(digest(attempt / (k + ".zip")) != v["file_sha256"] for k, v in snapshots.items())):
        raise ValueError("schedule or checkpoint verification failed")
    first = next(r for r in state["episodes"] if r["phase"] == "medium" and r["agent_transitions_end"] >= START)
    if entry["end"] == first["agent_transitions_end"] and (
            snapshots["final"]["parameter_sha256"] != original["final"]["parameter_sha256"]):
        raise ValueError("unmodified schedule did not reproduce")
    return attempt, state


def train(work, plan, seed):
    """Run an uninterrupted PPO job with the same CPU recipe as Decision 0036."""
    folder = work / str(seed)
    folder.mkdir(exist_ok=True)
    if (folder / "complete.json").exists():
        checked(work, plan, seed)
        return
    attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:02d}"
    attempt.mkdir()
    config = TrainingConfig(**plan["training"][str(seed)])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = PromotionGrid(GridConfig(**plan["grid"]), config, plan)
    try:
        model = MaskablePPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=config.n_steps,
                            batch_size=config.batch_size, n_epochs=config.n_epochs,
                            learning_rate=config.learning_rate, gamma=config.gamma, ent_coef=0.0,
                            policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}})
        model.set_logger(configure(str(attempt), ["csv"]))
        snapshots = StageSnapshots(env, attempt)
        model.learn(total_timesteps=config.total_transitions, callback=snapshots)
        snapshots.capture("final")
        if env.medium != [r["pickups"] for r in env.episode_records if r["phase"] == "medium"]:
            raise ValueError("terminal pickup counts differ")
        states = {}
        for name, state in snapshots.records.items():
            path = attempt / (name + ".zip")
            if name == "early_target":
                name = "budget_probe"
                path = path.rename(attempt / (name + ".zip"))
            loaded = MaskablePPO.load(path, device="cpu")
            check_frozen(loaded, dict(path=str(path), **state))
            if loaded.num_timesteps != state["transitions"] or not all(
                    torch.isfinite(t).all().item() for t in loaded.policy.state_dict().values()):
                raise ValueError("checkpoint reload failed")
            states[name] = state
        write_json(attempt / "training.json", dict(training=plan["training"][str(seed)], snapshots=states,
                   entry=env.entry, late=env.late_resets, late_medium=env.late_medium_resets,
                   episodes=env.episode_records, progress=digest(attempt / "progress.csv")))
    finally:
        env.close()
    write_json(folder / "complete.json", dict(attempt=attempt.name, training=digest(attempt / "training.json"),
                                              protocol=digest(work / "protocol.json")))
    checked(work, plan, seed)
    print(seed, env.entry, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "benchmark", "work"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    spec = protocol(args.old, args.benchmark)
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.work / "protocol.json"
    if not path.exists():
        write_json(path, spec)
    if read_json(path) != spec:
        raise ValueError("protocol drift")
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(train, args.work, spec, s) for s in SEEDS]
        for future in futures:
            future.result()
