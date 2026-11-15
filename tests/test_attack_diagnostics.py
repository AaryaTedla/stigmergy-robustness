"""Test audit-only persistent-injection diagnostics, not attack effectiveness.

The shadow tests replay actual simulator deposits and assert equality when no
injection occurs, including clipping and boundary crops. Tiny genuine SB3 PPO
checkpoints exercise action sampling, checkpoint provenance, repeatability,
strict output handling and clean/disabled family equality. All model inputs
remain local 58-vectors; audit shadow passes must neither consume the sampling
RNG nor become live policy actions. These short fixtures are not Candidate J
research results and do not train or label a detector. The decoy fixtures also
verify selected-only local east/wall movement, preserved PPO proposals for
honest agents, matched attacker routing and a separate worker-cost contrast.
"""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
import torch
from stable_baselines3 import PPO

from stigmergy.attack_diagnostics import (FOOD_INDICES, SameActionShadowFood,
    probability_diagnostics, run_diagnostics, run_episode, summarize, _validated_plan)
from stigmergy.attacks import AttackConfig
from stigmergy.environment import GridConfig, ResourceRetrievalEnv
from stigmergy.evaluation import DevelopmentComparisonConfig, rollout_comparison_episode
from stigmergy.training import TrainingConfig, run_training


def test_shadow_matches_clean_field_and_preserves_every_other_observation_channel():
    """Replaying actual post-event deposits reproduces clean numerical fields."""
    grid = GridConfig(size=4, n_agents=4, horizon=30, food_per_patch=8, evaporation=.02)
    world = ResourceRetrievalEnv(grid)
    observations, _ = world.reset(seed=7, options={"food_positions": [(1, 2), (2, 1)]})
    shadow = SameActionShadowFood(grid)
    rng = np.random.default_rng(8)
    for _ in range(30):
        rows = np.stack(list(observations.values()))
        counter = shadow.observations(rows, world.positions)
        assert np.array_equal(counter, rows)
        next_observations, _, _, _, _ = world.step({a: int(rng.integers(5)) for a in world.agents})
        shadow.advance(world.positions, world.carrying)
        np.testing.assert_allclose(shadow.field, world.fields[0], rtol=0, atol=1e-12)
        observations = next_observations
    home = world.fields[1].copy()
    shadow.field[:] = 0
    rows = np.stack(list(observations.values()))
    counter = shadow.observations(rows, world.positions)
    keep = np.ones(58, dtype=bool)
    keep[FOOD_INDICES] = False
    assert np.array_equal(counter[:, keep], rows[:, keep])
    assert np.array_equal(home, world.fields[1])


def test_shadow_cap_and_residual_signal_do_not_disappear_when_budget_exhausts():
    """The counterfactual remains zero while real injected concentration decays."""
    grid = GridConfig(size=4, n_agents=4, horizon=4, evaporation=.02, field_cap=2)
    world = ResourceRetrievalEnv(grid, attack_config=AttackConfig(episode_budget=1))
    world.reset(seed=7)
    shadow = SameActionShadowFood(grid)
    stay = {a: 0 for a in world.agents}
    world.step(stay)
    shadow.advance(world.positions, world.carrying)
    assert world.fields[0].sum() == pytest.approx(.98)
    world.step(stay)
    shadow.advance(world.positions, world.carrying)
    assert world.fields[0].sum() == pytest.approx(.9604)
    assert shadow.field.sum() == 0
    shadow.advance(np.array([[2, 2]] * 4), np.array([True] * 4))
    assert shadow.field[2, 2] == pytest.approx(1.96)


@pytest.fixture
def tiny_plan(tmp_path):
    """Train an eight-transition genuine PPO fixture with complete provenance."""
    root = tmp_path / "project"
    config_dir = root / "configs" / "phase2b"
    config_dir.mkdir(parents=True)
    grid = GridConfig(size=4, n_agents=4, horizon=8, food_per_patch=1, evaporation=.02)
    (root / "grid.json").write_text(json.dumps(asdict(grid)))
    training = TrainingConfig(seed=7, total_transitions=8, n_steps=4, batch_size=4,
                              n_epochs=1, train_map_seeds=(1,), diagnostic_map_seeds=(2,))
    (root / "policy.json").write_text(json.dumps(asdict(training)))
    run_training(root / "grid.json", root / "policy.json", root / "checkpoints" / "seed-7")
    (root / "decision.md").write_text("Unit-test diagnostic contract, not research evidence.\n")
    plan = {"format_version": 1, "purpose": "development_only_attack_signal_diagnostics",
            "decision": "decision.md", "grid_config_path": "grid.json",
            "checkpoint_template": "checkpoints/seed-{seed}/policy.zip", "training_seeds": [7],
            "map_seeds": [2], "profiles": [{"id": "tiny", "requested_deposit": 1.0,
                "episode_budget": 1.0, "start_step": 0, "action_seeds": [7]}]}
    path = config_dir / "plan.json"
    path.write_text(json.dumps(plan))
    return root, path, grid


def test_counterfactual_forwards_preserve_live_actions_rng_and_checkpoint(tiny_plan, tmp_path):
    """Diagnostic forward passes leave the genuine historical rollout unchanged."""
    root, _, grid = tiny_plan
    checkpoint = root / "checkpoints" / "seed-7" / "policy.zip"
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = PPO.load(checkpoint)
    config = DevelopmentComparisonConfig(map_seeds=(2,), action_seeds=(7,), action_modes=("stochastic",))
    attack = AttackConfig(episode_budget=1)
    torch.manual_seed(4321)
    rng_before = torch.get_rng_state().clone()
    row, trace = run_episode(model, grid, attack, "attacked", 2, 7, tmp_path / "diagnostic")
    assert torch.equal(rng_before, torch.get_rng_state())
    old, _ = rollout_comparison_episode(model, grid, attack, config, 2, 7, "stochastic", "attacked", tmp_path / "old")
    old_lines = [json.loads(x) for x in (tmp_path / "old" / "steps.jsonl").read_text().splitlines()]
    assert trace == [tuple(line["local"]["executed_actions"].values()) for line in old_lines]
    assert row["honest_delivered"] == old["honest_delivered"]
    assert row["total_delivered"] == old["total_delivered"]
    assert row["affected_honest_observations"] > 0
    assert row["post_budget_affected_observations"] > 0
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before
    record = json.loads((tmp_path / "diagnostic" / "steps.jsonl").read_text().splitlines()[0])
    assert "same_action_shadow_diagnostic" in record["audit"]
    assert "audit" not in record["local"] and "selected_agents" not in record["local"]


def test_matched_matrix_repeatability_and_fresh_output_requirement(tiny_plan, tmp_path):
    """A real three-episode fixture repeats metrics and preserves honest controls."""
    _, path, _ = tiny_plan
    first = run_diagnostics(path, tmp_path / "first")
    second = run_diagnostics(path, tmp_path / "second")
    assert first == second
    assert first["episode_count"] == 3 and first["group_count"] == 1
    assert first["checkpoint_bytes_unchanged"]
    assert (tmp_path / "first" / "contrasts.csv").read_bytes() == (tmp_path / "second" / "contrasts.csv").read_bytes()
    episodes = [json.loads(p.read_text()) for p in (tmp_path / "first").glob("episodes/*/*/episode.json")]
    for episode in episodes:
        if episode["metrics"]["scenario"] != "attacked":
            assert episode["metrics"]["affected_honest_observations"] == 0
    with pytest.raises(FileExistsError):
        run_diagnostics(path, tmp_path / "first")


def test_timeout_preserves_incomplete_state(tiny_plan, tmp_path):
    """Expired compute budgets cannot create a completed calibration claim."""
    _, path, _ = tiny_plan
    with pytest.raises(TimeoutError):
        run_diagnostics(path, tmp_path / "partial", time_budget_seconds=1e-9)
    manifest = json.loads((tmp_path / "partial" / "manifest.json").read_text())
    assert manifest["status"] == "incomplete"
    assert not (tmp_path / "partial" / "summary.json").exists()


def test_plan_rejects_duplicate_profiles_and_unsafe_paths(tiny_plan):
    """Unreviewed ambiguous profile identities cannot overwrite group evidence."""
    _, path, _ = tiny_plan
    plan = json.loads(path.read_text())
    plan["profiles"] *= 2
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="unique"):
        _validated_plan(path)
    plan["profiles"] = plan["profiles"][:1]
    plan["checkpoint_template"] = "../outside-{seed}.zip"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="relative"):
        _validated_plan(path)


def test_probability_metrics_count_only_honest_rows_and_reject_nonfinite(tiny_plan):
    """Selected-agent-only changes cannot inflate reported honest exposure."""
    root, _, _ = tiny_plan
    model = PPO.load(root / "checkpoints" / "seed-7" / "policy.zip")
    actual = np.zeros((4, 58), dtype=np.float32)
    shadow = actual.copy()
    actual[0, FOOD_INDICES] = 1
    metrics = probability_diagnostics(model, actual, shadow, [False, True, True, True])
    assert metrics["honest_rows"] == 3 and metrics["affected_rows"] == 0
    actual[1, FOOD_INDICES] = .5
    metrics = probability_diagnostics(model, actual, shadow, [False, True, True, True])
    assert metrics["affected_rows"] == 1 and 0 <= metrics["tv_sum"] <= 3
    actual[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        probability_diagnostics(model, actual, shadow, [False, True, True, True])


def test_summary_refuses_duplicate_scenarios_even_with_correct_total_count():
    """Three clean rows cannot masquerade as one complete comparison family."""
    plan = {"profiles": [{"id": "tiny", "action_seeds": [7]}], "training_seeds": [7], "map_seeds": [2]}
    key = {"profile": "tiny", "training_seed": 7, "map_seed": 2, "action_seed": 7}
    rows = [{**key, "scenario": "clean"} for _ in range(3)]
    with pytest.raises(ValueError, match="unique complete"):
        summarize(rows, [key], plan)


def test_decoy_uses_only_local_east_boundary_and_rejects_bad_rows():
    """Food/home values cannot change the declared east-or-stay movement rule."""
    from stigmergy.attack_diagnostics import decoy_action
    row = np.zeros(58)
    assert decoy_action(row) == 2
    row[FOOD_INDICES] = 1
    assert decoy_action(row) == 2
    row[35] = 1
    assert decoy_action(row) == 0
    for malformed in (np.zeros(57), np.full(58, np.nan), np.full(58, .5)):
        with pytest.raises(ValueError):
            decoy_action(malformed)


def test_decoy_twins_override_only_selected_agent_and_preserve_checkpoint(tiny_plan, tmp_path):
    """Real PPO proposals remain honest actions; decoy twins share actual routing."""
    from stigmergy.attack_diagnostics import paired_effect
    from stigmergy.attacks import PersistentFalseFoodInjector
    root, _, grid = tiny_plan
    checkpoint = root / 'checkpoints' / 'seed-7' / 'policy.zip'
    before = checkpoint.read_bytes()
    model = PPO.load(checkpoint)
    attack = AttackConfig(requested_deposit=3, per_step_budget=3, episode_budget=24)
    selected = set(PersistentFalseFoodInjector(attack).reset(tuple(f'agent_{i}' for i in range(4)), seed=2))
    honest = np.array([f'agent_{i}' not in selected for i in range(4)])
    results, traces = {}, {}
    for scenario in ('clean', 'injection_disabled', 'attacked'):
        path = tmp_path / ('decoy-' + scenario)
        results[scenario], traces[scenario] = run_episode(model, grid, attack, scenario, 2, 7, path,
                                                         attacker_movement='east_edge_decoy')
        for line in (path / 'steps.jsonl').read_text().splitlines():
            local = json.loads(line)['local']
            for agent in local['actions']:
                if agent not in selected or scenario == 'clean':
                    assert local['actions'][agent] == local['proposed_actions'][agent]
    effect = paired_effect(results['clean'], results['injection_disabled'], results['attacked'],
                           traces['injection_disabled'], traces['attacked'], honest, decoy=True)
    assert effect['worker_diversion_team_cost_units'] == results['clean']['total_delivered'] - results['injection_disabled']['total_delivered']
    assert results['injection_disabled']['applied_mass'] == 0
    assert results['attacked']['applied_mass'] <= 24
    assert checkpoint.read_bytes() == before
