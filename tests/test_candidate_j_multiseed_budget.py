"""Protect the multi-seed budget study's fairness and decision rules.

The synthetic episode matrix exercises validation and paired reporting
without training PPO. It includes a separate deterministic outcome per
map, an all-seed budget gain and a masked policy that improves even more.
"""

import importlib
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    """Import the experiment scripts without running their command-line stages."""
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    return (importlib.import_module("candidate_j_multiseed_budget"),
            importlib.import_module("analyze_candidate_j_multiseed_budget"))


def fixture_scores(engine):
    """Build a complete synthetic study with a deterministic zero-delivery outcome."""
    sampled = {(300000, "full"): 70, (600000, "full"): 80,
               (300000, "no_pheromone"): 60, (600000, "no_pheromone"): 75}
    rows = []
    for (seed, budget, mode), map_seed, action in product(engine.JOBS, engine.MAPS, (*engine.ACTIONS, None)):
        delivered = sampled[(budget, mode)] if action is not None else 0
        rows.append({"training_seed": str(seed), "budget": str(budget), "mode": mode,
                     "map_seed": str(map_seed), "action_seed": str(action) if action is not None else "",
                     "steps": "1100", "deliveries": str(delivered), "completed": "False",
                     "first_pickup": "10" if delivered else "", "first_delivery": "20" if delivered else "",
                     "delivery_50": "100" if delivered else "", "delivery_100": ""})
    return rows


def test_protocol_balances_fresh_layouts_and_keeps_job_settings_paired(modules):
    engine, _ = modules
    protocol = engine.protocol()
    assert [r["seed"] for r in protocol["layouts"]] == list(engine.MAPS)
    assert len({r["layout_id"] for r in protocol["layouts"]}) == 12
    prior = engine.read_json(engine.PREVIOUS / "protocol.json")
    pilot = engine.read_json(engine.PREVIOUS / "budget-protocol.json")
    assert set(engine.MAPS).isdisjoint(prior["confirmation_seeds"] + prior["final_seeds"] + pilot["map_seeds"])
    assert len(protocol["jobs"]) == 20
    common = [{k: v for k, v in j["training"].items()
               if k not in ("seed", "observation_mode", "total_transitions")} for j in protocol["jobs"].values()]
    assert all(c == common[0] for c in common)
    assert {j["actual_agent_transitions"] for j in protocol["jobs"].values()} == {300032, 600064}


def test_signed_paired_gains_ignore_deterministic_trials(modules):
    engine, analysis = modules
    result = analysis.summarize(analysis.index_episodes(fixture_scores(engine), 100, 1100))
    assert result["full_gain_mean"] == 10
    assert result["full_gain_95_percent_interval"] == [10, 10]
    assert result["full_gain_positive_seeds"] == 5
    assert result["masked_gain_mean"] == 15
    assert result["gap_change_mean"] == -5
    assert result["repeatable_full_gain"]
    assert result["all_seed_600k_clean_gate"]
    assert all(row["mean_deliveries"] == 0 for row in result["deterministic"].values())


def test_reject_duplicate_missing_and_inconsistent_episode_rows(modules):
    engine, analysis = modules
    rows = fixture_scores(engine)
    with pytest.raises(ValueError, match="duplicate episode"):
        analysis.index_episodes([*rows, rows[0]], 100, 1100)
    with pytest.raises(ValueError, match="1 missing"):
        analysis.index_episodes(rows[:-1], 100, 1100)
    rows[0]["first_delivery"] = ""
    with pytest.raises(ValueError, match="invalid delivery or timing"):
        analysis.index_episodes(rows, 100, 1100)
