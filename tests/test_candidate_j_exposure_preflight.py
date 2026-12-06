"""Protect the proposed detector layout split without creating dataset rows."""

from importlib import import_module
from pathlib import Path

import pytest

from stigmergy.environment import GridConfig


def test_group_proposal_keeps_seed_aliases_and_final_reservations(monkeypatch):
    """Verify the detector proposal has no physical overlap and covers all layouts."""
    pytest.importorskip("sb3_contrib")
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "scripts")
    preflight = import_module("candidate_j_exposure_preflight")
    archived = preflight.read_json(preflight.ARCHIVE / "candidate-j-confirmation" / "protocol.json")
    layouts = preflight.assign_groups(GridConfig(**archived["grid"]))
    assert len({row["layout_id"] for row in layouts}) == 72
    assert len([row for row in layouts if row["partition"] == "train"]) == 48
    final = {row["seed"] for row in layouts if row["partition"] == "final_reserved"}
    assert final == set(archived["final_seeds"])
    validation = [row for row in layouts if row["partition"] == "validation"]
    assert len(validation) == 12
    assert all(all(alias >= 16 for alias in row["previous_seeds"]) for row in validation)
    duplicated_layout = next(row for row in layouts if {10, 100}.issubset(row["previous_seeds"]))
    assert duplicated_layout["partition"] == "train"
