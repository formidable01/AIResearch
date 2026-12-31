import json
import sqlite3

import pytest

from agent import experiment_manager


def test_registry_initialization(tmp_path, monkeypatch):
    registry = tmp_path / "model_history.db"
    monkeypatch.setattr(experiment_manager, "REGISTRY", registry)

    experiment_manager.init_registry()

    connection = sqlite3.connect(registry)
    columns = {
        row[1]
        for row in connection.execute(
            "PRAGMA table_info(experiments)"
        )
    }
    connection.close()

    assert "status" in columns
    assert "promotion_reason" in columns


def test_human_approval_is_required(tmp_path):
    proposal = tmp_path / "proposal.json"
    proposal.write_text(
        json.dumps({
            "scenario_pairs": [
                {"human_verified": False},
            ]
        }),
        encoding="utf-8",
    )

    with pytest.raises(PermissionError, match="Human approval"):
        experiment_manager.require_human_approval(proposal)


def test_promotion_thresholds(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate.json"
    protected = tmp_path / "protected.json"
    protected_results = [
        {"skill": skill, "correct": True}
        for skill in (
            ["quantifiers"] * 10
            + ["transitivity"] * 10
            + ["contrapositive"] * 10
            + ["converse"] * 8
            + ["converse"] * 2
        )
    ]
    protected_results[-1]["correct"] = False
    candidate.write_text(
        json.dumps({
            "dataset": "validation",
            "accuracy": 0.85,
            "adapter_path": "experiments/adapters/test_candidate",
        }),
        encoding="utf-8",
    )
    protected.write_text(
        json.dumps({
            "dataset": "protected",
            "accuracy": 0.90,
            "adapter_path": "experiments/adapters/test_candidate",
            "results": protected_results,
        }),
        encoding="utf-8",
    )

    accepted, reason = experiment_manager.promote(protected, candidate)
    assert accepted
    assert "Promoted" in reason


def test_promotion_rejects_adapter_mismatch(tmp_path):
    candidate = tmp_path / "candidate.json"
    protected = tmp_path / "protected.json"
    candidate.write_text(
        json.dumps({
            "dataset": "validation",
            "accuracy": 0.90,
            "adapter_path": "experiments/adapters/candidate_a",
        }),
        encoding="utf-8",
    )
    protected.write_text(
        json.dumps({
            "dataset": "protected",
            "accuracy": 0.95,
            "adapter_path": "experiments/adapters/candidate_b",
            "results": [],
        }),
        encoding="utf-8",
    )

    accepted, reason = experiment_manager.promote(protected, candidate)
    assert not accepted
    assert "different adapters" in reason


def test_promotion_requires_converse_threshold(tmp_path):
    candidate = tmp_path / "candidate.json"
    protected = tmp_path / "protected.json"
    protected_results = []
    for skill, count in {
        "quantifiers": 10,
        "transitivity": 10,
        "contrapositive": 10,
    }.items():
        protected_results.extend(
            {"skill": skill, "correct": True}
            for _ in range(count)
        )
    protected_results.extend(
        {"skill": "converse", "correct": index < 7}
        for index in range(10)
    )
    candidate.write_text(
        json.dumps({
            "dataset": "validation",
            "accuracy": 0.90,
            "adapter_path": "experiments/adapters/test_candidate",
        }),
        encoding="utf-8",
    )
    protected.write_text(
        json.dumps({
            "dataset": "protected",
            "accuracy": 0.95,
            "adapter_path": "experiments/adapters/test_candidate",
            "results": protected_results,
        }),
        encoding="utf-8",
    )

    accepted, reason = experiment_manager.promote(protected, candidate)
    assert not accepted
    assert "converse" in reason
