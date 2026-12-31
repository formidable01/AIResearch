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
    candidate.write_text(
        json.dumps({"dataset": "validation", "accuracy": 0.85}),
        encoding="utf-8",
    )
    protected.write_text(
        json.dumps({"dataset": "protected", "accuracy": 0.90}),
        encoding="utf-8",
    )

    accepted, reason = experiment_manager.promote(protected, candidate)
    assert accepted
    assert "Promoted" in reason
