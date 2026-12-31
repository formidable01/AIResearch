import json
from pathlib import Path

import pytest

from agent import researcher


def test_save_proposal_rejects_circular_reference(monkeypatch, tmp_path):
    proposal_path = tmp_path / "latest_proposal.json"
    monkeypatch.setattr(researcher, "PROPOSAL_FILE", proposal_path)

    proposal = {"scenario_pairs": []}
    proposal["self"] = proposal

    with pytest.raises(ValueError, match="cannot be serialized"):
        researcher.Researcher.save_proposal(proposal)

    assert not proposal_path.exists()


def test_save_proposal_writes_valid_json(monkeypatch, tmp_path):
    proposal_path = tmp_path / "latest_proposal.json"
    monkeypatch.setattr(researcher, "PROPOSAL_FILE", proposal_path)

    proposal = {
        "observations": ["Observation"],
        "scenario_pairs": [],
    }

    researcher.Researcher.save_proposal(proposal)

    assert json.loads(proposal_path.read_text(encoding="utf-8")) == proposal
