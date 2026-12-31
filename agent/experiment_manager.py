import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"
PROPOSAL = ROOT / "experiments/proposals/latest_proposal.json"
REGISTRY = ROOT / "registry/model_history.db"
PROTECTED_DIR = ROOT / "benchmarks/protected"
STUDENT_MODEL = "mlx-community/Qwen3-0.6B-4bit"


def run(command):
    print("+", " ".join(str(part) for part in command))
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)


def init_registry():
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(REGISTRY)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            proposal_path TEXT,
            dataset_path TEXT,
            adapter_path TEXT,
            baseline_result TEXT,
            candidate_result TEXT,
            protected_result TEXT,
            promotion_reason TEXT
        )
    """)
    connection.commit()
    connection.close()


def record_experiment(status, **values):
    init_registry()
    connection = sqlite3.connect(REGISTRY)
    connection.execute(
        """
        INSERT INTO experiments (
            created_at, status, proposal_path, dataset_path, adapter_path,
            baseline_result, candidate_result, protected_result, promotion_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            status,
            values.get("proposal"),
            values.get("dataset"),
            values.get("adapter"),
            values.get("baseline"),
            values.get("candidate"),
            values.get("protected"),
            values.get("reason"),
        ),
    )
    connection.commit()
    connection.close()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hash_protected_files():
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(PROTECTED_DIR.iterdir())
        if path.is_file()
    }


def require_human_approval(proposal_path):
    proposal = load_json(proposal_path)
    pairs = proposal.get("scenario_pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Proposal has no scenario pairs.")
    unapproved = [
        index
        for index, pair in enumerate(pairs, start=1)
        if pair.get("human_verified") is not True
    ]
    if unapproved:
        raise PermissionError(
            "Human approval is required. Unapproved scenarios: "
            + ", ".join(str(index) for index in unapproved)
        )
    return proposal


def approve(proposal_path):
    proposal = load_json(proposal_path)
    pairs = proposal.get("scenario_pairs")
    if not isinstance(pairs, list):
        raise ValueError("Proposal has no scenario_pairs list.")
    for pair in pairs:
        pair["human_verified"] = True
    proposal["human_approval"] = {
        "approved": True,
        "approved_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = proposal_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(proposal, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(proposal_path)


def promote(protected_result, candidate_result):
    protected = load_json(protected_result)
    candidate = load_json(candidate_result)
    if protected["dataset"] != "protected":
        raise ValueError("Protected result is missing.")
    if candidate["dataset"] != "validation":
        raise ValueError("Candidate validation result is missing.")

    protected_adapter = protected.get("adapter_path")
    candidate_adapter = candidate.get("adapter_path")
    if not isinstance(protected_adapter, str) or not protected_adapter:
        raise ValueError("Protected result is missing adapter_path.")
    if not isinstance(candidate_adapter, str) or not candidate_adapter:
        raise ValueError("Candidate validation result is missing adapter_path.")

    def resolve_adapter(adapter_path):
        path = Path(adapter_path)
        if not path.is_absolute():
            path = ROOT / path
        return path.resolve()

    if resolve_adapter(protected_adapter) != resolve_adapter(candidate_adapter):
        return False, (
            "Rejected: candidate validation and protected results "
            "reference different adapters."
        )

    category_counts = {}
    results = protected.get("results")
    if not isinstance(results, list):
        raise ValueError("Protected result is missing results.")
    for result in results:
        skill = result.get("skill")
        correct = result.get("correct")
        if skill not in category_counts:
            category_counts[skill] = [0, 0]
        category_counts[skill][1] += 1
        category_counts[skill][0] += int(correct is True)

    category_requirements = {
        "quantifiers": 10,
        "transitivity": 10,
        "contrapositive": 10,
        "converse": 8,
    }
    category_failures = []
    for skill, minimum in category_requirements.items():
        correct, total = category_counts.get(skill, [0, 0])
        if total != 10:
            category_failures.append(
                f"{skill} has {total}/10 examples instead of 10"
            )
        elif correct < minimum:
            category_failures.append(
                f"{skill} {correct}/{total} is below {minimum}/{total}"
            )
    if category_failures:
        return False, "Rejected: " + "; ".join(category_failures) + "."

    protected_accuracy = protected["accuracy"]
    validation_accuracy = candidate["accuracy"]
    if protected_accuracy < 0.80:
        return False, (
            f"Rejected: protected accuracy {protected_accuracy:.1%} "
            "is below 80%."
        )
    if validation_accuracy < 0.80:
        return False, (
            f"Rejected: validation accuracy {validation_accuracy:.1%} "
            "is below 80%."
        )
    return True, (
        f"Promoted: validation {validation_accuracy:.1%}; "
        f"protected {protected_accuracy:.1%}."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Manage LLM research experiments and candidate promotion."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    propose = subparsers.add_parser("propose")
    propose.add_argument("--report", required=True)

    approve_parser = subparsers.add_parser("approve")
    approve_parser.add_argument("--proposal", type=Path, default=PROPOSAL)
    approve_parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly confirm human review of every scenario.",
    )

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--proposal", type=Path, default=PROPOSAL)
    prepare.add_argument("--output-dir", type=Path)

    train = subparsers.add_parser("train")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--adapter-path", type=Path, required=True)
    train.add_argument("--iters", type=int, default=300)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--adapter-path", type=Path, required=True)
    evaluate.add_argument(
        "--dataset",
        choices=("validation", "protected"),
        required=True,
    )
    evaluate.add_argument("--output", type=Path, required=True)

    promote_parser = subparsers.add_parser("promote")
    promote_parser.add_argument("--candidate", type=Path, required=True)
    promote_parser.add_argument("--protected", type=Path, required=True)

    args = parser.parse_args()
    init_registry()

    if args.command == "propose":
        run([
            sys.executable,
            AGENT_DIR / "researcher.py",
            "--report",
            args.report,
        ])
    elif args.command == "approve":
        if not args.confirm:
            raise PermissionError(
                "Pass --confirm to acknowledge manual human approval."
            )
        approve(args.proposal)
    elif args.command == "prepare":
        require_human_approval(args.proposal)
        before_hashes = hash_protected_files()
        command = [
            sys.executable,
            AGENT_DIR / "prepare_dataset.py",
            "--proposal",
            args.proposal,
        ]
        if args.output_dir:
            command.extend(["--output-dir", args.output_dir])
        run(command)
        if hash_protected_files() != before_hashes:
            raise RuntimeError("Protected benchmark files changed during preparation.")
    elif args.command == "train":
        adapter_path = args.adapter_path
        adapter_path.mkdir(parents=True, exist_ok=True)
        data_path = args.data
        if data_path.is_file():
            data_path = data_path.parent
        if not data_path.is_dir():
            raise FileNotFoundError(
                f"Training data directory not found: {data_path}"
            )
        run([
            sys.executable,
            "-m",
            "mlx_lm",
            "lora",
            "--train",
            "--model",
            STUDENT_MODEL,
            "--data",
            data_path,
            "--adapter-path",
            adapter_path,
            "--iters",
            str(args.iters),
            "--seed",
            "42",
        ])
    elif args.command == "evaluate":
        before_hashes = hash_protected_files()
        run([
            sys.executable,
            AGENT_DIR / "evaluate_candidate.py",
            "--adapter-path",
            args.adapter_path,
            "--dataset",
            args.dataset,
            "--output",
            args.output,
        ])
        if hash_protected_files() != before_hashes:
            raise RuntimeError("Protected benchmark files changed during evaluation.")
    elif args.command == "promote":
        accepted, reason = promote(args.protected, args.candidate)
        status = "promoted" if accepted else "rejected"
        protected_result = load_json(args.protected)
        adapter_path = protected_result.get("adapter_path")
        record_experiment(
            status,
            candidate=str(args.candidate),
            protected=str(args.protected),
            adapter=adapter_path,
            reason=reason,
        )
        print(reason)
        if not accepted:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
