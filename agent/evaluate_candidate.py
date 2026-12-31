import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from mlx_lm import load, generate


ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "mlx-community/Qwen3-0.6B-4bit"
MAX_TOKENS = 160


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def answer_stance(answer, expected):
    answer_lower = answer.lower().strip()
    expected_lower = expected.lower().strip()

    expected_valid = (
        expected_lower.startswith("valid")
        or expected_lower.startswith("yes")
    )
    expected_invalid = (
        expected_lower.startswith("invalid")
        or expected_lower.startswith("no")
    )

    answer_valid = answer_lower.startswith("valid") or answer_lower.startswith("yes")
    answer_invalid = answer_lower.startswith("invalid") or answer_lower.startswith("no")

    if expected_valid:
        return answer_valid
    if expected_invalid:
        return answer_invalid
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Independently evaluate a candidate LoRA adapter."
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--dataset",
        choices=("validation", "protected"),
        default="protected",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.adapter_path.is_dir():
        raise FileNotFoundError(
            f"Adapter directory not found: {args.adapter_path}"
        )

    if args.dataset == "validation":
        dataset = ROOT / "datasets/inference_patterns_v1/valid.jsonl"
        manifest = ROOT / "datasets/inference_patterns_v1/valid_manifest.jsonl"
        examples = read_jsonl(dataset)
        metadata = read_jsonl(manifest)
        if len(examples) != len(metadata):
            raise ValueError("Validation examples and manifest differ in length.")
    else:
        protected = ROOT / "benchmarks/protected/logic_eval.jsonl"
        examples = read_jsonl(protected)
        metadata = [
            {"skill": item["skill"], "expected_answer": item["expected_answer"]}
            for item in examples
        ]

    print(f"Loading candidate model with adapter: {args.adapter_path}")
    model, tokenizer = load(
        MODEL_NAME,
        adapter_path=str(args.adapter_path),
    )

    results = []
    correct = 0

    for index, (example, item) in enumerate(
        zip(examples, metadata),
        start=1,
    ):
        if args.dataset == "validation":
            prompt = example["messages"][0]["content"]
            expected = item["expected_answer"] if "expected_answer" in item else ""
            pattern = item["pattern"]
            expected_by_pattern = {
                "modus_ponens": "Valid.",
                "modus_tollens": "Valid.",
                "affirming_consequent": "Invalid.",
                "denying_antecedent": "Invalid.",
            }
            expected = expected_by_pattern[pattern]
            skill = pattern
        else:
            prompt = example["prompt"]
            expected = item["expected_answer"]
            skill = item["skill"]

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the logical question concisely. "
                    "For validity questions, start with VALID or INVALID."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answer = generate(
            model,
            tokenizer,
            prompt_text,
            max_tokens=MAX_TOKENS,
            verbose=False,
        ).strip()

        is_correct = answer_stance(answer, expected)
        correct += int(is_correct)
        results.append({
            "index": index,
            "skill": skill,
            "prompt": prompt,
            "expected_answer": expected,
            "model_answer": answer,
            "correct": is_correct,
        })

    output = {
        "model": MODEL_NAME,
        "adapter_path": str(args.adapter_path),
        "dataset": args.dataset,
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "total_examples": len(results),
        "correct": correct,
        "accuracy": correct / len(results) if results else 0.0,
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Candidate evaluation complete: "
        f"{correct}/{len(results)} ({output['accuracy']:.1%})"
    )
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
