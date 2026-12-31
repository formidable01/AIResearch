import json
from pathlib import Path
from datetime import datetime, timezone

from mlx_lm import load, generate


ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "mlx-community/Qwen3-0.6B-4bit"

ADAPTER_PATH = (
    ROOT / "experiments/adapters/inference_patterns_v1_pilot"
)

VALIDATION_FILE = (
    ROOT / "datasets/inference_patterns_v1/valid.jsonl"
)

MANIFEST_FILE = (
    ROOT / "datasets/inference_patterns_v1/valid_manifest.jsonl"
)

OUTPUT_FILE = (
    ROOT / "experiments/results/student_validation_lora_pilot.json"
)

MAX_TOKENS = 160


EXPECTED = {
    "modus_ponens": (
        "Valid. Given P implies Q and P is true, Q follows."
    ),
    "modus_tollens": (
        "Valid. Given P implies Q and Q is false, P must be false."
    ),
    "affirming_consequent": (
        "Invalid. Q being true does not establish P."
    ),
    "denying_antecedent": (
        "Invalid. P being false does not establish that Q is false."
    ),
}


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    print("Loading validation dataset...")

    examples = read_jsonl(VALIDATION_FILE)
    manifest = read_jsonl(MANIFEST_FILE)

    if len(examples) != 20 or len(manifest) != 20:
        raise ValueError(
            "Expected exactly 20 validation examples and 20 manifest entries."
        )

    # Confirm the corrected geometry scenario is present.
    domains = {item["domain"] for item in manifest}

    if "materials" in domains or "geometry" not in domains:
        raise ValueError(
            "Validation manifest still contains the old materials scenario. "
            "Replace the copper-wire scenario with the square/four-sides "
            "scenario and regenerate the validation dataset."
        )

    # Confirm that the manifest and validation file correspond.
    counts = {}

    for example, metadata in zip(examples, manifest):
        if metadata["pattern"] not in EXPECTED:
            raise ValueError(
                f"Unexpected pattern: {metadata['pattern']}"
            )

        if not example.get("messages"):
            raise ValueError("Validation example has no messages.")

        if example["messages"][0]["role"] != "user":
            raise ValueError("First message must be from the user.")

        counts[metadata["pattern"]] = (
            counts.get(metadata["pattern"], 0) + 1
        )

    if any(counts.get(pattern, 0) != 5 for pattern in EXPECTED):
        raise ValueError(
            f"Unexpected pattern distribution: {counts}"
        )

    print("Validation dataset checks passed.")
    print("Pattern distribution:", counts)

    print("\nLoading student model:", MODEL_NAME)

    model, tokenizer = load(
        MODEL_NAME,
        adapter_path=str(ADAPTER_PATH),
    )

    results = []

    for index, (example, metadata) in enumerate(
        zip(examples, manifest), start=1
    ):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are evaluating formal logical arguments. "
                    "Answer in no more than three sentences. "
                    "Start with either VALID or INVALID. "
                    "Name the exact inference pattern. "
                    "Briefly explain why the conclusion does or does not follow. "
                    "Do not invent facts or add unnecessary discussion."
                ),
            },
            example["messages"][0],
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        print(
            f"\nEvaluating question {index}/20 "
            f"({metadata['pattern']})"
        )

        answer = generate(
            model,
            tokenizer,
            prompt,
            max_tokens=MAX_TOKENS,
            verbose=False,
        )

        results.append({
            "example_id": metadata["example_id"],
            "domain": metadata["domain"],
            "pattern": metadata["pattern"],
            "p_statement": metadata["p_statement"],
            "q_statement": metadata["q_statement"],
            "prompt": example["messages"][0]["content"],
            "expected_answer": EXPECTED[metadata["pattern"]],
            "model_answer": answer.strip(),
        })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "model": MODEL_NAME,
        "dataset": str(VALIDATION_FILE.relative_to(ROOT)),
        "generation_max_tokens": MAX_TOKENS,
        "evaluation_date": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_examples": len(results),
        "pattern_distribution": counts,
        "results": results,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\nValidation baseline completed.")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
