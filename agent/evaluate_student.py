
import json

from pathlib import Path
from datetime import datetime, timezone

from mlx_lm import load, generate

ROOT = Path(__file__).resolve().parent.parent

MODEL = "mlx-community/Qwen3-0.6B-4bit"

EVALUATION_FILE = (
    ROOT / "benchmarks/protected/logic_eval.jsonl"
)

RESULTS_DIR = ROOT / "experiments/results"
RESULTS_FILE = RESULTS_DIR / "student_baseline.json"

MAX_TOKENS = 160

SYSTEM_INSTRUCTION = """
You are taking a formal logic benchmark.

Answer each question directly in no more than three sentences.
State your conclusion first, then briefly explain why.
Do not invent facts or introduce unrelated examples.
Distinguish carefully between what follows logically and
what is merely possible.
If a conclusion does not follow from the premises, say so.
"""


def main():

    print(f"Loading student model: {MODEL}")
    model, tokenizer = load(MODEL)

    with EVALUATION_FILE.open(encoding="utf-8") as f:
        examples = [
            json.loads(line)
            for line in f if line.strip()
        ]

    results = []

    for index, example in enumerate(examples, 1):

        skill = example["skill"]
        question = example["prompt"]
        expected_answer = example["expected_answer"]

        messages = [
            {
                "role": "system",
                "content": SYSTEM_INSTRUCTION
            },
            {
                "role": "user",
                "content": question
            }
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        print(
            f"\nEvaluating question "
            f"{index}/{len(examples)} ({skill})"
        )

        answer = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=MAX_TOKENS,
            verbose=False
        )

        result = {
            "question_number": index,
            "skill": skill,
            "prompt": question,
            "expected_answer": expected_answer,
            "model_answer": answer
        }

        results.append(result)

        print("Expected:", expected_answer)
        print("Answer:", answer)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "model": MODEL,
        "generation_max_tokens": MAX_TOKENS,
        "answer_format": "concise_three_sentences",
        "evaluation_date": datetime.now(
            timezone.utc
        ).isoformat(),
        "number_of_questions": len(results),
        "results": results
    }

    with RESULTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\nBaseline evaluation complete.")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()

