
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "datasets/inference_patterns_v1"
TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VALID_FILE = OUTPUT_DIR / "valid.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "valid_manifest.jsonl"

RANDOM_SEED = 2027

SCENARIO_PAIRS = [
    {
        "p_statement": "this city is in Japan",
        "q_statement": "this city is in Asia",
        "domain": "geography"
    },
    {
        "p_statement": "this integer is divisible by 9",
        "q_statement": "this integer is divisible by 3",
        "domain": "mathematics"
    },
    {
        "p_statement": "this shape is a square",
        "q_statement": "this shape has four sides",
        "domain": "geometry"
    },
    {
        "p_statement": "this planet is Mars",
        "q_statement": "this planet orbits the Sun",
        "domain": "astronomy"
    },
    {
        "p_statement": "this animal is a bat",
        "q_statement": "this animal is a mammal",
        "domain": "biology"
    }
]

PATTERNS = {
    "modus_ponens": {
        "fact": "p",
        "conclusion": "q",
        "valid": True,
        "name": "modus ponens"
    },
    "modus_tollens": {
        "fact": "not_q",
        "conclusion": "not_p",
        "valid": True,
        "name": "modus tollens"
    },
    "affirming_consequent": {
        "fact": "q",
        "conclusion": "p",
        "valid": False,
        "name": "affirming the consequent"
    },
    "denying_antecedent": {
        "fact": "not_p",
        "conclusion": "not_q",
        "valid": False,
        "name": "denying the antecedent"
    }
}


def negate(statement):
    return f"It is not the case that {statement}."


def make_fact(pattern, p, q):
    fact_type = PATTERNS[pattern]["fact"]

    if fact_type == "p":
        return f"{p.capitalize()}."

    if fact_type == "q":
        return f"{q.capitalize()}."

    if fact_type == "not_p":
        return negate(p)

    if fact_type == "not_q":
        return negate(q)

    raise ValueError(f"Unknown fact type: {fact_type}")


def make_conclusion(pattern, p, q):
    conclusion_type = PATTERNS[pattern]["conclusion"]

    if conclusion_type == "p":
        return f"{p.capitalize()}."

    if conclusion_type == "q":
        return f"{q.capitalize()}."

    if conclusion_type == "not_p":
        return negate(p)

    if conclusion_type == "not_q":
        return negate(q)

    raise ValueError(
        f"Unknown conclusion type: {conclusion_type}"
    )


def make_answer(pattern):
    info = PATTERNS[pattern]
    name = info["name"]

    if info["valid"]:
        if pattern == "modus_ponens":
            explanation = (
                "The conditional says that P implies Q, "
                "and P is given as true. Therefore Q follows."
            )
        else:
            explanation = (
                "If P implies Q, but Q is false, "
                "then P must also be false."
            )

        return (
            f"Yes, this reasoning is logically valid. "
            f"This is {name}. {explanation}"
        )

    if pattern == "affirming_consequent":
        explanation = (
            "Knowing Q is true does not establish P. "
            "Q could be true for another reason."
        )
    else:
        explanation = (
            "Knowing P is false does not establish that Q is false. "
            "Q could still be true for another reason."
        )

    return (
        f"No, this reasoning is logically invalid. "
        f"This is {name}. {explanation} "
        f"This is the fallacy of {name}."
    )


def build_example(pair, pattern):
    p = pair["p_statement"]
    q = pair["q_statement"]

    fact = make_fact(pattern, p, q)
    conclusion = make_conclusion(pattern, p, q)

    prompt = (
        "Consider the following conditional statement:\n"
        f"If {p}, then {q}.\n\n"
        "We are also given:\n"
        f"{fact}\n"
        "Therefore:\n"
        f"{conclusion}\n\n"
        "Is this reasoning logically valid? "
        "Identify the inference pattern and explain why."
    )

    answer = make_answer(pattern)

    return {
        "pattern": pattern,
        "domain": pair["domain"],
        "p_statement": p,
        "q_statement": q,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer}
        ]
    }


def validate_training_separation(examples):
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    with TRAIN_FILE.open(encoding="utf-8") as f:
        training_records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    training_prompts = {
        record["messages"][0]["content"]
        for record in training_records
    }

    validation_prompts = {
        example["messages"][0]["content"]
        for example in examples
    }

    overlap = training_prompts.intersection(validation_prompts)

    if overlap:
        raise ValueError(
            f"Validation data overlaps training data: {len(overlap)}"
        )

    print("Training/validation prompt separation verified.")


def main():
    examples = []

    # Build four inference patterns for each scenario.
    for pair in SCENARIO_PAIRS:
        for pattern in PATTERNS:
            examples.append(build_example(pair, pattern))

    if len(examples) != 20:
        raise ValueError(
            f"Expected 20 examples, got {len(examples)}"
        )

    # Independently shuffle the validation examples.
    random.Random(RANDOM_SEED).shuffle(examples)

    counts = {pattern: 0 for pattern in PATTERNS}

    for example in examples:
        counts[example["pattern"]] += 1

    if any(count != 5 for count in counts.values()):
        raise ValueError(
            f"Incorrect pattern distribution: {counts}"
        )

    # Check that no validation prompt duplicates a training prompt.
    validate_training_separation(examples)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # MLX-LM training-compatible chat format.
    with VALID_FILE.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(
                {"messages": example["messages"]},
                ensure_ascii=False
            ) + "\n")

    # Separate metadata for validation analysis.
    with MANIFEST_FILE.open("w", encoding="utf-8") as f:
        for index, example in enumerate(examples, start=1):
            record = {
                "example_id": index,
                "pattern": example["pattern"],
                "domain": example["domain"],
                "p_statement": example["p_statement"],
                "q_statement": example["q_statement"]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nValidation dataset created successfully.")
    print(f"Validation file: {VALID_FILE}")
    print(f"Manifest file: {MANIFEST_FILE}")
    print(f"Total examples: {len(examples)}")
    print(f"Random seed: {RANDOM_SEED}")
    print("\nPattern distribution:")

    for pattern, count in counts.items():
        print(f"  {pattern}: {count}")

    print("\nStructural validation passed.")


if __name__ == "__main__":
    main()

