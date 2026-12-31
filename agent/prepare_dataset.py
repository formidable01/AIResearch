
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PROPOSAL = (
    ROOT / "experiments/proposals/latest_proposal.json"
)

DEFAULT_OUTPUT_DIR = (
    ROOT / "datasets/inference_patterns_v3"
)

PATTERNS = [
    "modus_ponens",
    "modus_tollens",
    "affirming_consequent",
    "denying_antecedent",
]

VALID_PATTERNS = {"modus_ponens", "modus_tollens"}
INVALID_PATTERNS = {
    "affirming_consequent",
    "denying_antecedent",
}

PROMPT_TEMPLATES = [
    (
        "Evaluate the following logical argument.\n\n"
        "Conditional statement:\nIf {p}, then {q}.\n\n"
        "Given:\n{fact}\n\n"
        "Conclusion:\n{conclusion}\n\n"
        "Is the conclusion logically entailed by the premises? "
        "Identify the inference pattern and explain your answer."
    ),
    (
        "Determine whether this argument is valid or invalid.\n\n"
        "We know that if {p}, then {q}.\n"
        "We are also told that {fact}\n"
        "The proposed conclusion is that {conclusion}\n\n"
        "Does the conclusion necessarily follow? "
        "Name the logical inference pattern and justify your answer."
    ),
    (
        "Analyze this argument using formal logic.\n\n"
        "Premise 1: If {p}, then {q}.\n"
        "Premise 2: {fact}\n"
        "Proposed conclusion: {conclusion}\n\n"
        "State whether the argument is VALID or INVALID. "
        "Identify its inference pattern and explain why."
    ),
]


def negate(statement):
    return f"It is not the case that {statement}."


def build_argument(pattern, p, q):
    if pattern == "modus_ponens":
        return (
            f"{p}.",
            f"{q}.",
            "P -> Q; P; therefore Q",
            "valid",
        )

    if pattern == "modus_tollens":
        return (
            negate(q),
            negate(p),
            "P -> Q; not Q; therefore not P",
            "valid",
        )

    if pattern == "affirming_consequent":
        return (
            f"{q}.",
            f"{p}.",
            "P -> Q; Q; therefore P",
            "invalid",
        )

    if pattern == "denying_antecedent":
        return (
            negate(p),
            negate(q),
            "P -> Q; not P; therefore not Q",
            "invalid",
        )

    raise ValueError(f"Unknown pattern: {pattern}")


def build_counterexample(scenario):
    example = scenario["counterexample"].strip()

    return (
        f"Consider this counterexample: {example} "
        "It demonstrates that Q can be true while P is false. "
        "Therefore, the premises can be true while the proposed "
        "conclusion is false."
    )


def build_answer(pattern, counterexample=None):
    if pattern == "modus_ponens":
        return (
            "VALID. This is modus ponens. "
            "Logical form: P -> Q; P; therefore Q. "
            "The conditional guarantees Q whenever P is true. "
            "Since P is given, Q necessarily follows."
        )

    if pattern == "modus_tollens":
        return (
            "VALID. This is modus tollens. "
            "Logical form: P -> Q; not Q; therefore not P. "
            "If P were true, Q would have to be true. "
            "Since Q is false, P must also be false."
        )

    if pattern == "affirming_consequent":
        if not counterexample:
            raise ValueError(
                "Affirming consequent requires a counterexample."
            )

        return (
            "INVALID. This is affirming the consequent. "
            "Logical form: P -> Q; Q; therefore P. "
            "The conditional establishes that P is sufficient "
            "for Q, not that P is the only way Q can be true. "
            f"{counterexample}"
        )

    if pattern == "denying_antecedent":
        if not counterexample:
            raise ValueError(
                "Denying antecedent requires a counterexample."
            )

        return (
            "INVALID. This is denying the antecedent. "
            "Logical form: P -> Q; not P; therefore not Q. "
            "The fact that P is false does not establish that "
            "Q is false. "
            f"{counterexample}"
        )

    raise ValueError(f"Unknown pattern: {pattern}")


def validate_scenarios(scenarios):
    if not isinstance(scenarios, list):
        raise ValueError("scenario_pairs must be a JSON array.")

    if len(scenarios) < 5:
        raise ValueError("At least five scenario pairs are required.")

    seen = set()

    conditional_terms = re.compile(
        r"\b(if|then|only if|provided that)\b",
        re.IGNORECASE,
    )

    for index, scenario in enumerate(scenarios, start=1):
        if not isinstance(scenario, dict):
            raise ValueError(
                f"Scenario {index} must be a JSON object."
            )

        for field in (
            "p_statement",
            "q_statement",
            "domain",
            "counterexample",
        ):
            value = scenario.get(field)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Scenario {index}: missing or invalid {field}."
                )

        # This is a deliberate human-review gate.
        if scenario.get("human_verified") is not True:
            raise ValueError(
                f"Scenario {index} has not been human-verified. "
                "Review P -> Q and the counterexample, then set "
                "'human_verified' to true."
            )

        p = scenario["p_statement"].strip()
        q = scenario["q_statement"].strip()
        domain = scenario["domain"].strip()
        counterexample = scenario["counterexample"].strip()

        if p.casefold() == q.casefold():
            raise ValueError(
                f"Scenario {index}: P and Q are identical."
            )

        if conditional_terms.search(p):
            raise ValueError(
                f"Scenario {index}: P contains conditional language."
            )

        if conditional_terms.search(q):
            raise ValueError(
                f"Scenario {index}: Q contains conditional language."
            )

        key = (
            re.sub(r"\s+", " ", p.casefold()),
            re.sub(r"\s+", " ", q.casefold()),
        )

        if key in seen:
            raise ValueError(
                f"Scenario {index}: duplicate P/Q pair."
            )

        seen.add(key)

        # Normalize approved values.
        scenario["p_statement"] = p
        scenario["q_statement"] = q
        scenario["domain"] = domain
        scenario["counterexample"] = counterexample

    print("Scenario review gate passed.")
    print(f"Human-verified scenarios: {len(scenarios)}")


def make_examples(scenarios, seed):
    examples = []
    manifest = []

    for scenario_index, scenario in enumerate(scenarios):
        p = scenario["p_statement"]
        q = scenario["q_statement"]
        domain = scenario["domain"]

        scenario_id = f"scenario_{scenario_index + 1:03d}"

        # Construct the witness only for invalid-pattern answers.
        counterexample = build_counterexample(scenario)

        for pattern_index, pattern in enumerate(PATTERNS):
            fact, conclusion, logical_form, validity = (
                build_argument(pattern, p, q)
            )

            template_index = (
                scenario_index + pattern_index
            ) % len(PROMPT_TEMPLATES)

            prompt = PROMPT_TEMPLATES[template_index].format(
                p=p,
                q=q,
                fact=fact,
                conclusion=conclusion,
            )

            # Valid patterns do not receive counterexample text.
            answer_counterexample = (
                counterexample
                if pattern in INVALID_PATTERNS
                else None
            )

            answer = build_answer(
                pattern,
                answer_counterexample,
            )

            examples.append({
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ]
            })

            manifest.append({
                "scenario_id": scenario_id,
                "domain": domain,
                "pattern": pattern,
                "p_statement": p,
                "q_statement": q,
                "logical_form": logical_form,
                "expected_validity": validity,

                # Formal countermodel for the two invalid patterns.
                "countermodel": (
                    {"p": False, "q": True}
                    if pattern in INVALID_PATTERNS
                    else None
                ),

                # Concrete witness is only attached to invalid patterns.
                "counterexample": (
                    counterexample
                    if pattern in INVALID_PATTERNS
                    else None
                ),

                "prompt": prompt,
                "expected_answer": answer,
                "human_verified": True,
            })

    combined = list(zip(examples, manifest))
    random.Random(seed).shuffle(combined)

    examples, manifest = zip(*combined)

    return list(examples), list(manifest)


def validate_output(examples, manifest, scenario_count):
    expected_total = scenario_count * 4

    if len(examples) != expected_total:
        raise ValueError("Incorrect number of training examples.")

    if len(manifest) != expected_total:
        raise ValueError("Incorrect number of manifest records.")

    counts = Counter(item["pattern"] for item in manifest)

    for pattern in PATTERNS:
        if counts[pattern] != scenario_count:
            raise ValueError(
                f"Incorrect distribution for {pattern}: "
                f"{counts[pattern]}"
            )

    prompts = [item["prompt"] for item in manifest]

    if len(prompts) != len(set(prompts)):
        raise ValueError("Duplicate prompts detected.")

    scenario_patterns = {}

    for item in manifest:
        pattern = item["pattern"]
        validity = item["expected_validity"]

        expected = (
            "valid"
            if pattern in VALID_PATTERNS
            else "invalid"
        )

        if validity != expected:
            raise ValueError(
                f"Incorrect validity label for {pattern}."
            )

        scenario_id = item["scenario_id"]

        scenario_patterns.setdefault(
            scenario_id, set()
        ).add(pattern)

        if pattern in VALID_PATTERNS:
            if item["counterexample"] is not None:
                raise ValueError(
                    f"{pattern} must not contain a counterexample."
                )

            if item["countermodel"] is not None:
                raise ValueError(
                    f"{pattern} must not contain a countermodel."
                )

        else:
            if not item["counterexample"]:
                raise ValueError(
                    f"{pattern} is missing its counterexample."
                )

            if item["countermodel"] != {
                "p": False,
                "q": True,
            }:
                raise ValueError(
                    f"{pattern} has an incorrect countermodel."
                )

    for scenario_id, patterns in scenario_patterns.items():
        if patterns != set(PATTERNS):
            raise ValueError(
                f"{scenario_id} does not contain exactly "
                "the four required patterns."
            )

    if len(scenario_patterns) != scenario_count:
        raise ValueError("Incorrect number of unique scenarios.")

    return counts


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Generate verified logical inference training data."
    )

    parser.add_argument(
        "--proposal",
        type=Path,
        default=DEFAULT_PROPOSAL,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    print("Loading researcher proposal:", args.proposal)

    with args.proposal.open("r", encoding="utf-8") as f:
        proposal = json.load(f)

    scenarios = proposal.get("scenario_pairs")

    validate_scenarios(scenarios)

    scenario_count = len(scenarios)

    print("Scenario pairs:", scenario_count)

    examples, manifest = make_examples(
        scenarios,
        args.seed,
    )

    counts = validate_output(
        examples,
        manifest,
        scenario_count,
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = args.output_dir / "train.jsonl"
    manifest_path = args.output_dir / "manifest.jsonl"

    write_jsonl(train_path, examples)
    write_jsonl(manifest_path, manifest)

    print("\nTraining dataset created successfully.")
    print("Training file:", train_path)
    print("Manifest file:", manifest_path)
    print("Scenario pairs:", scenario_count)
    print("Total examples:", len(examples))
    print("Random seed:", args.seed)

    print("\nPattern distribution:")

    for pattern in PATTERNS:
        print(f"  {pattern}: {counts[pattern]}")

    print("\nStructural and logical-form validation passed.")
    print(
        "Reminder: human verification establishes the factual "
        "quality of the scenario relationships."
    )


if __name__ == "__main__":
    main()

