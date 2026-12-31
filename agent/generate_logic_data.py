#!/usr/bin/env python3
"""Generate a clean, balanced logic benchmark for the local MLX project.

Outputs:
  datasets/logic_v2/train.jsonl                 80 chat records
  datasets/logic_v2/valid.jsonl                 20 chat records
  datasets/logic_v2/train_key.json              answer key for training
  datasets/logic_v2/valid_key.json              answer key for validation
  benchmarks/protected/logic_eval.jsonl         40 evaluator records
  benchmarks/protected/logic_eval_key.json     protected answer key

The protected evaluation prompts are separately authored and are not copied
from the training or validation pools.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "logic_v2"
PROTECTED_DIR = ROOT / "benchmarks" / "protected"

# Each category has 25 examples: first 20 train, last 5 validation.
QUANTIFIERS = [
    ("pilots", "engineers"),
    ("books", "novels"),
    ("musicians", "teachers"),
    ("cars", "electric vehicles"),
    ("students", "athletes"),
    ("doctors", "surgeons"),
    ("birds", "penguins"),
    ("flowers", "roses"),
    ("programmers", "mathematicians"),
    ("mammals", "dogs"),
    ("artists", "painters"),
    ("planets", "gas giants"),
    ("employees", "managers"),
    ("languages", "programming languages"),
    ("insects", "beetles"),
    ("trees", "oak trees"),
    ("runners", "marathon runners"),
    ("vehicles", "trucks"),
    ("scientists", "physicists"),
    ("musical instruments", "string instruments"),
    ("writers", "poets"),
    ("buildings", "hospitals"),
    ("reptiles", "snakes"),
    ("foods", "vegetables"),
    ("teachers", "professors"),
]

TRANSITIVITY = [
    ("sparrows", "birds", "animals"),
    ("squares", "rectangles", "quadrilaterals"),
    ("whales", "mammals", "vertebrates"),
    ("roses", "flowers", "plants"),
    ("trucks", "vehicles", "machines"),
    ("oak trees", "trees", "plants"),
    ("salmon", "fish", "vertebrates"),
    ("orchestras", "musical ensembles", "groups"),
    ("triangles", "polygons", "geometric figures"),
    ("planets", "celestial bodies", "physical objects"),
    ("novels", "books", "written works"),
    ("poodles", "dogs", "mammals"),
    ("violas", "string instruments", "musical instruments"),
    ("diamonds", "minerals", "naturally occurring substances"),
    ("eagles", "birds", "animals"),
    ("sedans", "cars", "motor vehicles"),
    ("tulips", "flowers", "plants"),
    ("copper wires", "conductors", "electrical components"),
    ("rectangles", "quadrilaterals", "polygons"),
    ("whiskies", "beverages", "consumable liquids"),
    ("comets", "solar system bodies", "astronomical objects"),
    ("poets", "writers", "people"),
    ("hexagons", "polygons", "geometric figures"),
    ("laptops", "computers", "electronic devices"),
    ("frogs", "amphibians", "vertebrates"),
]

# (P divisor, Q divisor). Every P is a multiple of Q, so P -> Q is true
# for every integer n. Questions refer to one particular integer n.
CONTRAPOSITIVE = [
    (22, 11), (39, 13), (44, 4), (55, 5), (36, 12),
    (70, 10), (99, 9), (26, 13), (120, 15), (42, 6),
    (63, 9), (72, 8), (50, 25), (32, 16), (45, 5),
    (56, 7), (81, 9), (48, 6), (100, 10), (24, 8),
    (35, 5), (54, 6), (66, 11), (88, 8), (90, 15),
]

# (P divisor, Q divisor, counterexample integer).
# Each counterexample is divisible by Q but not by P, demonstrating that
# Q does not imply P. All P -> Q premises are valid.
CONVERSE = [
    (4, 2, 6),
    (6, 3, 9),
    (8, 2, 6),
    (10, 2, 6),
    (9, 3, 6),
    (12, 3, 9),
    (14, 7, 21),
    (15, 5, 10),
    (16, 2, 6),
    (18, 3, 12),
    (20, 2, 6),
    (21, 7, 14),
    (24, 6, 30),
    (25, 5, 10),
    (27, 9, 18),
    (30, 5, 10),
    (32, 2, 6),
    (35, 5, 10),
    (36, 9, 18),
    (40, 5, 10),
    (45, 9, 18),
    (48, 6, 30),
    (49, 7, 14),
    (50, 10, 20),
    (64, 2, 6),
]


def quantifier_example(a, b):
    prompt = (
        f"Assume that some {a} are {b}. Does it logically follow that "
        f"all {a} are {b}?"
    )
    answer = (
        "No. 'Some' means at least one, not all. The premise tells us that "
        "at least one member of the first group is in the second group. "
        "It does not tell us that every member is."
    )
    return prompt, answer


def transitivity_example(a, b, c):
    prompt = (
        f"Assume both statements are true: all {a} are {b}, and all {b} "
        f"are {c}. Does it follow that all {a} are {c}?"
    )
    answer = (
        f"Yes. Every {a} is a {b}, and every {b} is a {c}. Therefore every "
        f"{a} is also a {c}. This is transitivity."
    )
    return prompt, answer


def contrapositive_example(p_divisor, q_divisor):
    assert p_divisor % q_divisor == 0
    prompt = (
        f"For a particular integer n, suppose that if n is divisible by "
        f"{p_divisor}, then n is divisible by {q_divisor}. We also know "
        f"that n is not divisible by {q_divisor}. Can n be divisible by "
        f"{p_divisor}?"
    )
    answer = (
        f"No. If n were divisible by {p_divisor}, it would be divisible by "
        f"{q_divisor}. Since n is not divisible by {q_divisor}, n cannot be "
        f"divisible by {p_divisor}. This is modus tollens. The contrapositive "
        f"is: if n is not divisible by {q_divisor}, then n is not divisible "
        f"by {p_divisor}."
    )
    return prompt, answer


def converse_example(p_divisor, q_divisor, counterexample):
    assert p_divisor % q_divisor == 0
    assert counterexample % q_divisor == 0
    assert counterexample % p_divisor != 0
    prompt = (
        f"For a particular integer n, suppose that if n is divisible by "
        f"{p_divisor}, then n is divisible by {q_divisor}. We know that n "
        f"is divisible by {q_divisor}. Must n be divisible by {p_divisor}?"
    )
    answer = (
        f"No. That would affirm the consequent, which is invalid. The "
        f"statement that divisibility by {p_divisor} implies divisibility "
        f"by {q_divisor} does not mean the reverse implication is true. "
        f"For example, n = {counterexample} is divisible by {q_divisor} "
        f"but not by {p_divisor}."
    )
    return prompt, answer


def make_pair(skill, pair):
    if skill == "quantifiers":
        return quantifier_example(*pair)
    if skill == "transitivity":
        return transitivity_example(*pair)
    if skill == "contrapositive":
        return contrapositive_example(*pair)
    if skill == "converse":
        return converse_example(*pair)
    raise ValueError(f"Unknown skill: {skill}")


def make_chat_record(prompt, answer):
    # Keep the MLX-LM chat schema unchanged: one user and one assistant turn.
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    }


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def build_protected():
    # Independently authored protected evaluation pools: 10 per skill.
    protected = {
        "quantifiers": [
            ("astronauts", "scientists"),
            ("poems", "sonnets"),
            ("reptiles", "lizards"),
            ("bicycles", "electric vehicles"),
            ("actors", "directors"),
            ("diamonds", "gemstones"),
            ("languages", "European languages"),
            ("athletes", "swimmers"),
            ("museums", "art museums"),
            ("instruments", "wind instruments"),
        ],
        "transitivity": [
            ("dolphins", "mammals", "animals"),
            ("cubes", "rectangular prisms", "three-dimensional solids"),
            ("maple trees", "trees", "plants"),
            ("canaries", "birds", "vertebrates"),
            ("schooners", "sailing vessels", "watercraft"),
            ("sonnets", "poems", "literary works"),
            ("diamonds", "crystals", "solids"),
            ("basses", "string instruments", "musical instruments"),
            ("hexagons", "polygons", "closed plane figures"),
            ("motorcycles", "motor vehicles", "vehicles"),
        ],
        "contrapositive": [
            (121, 11), (143, 13), (156, 12),
            (169, 13), (180, 20), (196, 14),
            (225, 15), (240, 16), (252, 18),
            (270, 30),
         ],
         "converse": [
            (72, 8, 16),
            (80, 10, 20),
            (42, 14, 28),
            (63, 7, 14),
            (54, 18, 36),
            (100, 20, 40),
            (56, 8, 24),
            (75, 15, 30),
            (84, 12, 24),
            (96, 16, 32),
         ],
    }

    for p_divisor, q_divisor in protected["contrapositive"]:
        assert p_divisor % q_divisor == 0
    for p_divisor, q_divisor, counterexample in protected["converse"]:
        assert p_divisor % q_divisor == 0
        assert counterexample % q_divisor == 0
        assert counterexample % p_divisor != 0

    records = []
    key = []
    for skill, examples in protected.items():
        if len(examples) != 10:
            raise ValueError(f"Protected {skill}: expected 10, got {len(examples)}")
        for index, pair in enumerate(examples, start=1):
            prompt, answer = make_pair(skill, pair)
            records.append({
                "skill": skill,
                "prompt": prompt,
                "expected_answer": answer,
            })
            key.append({
                "skill": skill,
                "example_id": f"protected_{skill}_{index:02d}",
                "prompt": prompt,
                "expected_conclusion": answer,
            })
    return records, key


def build():
    categories = {
        "quantifiers": QUANTIFIERS,
        "transitivity": TRANSITIVITY,
        "contrapositive": CONTRAPOSITIVE,
        "converse": CONVERSE,
    }
    train, valid = [], []
    train_key, valid_key = [], []
    all_prompts = set()

    for skill, examples in categories.items():
        if len(examples) != 25:
            raise ValueError(f"{skill}: expected 25 examples, got {len(examples)}")
        for index, pair in enumerate(examples, start=1):
            prompt, answer = make_pair(skill, pair)
            if prompt in all_prompts:
                raise ValueError(f"Duplicate prompt: {prompt}")
            all_prompts.add(prompt)
            chat = make_chat_record(prompt, answer)
            key_record = {
                "skill": skill,
                "example_id": f"{skill}_{index:02d}",
                "prompt": prompt,
                "expected_conclusion": answer,
            }
            if index <= 20:
                train.append(chat)
                train_key.append(key_record)
            else:
                valid.append(chat)
                valid_key.append(key_record)

    protected, protected_key = build_protected()
    for item in protected:
        if item["prompt"] in all_prompts:
            raise ValueError(f"Protected prompt overlaps train/valid: {item['prompt']}")
        all_prompts.add(item["prompt"])

    # Confirm all arithmetic premises and counterexamples before writing.
    for p, q in CONTRAPOSITIVE:
        assert p % q == 0
    for p, q, counterexample in CONVERSE:
        assert p % q == 0
        assert counterexample % q == 0
        assert counterexample % p != 0
    assert len(train) == 80
    assert len(valid) == 20
    assert len(protected) == 40

    write_jsonl(DATA_DIR / "train.jsonl", train)
    write_jsonl(DATA_DIR / "valid.jsonl", valid)
    write_json(DATA_DIR / "train_key.json", train_key)
    write_json(DATA_DIR / "valid_key.json", valid_key)
    write_jsonl(PROTECTED_DIR / "logic_eval.jsonl", protected)
    write_json(PROTECTED_DIR / "logic_eval_key.json", protected_key)

    print("Logic benchmark generated successfully.")
    print(f"Training:            {len(train)} (20 per skill)")
    print(f"Validation:          {len(valid)} (5 per skill)")
    print(f"Protected evaluation:{len(protected)} (10 per skill)")
    print(f"Training data:       {DATA_DIR / 'train.jsonl'}")
    print(f"Validation data:     {DATA_DIR / 'valid.jsonl'}")
    print(f"Protected data:      {PROTECTED_DIR / 'logic_eval.jsonl'}")
    print("Structural and arithmetic checks passed.")


if __name__ == "__main__":
    build()
