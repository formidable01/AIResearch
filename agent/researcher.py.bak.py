import argparse
import json
import re
import sys
from pathlib import Path

from mlx_lm import load, generate

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import RESEARCH_MODEL


PROPOSAL_FILE = ROOT / "experiments/proposals/latest_proposal.json"

MAX_COUNTEREXAMPLE_LENGTH = 500
SCENARIOS_REQUIRED = 40
BATCH_SIZE = 5
MIN_DOMAINS = 8


SUMMARY_SYSTEM_PROMPT = """
You are an AI research scientist analyzing a small language model's
performance on logical reasoning tasks.

The research focus is distinguishing valid implications from invalid
converse reasoning, especially affirming the consequent.

Analyze only what the supplied evaluation report actually demonstrates.
Be conservative. Do not claim abilities or deficiencies that were not tested.

Return ONLY a valid JSON object with these fields:

{
  "observations": ["..."],
  "weaknesses": ["..."],
  "hypothesis": "...",
  "proposed_intervention": "...",
  "success_criteria": ["..."],
  "risks": ["..."]
}

The hypothesis should be testable.

The proposed intervention should describe training on all four patterns:
modus ponens, modus tollens, affirming the consequent, and denying the
antecedent.

Success criteria must be measurable and distinguish improvement on
affirming the consequent from preservation of the other reasoning abilities.

Do not generate scenario pairs, inference questions, ideal answers,
validity labels, or training examples.

Return JSON only. No Markdown fences or commentary.
"""

SCENARIO_SYSTEM_PROMPT = """
You are a structured data generator for a logic reasoning dataset.

Generate candidate conditional reasoning scenarios.

Your task is to produce pairs of propositions P and Q satisfying
the logical requirements below.

LOGICAL REQUIREMENTS:

1. P must imply Q.
2. Q must not imply P.
3. P and Q must describe the same subject.
4. Both statements must be precise and unambiguous.
5. Avoid broad generalizations and unspecified assumptions.
6. Avoid typically, usually, generally, often, and sometimes.
7. Avoid equivalent statements and definitions.
8. Every counterexample must demonstrate:
   - P is false.
   - Q is true.
   - Both statements refer to the same subject.
11. Counterexamples must be no longer than 500 characters.
12. Each counterexample must consist of exactly one concise sentence.
13. Never include reasoning, analysis, alternative examples,
    corrections, revisions, or discussion in a counterexample.
14. If you cannot construct a valid counterexample, do not
    substitute an explanation. Generate a different scenario pair.

EXAMPLE:

{
  "p_statement": "This integer is divisible by 4.",
  "q_statement": "This integer is even.",
  "domain": "mathematics",
  "counterexample": "The integer 6 is even but is not divisible by 4."
}

OUTPUT RULES:

1. Return exactly the requested number of scenario pairs.
2. Return one JSON object with a scenario_pairs array.
3. Every array element must contain exactly these four fields:
   p_statement, q_statement, domain, counterexample.
4. Every field must contain a nonempty string.
5. Do not include explanations, analysis, commentary, or revisions.
6. Do not include Markdown or code fences.
7. Do not include text before or after the JSON object.
8. Never discuss whether a candidate is valid.
9. Never discuss duplicate detection.
10. If a candidate is unsuitable, silently generate a different candidate.

OUTPUT MUST BE VALID JSON.
"""

class Researcher:

    def __init__(self):
        print(f"Loading researcher model: {RESEARCH_MODEL}")
        self.model, self.tokenizer = load(RESEARCH_MODEL)

    def generate_response(self, messages, max_tokens):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        return generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=False
        )

    @staticmethod
    def extract_json(response):
        start = response.find("{")

        if start == -1:
            raise ValueError(
                "Researcher did not return a JSON object."
            )

        try:
            proposal, _ = json.JSONDecoder().raw_decode(
                response[start:]
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Researcher returned malformed JSON: {exc}"
            ) from exc

        if not isinstance(proposal, dict):
            raise ValueError("Researcher JSON must be an object.")

        return proposal

    def analyze_report(self, report):
        messages = [
            {
                "role": "system",
                "content": SUMMARY_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    "Analyze the following student evaluation report.\n\n"
                    + report
                )
            }
        ]

        print("Generating research analysis...")

        response = self.generate_response(
            messages,
            max_tokens=900,
        )

        return self.extract_json(response)


    def generate_scenario_batch(
        self,
        batch_number,
        report,
        existing_pairs
    ):
        collected = []
        max_attempts = BATCH_SIZE * 3

        for attempt in range(1, max_attempts + 1):

            remaining = BATCH_SIZE - len(collected)

            if remaining <= 0:
                break

            previous = []

            for pair in existing_pairs + collected:
                previous.append({
                    "p_statement": pair["p_statement"],
                    "q_statement": pair["q_statement"],
                    "domain": pair["domain"]
                })

            user_prompt = f"""
Generate batch {batch_number} of {SCENARIOS_REQUIRED // BATCH_SIZE}.

Generate exactly {remaining} NEW candidate scenario pairs.

Research context:

{report}

Previously generated scenarios
(do not repeat or closely paraphrase these):

{json.dumps(previous, indent=2, ensure_ascii=False)}

Requirements:

- Generate exactly {remaining} new pairs.
- Make all scenarios distinct from previous pairs.
- Do not reuse the same mathematical relationship with different
  numbers or superficial wording.
- If a previous candidate is similar, choose a different domain
  and a different logical relationship.
- Prefer domains not heavily represented in previous scenarios.
- Never repeat a previously rejected candidate.
- Prefer deterministic and readily verifiable relationships.
- Avoid broad factual generalizations and relationships with
  obvious exceptions.
- Each counterexample must identify one concrete subject for which
  Q is true and P is false.
- Do not include reasoning or self-correction in any field.
- Each counterexample must be no longer than {MAX_COUNTEREXAMPLE_LENGTH} characters.
- Each counterexample must be one concise sentence.
- Do not include reasoning or self-correction.

These are unverified candidates. Do not mark them as approved.

Return exactly this JSON structure:

{{
  "scenario_pairs": [
    {{
      "p_statement": "...",
      "q_statement": "...",
      "domain": "...",
      "counterexample": "..."
    }}
  ]
}}

Return exactly {remaining} objects.
Return JSON only.
"""

            if attempt > 1:
                user_prompt += f"""

RETRY INSTRUCTIONS:

This is generation attempt {attempt}.

Your previous response was unsuccessful.

Generate completely different scenarios.

Use a different domain and different logical relationships.

Every counterexample MUST be no longer than
{MAX_COUNTEREXAMPLE_LENGTH} characters.

Do not explain your reasoning or include alternative candidates.

Return only the requested JSON.
"""
            messages = [
                {
                    "role": "system",
                    "content": SCENARIO_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ]

            print(
                f"Generating scenario batch "
                f"{batch_number}/{SCENARIOS_REQUIRED // BATCH_SIZE} "
                f"(attempt {attempt}/{max_attempts}, "
                f"requesting {remaining})..."
            )

            try:
                response = self.generate_response(
                    messages,
                    max_tokens=max(2000, remaining * 1000)
                )

                print("Generated response length:", len(response))
                result = self.extract_json(response)

                print("Parsed JSON keys:", list(result.keys()))
                print("Parsed JSON:", json.dumps(result, indent=2)[:2000])
                pairs = result.get("scenario_pairs")

                # Recover when the researcher returns one scenario
                # instead of the required scenario_pairs wrapper.
                if pairs is None and all(
                    isinstance(result.get(field), str)
                    for field in (
                        "p_statement",
                        "q_statement",
                        "domain",
                        "counterexample"
                    )
                ):
                    pairs = [result]

                if not isinstance(pairs, list):
                    raise ValueError(
                        "scenario_pairs must be a list."
                    )

                if not pairs:
                    raise ValueError(
                        "Researcher returned an empty scenario list."
                    )

                for pair in pairs:

                    if not isinstance(pair, dict):
                        continue

                    required = [
                        "p_statement",
                        "q_statement",
                        "domain",
                        "counterexample"
                    ]

                    if not all(
                        isinstance(pair.get(field), str)
                        and pair[field].strip()
                        for field in required
                    ):
                        continue

                    if len(pair["counterexample"]) > MAX_COUNTEREXAMPLE_LENGTH:
                        print(
                            f"Rejected scenario: counterexample length "
                            f"{len(pair['counterexample'])} exceeds "
                            f"maximum {MAX_COUNTEREXAMPLE_LENGTH}."
                        )
                        continue

                    key = (
                        re.sub(
                            r"\s+",
                            " ",
                            pair["p_statement"].strip().casefold()
                        ),
                        re.sub(
                            r"\s+",
                            " ",
                            pair["q_statement"].strip().casefold()
                        )
                    )

                    existing_keys = {
                        (
                            re.sub(
                                r"\s+",
                                " ",
                                item["p_statement"].strip().casefold()
                            ),
                            re.sub(
                                r"\s+",
                                " ",
                                item["q_statement"].strip().casefold()
                            )
                        )
                        for item in existing_pairs + collected
                    }

                    if key in existing_keys:
                        print("Rejected duplicate scenario.")
                        continue

                    collected.append(pair)

                    if len(collected) == BATCH_SIZE:
                        break

                print(
                    f"Accepted {len(collected)}/{BATCH_SIZE} "
                    f"scenarios in this batch."
                )

            except (ValueError, json.JSONDecodeError) as exc:
                print(
                    f"Attempt {attempt} returned unusable output: {exc}"
                )

        if len(collected) != BATCH_SIZE:
            raise ValueError(
                f"Batch {batch_number}: could only generate "
                f"{len(collected)}/{BATCH_SIZE} unique scenarios "
                f"after {max_attempts} attempts."
            )

        return collected

    def propose_experiment(self, report):
        print("Generating research analysis...")

        analysis = self.analyze_report(report)
        scenario_pairs = []

        total_batches = SCENARIOS_REQUIRED // BATCH_SIZE

        for batch_number in range(1, total_batches + 1):
            print(
                f"Generating scenario batch "
                f"{batch_number}/{total_batches}..."
            )

            batch = self.generate_scenario_batch(
                batch_number=batch_number,
                report=analysis,
                existing_pairs=scenario_pairs,
            )

            scenario_pairs.extend(batch)

            print(
                f"Scenario pairs generated: "
                f"{len(scenario_pairs)}/{SCENARIOS_REQUIRED}"
            )

        proposal = {
            **analysis,
            "scenario_pairs": scenario_pairs,
        }

        self.validate_proposal(proposal)

        self.validate_scenario_semantics(proposal)

        return proposal

    def review_scenario_semantics(self, scenario):
        """
        Use the researcher model to screen one scenario for
        logical validity. This is not a mathematical proof.
        """

        system_prompt = """
You are an independent logic reviewer.

Evaluate a proposed conditional relationship P -> Q.

Check these four requirements:

1. implication_valid:
   Is it necessarily true that whenever P is true, Q is true?

2. q_without_p_possible:
   Is there a possible case where Q is true and P is false?
   P and Q must not be logically equivalent.

3. counterexample_valid:
   Does the supplied counterexample describe the same subject
   and establish P=false and Q=true?

4. unambiguous:
   Are P and Q sufficiently precise to evaluate their truth?

Be strict. Do not assume a claim is true merely because it
sounds plausible. Reject statements that depend on vague,
typical, or context-dependent assumptions.

Return only a JSON object with these fields:

{
  "implication_valid": true,
  "q_without_p_possible": true,
  "counterexample_valid": true,
  "unambiguous": true,
  "reason": "Brief explanation"
}

All four boolean fields must contain actual JSON booleans.
"""

        user_prompt = f"""
Evaluate this scenario:

P: {scenario['p_statement']}

Q: {scenario['q_statement']}

Domain: {scenario['domain']}

Proposed counterexample:
{scenario['counterexample']}
"""

        response = self.generate_response(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=400,
        )

        result = self.extract_json(response)

        required = [
            "implication_valid",
            "q_without_p_possible",
            "counterexample_valid",
            "unambiguous",
            "reason",
        ]

        for field in required:
            if field not in result:
                raise ValueError(
                    f"Semantic reviewer omitted '{field}'."
                )

        for field in required[:4]:
            if not isinstance(result[field], bool):
                raise ValueError(
                    f"Semantic reviewer returned a non-boolean "
                    f"value for '{field}'."
                )

        if not isinstance(result["reason"], str):
            raise ValueError(
                "Semantic reviewer returned an invalid reason."
            )

        # Compute the result ourselves rather than trusting
        # a separate 'valid' field generated by the model.
        result["valid"] = all(
            result[field] for field in required[:4]
        )

        return result

    def validate_scenario_semantics(self, proposal):
        """
        Screen all scenarios and attach individual review results.
        Never approves a scenario for training.
        """

        pairs = proposal["scenario_pairs"]

        print("\nStarting semantic review...")
        print(f"Scenarios to review: {len(pairs)}")

        passed = 0
        flagged = 0
        errors = 0

        for index, scenario in enumerate(pairs, start=1):
            print(
                f"Reviewing scenario {index}/{len(pairs)}..."
            )

            try:
                review = self.review_scenario_semantics(
                    scenario
                )

                scenario["semantic_review"] = review

                if review["valid"]:
                    passed += 1
                    print("  SCREENING PASS")
                else:
                    flagged += 1
                    print("  FLAGGED")
                    print(f"  Reason: {review['reason']}")

            except (ValueError, KeyError, TypeError) as exc:
                errors += 1

                scenario["semantic_review"] = {
                    "valid": False,
                    "review_error": str(exc),
                    "reason": (
                        "Semantic review failed. "
                        "Manual review required."
                    ),
                }

                print(f"  REVIEW ERROR: {exc}")

            # Preserve the human approval gate.
            scenario["human_verified"] = False

        proposal["semantic_review_summary"] = {
            "total": len(pairs),
            "passed_screening": passed,
            "flagged": flagged,
            "review_errors": errors,
            "human_approval_required": True,
        }

        print("\nSemantic review completed.")
        print(f"Screening passes: {passed}")
        print(f"Flagged: {flagged}")
        print(f"Review errors: {errors}")
        print("Human approval: REQUIRED")

    @staticmethod
    def validate_proposal(proposal):
        required_fields = [
            "observations",
            "weaknesses",
            "hypothesis",
            "proposed_intervention",
            "scenario_pairs",
            "success_criteria",
            "risks"
        ]

        for field in required_fields:
            if field not in proposal:
                raise ValueError(
                    f"Proposal is missing required field: {field}"
                )

        for field in [
            "observations",
            "weaknesses",
            "success_criteria",
            "risks"
        ]:
            if not isinstance(proposal[field], list):
                raise ValueError(
                    f"'{field}' must be a JSON list."
                )

            if not proposal[field]:
                raise ValueError(
                    f"'{field}' cannot be empty."
                )

        for field in [
            "hypothesis",
            "proposed_intervention"
        ]:
            if not isinstance(proposal[field], str):
                raise ValueError(
                    f"'{field}' must be a string."
                )

            if not proposal[field].strip():
                raise ValueError(
                    f"'{field}' cannot be empty."
                )

        pairs = proposal["scenario_pairs"]

        if not isinstance(pairs, list):
            raise ValueError(
                "'scenario_pairs' must be a JSON list."
            )

        if len(pairs) != SCENARIOS_REQUIRED:
            raise ValueError(
                f"Expected {SCENARIOS_REQUIRED} scenario pairs; "
                f"received {len(pairs)}."
            )

        conditional_pattern = re.compile(
            r"\b(if|then|only if|provided that)\b",
            re.IGNORECASE
        )

        seen_pairs = set()
        domains = set()

        for index, pair in enumerate(pairs, start=1):

            if not isinstance(pair, dict):
                raise ValueError(
                    f"Scenario pair {index} must be a JSON object."
                )

            required_pair_fields = [
                "p_statement",
                "q_statement",
                "domain",
                "counterexample"
            ]

            for field in required_pair_fields:
                value = pair.get(field)

                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Scenario pair {index} has a missing "
                        f"or empty '{field}'."
                    )

            p = pair["p_statement"].strip()
            q = pair["q_statement"].strip()
            domain = pair["domain"].strip()
            counterexample = pair["counterexample"].strip()

            if p.casefold() == q.casefold():
                raise ValueError(
                    f"Scenario pair {index}: P and Q are identical."
                )

            if conditional_pattern.search(p):
                raise ValueError(
                    f"Scenario pair {index}: P contains conditional "
                    "language."
                )

            if conditional_pattern.search(q):
                raise ValueError(
                    f"Scenario pair {index}: Q contains conditional "
                    "language."
                )

            if len(counterexample) > MAX_COUNTEREXAMPLE_LENGTH:
                raise ValueError(
                    f"Scenario pair {index}: counterexample is "
                    "excessively long. Review for leaked reasoning."
                )

            pair_key = (
                re.sub(r"\s+", " ", p.casefold()),
                re.sub(r"\s+", " ", q.casefold())
            )

            if pair_key in seen_pairs:
                raise ValueError(
                    f"Scenario pair {index} duplicates an earlier pair."
                )

            seen_pairs.add(pair_key)
            domains.add(domain.casefold())

            pair["p_statement"] = p
            pair["q_statement"] = q
            pair["domain"] = domain
            pair["counterexample"] = counterexample

            # The researcher cannot approve its own scenarios.
            pair["human_verified"] = False

        if len(domains) < MIN_DOMAINS:
            raise ValueError(
                f"Expected at least {MIN_DOMAINS} distinct domains; "
                f"received {len(domains)}: {sorted(domains)}"
            )

        print("Proposal structure validated.")
        print("Human review status: REQUIRED")
        print(f"Scenario pairs: {len(pairs)}")
        print(f"Distinct domains: {len(domains)}")
        print(f"Expected training examples: {len(pairs) * 4}")

        print("\nDomain distribution:")

        domain_counts = {}

        for pair in pairs:
            domain = pair["domain"]
            domain_counts[domain] = (
                domain_counts.get(domain, 0) + 1
            )

        for domain, count in sorted(domain_counts.items()):
            print(f"  {domain}: {count}")

    @staticmethod
    def save_proposal(proposal):
        PROPOSAL_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with PROPOSAL_FILE.open("w", encoding="utf-8") as f:
            json.dump(
                proposal,
                f,
                indent=2,
                ensure_ascii=False
            )

        print()
        print("Research proposal saved:")
        print(PROPOSAL_FILE)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a controlled research proposal."
    )

    parser.add_argument(
        "--report",
        required=True,
        help="Path to the student evaluation report."
    )

    args = parser.parse_args()

    report_path = Path(args.report)

    if not report_path.is_absolute():
        report_path = ROOT / report_path

    if not report_path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {report_path}"
        )

    report = report_path.read_text(encoding="utf-8")

    researcher = Researcher()
    proposal = researcher.propose_experiment(report)

    researcher.save_proposal(proposal)


if __name__ == "__main__":
    main()

