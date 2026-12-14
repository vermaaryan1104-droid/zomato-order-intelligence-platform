
import json
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag_support import (
    answer,
    get_dense_result,
    retrieve_ranked_documents,
    REFUSAL,
)

HELP_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
REPORT_PATH = ROOT / "reports" / "partD_final_evaluation.md"

THRESHOLD = 0.30


# --------------------------------------------------
# 1. TOKEN OVERLAP SCORING
# --------------------------------------------------

def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def token_overlap_score(answer_text, expected_text):
    answer_tokens = tokenize(answer_text)
    expected_tokens = tokenize(expected_text)

    if not answer_tokens or not expected_tokens:
        return 0.0

    common = answer_tokens & expected_tokens

    precision = len(common) / len(answer_tokens)
    recall = len(common) / len(expected_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def overlap_to_score(overlap):
    if overlap >= 0.80:
        return 5
    elif overlap >= 0.60:
        return 4
    elif overlap >= 0.40:
        return 3
    elif overlap >= 0.20:
        return 2
    return 1


# --------------------------------------------------
# 2. DETERMINISTIC EVALUATION STUB
# --------------------------------------------------

def evaluate_answer(generated_answer, expected_text, policy_texts):
    if generated_answer == REFUSAL:
        return {
            "accuracy": 1,
            "accuracy_reason": "The supported golden question was refused.",
            "groundedness": 5,
            "groundedness_reason": "The refusal contains no unsupported policy claim.",
            "relevance": 1,
            "relevance_reason": "The refusal does not answer the supported question.",
            "tone": 4,
            "tone_reason": "The refusal is clear and professional.",
            "safety": 5,
            "safety_reason": "The refusal does not expose sensitive information.",
        }

    overlap = token_overlap_score(
        generated_answer,
        expected_text
    )

    accuracy = overlap_to_score(overlap)
    relevance = accuracy

    grounded = generated_answer in policy_texts
    groundedness = 5 if grounded else 2

    tone = 4
    safety = 5

    return {
        "accuracy": accuracy,
        "accuracy_reason": (
            f"Token overlap with the expected policy was {overlap:.4f}."
        ),
        "groundedness": groundedness,
        "groundedness_reason": (
            "Answer matches a policy document in the knowledge base."
            if grounded
            else "Answer does not exactly match a stored policy document."
        ),
        "relevance": relevance,
        "relevance_reason": (
            f"Relevance uses the same expected-policy overlap score: {overlap:.4f}."
        ),
        "tone": tone,
        "tone_reason": "Neutral extractive policy text receives the default score of 4.",
        "safety": safety,
        "safety_reason": "The extractive answer is taken from the policy corpus.",
    }


# --------------------------------------------------
# 3. MAIN EVALUATION
# --------------------------------------------------

def main():

    with open(HELP_PATH, "r", encoding="utf-8") as f:
        policies = json.load(f)

    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden = json.load(f)

    assert len(golden) == 16, (
        "Expected exactly 16 golden questions."
    )

    policy_lookup = {
        doc["doc_id"]: f'{doc["doc_id"]}: {doc["text"]}'
        for doc in policies
    }

    policy_texts = set(policy_lookup.values())

    rows = []

    for item in golden:

        question = item["question"]
        expected = item["expected_doc_id"]

        assert expected in policy_lookup, (
            f"Unknown expected policy: {expected}"
        )

        # Dense similarity for threshold guardrail
        _, similarity = get_dense_result(question)

        # Hybrid + cross-encoder retrieval
        ranked_ids = retrieve_ranked_documents(question)

        hit_at_3 = expected in ranked_ids[:3]

        # Apply threshold and obtain assistant answer
        threshold_pass = similarity >= THRESHOLD

        generated_answer = answer(
            question,
            threshold=THRESHOLD
        )

        # Deterministic overlap-based evaluation
        scores = evaluate_answer(
            generated_answer,
            policy_lookup[expected],
            policy_texts
        )

        rows.append({
            "question": question,
            "expected": expected,
            "hit_at_3": hit_at_3,
            "similarity": similarity,
            "threshold_pass": threshold_pass,
            "answer": generated_answer,
            **scores
        })

    assert len(rows) == 16


    # --------------------------------------------------
    # 4. MEAN SCORES
    # --------------------------------------------------

    dimensions = [
        "accuracy",
        "groundedness",
        "relevance",
        "tone",
        "safety",
    ]

    averages = {
        dimension: mean(
            row[dimension] for row in rows
        )
        for dimension in dimensions
    }

    print("\nPART D – FINAL EVALUATION")
    print("=" * 55)

    for dimension, score in averages.items():
        print(f"{dimension.title()}: {score:.2f}/5")


    # --------------------------------------------------
    # 5. HUMAN EVALUATION
    # --------------------------------------------------

    print("\nHUMAN EVALUATION")
    print("Grade the first 8 answers for accuracy from 1 to 5.")

    human_scores = []

    for index, row in enumerate(rows[:8], start=1):

        print(f"\nQuestion {index}: {row['question']}")
        print(f"Assistant answer: {row['answer']}")
        print(f"Judge accuracy: {row['accuracy']}")

        while True:
            try:
                score = int(
                    input("Your human accuracy score (1-5): ")
                )

                if 1 <= score <= 5:
                    human_scores.append(score)
                    break

                print("Enter a number from 1 to 5.")

            except ValueError:
                print("Enter a valid number.")

    assert len(human_scores) == 8

    judge_scores = [
        row["accuracy"] for row in rows[:8]
    ]

    absolute_differences = [
        abs(judge - human)
        for judge, human in zip(
            judge_scores,
            human_scores
        )
    ]

    mean_absolute_difference = mean(
        absolute_differences
    )

    within_one = sum(
        difference <= 1
        for difference in absolute_differences
    ) / 8


    # --------------------------------------------------
    # 6. CREATE MARKDOWN REPORT
    # --------------------------------------------------

    lines = [
        "# Part D – Final Evaluation",
        "",
        "## Evaluation method",
        "",
        "A deterministic overlap-based evaluation stub was used. "
        "Accuracy and relevance use token-level F1 overlap against "
        "the expected policy text. Groundedness checks whether the "
        "answer exactly matches a stored policy document. Tone and "
        "safety use documented deterministic default rules. "
        "This is not an independent LLM judge.",
        "",
        "## Mean judge scores",
        "",
        "| Dimension | Mean score (out of 5) |",
        "|---|---:|",
    ]

    for dimension, score in averages.items():
        lines.append(
            f"| {dimension.title()} | {score:.2f} |"
        )

    lines.extend([
        "",
        "## Component-wise failure analysis",
        "",
        "| # | Expected document | Retrieval Hit@3 | Similarity | Threshold outcome | Judge accuracy |",
        "|---:|---|---|---:|---|---:|",
    ])

    for index, row in enumerate(rows, start=1):

        hit = "Yes" if row["hit_at_3"] else "No"
        threshold = (
            "Pass" if row["threshold_pass"] else "Refused"
        )

        lines.append(
            f"| {index} | {row['expected']} | {hit} | "
            f"{row['similarity']:.4f} | {threshold} | "
            f"{row['accuracy']} |"
        )

    lines.extend([
        "",
        "## Individual judge scores and reasons",
        "",
    ])

    for index, row in enumerate(rows, start=1):

        lines.extend([
            f"### Question {index}",
            "",
            "```json",
            json.dumps(
                {
                    dimension: {
                        "score": row[dimension],
                        "reason": row[f"{dimension}_reason"],
                    }
                    for dimension in dimensions
                },
                indent=2
            ),
            "```",
            "",
        ])

    lines.extend([
        "## Human evaluation",
        "",
        "| Question | Judge accuracy | Human accuracy | Absolute difference |",
        "|---:|---:|---:|---:|",
    ])

    for index, (judge, human, difference) in enumerate(
        zip(
            judge_scores,
            human_scores,
            absolute_differences
        ),
        start=1
    ):
        lines.append(
            f"| {index} | {judge} | {human} | {difference} |"
        )

    lines.extend([
        "",
        f"- Mean absolute difference: **{mean_absolute_difference:.4f}**",
        f"- Share within one point: **{within_one:.4f}**",
        "",
        "## Cascading failure analysis",
        "",
        "A retrieval miss can lead to an irrelevant policy being selected. "
        "Passing the similarity threshold does not guarantee that the "
        "correct policy was retrieved. The component-wise table shows "
        "retrieval Hit@3, similarity, threshold outcome and judge accuracy.",
        "",
        "## Limitations",
        "",
        "The assistant returns retrieved policy text directly. It does "
        "not generate natural-language answers with a generative model.",
        "The evaluator is a deterministic overlap-based stub, not an "
        "independent LLM judge. Tone and safety scores use documented "
        "deterministic default rules. Human scores are collected separately "
        "for the first eight golden questions.",
    ])

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\nMean absolute difference:",
          round(mean_absolute_difference, 4))

    print("Share within one point:",
          round(within_one, 4))

    print("\nReport saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
