
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag_support import get_dense_result, REFUSAL

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
REPORT_PATH = ROOT / "reports" / "partD_threshold_evaluation.md"

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def main():
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden = json.load(f)

    with open(OOS_PATH, "r", encoding="utf-8") as f:
        oos = json.load(f)

    assert len(golden) == 16, "Expected 16 golden questions"
    assert len(oos) == 8, "Expected 8 out-of-scope questions"

    # Calculate dense similarity for every question
    golden_scores = [
        get_dense_result(item["question"])[1]
        for item in golden
    ]

    oos_scores = [
        get_dense_result(item["question"])[1]
        for item in oos
    ]

    results = []

    for threshold in THRESHOLDS:
        golden_answered = sum(
            score >= threshold for score in golden_scores
        )

        oos_refused = sum(
            score < threshold for score in oos_scores
        )

        golden_share = golden_answered / len(golden)
        oos_refused_share = oos_refused / len(oos)

        combined = (
            golden_answered + oos_refused
        ) / (len(golden) + len(oos))

        results.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_share": golden_share,
            "oos_refused": oos_refused,
            "oos_refused_share": oos_refused_share,
            "combined": combined
        })

    # Select highest combined score; ties choose lower threshold
    best = sorted(
        results,
        key=lambda row: (-row["combined"], row["threshold"])
    )[0]

    lines = [
        "# Part D – Similarity Threshold Evaluation",
        "",
        "## Evaluation setup",
        "",
        "- Golden questions: 16",
        "- Out-of-scope questions: 8",
        "- Similarity: 1 - Chroma cosine distance",
        "- Golden questions are considered answered when similarity is at or above the threshold.",
        "- Out-of-scope questions are considered refused when similarity is below the threshold.",
        "- Combined correct behaviour = (golden answered + OOS refused) / 24.",
        "",
        "## Threshold comparison",
        "",
        "| Threshold | Golden answered | Golden share | OOS refused | OOS refused share | Combined correct behaviour |",
        "|---:|---:|---:|---:|---:|---:|"
    ]

    for row in results:
        lines.append(
            f'| {row["threshold"]:.2f} '
            f'| {row["golden_answered"]}/16 '
            f'| {row["golden_share"]:.4f} '
            f'| {row["oos_refused"]}/8 '
            f'| {row["oos_refused_share"]:.4f} '
            f'| {row["combined"]:.4f} |'
        )

    lines.extend([
        "",
        "## Selected threshold",
        "",
        f'- Best threshold: **{best["threshold"]:.2f}**',
        f'- Golden answered: {best["golden_answered"]}/16',
        f'- Out-of-scope refused: {best["oos_refused"]}/8',
        f'- Combined correct behaviour: {best["combined"]:.4f}',
        "",
        "The threshold with the highest combined correct-behaviour score was selected. If scores tied, the lower threshold was selected.",
        "",
        "## Trade-off explanation",
        "",
        "A threshold that is too low may allow unrelated questions to pass the guardrail.",
        "A threshold that is too high may reject valid customer policy questions.",
        "The selected threshold balances answering supported questions and refusing unsupported questions.",
        "",
        "## Important limitation",
        "",
        "This evaluation measures threshold acceptance and refusal using dense similarity. It does not independently verify the factual correctness of generated answers. The current assistant uses an extractive policy-text fallback rather than a generative language model."
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("\nPART D – THRESHOLD EVALUATION")
    print("=" * 55)

    for row in results:
        print(
            f'Threshold {row["threshold"]:.2f}: '
            f'Golden answered {row["golden_answered"]}/16, '
            f'OOS refused {row["oos_refused"]}/8, '
            f'Combined={row["combined"]:.4f}'
        )

    print("\nSelected threshold:", best["threshold"])
    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
