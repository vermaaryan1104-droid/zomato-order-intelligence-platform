
import json
import re
from pathlib import Path
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ticket_triage import classify_ticket
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "tickets.csv"
ZERO_PROMPT_FILE = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_PROMPT_FILE = ROOT / "prompts" / "triage_few_shot.txt"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

REPORT_FILE = REPORT_DIR / "partD_ticket_triage.md"

LABELS = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]

# Exact six example texts used in triage_few_shot.txt
FEW_SHOT_EXAMPLES = {
    "account": "cannot log in to my account",
    "delivery_delay": "still waiting for my order since long",
    "food_quality": "the food was cold and stale please help",
    "payment_failure": "payment failed twice on UPI please help",
    "refund": "I want my money back this is the third time",
    "wrong_item": "you sent the wrong order",
}


# --------------------------------------------------
# 2. LOAD DATA AND PROMPTS
# --------------------------------------------------

tickets = pd.read_csv(DATA_FILE)

zero_prompt = ZERO_PROMPT_FILE.read_text(encoding="utf-8")
few_prompt = FEW_PROMPT_FILE.read_text(encoding="utf-8")

required_columns = {"ticket_id", "text", "category"}

assert required_columns.issubset(tickets.columns), (
    f"Missing columns: {required_columns - set(tickets.columns)}"
)

assert set(tickets["category"].unique()) == set(LABELS), (
    "Dataset categories do not match the six expected labels."
)

assert tickets["text"].notna().all(), "Ticket text contains missing values."

# Exactly the same evaluation sample for both prompts
evaluation = tickets.sample(100, random_state=42).copy()

evaluation_texts = set(evaluation["text"].astype(str))


# --------------------------------------------------
# 3. ASSERT FEW-SHOT EXAMPLE TEXT DISJOINTNESS
# --------------------------------------------------

assert set(FEW_SHOT_EXAMPLES.keys()) == set(LABELS)

for category, example_text in FEW_SHOT_EXAMPLES.items():

    category_tickets = tickets[tickets["category"] == category]

    unused_texts = set(
        category_tickets.loc[
            ~category_tickets["text"].isin(evaluation_texts),
            "text"
        ].astype(str)
    )

    # At least 11 distinct unused texts in every category
    assert len(unused_texts) >= 11, (
        f"Not enough unused texts for category: {category}"
    )

    # Example must exist in its correct category
    assert example_text in unused_texts, (
        f"Example not found among unused texts: {example_text}"
    )

    # Example must not appear in the evaluation sample
    assert example_text not in evaluation_texts, (
        f"Few-shot example overlaps evaluation: {example_text}"
    )

print("Few-shot text-disjointness checks passed.")


# --------------------------------------------------
# 4. DETERMINISTIC STUB CLASSIFIER
# --------------------------------------------------

def normalize_text(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()





# --------------------------------------------------
# 5. PARSE AND VALIDATE MODEL OUTPUT
# --------------------------------------------------

def parse_prediction(output):
    try:
        result = json.loads(output)

        if not isinstance(result, dict):
            return None

        if set(result.keys()) != {"category"}:
            return None

        category = result["category"]

        if category not in LABELS:
            return None

        return category

    except (json.JSONDecodeError, TypeError):
        return None


# --------------------------------------------------
# 6. EVALUATE ONE PROMPT
# --------------------------------------------------

def evaluate_prompt(prompt_name, prompt):
    predictions = []
    invalid_count = 0

    for ticket_text in evaluation["text"]:

        output = classify_ticket(ticket_text, prompt)

        predicted = parse_prediction(output)

        if predicted is None:
            invalid_count += 1
            predictions.append("INVALID")
        else:
            predictions.append(predicted)

    actual = evaluation["category"].tolist()

    valid_pairs = [
        (a, p)
        for a, p in zip(actual, predictions)
        if p in LABELS
    ]

    valid_actual = [a for a, p in valid_pairs]
    valid_predictions = [p for a, p in valid_pairs]

    accuracy = accuracy_score(
        actual,
        predictions
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predictions,
        labels=LABELS,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=LABELS,
    )

    invalid_rate = invalid_count / len(evaluation)

    return {
        "name": prompt_name,
        "predictions": predictions,
        "accuracy": accuracy,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_rate,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "matrix": matrix,
    }


# --------------------------------------------------
# 7. RUN BOTH PROMPTS ON THE SAME 100 TICKETS
# --------------------------------------------------

zero_results = evaluate_prompt(
    "Zero-shot",
    zero_prompt
)

few_results = evaluate_prompt(
    "Few-shot",
    few_prompt
)


# --------------------------------------------------
# 8. CREATE MARKDOWN REPORT
# --------------------------------------------------

report = []

report.append("# Part D – Ticket Triage Evaluation\n")

report.append(
    "## Evaluation Method\n\n"
    "A deterministic Python keyword-rule stub was used because "
    "a local language model was not loaded. This is the permitted "
    "free fallback. Both prompts were evaluated on the same "
    "100 tickets selected using tickets.sample(100, random_state=42).\n"
)

report.append(
    "\n## Few-shot Example Text Validation\n\n"
    "All six example texts were checked against the exact text "
    "strings in the evaluation sample. All six were absent. "
    "At least 11 distinct unused texts were available in every "
    "category.\n"
)

for result in [zero_results, few_results]:

    report.append(f"\n## {result['name']} Results\n")

    report.append(
        f"\n- Accuracy: {result['accuracy']:.4f}\n"
        f"- Invalid outputs: {result['invalid_count']}\n"
        f"- Invalid-output rate: {result['invalid_rate']:.4f}\n"
    )

    report.append("\n### Per-class Metrics\n\n")

    report.append(
        "| Category | Precision | Recall | F1 | Support |\n"
        "|---|---:|---:|---:|---:|\n"
    )

    for i, label in enumerate(LABELS):
        report.append(
            f"| {label} | {result['precision'][i]:.4f} "
            f"| {result['recall'][i]:.4f} "
            f"| {result['f1'][i]:.4f} "
            f"| {result['support'][i]} |\n"
        )

    report.append("\n### Confusion Matrix\n\n")

    header = "| Actual / Predicted | " + " | ".join(LABELS) + " |\n"
    separator = "|---|" + "---:|" * len(LABELS) + "\n"

    report.append(header)
    report.append(separator)

    for i, label in enumerate(LABELS):
        row = "| " + label + " | "
        row += " | ".join(
            str(int(value)) for value in result["matrix"][i]
        )
        row += " |\n"
        report.append(row)


# --------------------------------------------------
# 9. FEW-SHOT COMPARISON
# --------------------------------------------------

difference = few_results["accuracy"] - zero_results["accuracy"]

report.append("\n## Few-shot vs Zero-shot Analysis\n\n")

report.append(
    f"The zero-shot accuracy was {zero_results['accuracy']:.4f}, "
    f"while the few-shot accuracy was {few_results['accuracy']:.4f}. "
    f"The difference was {difference:+.4f}. "
    "Because this implementation uses a deterministic keyword-rule "
    "stub rather than a generative language model, the worked "
    "examples do not directly change the classification rules. "
    "The comparison therefore measures the same stub under two "
    "prompt configurations, not a true language-model prompt effect. "
    "A real model evaluation would be needed to measure the effect "
    "of few-shot prompting."
)

REPORT_FILE.write_text(
    "".join(report),
    encoding="utf-8"
)

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\nPART D – TICKET TRIAGE")
print("=" * 50)

for result in [zero_results, few_results]:

    print(f"\n{result['name']}")

    print("Accuracy:", round(result["accuracy"], 4))
    print("Invalid outputs:", result["invalid_count"])
    print("Invalid rate:", round(result["invalid_rate"], 4))

    print("\nConfusion Matrix:")
    print(pd.DataFrame(
        result["matrix"],
        index=LABELS,
        columns=LABELS
    ))

print("\nFew-shot accuracy difference:", round(difference, 4))

print("\nReport saved to:", REPORT_FILE)
print("\nTicket triage evaluation completed.")
