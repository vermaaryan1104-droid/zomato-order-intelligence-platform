# Part D – Ticket Triage Evaluation
## Evaluation Method

A deterministic Python keyword-rule stub was used because a local language model was not loaded. This is the permitted free fallback. Both prompts were evaluated on the same 100 tickets selected using tickets.sample(100, random_state=42).

## Few-shot Example Text Validation

All six example texts were checked against the exact text strings in the evaluation sample. All six were absent. At least 11 distinct unused texts were available in every category.

## Zero-shot Results

- Accuracy: 0.7000
- Invalid outputs: 0
- Invalid-output rate: 0.0000

### Per-class Metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| account | 0.3023 | 1.0000 | 0.4643 | 13 |
| delivery_delay | 1.0000 | 0.6111 | 0.7586 | 18 |
| food_quality | 1.0000 | 0.4667 | 0.6364 | 15 |
| payment_failure | 1.0000 | 0.6957 | 0.8205 | 23 |
| refund | 1.0000 | 1.0000 | 1.0000 | 13 |
| wrong_item | 1.0000 | 0.5556 | 0.7143 | 18 |

### Confusion Matrix

| Actual / Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 7 | 11 | 0 | 0 | 0 | 0 |
| food_quality | 8 | 0 | 7 | 0 | 0 | 0 |
| payment_failure | 7 | 0 | 0 | 16 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 8 | 0 | 0 | 0 | 0 | 10 |

## Few-shot Results

- Accuracy: 0.7000
- Invalid outputs: 0
- Invalid-output rate: 0.0000

### Per-class Metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| account | 0.3023 | 1.0000 | 0.4643 | 13 |
| delivery_delay | 1.0000 | 0.6111 | 0.7586 | 18 |
| food_quality | 1.0000 | 0.4667 | 0.6364 | 15 |
| payment_failure | 1.0000 | 0.6957 | 0.8205 | 23 |
| refund | 1.0000 | 1.0000 | 1.0000 | 13 |
| wrong_item | 1.0000 | 0.5556 | 0.7143 | 18 |

### Confusion Matrix

| Actual / Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 7 | 11 | 0 | 0 | 0 | 0 |
| food_quality | 8 | 0 | 7 | 0 | 0 | 0 |
| payment_failure | 7 | 0 | 0 | 16 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 8 | 0 | 0 | 0 | 0 | 10 |

## Few-shot vs Zero-shot Analysis

The zero-shot accuracy was 0.7000, while the few-shot accuracy was 0.7000. The difference was +0.0000. Because this implementation uses a deterministic keyword-rule stub rather than a generative language model, the worked examples do not directly change the classification rules. The comparison therefore measures the same stub under two prompt configurations, not a true language-model prompt effect. A real model evaluation would be needed to measure the effect of few-shot prompting.