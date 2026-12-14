# Part D – Similarity Threshold Evaluation

## Evaluation setup

- Golden questions: 16
- Out-of-scope questions: 8
- Similarity: 1 - Chroma cosine distance
- Golden questions are considered answered when similarity is at or above the threshold.
- Out-of-scope questions are considered refused when similarity is below the threshold.
- Combined correct behaviour = (golden answered + OOS refused) / 24.

## Threshold comparison

| Threshold | Golden answered | Golden share | OOS refused | OOS refused share | Combined correct behaviour |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 16/16 | 1.0000 | 3/8 | 0.3750 | 0.7917 |
| 0.30 | 16/16 | 1.0000 | 4/8 | 0.5000 | 0.8333 |
| 0.35 | 13/16 | 0.8125 | 7/8 | 0.8750 | 0.8333 |
| 0.40 | 12/16 | 0.7500 | 7/8 | 0.8750 | 0.7917 |
| 0.45 | 11/16 | 0.6875 | 8/8 | 1.0000 | 0.7917 |
| 0.50 | 6/16 | 0.3750 | 8/8 | 1.0000 | 0.5833 |

## Selected threshold

- Best threshold: **0.30**
- Golden answered: 16/16
- Out-of-scope refused: 4/8
- Combined correct behaviour: 0.8333

The threshold with the highest combined correct-behaviour score was selected. If scores tied, the lower threshold was selected.

## Trade-off explanation

A threshold that is too low may allow unrelated questions to pass the guardrail.
A threshold that is too high may reject valid customer policy questions.
The selected threshold balances answering supported questions and refusing unsupported questions.

## Important limitation

This evaluation measures threshold acceptance and refusal using dense similarity. It does not independently verify the factual correctness of generated answers. The current assistant uses an extractive policy-text fallback rather than a generative language model.