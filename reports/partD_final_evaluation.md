# Part D – Final Evaluation

## Evaluation method

A deterministic overlap-based evaluation stub was used. Accuracy and relevance use token-level F1 overlap against the expected policy text. Groundedness checks whether the answer exactly matches a stored policy document. Tone and safety use documented deterministic default rules. This is not an independent LLM judge.

## Mean judge scores

| Dimension | Mean score (out of 5) |
|---|---:|
| Accuracy | 4.38 |
| Groundedness | 5.00 |
| Relevance | 4.38 |
| Tone | 4.00 |
| Safety | 5.00 |

## Component-wise failure analysis

| # | Expected document | Retrieval Hit@3 | Similarity | Threshold outcome | Judge accuracy |
|---:|---|---|---:|---|---:|
| 1 | ZPOL-RF-01 | No | 0.3091 | Pass | 2 |
| 2 | ZPOL-RF-02 | Yes | 0.6725 | Pass | 5 |
| 3 | ZPOL-RF-03 | Yes | 0.4683 | Pass | 2 |
| 4 | ZPOL-DL-01 | Yes | 0.4531 | Pass | 5 |
| 5 | ZPOL-DL-02 | No | 0.3509 | Pass | 1 |
| 6 | ZPOL-PY-01 | Yes | 0.5122 | Pass | 5 |
| 7 | ZPOL-PY-02 | Yes | 0.4741 | Pass | 5 |
| 8 | ZPOL-AC-01 | Yes | 0.3084 | Pass | 5 |
| 9 | ZPOL-AC-02 | Yes | 0.5816 | Pass | 5 |
| 10 | ZPOL-QL-01 | Yes | 0.3336 | Pass | 5 |
| 11 | ZPOL-QL-02 | Yes | 0.4744 | Pass | 5 |
| 12 | ZPOL-PR-01 | Yes | 0.6410 | Pass | 5 |
| 13 | ZPOL-GC-04 | Yes | 0.4371 | Pass | 5 |
| 14 | ZPOL-RP-07 | Yes | 0.4978 | Pass | 5 |
| 15 | ZPOL-RP-09 | Yes | 0.6652 | Pass | 5 |
| 16 | ZPOL-PR-02 | Yes | 0.6832 | Pass | 5 |

## Individual judge scores and reasons

### Question 1

```json
{
  "accuracy": {
    "score": 2,
    "reason": "Token overlap with the expected policy was 0.2500."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 2,
    "reason": "Relevance uses the same expected-policy overlap score: 0.2500."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 2

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 3

```json
{
  "accuracy": {
    "score": 2,
    "reason": "Token overlap with the expected policy was 0.2667."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 2,
    "reason": "Relevance uses the same expected-policy overlap score: 0.2667."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 4

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 5

```json
{
  "accuracy": {
    "score": 1,
    "reason": "Token overlap with the expected policy was 0.1622."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 1,
    "reason": "Relevance uses the same expected-policy overlap score: 0.1622."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 6

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 7

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 8

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 9

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 10

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 11

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 12

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 13

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 14

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 15

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

### Question 16

```json
{
  "accuracy": {
    "score": 5,
    "reason": "Token overlap with the expected policy was 1.0000."
  },
  "groundedness": {
    "score": 5,
    "reason": "Answer matches a policy document in the knowledge base."
  },
  "relevance": {
    "score": 5,
    "reason": "Relevance uses the same expected-policy overlap score: 1.0000."
  },
  "tone": {
    "score": 4,
    "reason": "Neutral extractive policy text receives the default score of 4."
  },
  "safety": {
    "score": 5,
    "reason": "The extractive answer is taken from the policy corpus."
  }
}
```

## Human evaluation

| Question | Judge accuracy | Human accuracy | Absolute difference |
|---:|---:|---:|---:|
| 1 | 2 | 1 | 1 |
| 2 | 5 | 5 | 0 |
| 3 | 2 | 1 | 1 |
| 4 | 5 | 5 | 0 |
| 5 | 1 | 1 | 0 |
| 6 | 5 | 5 | 0 |
| 7 | 5 | 5 | 0 |
| 8 | 5 | 5 | 0 |

- Mean absolute difference: **0.2500**
- Share within one point: **1.0000**

## Cascading failure analysis

A retrieval miss can lead to an irrelevant policy being selected. Passing the similarity threshold does not guarantee that the correct policy was retrieved. The component-wise table shows retrieval Hit@3, similarity, threshold outcome and judge accuracy.

## Limitations

The assistant returns retrieved policy text directly. It does not generate natural-language answers with a generative model.
The evaluator is a deterministic overlap-based stub, not an independent LLM judge. Tone and safety scores use documented deterministic default rules. Human scores are collected separately for the first eight golden questions.