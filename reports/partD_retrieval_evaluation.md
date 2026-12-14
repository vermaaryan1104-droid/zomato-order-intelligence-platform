# Part D – Retrieval Evaluation

## Evaluation setup

- Policy documents: 18
- Golden questions: 16
- Dense embedding: all-MiniLM-L6-v2, normalized embeddings
- Dense similarity: Chroma cosine distance converted to similarity using 1 - distance
- BM25: regex tokenization using lowercase alphanumeric tokens
- BM25 results: positive-score documents only
- Hybrid: Reciprocal Rank Fusion over top 10 dense and top 10 BM25 results
- RRF constant: 60
- Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 over hybrid top 10

## Overall metrics

| Method | Hit Rate @3 | MRR |
|---|---:|---:|
| Dense cosine | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7439 |
| Hybrid RRF + Cross-encoder | 0.8750 | 0.8620 |

## Per-question expected document ranks

| Question | Expected ID | Dense rank | BM25 rank | Hybrid rank | Reranked rank |
|---|---|---:|---:|---:|---:|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | Miss | 9 | 6 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| I want all my personal data erased | ZPOL-AC-01 | 1 | Miss | 1 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | Miss | 8 | 1 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

## Retrieval failure analysis

### Failure 1: Vocabulary mismatch

The question 'The dal was spoiled, until when can I complain?' expects ZPOL-QL-01. BM25 ranked this document 14th because the question uses words such as 'spoiled' and 'complain', while the policy uses 'food quality complaints' and 'problem'. Dense retrieval ranked it 1st.

### Failure 2: Missing exact-term match

The question 'I want all my personal data erased' expects ZPOL-AC-01. BM25 returned Miss because the policy uses 'account deletion request' rather than 'personal data erased'. Dense retrieval ranked the correct document 1st.

### What we learned

BM25 is useful for exact keyword matches but can miss paraphrased questions. Dense retrieval handles semantic variations better. Hybrid retrieval combines both approaches. Cross-encoder reranking improved MRR from 0.7439 to 0.8620 without changing Hit Rate @3.