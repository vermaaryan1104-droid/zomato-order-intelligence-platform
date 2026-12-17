
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "chroma_store"
HELP_PATH = ROOT / "data" / "help_center.json"
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

REFUSAL = "I don't have information about that. Please contact support."

# Load resources
with open(HELP_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)

with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    ANSWER_PROMPT = f.read()

doc_ids = [doc["doc_id"] for doc in documents]
doc_texts = [f'{doc["doc_id"]}: {doc["text"]}' for doc in documents]

doc_lookup = dict(zip(doc_ids, doc_texts))

embedding_model = SentenceTransformer(EMBEDDING_MODEL)
reranker = CrossEncoder(RERANK_MODEL)

client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(COLLECTION_NAME)

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


bm25 = BM25Okapi([tokenize(text) for text in doc_texts])


def get_dense_result(question):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0].tolist()

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=1
    )

    distance = result["distances"][0][0]
    similarity = 1 - distance

    return result["ids"][0][0], similarity



def retrieve_ranked_documents(question):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0].tolist()

    dense_result = collection.query(
        query_embeddings=[query_embedding],
        n_results=10
    )

    dense_ids = dense_result["ids"][0]

    scores = bm25.get_scores(tokenize(question))

    bm25_order = sorted(
        range(len(doc_ids)),
        key=lambda i: (-scores[i], doc_ids[i])
    )

    bm25_ids = [
        doc_ids[i]
        for i in bm25_order
        if scores[i] > 0
    ][:10]

    # Reciprocal Rank Fusion
    rrf_scores = {}

    for ranking in [dense_ids, bm25_ids]:
        for rank, doc_id in enumerate(ranking, start=1):
            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0) + 1 / (60 + rank)
            )

    candidates = sorted(
        rrf_scores,
        key=lambda doc_id: (-rrf_scores[doc_id], doc_id)
    )[:10]

    pairs = [
        (question, doc_lookup[doc_id])
        for doc_id in candidates
    ]

    rerank_scores = reranker.predict(pairs)

    ranked_ids = [
        doc_id
        for _, doc_id in sorted(
            zip(rerank_scores, candidates),
            key=lambda item: (-float(item[0]), item[1])
        )
    ]

    return ranked_ids


def retrieve_best_document(question):
    ranked_ids = retrieve_ranked_documents(question)
    best_id = ranked_ids[0]

    return best_id, doc_lookup[best_id]


def answer(question, threshold=0.30):
    """
    Answer a question using retrieved policy context.

    Returns the exact refusal message if dense similarity
    is below the selected threshold.
    """

    if not isinstance(question, str) or not question.strip():
        return REFUSAL

    _, similarity = get_dense_result(question)

    if similarity < threshold:
        return REFUSAL

    _, context = retrieve_best_document(question)

    # Deterministic extractive fallback:
    # return the retrieved policy text, not an invented answer.
    prompt = ANSWER_PROMPT.format(
        context=context,
        question=question
    )

    assert "Answer only using the context below." in prompt

    return context
