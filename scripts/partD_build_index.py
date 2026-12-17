
import json
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "help_center.json"
DB_PATH = ROOT / "chroma_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "zomato_help_center"

def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    assert len(documents) == 18, "Expected 18 policy documents"
    # Verify recursive splitting behaviour
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=0
    )

    chunk_counts = []

    for doc in documents:
        chunks = splitter.split_text(
            f'{doc["doc_id"]}: {doc["text"]}'
        )
        chunk_counts.append(len(chunks))

    assert all(count == 1 for count in chunk_counts)

    print("Recursive splitter chunk size: 300")
    print("Total chunks:", sum(chunk_counts))
    print("Documents remaining as one chunk:", sum(
        count == 1 for count in chunk_counts
    ))

    model = SentenceTransformer(MODEL_NAME)

    ids = []
    texts = []
    categories = []

    for doc in documents:
        doc_id = doc["doc_id"]
        text = doc["text"]

        ids.append(doc_id)
        texts.append(f"{doc_id}: {text}")

        match = re.search(r"ZPOL-([A-Z]{2})-", doc_id)
        assert match, f"Invalid document ID: {doc_id}"
        categories.append(match.group(1))

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    ).tolist()

    # Check embedding dimensions and unit norms
    dimension = len(embeddings[0])
    assert all(len(vector) == dimension for vector in embeddings)

    for vector in embeddings:
        norm = sum(value * value for value in vector) ** 0.5
        assert abs(norm - 1.0) < 1e-6

    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Rebuild the collection cleanly
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {"category": category}
            for category in categories
        ]
    )

    print("Index built successfully.")
    print("Document count:", collection.count())
    print("Embedding dimension:", dimension)
    print("Maximum original text length:", max(len(d["text"]) for d in documents))
    print("Maximum indexed text length:", max(len(t) for t in texts))

    # Demonstrate category metadata filtering
    results = collection.query(
        query_embeddings=[
            model.encode(
                ["How do I get a refund?"],
                normalize_embeddings=True
            )[0].tolist()
        ],
        n_results=3,
        where={"category": "RF"}
    )

    print("\nRefund category search:")
    for doc_id, document, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0]
    ):
        print(doc_id, "| similarity:", round(1 - distance, 4))
        print(document)

if __name__ == "__main__":
    main()
