"""Phase 1, step 3 - embed chunks with bge-m3 (dense) and store them in local Qdrant.

Re-indexing one document = delete its points (filter doc_id) + upsert the new ones.
We never use delete_collection / force_recreate: in local mode that left old points
behind and duplicated chunks (see notes from Nov 2026).

Run (in WSL):  python step3_index.py tcw2000_manual   (reads chunks/<doc_id>.jsonl)
"""
import json
import sys
import uuid

from qdrant_client import QdrantClient, models

from docs_config import CHUNKS_DIR, COLLECTION, EMBED_DIM, QDRANT_PATH
from llm import embed

DIM = EMBED_DIM   # bge-m3: 1024 (local) / Gemini: 768 (cloud)


def get_client():
    client = QdrantClient(path=str(QDRANT_PATH))
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        )
    return client


def doc_filter(doc_id):
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


def point_id(doc_id, chunk_no):
    """Same doc + same chunk number -> same id, so a re-run overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"cce-rag/{doc_id}/{chunk_no}"))


def index_chunks(client, doc_id, chunks):
    vectors = embed([c["text"] for c in chunks], kind="document")
    assert vectors.shape == (len(chunks), DIM), vectors.shape
    client.delete(COLLECTION, points_selector=models.FilterSelector(filter=doc_filter(doc_id)))
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(id=point_id(doc_id, c["chunk_no"]), vector=v.tolist(), payload=c)
            for c, v in zip(chunks, vectors)
        ],
    )
    # Check: Qdrant now holds exactly this doc's chunks (no leftovers, no duplicates).
    stored = client.count(COLLECTION, count_filter=doc_filter(doc_id), exact=True).count
    assert stored == len(chunks), f"{doc_id}: {stored} points stored, expected {len(chunks)}"
    return stored


if __name__ == "__main__":
    doc_id = sys.argv[1]
    chunks = [json.loads(line) for line in open(CHUNKS_DIR / f"{doc_id}.jsonl", encoding="utf-8")]
    client = get_client()
    try:
        print(f"{doc_id}: {index_chunks(client, doc_id, chunks)} points in '{COLLECTION}'")
    finally:
        client.close()
