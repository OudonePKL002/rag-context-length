import os
import faiss
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer

INDEX_PATH = "data/indexes/index_cs128_ov10.faiss"
META_PATH = "data/indexes/index_cs128_ov10_meta.csv"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print("Loading model...")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Loading FAISS index...")
    index = faiss.read_index(INDEX_PATH)

    print("Loading metadata...")
    meta = pd.read_csv(META_PATH)

    query = "When did Beyonce start becoming popular?"
    print(f"\nQuery: {query}")

    query_emb = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    top_k = 3
    scores, indices = index.search(query_emb, top_k)

    print("\nTop results:")
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        row = meta.iloc[idx]
        print("-" * 80)
        print(f"Rank: {rank}")
        print(f"Score: {score:.4f}")
        print(f"doc_id: {row['doc_id']}")
        print(f"title: {row['title']}")
        print(f"chunk_id: {row['chunk_id']}")
        print(f"chunk_text: {str(row['chunk_text'])[:500]}")


if __name__ == "__main__":
    main()