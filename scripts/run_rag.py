import os
import time
import json
import requests
import faiss
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer

# =========================
# CONFIG
# =========================
INDEX_PATH = "data/indexes/index_cs128_ov10.faiss"
META_PATH = "data/indexes/index_cs128_ov10_meta.csv"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"

TOP_K = 3
MAX_CONTEXT_CHARS_PER_CHUNK = 1200


# =========================
# LOADERS
# =========================
def load_embedder():
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    return SentenceTransformer(EMBED_MODEL_NAME)


def load_index_and_meta(index_path, meta_path):
    print(f"Loading FAISS index: {index_path}")
    index = faiss.read_index(index_path)

    print(f"Loading metadata: {meta_path}")
    meta = pd.read_csv(meta_path)

    return index, meta


# =========================
# RETRIEVAL
# =========================
def retrieve_chunks(query, model, index, meta, top_k=3):
    query_emb = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_emb, top_k)

    retrieved = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        row = meta.iloc[idx]
        retrieved.append({
            "score": float(score),
            "doc_id": str(row["doc_id"]),
            "title": str(row["title"]),
            "chunk_id": str(row["chunk_id"]),
            "chunk_index": int(row["chunk_index"]),
            "chunk_text": str(row["chunk_text"])
        })

    return retrieved


def build_context(retrieved_chunks, max_chars_per_chunk=1200):
    parts = []
    for i, item in enumerate(retrieved_chunks, start=1):
        chunk_text = item["chunk_text"][:max_chars_per_chunk]
        part = (
            f"[Chunk {i} | title={item['title']} | chunk_id={item['chunk_id']}]\n"
            f"{chunk_text}"
        )
        parts.append(part)
    return "\n\n".join(parts)


# =========================
# PROMPTING
# =========================
def build_prompt(context, question):
    prompt = f"""You are a question answering assistant.

Answer the question using only the provided context.
If the answer is not clearly supported by the context, say "I don't know."

Context:
{context}

Question:
{question}

Answer:"""
    return prompt


# =========================
# OLLAMA CALL
# =========================
def ask_ollama(prompt, model_name=OLLAMA_MODEL):
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    start_time = time.time()
    response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    end_time = time.time()

    response.raise_for_status()
    data = response.json()

    answer = data.get("response", "").strip()
    total_duration_sec = end_time - start_time

    return {
        "answer": answer,
        "latency_sec": total_duration_sec,
        "raw_response": data
    }


# =========================
# MAIN
# =========================
def main():
    embedder = load_embedder()
    index, meta = load_index_and_meta(INDEX_PATH, META_PATH)

    # question = "When did Beyonce start becoming popular?"
    # print(f"\nQuestion: {question}")
    qa_df = pd.read_csv("data/squad_200.csv")
    sample = qa_df.iloc[0]

    question = str(sample["question"])
    reference_answer = str(sample["answer"])

    print(f"\nQuestion: {question}")
    print(f"Reference Answer: {reference_answer}")

    retrieved = retrieve_chunks(
        query=question,
        model=embedder,
        index=index,
        meta=meta,
        top_k=TOP_K
    )

    print("\nRetrieved Chunks:")
    for rank, item in enumerate(retrieved, start=1):
        print("-" * 80)
        print(f"Rank: {rank}")
        print(f"Score: {item['score']:.4f}")
        print(f"Title: {item['title']}")
        print(f"Chunk ID: {item['chunk_id']}")
        print(f"Text: {item['chunk_text'][:400]}")

    context = build_context(retrieved, max_chars_per_chunk=MAX_CONTEXT_CHARS_PER_CHUNK)
    prompt = build_prompt(context, question)

    print("\nSending prompt to Ollama...")
    result = ask_ollama(prompt)

    print("\nGenerated Answer:")
    print(result["answer"])

    print(f"\nLatency: {result['latency_sec']:.3f} sec")

    # print("\nRaw Ollama keys:")
    # print(list(result["raw_response"].keys()))


if __name__ == "__main__":
    main()