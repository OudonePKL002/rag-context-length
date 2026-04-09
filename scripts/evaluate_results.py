import os
import re
import time
import string
import requests
import faiss
import pandas as pd

from collections import Counter
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# =========================
# GLOBAL CONFIG
# =========================
QA_PATH = "data/squad_200_diverse.csv"
OUTPUT_DIR = "results_v2"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"

CHUNK_SIZES = [128, 256, 512]
OVERLAPS = [0, 10, 20]
TOP_K = 5
MAX_CONTEXT_CHARS_PER_CHUNK = 10000
NUM_SAMPLES = 20

# ถ้าอยากเริ่มแบบลองก่อน ให้เปลี่ยนเป็น True
DEBUG_FIRST_N = None  # เช่น 10


# =========================
# TEXT NORMALIZATION + F1
# =========================
def normalize_text(s: str) -> str:
    s = str(s).lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    gt_tokens = normalize_text(ground_truth).split()

    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


# =========================
# LOADING
# =========================
def load_embedder():
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    return SentenceTransformer(EMBED_MODEL_NAME)


def load_index_and_meta(chunk_size, overlap):
    index_path = f"data/indexes_long/index_cs{chunk_size}_ov{overlap}.faiss"
    meta_path = f"data/indexes_long/index_cs{chunk_size}_ov{overlap}_meta.csv"

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index not found: {index_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata not found: {meta_path}")

    index = faiss.read_index(index_path)
    meta = pd.read_csv(meta_path)
    return index, meta, index_path, meta_path


# =========================
# RETRIEVAL
# =========================
def retrieve_chunks(query, model, index, meta, top_k=5):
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
        chunk_text = str(row["chunk_text"])

        retrieved.append({
            "score": float(score),
            "doc_id": str(row["doc_id"]),
            "title": str(row["title"]),
            "chunk_id": str(row["chunk_id"]),
            "chunk_index": int(row["chunk_index"]),
            "chunk_text": chunk_text,
            "chunk_char_len": len(chunk_text),
            "chunk_word_len": len(chunk_text.split())
        })

    return retrieved


def build_context(retrieved_chunks, max_chars_per_chunk=10000):
    parts = []
    for i, item in enumerate(retrieved_chunks, start=1):
        chunk_text = item["chunk_text"][:max_chars_per_chunk]
        part = (
            f"[Chunk {i} | title={item['title']} | chunk_id={item['chunk_id']} | "
            f"score={item['score']:.4f}]\n{chunk_text}"
        )
        parts.append(part)
    return "\n\n".join(parts)


# =========================
# PROMPT
# =========================
def build_prompt(context, question):
    return f"""You are a question answering assistant.

Answer the question using only the provided context.
Give a short factual answer.
If the answer is not clearly supported by the context, say "I don't know."

Context:
{context}

Question:
{question}

Answer:"""


def rough_token_count(text: str) -> int:
    return len(str(text).split())


# =========================
# OLLAMA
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
    response = requests.post(OLLAMA_URL, json=payload, timeout=600)
    end_time = time.time()

    response.raise_for_status()
    data = response.json()

    answer = data.get("response", "").strip()

    return {
        "answer": answer,
        "latency_sec": end_time - start_time,
        "raw_response": data
    }


# =========================
# EVALUATE ONE CONFIG
# =========================
def evaluate_one_config(qa_df, embedder, chunk_size, overlap):
    index, meta, index_path, meta_path = load_index_and_meta(chunk_size, overlap)
    rows = []

    print("\n" + "=" * 100)
    print(f"Running config: chunk_size={chunk_size}, overlap={overlap}%")
    print(f"Index path: {index_path}")
    print(f"Meta path : {meta_path}")
    print(f"Number of indexed chunks: {len(meta)}")

    for row_idx, row in tqdm(qa_df.iterrows(), total=len(qa_df)):
        question_id = str(row["id"])
        question = str(row["question"])
        reference_answer = str(row["answer"])

        retrieved = retrieve_chunks(
            query=question,
            model=embedder,
            index=index,
            meta=meta,
            top_k=TOP_K
        )

        context = build_context(retrieved, max_chars_per_chunk=MAX_CONTEXT_CHARS_PER_CHUNK)
        prompt = build_prompt(context, question)

        prompt_tokens_rough = rough_token_count(prompt)
        context_tokens_rough = rough_token_count(context)
        context_chars = len(context)

        retrieved_scores = [x["score"] for x in retrieved]
        retrieved_chunk_ids = [x["chunk_id"] for x in retrieved]
        retrieved_doc_ids = [x["doc_id"] for x in retrieved]
        retrieved_chunk_word_lens = [x["chunk_word_len"] for x in retrieved]

        try:
            result = ask_ollama(prompt)
            predicted_answer = result["answer"]
            latency_sec = result["latency_sec"]
            output_tokens_rough = rough_token_count(predicted_answer)
            total_tokens_rough = prompt_tokens_rough + output_tokens_rough
            f1 = compute_f1(predicted_answer, reference_answer)
            error_msg = ""
        except Exception as e:
            predicted_answer = ""
            latency_sec = None
            output_tokens_rough = None
            total_tokens_rough = None
            f1 = 0.0
            error_msg = str(e)

        rows.append({
            "chunk_size": chunk_size,
            "overlap": overlap,
            "question_row_index": row_idx,
            "question_id": question_id,
            "question": question,
            "reference_answer": reference_answer,
            "predicted_answer": predicted_answer,
            "f1": f1,
            "latency_sec": latency_sec,
            "prompt_tokens_rough": prompt_tokens_rough,
            "context_tokens_rough": context_tokens_rough,
            "output_tokens_rough": output_tokens_rough,
            "total_tokens_rough": total_tokens_rough,
            "context_chars": context_chars,
            "num_retrieved_chunks": len(retrieved),
            "retrieved_chunk_ids": " | ".join(retrieved_chunk_ids),
            "retrieved_doc_ids": " | ".join(retrieved_doc_ids),
            "retrieved_scores": " | ".join([f"{s:.4f}" for s in retrieved_scores]),
            "retrieved_chunk_word_lens": " | ".join([str(x) for x in retrieved_chunk_word_lens]),
            "error": error_msg
        })

        if DEBUG_FIRST_N is not None and len(rows) >= DEBUG_FIRST_N:
            break

    results_df = pd.DataFrame(rows)

    out_path = os.path.join(OUTPUT_DIR, f"eval_cs{chunk_size}_ov{overlap}.csv")
    results_df.to_csv(out_path, index=False)
    print(f"Saved results to: {out_path}")

    valid_df = results_df[results_df["error"] == ""].copy()

    if len(valid_df) == 0:
        summary = {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "samples": 0,
            "indexed_chunks": len(meta),
            "mean_f1": None,
            "mean_latency_sec": None,
            "mean_prompt_tokens_rough": None,
            "mean_context_tokens_rough": None,
            "mean_output_tokens_rough": None,
            "mean_total_tokens_rough": None,
            "mean_context_chars": None
        }
    else:
        summary = {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "samples": len(valid_df),
            "indexed_chunks": len(meta),
            "mean_f1": valid_df["f1"].mean(),
            "mean_latency_sec": valid_df["latency_sec"].mean(),
            "mean_prompt_tokens_rough": valid_df["prompt_tokens_rough"].mean(),
            "mean_context_tokens_rough": valid_df["context_tokens_rough"].mean(),
            "mean_output_tokens_rough": valid_df["output_tokens_rough"].mean(),
            "mean_total_tokens_rough": valid_df["total_tokens_rough"].mean(),
            "mean_context_chars": valid_df["context_chars"].mean()
        }

    print("Summary:", summary)
    return summary


# =========================
# MAIN
# =========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    qa_df = pd.read_csv(QA_PATH).head(NUM_SAMPLES)
    embedder = load_embedder()

    all_summaries = []

    for chunk_size in CHUNK_SIZES:
        for overlap in OVERLAPS:
            summary = evaluate_one_config(
                qa_df=qa_df,
                embedder=embedder,
                chunk_size=chunk_size,
                overlap=overlap
            )
            all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)
    summary_path = os.path.join(OUTPUT_DIR, "summary_all_configs_v2.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 100)
    print("All configurations completed.")
    print(f"Saved summary to: {summary_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()