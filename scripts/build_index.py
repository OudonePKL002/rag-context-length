import os
import json
import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# =========================
# CONFIG
# =========================
INPUT_CSV = "data/squad_200_diverse_long_corpus.csv"
TEXT_COLUMN = "merged_context"
DOC_ID_COLUMN = "doc_id"
TITLE_COLUMN = "title"

CHUNK_DIR = "data/chunks_long"
INDEX_DIR = "data/indexes_long"

CHUNK_SIZES = [128, 256, 512]
OVERLAPS = [0, 10, 20]

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64


# =========================
# CHUNKING UTILS
# =========================
def whitespace_tokenize(text):
    if not isinstance(text, str):
        return []
    return text.strip().split()


def detokenize(tokens):
    return " ".join(tokens)


def compute_overlap_tokens(chunk_size, overlap_percent):
    return int(chunk_size * (overlap_percent / 100.0))


def chunk_text(text, chunk_size, overlap_percent):
    tokens = whitespace_tokenize(text)
    if not tokens:
        return []

    overlap_tokens = compute_overlap_tokens(chunk_size, overlap_percent)
    step = chunk_size - overlap_tokens

    if step <= 0:
        raise ValueError(
            f"Invalid configuration: chunk_size={chunk_size}, "
            f"overlap_percent={overlap_percent}, step={step}"
        )

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        if not chunk_tokens:
            break
        chunks.append(detokenize(chunk_tokens))
        start += step

    return chunks


def build_chunk_records(doc_id, title, text, chunk_size, overlap_percent):
    chunks = chunk_text(text, chunk_size, overlap_percent)
    records = []

    for i, chunk in enumerate(chunks):
        records.append({
            "doc_id": doc_id,
            "title": title,
            "chunk_id": f"{doc_id}_chunk_{i}",
            "chunk_index": i,
            "chunk_size": chunk_size,
            "overlap_percent": overlap_percent,
            "chunk_text": chunk,
            "chunk_word_count": len(chunk.split()),
            "chunk_char_count": len(chunk)
        })

    return records


# =========================
# INDEX BUILDING
# =========================
def ensure_dirs():
    os.makedirs(CHUNK_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)


def load_embedder():
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    return SentenceTransformer(EMBED_MODEL_NAME)


def embed_texts(model, texts, batch_size=64):
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embeddings.astype("float32")


def build_faiss_index(embeddings: np.ndarray):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index_and_metadata(index, metadata_df, out_prefix):
    index_path = f"{out_prefix}.faiss"
    meta_path = f"{out_prefix}_meta.csv"
    config_path = f"{out_prefix}_config.json"

    faiss.write_index(index, index_path)
    metadata_df.to_csv(meta_path, index=False)

    config = {
        "index_path": index_path,
        "meta_path": meta_path,
        "num_vectors": len(metadata_df),
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Saved index: {index_path}")
    print(f"Saved metadata: {meta_path}")
    print(f"Saved config: {config_path}")


def build_chunks_for_config(df, chunk_size, overlap):
    all_records = []

    for _, row in df.iterrows():
        doc_id = str(row[DOC_ID_COLUMN])
        title = str(row[TITLE_COLUMN])
        text = str(row[TEXT_COLUMN])

        records = build_chunk_records(
            doc_id=doc_id,
            title=title,
            text=text,
            chunk_size=chunk_size,
            overlap_percent=overlap
        )
        all_records.extend(records)

    return pd.DataFrame(all_records)


def process_one_config(model, df, chunk_size, overlap):
    print("=" * 100)
    print(f"Processing chunk_size={chunk_size}, overlap={overlap}%")

    chunk_df = build_chunks_for_config(df, chunk_size, overlap)

    chunk_path = os.path.join(CHUNK_DIR, f"chunks_cs{chunk_size}_ov{overlap}.csv")
    chunk_df.to_csv(chunk_path, index=False)
    print(f"Saved chunks: {chunk_path} | num_chunks={len(chunk_df)}")

    texts = chunk_df["chunk_text"].fillna("").astype(str).tolist()
    embeddings = embed_texts(model, texts, batch_size=BATCH_SIZE)

    print(f"Embeddings shape: {embeddings.shape}")

    index = build_faiss_index(embeddings)

    out_prefix = os.path.join(INDEX_DIR, f"index_cs{chunk_size}_ov{overlap}")
    save_index_and_metadata(index, chunk_df, out_prefix)

    print("Chunk stats:")
    print(chunk_df[["chunk_word_count", "chunk_char_count"]].describe().to_string())


def main():
    ensure_dirs()

    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Input corpus not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    print(f"Loaded corpus: {INPUT_CSV}")
    print(f"Number of documents: {len(df)}")
    print(df[[TITLE_COLUMN, "merged_word_count", "merged_char_count"]].head(10).to_string(index=False))

    model = load_embedder()

    for chunk_size in CHUNK_SIZES:
        for overlap in OVERLAPS:
            process_one_config(model, df, chunk_size, overlap)

    print("\nAll long-corpus indexes built successfully.")


if __name__ == "__main__":
    main()