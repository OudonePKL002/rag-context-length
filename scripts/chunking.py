import math
from typing import List, Dict


def whitespace_tokenize(text: str) -> List[str]:
    """Simple whitespace tokenizer for chunking."""
    if not isinstance(text, str):
        return []
    return text.strip().split()


def detokenize(tokens: List[str]) -> str:
    """Join tokens back into text."""
    return " ".join(tokens)


def compute_overlap_tokens(chunk_size: int, overlap_percent: int) -> int:
    """Convert overlap percentage to number of tokens."""
    return int(chunk_size * (overlap_percent / 100.0))


def chunk_text(text: str, chunk_size: int, overlap_percent: int) -> List[str]:
    """
    Split text into chunks using token count and overlap percentage.

    Example:
    chunk_size=128, overlap_percent=10 -> overlap_tokens=12
    step=116
    """
    tokens = whitespace_tokenize(text)
    if not tokens:
        return []

    overlap_tokens = compute_overlap_tokens(chunk_size, overlap_percent)
    step = chunk_size - overlap_tokens

    if step <= 0:
        raise ValueError(
            f"Invalid configuration: chunk_size={chunk_size}, "
            f"overlap_percent={overlap_percent} gives step={step}"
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


def build_chunk_records(
    doc_id: str,
    title: str,
    context: str,
    chunk_size: int,
    overlap_percent: int
) -> List[Dict]:
    """
    Create structured chunk records for a single document.
    """
    chunks = chunk_text(context, chunk_size, overlap_percent)
    records = []

    for i, chunk in enumerate(chunks):
        records.append({
            "doc_id": doc_id,
            "title": title,
            "chunk_id": f"{doc_id}_chunk_{i}",
            "chunk_index": i,
            "chunk_size": chunk_size,
            "overlap_percent": overlap_percent,
            "chunk_text": chunk
        })

    return records


if __name__ == "__main__":
    sample_text = (
        "Retrieval augmented generation improves factuality by providing "
        "external knowledge to a language model before answer generation. "
        "However, the amount of context may affect both quality and efficiency."
    )

    for chunk_size in [8, 16]:
        for overlap in [0, 10, 20]:
            chunks = chunk_text(sample_text, chunk_size, overlap)
            print("=" * 60)
            print(f"chunk_size={chunk_size}, overlap={overlap}%")
            print(f"num_chunks={len(chunks)}")
            for i, c in enumerate(chunks):
                print(f"[{i}] {c}")