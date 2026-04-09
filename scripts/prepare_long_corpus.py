import os
import pandas as pd

INPUT_QA_PATH = "data/squad_200_diverse.csv"
OUTPUT_CORPUS_PATH = "data/squad_200_diverse_long_corpus.csv"


def normalize_text(text):
    return str(text).strip()


def main():
    if not os.path.exists(INPUT_QA_PATH):
        raise FileNotFoundError(f"Input file not found: {INPUT_QA_PATH}")

    df = pd.read_csv(INPUT_QA_PATH)

    if not {"id", "title", "context", "question", "answer"}.issubset(df.columns):
        raise ValueError("Input CSV missing required columns.")

    corpus_rows = []

    grouped = df.groupby("title", dropna=False)

    for title, group in grouped:
        title = str(title)

        # เอา context ที่ไม่ซ้ำกันตามลำดับเดิม
        seen = set()
        unique_contexts = []

        for ctx in group["context"].tolist():
            ctx_norm = normalize_text(ctx)
            if ctx_norm and ctx_norm not in seen:
                seen.add(ctx_norm)
                unique_contexts.append(ctx_norm)

        merged_context = "\n\n".join(unique_contexts)

        corpus_rows.append({
            "doc_id": title,
            "title": title,
            "num_source_rows": len(group),
            "num_unique_contexts": len(unique_contexts),
            "merged_context": merged_context,
            "merged_word_count": len(merged_context.split()),
            "merged_char_count": len(merged_context)
        })

    corpus_df = pd.DataFrame(corpus_rows)
    corpus_df = corpus_df.sort_values(by="merged_word_count", ascending=False).reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    corpus_df.to_csv(OUTPUT_CORPUS_PATH, index=False)

    print(f"Saved long corpus to: {OUTPUT_CORPUS_PATH}")
    print("\nTop 10 longest documents:")
    print(corpus_df[["title", "num_source_rows", "num_unique_contexts", "merged_word_count", "merged_char_count"]].head(10).to_string(index=False))

    print("\nCorpus summary:")
    print(f"Number of merged documents: {len(corpus_df)}")
    print(f"Mean merged word count: {corpus_df['merged_word_count'].mean():.2f}")
    print(f"Max merged word count: {corpus_df['merged_word_count'].max()}")
    print(f"Min merged word count: {corpus_df['merged_word_count'].min()}")


if __name__ == "__main__":
    main()