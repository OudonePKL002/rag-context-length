from datasets import load_dataset
import pandas as pd
import os
import random

OUTPUT_PATH = "data/squad_200_diverse.csv"
SEED = 42
MAX_ROWS = 200
MAX_PER_TITLE = 5  # จำกัดจำนวนต่อ title เพื่อให้กระจายหลายบทความ


def main():
    random.seed(SEED)

    dataset = load_dataset("squad", split="validation")
    rows = []

    for item in dataset:
        rows.append({
            "id": item["id"],
            "title": item["title"],
            "context": item["context"],
            "question": item["question"],
            "answer": item["answers"]["text"][0] if item["answers"]["text"] else ""
        })

    df = pd.DataFrame(rows)

    # สุ่มก่อน
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # จำกัดจำนวนต่อ title
    selected_rows = []
    title_counts = {}

    for _, row in df.iterrows():
        title = row["title"]
        current = title_counts.get(title, 0)

        if current < MAX_PER_TITLE:
            selected_rows.append(row)
            title_counts[title] = current + 1

        if len(selected_rows) >= MAX_ROWS:
            break

    out_df = pd.DataFrame(selected_rows)

    os.makedirs("data", exist_ok=True)
    out_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved: {OUTPUT_PATH}")
    print(f"Rows: {len(out_df)}")
    print(f"Unique titles: {out_df['title'].nunique()}")
    print("\nTop title counts:")
    print(out_df['title'].value_counts().head(20).to_string())


if __name__ == "__main__":
    main()