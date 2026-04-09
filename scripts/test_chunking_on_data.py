import pandas as pd
from chunking import build_chunk_records

df = pd.read_csv("data/squad_200.csv")

row = df.iloc[0]

doc_id = row["id"]
title = row["title"]
context = row["context"]

for chunk_size in [128, 256, 512]:
    for overlap in [0, 10, 20]:
        records = build_chunk_records(
            doc_id=doc_id,
            title=title,
            context=context,
            chunk_size=chunk_size,
            overlap_percent=overlap
        )

        print("=" * 80)
        print(f"chunk_size={chunk_size}, overlap={overlap}%")
        print(f"num_chunks={len(records)}")

        for r in records[:2]:
            print(f"\nchunk_id: {r['chunk_id']}")
            print(f"chunk_index: {r['chunk_index']}")
            print(f"chunk_text: {r['chunk_text'][:300]}")