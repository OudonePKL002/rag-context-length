import os
import pandas as pd
import matplotlib.pyplot as plt

INPUT_CSV = "results_v2/summary_all_configs_v2.csv"
OUTPUT_DIR = "results_v2/figures"


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(INPUT_CSV)
    df = df.sort_values(["chunk_size", "overlap"]).reset_index(drop=True)
    return df


def plot_f1_vs_chunk_size(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))

    for overlap in sorted(df["overlap"].unique()):
        subset = df[df["overlap"] == overlap].sort_values("chunk_size")
        plt.plot(
            subset["chunk_size"],
            subset["mean_f1"],
            marker="o",
            label=f"Overlap {overlap}%"
        )

    plt.xlabel("Chunk Size")
    plt.ylabel("Mean F1")
    plt.title("Mean F1 vs Chunk Size")
    plt.xticks(sorted(df["chunk_size"].unique()))
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "figure_f1_vs_chunk_size.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_latency_vs_chunk_size(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))

    for overlap in sorted(df["overlap"].unique()):
        subset = df[df["overlap"] == overlap].sort_values("chunk_size")
        plt.plot(
            subset["chunk_size"],
            subset["mean_latency_sec"],
            marker="o",
            label=f"Overlap {overlap}%"
        )

    plt.xlabel("Chunk Size")
    plt.ylabel("Mean Latency (s)")
    plt.title("Latency vs Chunk Size")
    plt.xticks(sorted(df["chunk_size"].unique()))
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "figure_latency_vs_chunk_size.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_tokens_vs_chunk_size(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))

    for overlap in sorted(df["overlap"].unique()):
        subset = df[df["overlap"] == overlap].sort_values("chunk_size")
        plt.plot(
            subset["chunk_size"],
            subset["mean_total_tokens_rough"],
            marker="o",
            label=f"Overlap {overlap}%"
        )

    plt.xlabel("Chunk Size")
    plt.ylabel("Mean Total Tokens")
    plt.title("Token Usage vs Chunk Size")
    plt.xticks(sorted(df["chunk_size"].unique()))
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "figure_tokens_vs_chunk_size.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_f1_vs_latency(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))

    for _, row in df.iterrows():
        plt.scatter(row["mean_latency_sec"], row["mean_f1"])
        label = f"{int(row['chunk_size'])}/{int(row['overlap'])}"
        plt.annotate(
            label,
            (row["mean_latency_sec"], row["mean_f1"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9
        )

    plt.xlabel("Mean Latency (s)")
    plt.ylabel("Mean F1")
    plt.title("Quality-Efficiency Trade-off")
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "figure_f1_vs_latency.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    ensure_output_dir()
    df = load_data()

    print("Loaded data:")
    print(df.to_string(index=False))

    plot_f1_vs_chunk_size(df)
    plot_latency_vs_chunk_size(df)
    plot_tokens_vs_chunk_size(df)
    plot_f1_vs_latency(df)

    print("\nAll figures created successfully.")


if __name__ == "__main__":
    main()