# RAG Context Length

This project explores how chunk size and chunk overlap affect retrieval-augmented generation (RAG) performance. It builds chunked corpora, creates FAISS indexes, runs question-answering evaluation with an Ollama model, and summarizes the quality and latency trade-offs across configurations.

## Repository layout

- `scripts/`: data preparation, chunking, indexing, evaluation, plotting, and quick test scripts
- `data/`: source CSV files and generated datasets
- `results/`: earlier experiment outputs
- `results_v2/`: evaluation outputs and summary tables for the newer run

## Environment

This project uses Python and local model tooling:

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Generator model: `llama3.1:8b` served by Ollama at `http://localhost:11434`

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

Prepare a 200-question SQuAD subset:

```bash
python scripts/prepare_data.py
```

Build the longer merged corpus:

```bash
python scripts/prepare_long_corpus.py
```

Build chunk files and FAISS indexes for all chunk-size and overlap settings:

```bash
python scripts/build_index.py
```

Run evaluation across all configurations:

```bash
python scripts/evaluate_results.py
```

Generate figures from the summary CSV:

```bash
python scripts/plot_results.py
```

For a quick manual smoke test:

```bash
python scripts/run_rag.py
```

## Notes

- `data/chunks*` and `data/indexes*` are generated artifacts and are excluded from Git.
- `results_v2/figures/` is also ignored because plots can be regenerated from the summary CSV.
- The scripts assume Ollama is running locally with the configured model already pulled.
