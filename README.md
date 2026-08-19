# CSE505 Project 12 — RAG over Mixed Text and Tables



## Research question

> How do different representations of tables affect evidence retrieval,
> table-retrieval accuracy, answer correctness, citation correctness, latency,
> and storage cost in a RAG system over documents that contain both prose and
> tables?

## Project objective

Documents in the wild mix prose and tables, and a RAG system must decide *how
tables enter the vector index*. This project performs a controlled comparison
of five table representation/indexing strategies under identical documents,
questions, embedder, retrieval depth, reader, and evaluation, so that measured
differences are attributable to the representation alone.

## Methods compared

| Method | Idea | Chunks per table |
|---|---|---|
| A `raw_text` | table flattened to plain extracted text | 1 |
| B `row_serial` | one natural-language sentence per row | 1 per row |
| C `markdown` | GitHub-style Markdown table | 1 |
| D `nl_summary` | lossy natural-language summary (entities + min/max/avg/total per numeric column) | 1 |
| E `separate_index` | separate prose and table (Markdown) FAISS indexes with **balanced quota fusion** (⌈K/2⌉ prose + ⌊K/2⌋ table slots) | 1 |

Prose is chunked identically (one chunk per paragraph) in all methods.

## Architecture

```
documents.json ── ingestion ─▶ blocks (prose / table)
        │
        ├─ representations (A–E)  ─▶ chunks with provenance (source_blocks)
        ├─ LSA embedder (TF-IDF + truncated SVD, 167-d, fitted ONCE on the
        │                union of all methods' chunk texts)
        ├─ FAISS IndexFlatIP + JSON metadata layer  (per method)
        ├─ retrieval (top-K; quota fusion for method E)
        ├─ deterministic extractive reader (answers ONLY from retrieved text)
        └─ evaluation: Recall@K, table acc, answer/citation correctness,
                       latency (mean/p50/p95), storage, ablation, errors
```

## Dataset

A fully **synthetic, deterministically generated** corpus (RNG seed 505):
12 documents across 4 domains (energy reports, product catalogs, university
enrollment, health networks), 34 prose paragraphs, 18 tables, 80 table rows.
All entities are fictional, so there are no licensing or privacy concerns and
gold answers can be verified programmatically. The benchmark contains **90
questions**, 15 in each of the six categories required by the assignment:
prose-only, single-cell lookup, row comparison, aggregation, mixed
prose+table evidence, and multi-table. Every question carries a gold answer
(computed from the source tables), gold evidence block ids, relevant table
ids, and a machine-readable logical form used by the deterministic reader.

Regenerate everything with `python3 scripts/prepare_data.py` — the output is
bit-for-bit identical on every machine.

## Setup

Requirements: Python ≥ 3.10, ~200 MB disk, no GPU, no internet after
installing packages, no API keys.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Optional LLM reader: copy `.env.example` to `.env`, fill in your own key, and
set `generation.backend: llm` in `config.yaml`. **All shipped results use the
deterministic reader and require no key.** There is no database server to set
up: the vector store is FAISS with a documented JSON metadata layer, written
to `experiments/indexes/`.

## Reproduce everything

```bash
python3 run_all.py --with-tests   # tests run after the pipeline (they need the generated data)
```

or step by step:

```bash
python3 scripts/prepare_data.py      # dataset + questions (deterministic)
python3 scripts/build_indexes.py     # fit embedder, build 6 FAISS indexes
python3 scripts/run_experiments.py   # 5 methods x K∈{1,3,5,10} x 90 questions
python3 scripts/evaluate.py          # all metrics + error analysis + sig. test
python3 scripts/generate_figures.py  # 6 report figures
python3 -m pytest tests/ -q          # 25 unit tests
```

## Expected outputs

- `results/tables/` — `main_results.csv`, `recall_at_k.csv`,
  `by_category.csv`, `latency.csv`, `storage.csv`, `ablation_topk.csv`,
  `significance.csv`
- `results/raw/runs.jsonl` — 1,800 per-question run records (full provenance)
- `results/processed/` — `summary.json`, `error_analysis.csv`
- `figures/fig1…fig6*.png`
- `report/report.pdf` — compiled IEEE-style report
  (`cd report/source && latexmk -pdf report.tex`)

Headline result (K = 5, deterministic reader): separate prose/table indexes
with quota fusion achieve 0.989 answer correctness vs 0.878 for whole-table
text/Markdown chunks and 0.678 for summary-only indexing; exact paired sign
tests vs every baseline give p < 0.05. Latency differences are negligible
(~1 ms/question); row serialization costs ~2.1× the storage of whole-table
chunking. Your machine's latency numbers will differ slightly; every other
number reproduces exactly.

## Metric definitions

- **Evidence Recall@K** — strict full coverage: 1 iff *every* gold evidence
  block appears in the provenance of the top-K chunks.
- **Table-retrieval accuracy@K** — all gold tables covered in top-K (only
  table-dependent questions).
- **Answer correctness** — numeric with relative tolerance 1e-6, else
  case-insensitive string match; unanswered counts as wrong.
- **Citation correctness** — answer given *and* every gold evidence block
  covered by the chunks the reader actually cited.
- **Latency** — wall clock per question; mean/p50/p95.
- **Storage** — FAISS index bytes + metadata bytes + chunk counts.

## Limitations

- Small synthetic corpus (12 docs / 90 questions): absolute scores are
  optimistic; the *relative* comparison is the contribution.
- LSA embeddings and a deterministic, oracle-parsed reader isolate
  representation effects but do not measure LLM generation errors.
- Templated questions; no linguistic paraphrase variance.
See the report's Limitations section for the full discussion.

## Citation

If you build on this project, please cite the report:
*"RAG over Mixed Text and Tables: A Controlled Comparison of Five Table
Representation Strategies," CSE505 Database Systems term project, East West
University, Summer 2026.* Software used: FAISS, scikit-learn, NumPy, SciPy,
Matplotlib, PyYAML, pytest (see `report/source/references.bib` for full
citations).
