# FINAL VERIFICATION — CSE505 Project 12

Verified on: 2026-08-18, Ubuntu 24 container, Python 3.12.3, CPU only.

## Commands executed (in order)

```bash
pip install -r requirements.txt
python3 scripts/prepare_data.py        # dataset + 90-question benchmark
python3 scripts/build_indexes.py       # shared LSA embedder + 6 FAISS indexes
python3 scripts/run_experiments.py     # 1,800 runs (5 methods x 4 K x 90 q)
python3 scripts/evaluate.py            # all metric tables + errors + sign tests
python3 scripts/generate_figures.py    # 6 figures
python3 -m pytest tests/ -q            # unit tests
cd report/source && latexmk -pdf report.tex   # final report
```

## Test results

`25 passed` — covering document parsing, table extraction, all five
representation builders (including exact round-trip of table content through
raw/Markdown/row-serial chunks and aggregate coverage of summaries),
chunk provenance, embedding normalization, single-index and quota-fusion
retrieval, the deterministic reader on every operation type (including the
deliberate partial-row and summary-loss failure behaviors), question loading,
and every metric function.

## Experiment completion status

- All 1,800 runs completed; `results/raw/runs.jsonl` holds full provenance.
- All result tables generated in `results/tables/` (7 CSVs).
- Error analysis generated: `results/processed/error_analysis.csv`
  (60 failing method×question pairs at K=5, auto-categorized).
- All 6 figures generated in `figures/`.
- **Every number in the report, README, and presentation outline was taken
  from these generated files. Nothing was hand-invented.** Latency numbers
  are wall-clock measurements from this machine and will vary slightly
  elsewhere; all other numbers are deterministic.

## Clean-checkout reproduction test

The repository was copied to a fresh directory **with `data/`, `results/`,
`figures/`, and `experiments/indexes/` deleted**, then `python3 run_all.py
--with-tests` was executed. All 25 tests passed and the regenerated
`main_results.csv`, `recall_at_k.csv`, `by_category.csv`, `storage.csv`,
`ablation_topk.csv`, and `significance.csv` were **byte-identical** to the
shipped ones after excluding the latency (ms) columns.

## Report generation status

- `report/report.pdf` compiles with `latexmk -pdf` from
  `report/source/report.tex` + `references.bib`: **0 LaTeX errors,
  0 undefined citations, 0 undefined references**, 4 pages (within the 4–5
  page recommendation, excluding nothing — references fit inside page 4).
- All 4 embedded figures exist in `report/source/figures/`.
- All 19 bibliography entries are real, well-known publications/software;
  entries were written from standard bibliographic knowledge of these
  papers (venue + year); no DOIs/URLs were fabricated. Please spot-check
  them once against DBLP/Google Scholar before submission, as with any
  bibliography.

## Secrets / hygiene checks

- No API keys anywhere; `.env.example` contains placeholders only; grep for
  `key`/`secret`/`token` returns only the placeholder file and config docs.
- No `__pycache__`, `.pytest_cache`, LaTeX aux files, or virtual
  environments in the ZIP.
- `experiments/indexes/` (regenerable FAISS binaries, ~0.4 MB) IS included
  so the storage numbers can be inspected without running anything; delete
  it freely — `run_all.py` rebuilds it.

## Known limitations (also in report §Limitations)

Small synthetic corpus; LSA embedder; deterministic oracle-parsed reader
(LLM reader is stubbed and config-selectable but requires the user's own
API key and was NOT used for any reported number); templated questions;
latency measured at toy index sizes.

## What YOU still need to do manually

1. **Report author block** — replace `[Student Name 1..3]` /
   `[Student ID 1..3]` in `report/source/report.tex` (delete unused author
   slots if your group is smaller), then recompile:
   `cd report/source && latexmk -pdf report.tex && cp report.pdf ..`
2. **GitHub link** — push this repository to GitHub and replace the
   placeholder URL in the abstract of `report.tex` (search for
   `YOUR-USERNAME`); recompile.
3. **Record the video presentation** yourself using
   `CSE505_Project12_Presentation.pptx` (11 slides, speaker notes with
   timings included) and `presentation_outline.md`; replace the two
   placeholders (name/ID on slide 1, GitHub URL on slide 11) first, then
   upload the video to the course YouTube playlist.
4. Submit `report/report.pdf` via Google Classroom.
5. Optional: spot-check the bibliography entries as noted above.
