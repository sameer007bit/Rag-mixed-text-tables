# Presentation Outline — CSE505 Project 12 (≈ 10 slides, ~10–12 minutes)

Per the course guidelines, the presentation emphasizes the research question,
experimental design, key results, error analysis, and limitations — not a UI
demo. Suggested speaking times sum to ~11 minutes; trim slides 4 and 9 if you
need a shorter video.

---

## Slide 1 — Title (30 s)
- **Title:** RAG over Mixed Text and Tables: A Controlled Comparison of Five
  Table Representation Strategies
- Project 12 · CSE505 Database Systems · Summer 2026 · your name(s) + ID(s)
- **Say:** One sentence: "Real documents mix prose and tables; we ask how the
  tables should be put into a vector index so that RAG answers reliably."

## Slide 2 — Problem & research question (60 s)
- Bullets: RAG indexes *text* chunks; tables are structured — flattening
  loses structure, summarizing loses cells, splitting rows loses context.
- RQ: *How do different table representations affect evidence recall,
  table-retrieval accuracy, answer correctness, citation correctness,
  latency, and storage?*
- **Say:** Emphasize this is a database physical-design question: same
  logical content, different index organizations.

## Slide 3 — The five methods (75 s)
- Show the 5-row methods table from README (raw text / row serialization /
  Markdown / NL summary / separate indexes with quota fusion).
- **Say:** Prose chunking, embedder, retrieval depth, reader, and evaluation
  are identical everywhere — only the table representation changes. Explain
  quota fusion in one sentence: half the top-K slots are reserved for tables.

## Slide 4 — Dataset & benchmark (60 s)
- 12 synthetic documents, 4 domains, 18 tables, 80 rows; RNG seed 505 →
  bit-for-bit reproducible; gold answers computed programmatically.
- 90 questions, 15 per category: prose / single-cell / row comparison /
  aggregation / mixed / multi-table.
- **Say:** Why synthetic: verifiable gold evidence + answers, no licensing
  issues, runs on any laptop. Acknowledge the trade-off (smaller scale).

## Slide 5 — Pipeline & controlled variables (60 s)
- Architecture diagram (draw from the README ASCII diagram): parse →
  represent → LSA embed (shared, fitted once) → FAISS + metadata → retrieve
  top-K → deterministic extractive reader → metrics.
- **Say:** The reader answers *only* from retrieved chunk text; an oracle
  question parser removes LLM variance so differences are attributable to
  representation + retrieval.

## Slide 6 — Headline results (90 s) — show **fig1** + main results table
- Answer correctness @K=5: separate index 0.989 > row serial 0.911 >
  raw/Markdown 0.878 > summary 0.678; paired exact sign tests p < 0.05 for
  all pairs vs separate index.
- Recall@5: 0.989 / 0.967 / 0.878 / 0.944.
- **Say:** Two headline findings: (1) formatting (raw vs Markdown) changed
  *nothing* under a lexical-semantic embedder — the two methods are
  identical to three decimals; (2) *where* tables live in the index matters
  far more than *how* they are formatted.

## Slide 7 — Results by question category (90 s) — show **fig3**
- Mixed-evidence questions are the differentiator: 0.400 (whole-table) vs
  0.933 (row serial, separate index).
- Summaries: 0.400 on cell lookup but 1.000 on aggregation (pre-computed
  totals/averages!), showing a representation–workload interaction.
- **Say:** Prose chunks lexically crowd out table chunks for entity+value
  questions; reserving table slots or serializing rows fixes it.

## Slide 8 — Ablation: retrieval depth K (75 s) — show **fig6**
- K ∈ {1,3,5,10}: row serialization needs depth (0.356 → 1.000); quota
  fusion *hurts* at K=3 (recall 0.756 < 0.811) but wins at K=5; summaries
  plateau at 0.700 no matter how deep — an information ceiling, not a
  retrieval problem. Context size grows ~linearly with K.
- **Say:** More retrieval cannot repair a lossy representation.

## Slide 9 — Efficiency & storage (45 s) — show **fig5** (+ latency row)
- Latency ≈ 1 ms/question for every method (exact FAISS search, 52–114
  vectors) — not a differentiator at this scale.
- Storage: row serialization 114 chunks / ~112 KB ≈ 2.1× whole-table
  methods; summaries add ~15% metadata.
- **Say:** The accuracy winner (separate index) is also storage-neutral.

## Slide 10 — Error analysis (75 s)
- Show 2–3 rows from `results/processed/error_analysis.csv`:
  - `gold_table_not_retrieved` (11× raw text): prose *about* prices outranks
    the table *containing* prices.
  - `partial_row_coverage` (5× row serial): aggregation over 3 of 5 retrieved
    rows → wrong mean.
  - `summary_information_loss` (24×): the cell simply is not in the index.
- **Say:** Each failure mode maps to a design lever: fusion policy, per-row
  vs per-table granularity, lossy vs lossless representation.

## Slide 11 — Limitations & conclusion (60 s)
- Limitations: small synthetic corpus; LSA embedder; oracle-parsed
  deterministic reader; templated questions; absolute numbers optimistic —
  relative ordering is the contribution.
- Conclusion: for mixed documents, index tables *separately* (or per-row)
  and guarantee them slots in the context; representation format matters
  less than index organization; summaries only for aggregate workloads.
- **Say:** Close with the one-sentence answer to the RQ and the GitHub link.

---

### Recording tips
- Figures to have open: fig1, fig3, fig5, fig6 (all in `figures/`).
- Every number above comes from `results/tables/` — read them from the CSVs
  while recording so nothing is misquoted.
- If multiple group members present, natural split: slides 1–5 / 6–8 / 9–11.
