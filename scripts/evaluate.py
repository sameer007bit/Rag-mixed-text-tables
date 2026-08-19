#!/usr/bin/env python3
"""Compute all metrics from results/raw/runs.jsonl (no re-running needed).

Outputs
-------
results/tables/main_results.csv        headline metrics per method (K = main_k)
results/tables/recall_at_k.csv         evidence Recall@K per method and K
results/tables/by_category.csv         answer correctness per method x category
results/tables/latency.csv             mean/p50/p95 latency per method
results/tables/storage.csv             chunks, index bytes, metadata bytes
results/tables/ablation_topk.csv       K-sensitivity: recall/answers/latency/context
results/processed/summary.json         machine-readable summary of everything
results/processed/error_analysis.csv   categorized failures at K = main_k
"""
import csv
import re
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from src.ingestion.parser import load_questions, load_documents  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

CATS = ["prose", "single_cell", "row_comparison", "aggregation", "mixed",
        "multi_table"]


def load_runs(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l]


def block_cover(gold_blocks, source_block_lists):
    got = set()
    for bl in source_block_lists:
        got.update(bl)
    return all(b in got for b in gold_blocks)


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    main_k = cfg["retrieval"]["main_k"]
    qs = {q["question_id"]: q
          for q in load_questions(ROOT / cfg["data"]["questions"])}
    docs = load_documents(ROOT / cfg["data"]["documents"])
    n_rows = {}  # table block -> row count (for partial-coverage diagnosis)
    for d in docs:
        for b in d["blocks"]:
            if b["type"] == "table":
                n_rows[b["block_id"]] = len(b["rows"])
    runs = load_runs(ROOT / cfg["results_dir"] / "raw" / "runs.jsonl")

    tables_dir = ROOT / cfg["results_dir"] / "tables"
    proc_dir = ROOT / cfg["results_dir"] / "processed"
    tables_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    by_mk = defaultdict(list)
    for r in runs:
        by_mk[(r["method"], r["k"])].append(r)
    methods = cfg["methods"]
    ks = cfg["retrieval"]["ablation_ks"]

    # ---- per (method, K) aggregates -----------------------------------------
    agg = {}
    for (m, k), rs in by_mk.items():
        rec_hits, tab_hits, ans_hits, cit_hits = [], [], [], []
        ret_lat, tot_lat, ctx = [], [], []
        cat_ans = defaultdict(list)
        for r in rs:
            q = qs[r["question_id"]]
            gold_blocks = q["gold_evidence"]
            gold_tab_blocks = [b for b in gold_blocks
                               if re.search(r"_t\d+$", b)]
            src_lists = [h["source_blocks"] for h in r["retrieved"]]
            rec = 1.0 if block_cover(gold_blocks, src_lists) else 0.0
            rec_hits.append(rec)
            if q["relevant_table_ids"]:
                tab_hits.append(1.0 if block_cover(gold_tab_blocks, src_lists)
                                else 0.0)
            ok = M.answer_correct(r["answer"], q["gold_answer"])
            ans_hits.append(1.0 if ok else 0.0)
            cit = (r["answer"] is not None
                   and block_cover(gold_blocks, [r["cited_blocks"]]))
            cit_hits.append(1.0 if cit else 0.0)
            ret_lat.append(r["retrieval_seconds"])
            tot_lat.append(r["total_seconds"])
            ctx.append(r["context_chars"])
            cat_ans[q["category"]].append(1.0 if ok else 0.0)
        agg[(m, k)] = {
            "evidence_recall": st.mean(rec_hits),
            "table_retrieval_acc": st.mean(tab_hits) if tab_hits else None,
            "answer_correct": st.mean(ans_hits),
            "citation_correct": st.mean(cit_hits),
            "retrieval_latency": M.latency_stats(ret_lat),
            "total_latency": M.latency_stats(tot_lat),
            "mean_context_chars": st.mean(ctx),
            "by_category": {c: (st.mean(v) if v else None)
                            for c, v in cat_ans.items()},
            "n": len(rs)}

    # ---- storage (from persisted index files) -------------------------------
    idx_root = ROOT / cfg["index_dir"]
    storage = {}
    for m in methods:
        if m == "separate_index":
            paths = [idx_root / m / "prose", idx_root / m / "table"]
        else:
            paths = [idx_root / m]
        ib = sum((p / "vectors.faiss").stat().st_size for p in paths)
        mb = sum((p / "metadata.json").stat().st_size for p in paths)
        nvec = sum(len(json.loads((p / "metadata.json").read_text()))
                   for p in paths)
        storage[m] = {"n_chunks": nvec, "index_bytes": ib,
                      "metadata_bytes": mb, "total_bytes": ib + mb}

    # ---- write tables --------------------------------------------------------
    with open(tables_dir / "main_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", f"recall@{main_k}", f"table_acc@{main_k}",
                    "answer_correct", "citation_correct",
                    "retrieval_mean_ms", "total_mean_ms", "n_chunks",
                    "total_storage_bytes"])
        for m in methods:
            a = agg[(m, main_k)]
            w.writerow([m, f"{a['evidence_recall']:.3f}",
                        f"{a['table_retrieval_acc']:.3f}",
                        f"{a['answer_correct']:.3f}",
                        f"{a['citation_correct']:.3f}",
                        f"{a['retrieval_latency']['mean_ms']:.2f}",
                        f"{a['total_latency']['mean_ms']:.2f}",
                        storage[m]["n_chunks"], storage[m]["total_bytes"]])

    with open(tables_dir / "recall_at_k.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + [f"recall@{k}" for k in ks])
        for m in methods:
            w.writerow([m] + [f"{agg[(m, k)]['evidence_recall']:.3f}"
                              for k in ks])

    with open(tables_dir / "by_category.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + CATS)
        for m in methods:
            bc = agg[(m, main_k)]["by_category"]
            w.writerow([m] + [f"{bc.get(c, 0.0):.3f}" for c in CATS])

    with open(tables_dir / "latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "retrieval_mean_ms", "retrieval_p50_ms",
                    "retrieval_p95_ms", "total_mean_ms", "total_p50_ms",
                    "total_p95_ms"])
        for m in methods:
            a = agg[(m, main_k)]
            rl, tl = a["retrieval_latency"], a["total_latency"]
            w.writerow([m, f"{rl['mean_ms']:.2f}", f"{rl['p50_ms']:.2f}",
                        f"{rl['p95_ms']:.2f}", f"{tl['mean_ms']:.2f}",
                        f"{tl['p50_ms']:.2f}", f"{tl['p95_ms']:.2f}"])

    with open(tables_dir / "storage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_chunks", "index_bytes", "metadata_bytes",
                    "total_bytes"])
        for m in methods:
            s = storage[m]
            w.writerow([m, s["n_chunks"], s["index_bytes"],
                        s["metadata_bytes"], s["total_bytes"]])

    with open(tables_dir / "ablation_topk.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "k", "evidence_recall", "answer_correct",
                    "retrieval_mean_ms", "mean_context_chars"])
        for m in methods:
            for k in ks:
                a = agg[(m, k)]
                w.writerow([m, k, f"{a['evidence_recall']:.3f}",
                            f"{a['answer_correct']:.3f}",
                            f"{a['retrieval_latency']['mean_ms']:.2f}",
                            f"{a['mean_context_chars']:.0f}"])

    # ---- error analysis at main K -------------------------------------------
    err_rows = []
    for m in methods:
        for r in by_mk[(m, main_k)]:
            q = qs[r["question_id"]]
            ok = M.answer_correct(r["answer"], q["gold_answer"])
            cit = (r["answer"] is not None
                   and block_cover(q["gold_evidence"], [r["cited_blocks"]]))
            if ok and cit:
                continue
            src_lists = [h["source_blocks"] for h in r["retrieved"]]
            evidence_in = block_cover(q["gold_evidence"], src_lists)
            if ok and not cit:
                cat = "citation_only_failure"
            elif not evidence_in:
                gold_tab = [b for b in q["gold_evidence"]
                            if re.search(r"_t\d+$", b)]
                if gold_tab and not block_cover(gold_tab, src_lists):
                    cat = "gold_table_not_retrieved"
                else:
                    cat = "gold_prose_not_retrieved"
            elif r["answer"] is None:
                cat = ("summary_information_loss" if m == "nl_summary"
                       else "evidence_retrieved_but_unparsed")
            else:
                if m == "row_serial" and q["category"] in (
                        "row_comparison", "aggregation", "multi_table"):
                    # any row chunk marks the table block as covered, but the
                    # computation may have run over a subset of rows
                    n_tab_chunks = sum(
                        1 for h in r["retrieved"]
                        if any(b in q["gold_evidence"]
                               for b in h["source_blocks"]))
                    need = sum(n_rows[b] for b in q["gold_evidence"]
                               if b in n_rows)
                    cat = ("partial_row_coverage"
                           if n_tab_chunks < need else "wrong_computation")
                else:
                    cat = "distractor_or_ambiguous_context"
            err_rows.append({"method": m, "question_id": q["question_id"],
                             "category": q["category"], "error_type": cat,
                             "question": q["question"],
                             "gold_answer": q["gold_answer"],
                             "predicted": r["answer"],
                             "answer_correct": ok,
                             "citation_correct": cit})
    with open(proc_dir / "error_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(err_rows[0].keys()))
        w.writeheader()
        w.writerows(err_rows)

    err_counts = defaultdict(lambda: defaultdict(int))
    for e in err_rows:
        err_counts[e["method"]][e["error_type"]] += 1

    # ---- paired exact sign test vs the best method (answers at main K) ----
    from scipy.stats import binomtest
    ans_by = {}
    for m in methods:
        ans_by[m] = {r["question_id"]:
                     M.answer_correct(r["answer"],
                                      qs[r["question_id"]]["gold_answer"])
                     for r in by_mk[(m, main_k)]}
    ref = "separate_index"
    with open(tables_dir / "significance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method_a", "method_b", "a_only_correct",
                    "b_only_correct", "exact_sign_test_p"])
        for m in methods:
            if m == ref:
                continue
            a_only = sum(1 for q in ans_by[ref]
                         if ans_by[ref][q] and not ans_by[m][q])
            b_only = sum(1 for q in ans_by[ref]
                         if ans_by[m][q] and not ans_by[ref][q])
            n = a_only + b_only
            pval = binomtest(a_only, n, 0.5).pvalue if n > 0 else 1.0
            w.writerow([ref, m, a_only, b_only, f"{pval:.4f}"])

    summary = {"main_k": main_k,
               "per_method_k": {f"{m}|{k}": agg[(m, k)] for m in methods
                                for k in ks},
               "storage": storage,
               "error_counts": {m: dict(v) for m, v in err_counts.items()}}
    (proc_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("== headline (K=%d) ==" % main_k)
    for m in methods:
        a = agg[(m, main_k)]
        print(f"{m:16s} recall={a['evidence_recall']:.3f} "
              f"tab={a['table_retrieval_acc']:.3f} "
              f"ans={a['answer_correct']:.3f} cit={a['citation_correct']:.3f} "
              f"lat={a['total_latency']['mean_ms']:.2f}ms "
              f"chunks={storage[m]['n_chunks']}")
    print("error rows:", len(err_rows))


if __name__ == "__main__":
    main()
