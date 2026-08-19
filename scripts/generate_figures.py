#!/usr/bin/env python3
"""Generate all report figures from results/ (never from hand-typed numbers)."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
LABELS = {"raw_text": "Raw text", "row_serial": "Row serial.",
          "markdown": "Markdown", "nl_summary": "NL summary",
          "separate_index": "Sep. index"}
COLORS = {"raw_text": "#4C72B0", "row_serial": "#DD8452",
          "markdown": "#55A868", "nl_summary": "#C44E52",
          "separate_index": "#8172B3"}
CATS = ["prose", "single_cell", "row_comparison", "aggregation", "mixed",
        "multi_table"]
CAT_LABELS = ["Prose", "Single cell", "Row comp.", "Aggreg.", "Mixed",
              "Multi-table"]

plt.rcParams.update({"font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 200,
                     "savefig.bbox": "tight"})


def read_csv(name):
    with open(ROOT / "results" / "tables" / name) as f:
        return list(csv.DictReader(f))


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    methods = cfg["methods"]
    main_k = cfg["retrieval"]["main_k"]
    FIG.mkdir(exist_ok=True)

    # 1) answer correctness by method ---------------------------------------
    rows = read_csv("main_results.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    vals = [float(r["answer_correct"]) for r in rows]
    bars = ax.bar([LABELS[r["method"]] for r in rows], vals,
                  color=[COLORS[r["method"]] for r in rows])
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_ylabel("Answer correctness")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Overall answer correctness (K={main_k})")
    fig.savefig(FIG / "fig1_answer_correctness.png")
    plt.close(fig)

    # 2) evidence Recall@K ----------------------------------------------------
    rk = read_csv("recall_at_k.csv")
    ks = [int(c.split("@")[1]) for c in rk[0] if c.startswith("recall@")]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for r in rk:
        ax.plot(ks, [float(r[f"recall@{k}"]) for k in ks], marker="o",
                label=LABELS[r["method"]], color=COLORS[r["method"]])
    ax.set_xlabel("K (retrieval depth)")
    ax.set_ylabel("Evidence Recall@K (full coverage)")
    ax.set_xticks(ks)
    ax.set_ylim(0.3, 1.02)
    ax.legend(fontsize=8)
    ax.set_title("Evidence Recall@K by representation")
    fig.savefig(FIG / "fig2_recall_at_k.png")
    plt.close(fig)

    # 3) answer correctness by question category ------------------------------
    bc = read_csv("by_category.csv")
    x = np.arange(len(CATS))
    w = 0.16
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, r in enumerate(bc):
        ax.bar(x + (i - 2) * w, [float(r[c]) for c in CATS], w,
               label=LABELS[r["method"]], color=COLORS[r["method"]])
    ax.set_xticks(x)
    ax.set_xticklabels(CAT_LABELS)
    ax.set_ylabel("Answer correctness")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, ncol=5, loc="upper center")
    ax.set_title(f"Answer correctness by question category (K={main_k})")
    fig.savefig(FIG / "fig3_by_category.png")
    plt.close(fig)

    # 4) latency ---------------------------------------------------------------
    lat = read_csv("latency.csv")
    x = np.arange(len(lat))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.bar(x - 0.2, [float(r["retrieval_mean_ms"]) for r in lat], 0.4,
           label="Retrieval (mean)", color="#4C72B0")
    ax.bar(x + 0.2, [float(r["total_mean_ms"]) for r in lat], 0.4,
           label="End-to-end (mean)", color="#DD8452")
    ax.errorbar(x + 0.2, [float(r["total_mean_ms"]) for r in lat],
                yerr=[[0] * len(lat),
                      [float(r["total_p95_ms"]) - float(r["total_mean_ms"])
                       for r in lat]],
                fmt="none", ecolor="k", capsize=3,
                label="whisker: p95 (end-to-end)")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[r["method"]] for r in lat])
    ax.set_ylabel("Latency per question (ms)")
    ax.legend(fontsize=8)
    ax.set_title(f"Per-question latency (K={main_k})")
    fig.savefig(FIG / "fig4_latency.png")
    plt.close(fig)

    # 5) storage ---------------------------------------------------------------
    stg = read_csv("storage.csv")
    x = np.arange(len(stg))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    a1.bar(x, [int(r["n_chunks"]) for r in stg],
           color=[COLORS[r["method"]] for r in stg])
    a1.set_xticks(x)
    a1.set_xticklabels([LABELS[r["method"]] for r in stg], rotation=20)
    a1.set_ylabel("Indexed chunks (vectors)")
    a1.set_title("Index cardinality")
    a2.bar(x - 0.2, [int(r["index_bytes"]) / 1024 for r in stg], 0.4,
           label="FAISS index")
    a2.bar(x + 0.2, [int(r["metadata_bytes"]) / 1024 for r in stg], 0.4,
           label="Metadata")
    a2.set_xticks(x)
    a2.set_xticklabels([LABELS[r["method"]] for r in stg], rotation=20)
    a2.set_ylabel("Storage (KiB)")
    a2.legend(fontsize=8)
    a2.set_title("Storage footprint")
    fig.savefig(FIG / "fig5_storage.png")
    plt.close(fig)

    # 6) ablation: retrieval depth vs answer quality vs context size ----------
    ab = read_csv("ablation_topk.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for m in methods:
        rs = [r for r in ab if r["method"] == m]
        kk = [int(r["k"]) for r in rs]
        a1.plot(kk, [float(r["answer_correct"]) for r in rs], marker="o",
                label=LABELS[m], color=COLORS[m])
        a2.plot(kk, [float(r["mean_context_chars"]) for r in rs], marker="s",
                label=LABELS[m], color=COLORS[m])
    a1.set_xlabel("K")
    a1.set_ylabel("Answer correctness")
    a1.set_xticks(kk)
    a1.set_title("Answer quality vs retrieval depth")
    a2.set_xlabel("K")
    a2.set_ylabel("Mean context size (chars)")
    a2.set_xticks(kk)
    a2.set_title("Context cost vs retrieval depth")
    a1.legend(fontsize=7)
    fig.savefig(FIG / "fig6_ablation_topk.png")
    plt.close(fig)

    print("figures written:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
