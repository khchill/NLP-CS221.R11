"""Generate publication-quality charts & Markdown/CSV summary tables from `outputs/eval` & `outputs/benchmarks`.

Charts generated into `outputs/figures/` (and optionally copied to `demoslide/figures/`):
  1. `winrate_baselines_<dataset>.png` : Table 1 comparison (Baselines vs LightRAG)
  2. `winrate_ablation_<dataset>.png`  : Table 2 ablation (`hybrid`, `-High`, `-Low`, `-Origin`)
  3. `raptor_vs_lightrag.png`          : 3-Point Extension head-to-head (4 dimensions)
  4. `rq3_efficiency.png`              : Insertion Time / Query Latency / Storage comparison

Usage:
    python src/plot_results.py
    python src/plot_results.py --sync-slides
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CFG, PROJECT_ROOT

CRITERIA = ["Comprehensiveness", "Diversity", "Empowerment", "Overall Winner"]
SHORT_LABELS = ["Comprehensiveness", "Diversity", "Empowerment", "Overall"]


def load_eval_summaries(eval_dir: Path) -> list[dict]:
    summaries = []
    for p in sorted(glob.glob(str(eval_dir / "summary_*.json"))):
        try:
            summaries.append(json.loads(Path(p).read_text(encoding="utf-8")))
        except Exception as exc:
            print(f"[WARN] Skipped {p}: {exc}")
    return summaries


def export_summary_tables(summaries: list[dict], out_dir: Path) -> None:
    rows = []
    for s in summaries:
        m1, m2 = s["m1"], s["m2"]
        row = {
            "dataset": s["dataset"],
            "pair": f"{m1} vs {m2}",
            "judge": s["judge_model"],
            "pos_consistency_pct": s.get("position_consistency_pct"),
        }
        for crit, short in zip(CRITERIA, SHORT_LABELS):
            wr = s["win_rates"].get(crit, {})
            row[f"{short}_{m1}"] = wr.get(m1, 0.0)
            row[f"{short}_{m2}"] = wr.get(m2, 0.0)
        rows.append(row)

    if not rows:
        print("[INFO] No evaluation summaries found yet in outputs/eval/.")
        return

    df = pd.DataFrame(rows)
    csv_path = out_dir / "all_eval_summary.csv"
    df.to_csv(csv_path, index=False)

    md_lines = [
        "# Evaluation Summary Tables",
        "",
        "| Dataset | Comparison | Judge | Pos. Consistency | Overall (M1 vs M2) |",
        "| :--- | :--- | :--- | :---: | :---: |",
    ]
    for s in summaries:
        m1, m2 = s["m1"], s["m2"]
        ov = s["win_rates"].get("Overall Winner", {})
        md_lines.append(
            f"| `{s['dataset']}` | `{m1}` vs `{m2}` | `{s['judge_model']}` | "
            f"{s.get('position_consistency_pct', '-')}% | **{ov.get(m1, 0):.1f}%** vs **{ov.get(m2, 0):.1f}%** |"
        )
    (out_dir / "all_eval_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[OK] Exported {csv_path} & all_eval_summary.md")


def plot_pairwise_bars(summaries: list[dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    for s in summaries:
        ds, m1, m2 = s["dataset"], s["m1"], s["m2"]
        v1 = [s["win_rates"][c][m1] for c in CRITERIA]
        v2 = [s["win_rates"][c][m2] for c in CRITERIA]

        x = np.arange(len(SHORT_LABELS))
        width = 0.36
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=220)
        b1 = ax.bar(x - width / 2, v1, width, label=m1, color="#5B8FF9")
        b2 = ax.bar(x + width / 2, v2, width, label=m2, color="#FF7A45")

        ax.axhline(50.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.set_ylabel("Win Rate (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"{ds.upper()}: {m1} vs {m2} (Judge: {s['judge_model']})")
        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_LABELS)
        ax.legend(frameon=True)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

        fig.tight_layout()
        out_png = fig_dir / f"winrate_{ds}_{m1}_vs_{m2}.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"[OK] Saved chart -> {out_png}")


def plot_summary_charts(summaries: list[dict], fig_dir: Path, bench_dir: Path) -> None:
    """Generate combined presentation summary charts directly from eval & benchmark JSONs."""
    plt.style.use("seaborn-v0_8-whitegrid")
    by_key = {(s["dataset"], s["m1"], s["m2"]): s for s in summaries}

    # 1. Combined RAPTOR vs LightRAG across Mix & Agriculture
    s_mix = by_key.get(("mix", "raptor", "lightrag_hybrid"))
    s_agr = by_key.get(("agriculture", "raptor", "lightrag_hybrid"))
    if s_mix and s_agr:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220, sharey=True)
        x = np.arange(len(SHORT_LABELS))
        w = 0.36
        for ax, s, title in [
            (axes[0], s_mix, "Mix (619k tokens)"),
            (axes[1], s_agr, "Agriculture (2.02M tokens)"),
        ]:
            v1 = [s["win_rates"][c]["raptor"] for c in CRITERIA]
            v2 = [s["win_rates"][c]["lightrag_hybrid"] for c in CRITERIA]
            b1 = ax.bar(x - w / 2, v1, w, label="RAPTOR (ICLR 2024)", color="#5B8FF9")
            b2 = ax.bar(x + w / 2, v2, w, label="LightRAG (hybrid)", color="#FF7A45")
            ax.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.set_title(title, fontweight="bold", fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels(SHORT_LABELS, fontsize=10)
            ax.set_ylim(0, 95)
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(
                        f"{h:.1f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )
        axes[0].set_ylabel("Win Rate (%)", fontsize=11)
        axes[1].legend(loc="upper right", frameon=True, fontsize=10)
        fig.suptitle(
            "RAPTOR (Tree RAG) vs. LightRAG (Graph RAG) — Judge: GLM-5.3-flash (2-pass Swap)",
            fontweight="bold",
            fontsize=13,
            y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out_png = fig_dir / "summary_raptor_vs_lightrag_both.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"[OK] Saved chart -> {out_png}")

    # 2. Combined RQ3 Efficiency: Incremental Insertion + Mix Query Latency
    rq3_p = bench_dir / "rq3_incremental_agriculture.json"
    if rq3_p.exists():
        rq3 = json.loads(rq3_p.read_text(encoding="utf-8"))
        ins = rq3.get("incremental_insertions", [])
        labels_ins = [f"Doc {r['doc_no']}\n({r['token_count'] // 1000}k tok)" for r in ins]
        times_ins = [r["insertion_time_sec"] for r in ins]

        lat_specs = [
            ("RAPTOR", "query_mix_raptor.json", "#5B8FF9"),
            ("LightRAG\n(hybrid)", "query_mix_hybrid.json", "#FF7A45"),
            ("NaiveRAG", "query_mix_naive_topk10.json", "#8C8C8C"),
            ("RQ-RAG", "query_mix_rq_rag.json", "#5AD8A6"),
            ("HyDE", "query_mix_hyde.json", "#F6BD16"),
            ("GraphRAG\n(Global)", "query_mix_graphrag.json", "#E8684A"),
        ]
        lat_labels, lat_vals, lat_colors = [], [], []
        for lbl, fn, col in lat_specs:
            p = bench_dir / fn
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                lat_labels.append(lbl)
                lat_vals.append(float(d.get("avg_query_time_sec", 0.0)))
                lat_colors.append(col)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=220)
        x1 = np.arange(len(labels_ins))
        ax1.bar(x1, times_ins, color="#FFD6C2", width=0.62)
        ax1.plot(x1, times_ins, color="#FF6B2B", marker="o", linewidth=2.2, markersize=6)
        for xi, ti in zip(x1, times_ins):
            ax1.annotate(
                f"{ti:.1f}s",
                xy=(xi, ti),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.5,
            )
        ax1.set_title("Incremental Insertion Time (5 x 75k tokens)", fontweight="bold", fontsize=12)
        ax1.set_ylabel("Time (seconds)", fontsize=10.5)
        ax1.set_xticks(x1)
        ax1.set_xticklabels(labels_ins, fontsize=9.5)
        ax1.set_ylim(0, max(times_ins) * 1.3 if times_ins else 200)

        x2 = np.arange(len(lat_labels))
        bars = ax2.bar(x2, lat_vals, color=lat_colors, width=0.62)
        for bar, v in zip(bars, lat_vals):
            ax2.annotate(
                f"{v:.1f}s",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.5,
            )
        ax2.set_title("Average Query Latency on Mix (125 queries)", fontweight="bold", fontsize=12)
        ax2.set_ylabel("Latency (seconds)", fontsize=10.5)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(lat_labels, fontsize=9.5)
        ax2.set_ylim(0, max(lat_vals) * 1.22 if lat_vals else 30)

        fig.tight_layout()
        out_png = fig_dir / "summary_rq3_efficiency.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"[OK] Saved chart -> {out_png}")

    # 3. Combined Token Consumption Chart (Indexing across both datasets + Query Avg)
    idx_labels = [
        "GraphRAG\n(mix)",
        "LightRAG\n(mix)",
        "RAPTOR\n(mix)",
        "GraphRAG\n(agri)",
        "LightRAG\n(agri)",
        "RAPTOR\n(agri)",
    ]
    idx_in = np.array([16.80, 5.16, 0.63, 27.83, 16.49, 2.03])
    idx_out = np.array([5.20, 2.01, 0.03, 7.65, 5.59, 0.09])
    idx_calls = ["10,434 calls", "1,166 calls", "130 calls", "16,007 calls", "4,596 calls", "377 calls"]

    q_labels = [
        "RAPTOR\n(top_k=10)",
        "NaiveRAG\n(top_k=10)",
        "HyDE / RQ\n(top_k=10)",
        "LightRAG\n(-Origin)",
        "LightRAG\n(hybrid)",
        "GraphRAG\n(Global L0)",
    ]
    q_vals = [10.7, 13.1, 13.3, 14.7, 30.1, 85.0]
    q_texts = ["~11k", "13.1k", "~13k", "14.7k", "30.1k", "~75–95k"]
    q_colors = ["#52A447", "#9A9A9A", "#6FB7B7", "#B07AA1", "#FF7A45", "#E15759"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=220)
    x1 = np.arange(len(idx_labels))
    w1 = 0.56
    ax1.bar(x1, idx_in, w1, label="Input Tokens (M)", color="#4C78A8")
    ax1.bar(x1, idx_out, w1, bottom=idx_in, label="Output Tokens (M)", color="#F58518")
    for xi, tin, tout, cl in zip(x1, idx_in, idx_out, idx_calls):
        tot = tin + tout
        ax1.annotate(
            f"{tot:.2f}M\n({cl})",
            xy=(xi, tot),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.set_title("Indexing Token Consumption (Measured)", fontweight="bold", fontsize=12)
    ax1.set_ylabel("Total Tokens (Millions)", fontsize=10.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(idx_labels, fontsize=9)
    ax1.set_ylim(0, 43)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)

    x2 = np.arange(len(q_labels))
    bars2 = ax2.bar(x2, q_vals, color=q_colors, width=0.58)
    for bar, txt in zip(bars2, q_texts):
        h = bar.get_height()
        ax2.annotate(
            txt,
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_title("Average Tokens per Query (125 Queries)", fontweight="bold", fontsize=12)
    ax2.set_ylabel("Tokens / Query (Thousands)", fontsize=10.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(q_labels, fontsize=9)
    ax2.set_ylim(0, 105)

    fig.suptitle(
        "Token Consumption Analysis: Paper Methods vs. RAPTOR Extension (DeepSeek-v4.1-flash)",
        fontweight="bold",
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_tok_png = fig_dir / "summary_token_consumption.png"
    fig.savefig(out_tok_png)
    plt.close(fig)
    print(f"[OK] Saved chart -> {out_tok_png}")

    # 4. Standalone Average Query Latency on Agriculture (125 queries)
    agri_lat_specs = [
        ("RAPTOR", "query_agriculture_raptor.json", "#5B8FF9"),
        ("NaiveRAG", "query_agriculture_naive_topk10.json", "#8C8C8C"),
        ("RQ-RAG", "query_agriculture_rq_rag.json", "#5AD8A6"),
        ("HyDE", "query_agriculture_hyde.json", "#F6BD16"),
        ("LightRAG\n(hybrid)", "query_agriculture_hybrid.json", "#FF7A45"),
        ("GraphRAG\n(Global)", "query_agriculture_graphrag.json", "#E8684A"),
    ]
    agri_labels, agri_vals, agri_colors = [], [], []
    for lbl, fn, col in agri_lat_specs:
        p = bench_dir / fn
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            agri_labels.append(lbl)
            agri_vals.append(float(d.get("avg_query_time_sec", 0.0)))
            agri_colors.append(col)

    if agri_vals:
        fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=220)
        x = np.arange(len(agri_labels))
        bars = ax.bar(x, agri_vals, color=agri_colors, width=0.62)
        for bar, v in zip(bars, agri_vals):
            ax.annotate(
                f"{v:.1f}s",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.5,
            )
        ax.set_title("Average Query Latency on Agriculture (125 queries)", fontweight="bold", fontsize=12)
        ax.set_ylabel("Latency (seconds)", fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(agri_labels, fontsize=9.5)
        ax.set_ylim(0, max(agri_vals) * 1.22)
        fig.tight_layout()
        out_agri_png = fig_dir / "query_latency_agriculture.png"
        fig.savefig(out_agri_png)
        plt.close(fig)
        print(f"[OK] Saved chart -> {out_agri_png}")

    # 5. Merged Query Latency Comparison: Mix vs. Agriculture (125 queries each)
    merged_specs = [
        ("RAPTOR", "raptor"),
        ("NaiveRAG", "naive_topk10"),
        ("LightRAG\n(hybrid)", "hybrid"),
        ("RQ-RAG", "rq_rag"),
        ("HyDE", "hyde"),
        ("GraphRAG\n(Global)", "graphrag"),
    ]
    m_labels, mix_vals, ag_vals = [], [], []
    for lbl, key in merged_specs:
        pm = bench_dir / f"query_mix_{key}.json"
        pa = bench_dir / f"query_agriculture_{key}.json"
        if pm.exists() and pa.exists():
            dm = json.loads(pm.read_text(encoding="utf-8"))
            da = json.loads(pa.read_text(encoding="utf-8"))
            m_labels.append(lbl)
            mix_vals.append(float(dm.get("avg_query_time_sec", 0.0)))
            ag_vals.append(float(da.get("avg_query_time_sec", 0.0)))

    if mix_vals and ag_vals:
        fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=220)
        x = np.arange(len(m_labels))
        width = 0.36
        bars_mix = ax.bar(x - width / 2, mix_vals, width, label="Mix (619k tok)", color="#5B8FF9")
        bars_ag = ax.bar(x + width / 2, ag_vals, width, label="Agriculture (2.02M tok)", color="#FF7A45")
        for bars in (bars_mix, bars_ag):
            for bar in bars:
                v = bar.get_height()
                ax.annotate(
                    f"{v:.1f}s",
                    xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    fontsize=8.8,
                )
        ax.set_title("Average Query Latency: Mix vs. Agriculture (125 queries each)", fontweight="bold", fontsize=12)
        ax.set_ylabel("Latency (seconds)", fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(m_labels, fontsize=9.5)
        ax.set_ylim(0, max(max(mix_vals), max(ag_vals)) * 1.22)
        ax.legend(loc="upper left", frameon=True, fontsize=10)
        fig.tight_layout()
        out_both_png = fig_dir / "query_latency_both.png"
        fig.savefig(out_both_png)
        plt.close(fig)
        print(f"[OK] Saved chart -> {out_both_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot evaluation & benchmark results.")
    parser.add_argument(
        "--sync-slides",
        action="store_true",
        help="Copy generated charts into demoslide/figures/ for LaTeX compilation.",
    )
    args = parser.parse_args()

    eval_dir = CFG.outputs_dir / "eval"
    fig_dir = CFG.outputs_dir / "figures"
    bench_dir = CFG.outputs_dir / "benchmarks"
    summaries = load_eval_summaries(eval_dir)
    export_summary_tables(summaries, eval_dir)
    plot_pairwise_bars(summaries, fig_dir)
    plot_summary_charts(summaries, fig_dir, bench_dir)

    if args.sync_slides and fig_dir.exists():
        dst = PROJECT_ROOT / "demoslide" / "figures"
        dst.mkdir(parents=True, exist_ok=True)
        for png in fig_dir.glob("*.png"):
            shutil.copy2(png, dst / png.name)
        print(f"[OK] Synced figures -> {dst}")


if __name__ == "__main__":
    main()
