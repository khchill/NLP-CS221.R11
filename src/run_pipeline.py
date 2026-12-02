"""End-to-end resumable pipeline runner for a dataset (mix or agriculture).

Runs sequentially (staying safely under Deploy Portal's 5 req/s limit):
  1. LightRAG Indexing (`step1_index_lightrag`)
  2. LightRAG Querying across all 5 modes (`hybrid`, `local`, `global`, `naive`, `no_origin`)
  3. HyDE Baseline (`baselines.hyde_rag`)
  4. RQ-RAG Baseline (`baselines.rq_rag`)
  5. RAPTOR Extension (`extension.raptor_runner`)
  6. Independent GLM-5.3-flash Evaluation with 2-pass Position Swap (`run_all_eval`)
  7. Plot charts & export summary tables (`plot_results --sync-slides`)

Note: Microsoft GraphRAG is run separately with `local_embed_server` active.

Usage:
    python -m src.run_pipeline --dataset mix
    python -m src.run_pipeline --dataset agriculture --skip-index
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def _run(cmd: list[str]) -> None:
    print(f"\n==================== RUN: {' '.join(cmd)} ====================", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full resumable experiment pipeline for one dataset.")
    parser.add_argument("--dataset", type=str, required=True, choices=["mix", "agriculture", "cs", "legal"])
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    ds = args.dataset

    if not args.skip_index:
        _run([py, "-u", "-m", "src.step1_index_lightrag", "--dataset", ds])

    _run([py, "-u", "-m", "src.step3_query_lightrag", "--dataset", ds, "--modes", "hybrid", "local", "global", "naive", "no_origin"])
    _run([py, "-u", "-m", "src.baselines.hyde_rag", "--dataset", ds])
    _run([py, "-u", "-m", "src.baselines.rq_rag", "--dataset", ds])
    _run([py, "-u", "-m", "src.extension.raptor_runner", "--dataset", ds, "--action", "all"])

    if not args.skip_eval:
        _run([py, "-u", "-m", "src.run_all_eval", "--dataset", ds, "--swap", "--judge", "glm"])
        _run([py, "-u", "-m", "src.plot_results", "--sync-slides"])

    print(f"\n[ALL DONE] Pipeline finished cleanly for dataset='{ds}'!", flush=True)


if __name__ == "__main__":
    main()
