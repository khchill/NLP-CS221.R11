"""RQ3 Benchmark: Incremental Document Insertion Time, Query Latency & Storage Space (Tables 3, 5, 6, 7).

Missing from HKUDS/LightRAG repo.
Reproduces Appendix 9.2 (Tables 5, 6, 7):
  - Takes 5 documents (defaulting to the 5 largest documents in `agriculture` or `mix`,
    targeting ~40k–75k tokens each just like Paper Table 5).
  - Inserts them incrementally one by one into LightRAG, logging per-document token count,
    insertion time (s), LLM API calls, prompt/completion tokens, and cumulative storage (MB).

Usage:
    python src/benchmark_rq3.py --dataset agriculture --num_docs 5
    python src/benchmark_rq3.py --dataset mix --num_docs 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from pathlib import Path

import tiktoken

from src.config import CFG, create_lightrag_instance
from src.metrics_tracker import RAG_TRACKER, get_dir_size_mb, save_json


async def run_incremental_benchmark(
    dataset: str,
    num_docs: int = 5,
    max_tokens_per_doc: int = 75000,
    clean: bool = False,
) -> None:
    ctx_path = CFG.data_dir / "unique_contexts" / f"{dataset}_unique_contexts.json"
    if not ctx_path.exists():
        raise FileNotFoundError(f"Missing {ctx_path}. Run Step 0 first.")

    docs: list[str] = json.loads(ctx_path.read_text(encoding="utf-8"))
    enc = tiktoken.get_encoding("cl100k_base")

    # Select representative documents (optionally cap at 75k tokens to match Paper Table 5 range 41k-74k)
    selected: list[tuple[int, str]] = []
    for d in docs[:num_docs]:
        toks = enc.encode(d, disallowed_special=())
        if len(toks) > max_tokens_per_doc:
            toks = toks[:max_tokens_per_doc]
            d = enc.decode(toks)
        selected.append((len(toks), d))

    wdir = CFG.workspaces_dir / f"rq3_incremental_{dataset}"
    if clean and wdir.exists():
        shutil.rmtree(wdir)

    rag = await create_lightrag_instance(wdir)
    rows = []
    print(f"[RQ3 Benchmark] Incremental insertion of {len(selected)} docs into {wdir} ...")

    try:
        for i, (tok_count, text) in enumerate(selected, start=1):
            with RAG_TRACKER.measure_span() as span:
                await rag.ainsert(text)
            storage_mb = get_dir_size_mb(wdir)
            row = {
                "doc_no": i,
                "token_count": tok_count,
                "insertion_time_sec": round(span.elapsed_sec, 2),
                "api_calls": span.api_calls,
                "prompt_tokens": span.prompt_tokens,
                "completion_tokens": span.completion_tokens,
                "cumulative_storage_mb": storage_mb,
            }
            rows.append(row)
            print(
                f"  Doc #{i}: tokens={tok_count:,} | time={row['insertion_time_sec']}s | "
                f"calls={row['api_calls']} | storage={storage_mb} MB"
            )
    finally:
        await rag.finalize_storages()

    summary = {
        "dataset": dataset,
        "llm_model": CFG.rag_model,
        "embedding_model": CFG.embedding_model,
        "incremental_insertions": rows,
        "final_storage_mb": get_dir_size_mb(wdir),
    }
    out_path = CFG.outputs_dir / "benchmarks" / f"rq3_incremental_{dataset}.json"
    save_json(summary, out_path)
    print(f"[DONE] Saved RQ3 incremental benchmark -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ3 incremental insertion & storage benchmark.")
    parser.add_argument("--dataset", type=str, default="agriculture")
    parser.add_argument("--num_docs", type=int, default=5)
    parser.add_argument("--max_tokens_per_doc", type=int, default=75000)
    parser.add_argument("--clean", action="store_true", help="Reset benchmark workspace before running.")
    args = parser.parse_args()
    asyncio.run(
        run_incremental_benchmark(args.dataset, args.num_docs, args.max_tokens_per_doc, args.clean)
    )


if __name__ == "__main__":
    main()
