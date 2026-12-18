"""Step 3: Query LightRAG across all Paper Modes & Ablation Variants (Tables 1, 2, 3, 6).

Supported modes:
  - `hybrid`    : Full LightRAG (Dual-level: Low-level + High-level + Original Chunks)
  - `local`     : Ablation `-High` (Low-level entity retrieval only)
  - `global`    : Ablation `-Low`  (High-level relationship/theme retrieval only)
  - `naive`     : Baseline NaiveRAG (Flat vector chunk retrieval)
  - `no_origin` : Ablation `-Origin` (CUSTOM — missing from HKUDS/LightRAG repo!
                  Retrieves dual-level KG context then strips original document chunks
                  so the LLM answers strictly from extracted Entities & Relationships.)

Supports checkpoint resume (skips already-answered queries if interrupted).

Usage:
    python src/step3_query_lightrag.py --dataset mix --modes hybrid local global naive no_origin
    python src/step3_query_lightrag.py --dataset mix --modes hybrid --limit 5   # smoke test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

from lightrag import QueryParam

from src.config import CFG, UNIFIED_RAG_SYSTEM_PROMPT, create_lightrag_instance, rag_llm_complete
from src.metrics_tracker import RAG_TRACKER, save_json
from src.step2_generate_queries import extract_questions_from_text


def strip_original_chunks_from_context(context: str) -> str:
    """Remove original text chunks (`Document Chunks` / `Sources`) for `-Origin` ablation (Table 2)."""
    patterns = [
        r"(?s)-----\s*Sources\s*-----.*",
        r"(?s)###\s*Document Chunks.*",
        r"(?s)-----\s*Document Chunks\s*-----.*",
        r"(?s)Reference Document List.*",
    ]
    cleaned = context
    for pat in patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


async def answer_with_unified_prompt(
    rag, query: str, mode: str, chunk_top_k: int | None = None
) -> tuple[str, str]:
    """Retrieve context via LightRAG (exact paper mode) and synthesize using UNIFIED_RAG_SYSTEM_PROMPT."""
    retrieval_mode = "hybrid" if mode == "no_origin" else mode
    effective_chunk_top_k = (
        0 if mode == "no_origin" else (chunk_top_k if chunk_top_k is not None else CFG.chunk_top_k)
    )
    raw_ctx = await rag.aquery(
        query,
        param=QueryParam(
            mode=retrieval_mode,
            only_need_context=True,
            top_k=CFG.top_k,
            chunk_top_k=effective_chunk_top_k,
        ),
    )
    ctx = strip_original_chunks_from_context(raw_ctx or "") if mode == "no_origin" else (raw_ctx or "")
    prompt = f"---Context---\n{ctx}\n\n---Question---\n{query}\n\n---Answer---"
    answer = await rag_llm_complete(
        prompt=prompt,
        system_prompt=UNIFIED_RAG_SYSTEM_PROMPT,
        temperature=0.0,
    )
    return answer, ctx


def _load_existing(out_path: Path) -> dict[str, dict]:
    if not out_path.exists():
        return {}
    try:
        with open(out_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        return {item["query"]: item for item in items if isinstance(item, dict) and "query" in item}
    except Exception:
        return {}


async def run_queries(
    dataset: str,
    modes: list[str],
    limit: int | None = None,
    working_dir: str | None = None,
    save_context: bool = False,
    chunk_top_k: int | None = None,
    tag: str = "",
) -> None:
    q_path = CFG.data_dir / "questions" / f"{dataset}_questions.txt"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing {q_path}. Run Step 2 first.")

    queries = extract_questions_from_text(q_path.read_text(encoding="utf-8"))
    if limit is not None and limit > 0:
        queries = queries[:limit]
    print(f"[Step 3] Loaded {len(queries)} queries from {q_path}")

    wdir = Path(working_dir) if working_dir else (CFG.workspaces_dir / f"lightrag_{dataset}")
    rag = await create_lightrag_instance(wdir)

    try:
        for mode in modes:
            effective_chunk_top_k = (
                0 if mode == "no_origin" else (chunk_top_k if chunk_top_k is not None else CFG.chunk_top_k)
            )
            suffix = f"_{tag}" if tag else ""
            out_name = (
                f"{dataset}_lightrag_{mode}{suffix}.json"
                if mode != "naive"
                else f"{dataset}_naive{suffix}.json"
            )
            out_path = CFG.outputs_dir / "answers" / out_name
            existing = _load_existing(out_path)

            results: list[dict] = []
            latencies: list[float] = []
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_calls = 0

            print(
                f"\n=== Running mode='{mode}' (chunk_top_k={effective_chunk_top_k}) on dataset='{dataset}' ({len(queries)} queries) ===",
                flush=True,
            )
            sem = asyncio.Semaphore(8)
            results_map: dict[int, dict] = {}

            async def _run_one(idx: int, q: str) -> None:
                if q in existing and existing[q].get("result"):
                    results_map[idx] = existing[q]
                    return
                async with sem:
                    q_t0 = time.perf_counter()
                    try:
                        ans, ctx_text = await answer_with_unified_prompt(
                            rag, q, mode, chunk_top_k=chunk_top_k
                        )
                        err = None
                    except Exception as exc:
                        ans, ctx_text = "", None
                        err = str(exc)
                        print(f"  [ERROR] q#{idx}: {err}", flush=True)
                    q_dt = round(time.perf_counter() - q_t0, 3)

                entry = {
                    "query_id": idx,
                    "query": q,
                    "result": ans,
                    "mode": mode,
                    "latency_sec": q_dt,
                    "error": err,
                }
                if save_context and ctx_text is not None:
                    entry["retrieved_context"] = ctx_text
                results_map[idx] = entry

            with RAG_TRACKER.measure_span() as mode_span:
                chunk_n = 16
                for start in range(0, len(queries), chunk_n):
                    batch = list(enumerate(queries[start : start + chunk_n], start=start + 1))
                    await asyncio.gather(*(_run_one(i, q) for i, q in batch))
                    ordered = [results_map[i] for i in sorted(results_map)]
                    save_json(ordered, out_path)
                    avg_t = sum(x["latency_sec"] for x in ordered) / max(len(ordered), 1)
                    print(
                        f"  [{len(ordered)}/{len(queries)}] avg_latency={avg_t:.2f}s",
                        flush=True,
                    )

            results = [results_map[i] for i in sorted(results_map)]
            latencies = [float(x.get("latency_sec", 0.0)) for x in results]
            total_prompt_tokens = mode_span.prompt_tokens
            total_completion_tokens = mode_span.completion_tokens
            total_calls = mode_span.api_calls

            avg_latency = round(sum(latencies) / max(len(latencies), 1), 3)
            bench_summary = {
                "dataset": dataset,
                "mode": mode,
                "chunk_top_k": effective_chunk_top_k,
                "num_queries": len(results),
                "avg_query_time_sec": avg_latency,
                "total_api_calls": total_calls,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "avg_tokens_per_query": round(
                    (total_prompt_tokens + total_completion_tokens) / max(len(results), 1), 1
                ),
            }
            save_json(
                bench_summary,
                CFG.outputs_dir / "benchmarks" / f"query_{dataset}_{mode}{suffix}.json",
            )
            print(f"[DONE] mode='{mode}' -> {out_path} (avg_query_time={avg_latency}s)")
    finally:
        await rag.finalize_storages()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Query LightRAG across modes & ablations.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["hybrid", "local", "global", "naive", "no_origin"],
        choices=["hybrid", "local", "global", "naive", "no_origin", "mix"],
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional query limit for smoke tests.")
    parser.add_argument("--working_dir", type=str, default=None)
    parser.add_argument("--save_context", action="store_true", help="Also save retrieved context for Case Studies.")
    parser.add_argument("--chunk_top_k", type=int, default=None, help="Override chunk_top_k for retrieval.")
    parser.add_argument("--tag", type=str, default="", help="Optional suffix tag for output answer/benchmark files.")
    args = parser.parse_args()
    asyncio.run(
        run_queries(
            args.dataset,
            args.modes,
            args.limit,
            args.working_dir,
            args.save_context,
            args.chunk_top_k,
            args.tag,
        )
    )


if __name__ == "__main__":
    main()
