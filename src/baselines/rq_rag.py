"""Baseline: RQ-RAG — Learning to Refine Queries for RAG (Chan et al., 2024).

Why implemented here:
  The original `chanchimin/RQ-RAG` repository uses a fine-tuned Llama-2-7B checkpoint
  (`chiminchan/rq_rag_llama2_7B`), requiring >=16GB VRAM and creating an unfair LLM mismatch.
  Here we faithfully implement RQ-RAG's three explicit query refinement operations
  (Rewriting, Decomposition, Disambiguation) using the same `deepseek-v4.1-flash-1017` LLM
  and the same 1200-token `BAAI/bge-m3` chunk store, fused via Reciprocal Rank Fusion (RRF).

Usage:
    python src/baselines/rq_rag.py --dataset mix
    python src/baselines/rq_rag.py --dataset agriculture --top_k 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import defaultdict
from pathlib import Path

from src.baselines.chunk_store import SharedChunkIndex
from src.config import CFG, UNIFIED_RAG_SYSTEM_PROMPT, rag_llm_complete
from src.metrics_tracker import RAG_TRACKER, save_json
from src.step2_generate_queries import extract_questions_from_text

REFINE_SYSTEM = """You are an expert search query refinement module following RQ-RAG (Chan et al., 2024).
Given a complex user query, apply three techniques:
1. Rewriting: clarify terminology and phrasing for dense retrieval.
2. Decomposition: break multi-faceted questions into atomic sub-queries.
3. Disambiguation: resolve vague terms into concrete domain sub-queries.

Return strictly a JSON object with a single key `"sub_queries"` containing 3 to 4 distinct, focused search queries."""

ANSWER_SYSTEM = UNIFIED_RAG_SYSTEM_PROMPT


def _parse_sub_queries(raw: str, fallback: str) -> list[str]:
    try:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            sqs = obj.get("sub_queries", [])
            cleaned = [str(s).strip() for s in sqs if str(s).strip()]
            if cleaned:
                return cleaned[:4]
    except Exception:
        pass
    lines = [re.sub(r"^[\-\*\d\.\s]+", "", ln).strip() for ln in raw.splitlines() if ln.strip()]
    return lines[:4] if lines else [fallback]


def _rrf_retrieve(index: SharedChunkIndex, queries: list[str], top_k: int = 10, k_rrf: int = 60) -> list[tuple[str, str, float]]:
    rrf_scores: dict[str, float] = defaultdict(float)
    id_to_text: dict[str, str] = {}
    per_q = max(top_k, 8)
    for sq in queries:
        hits = index.search(sq, top_k=per_q)
        for rank, (cid, txt, _) in enumerate(hits, start=1):
            rrf_scores[cid] += 1.0 / (k_rrf + rank)
            id_to_text[cid] = txt
    ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_k]
    return [(cid, id_to_text[cid], score) for cid, score in ranked]


def _load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        return {x["query"]: x for x in items if isinstance(x, dict) and "query" in x}
    except Exception:
        return {}


async def run_rq_rag(dataset: str, top_k: int = 10, limit: int | None = None) -> None:
    q_path = CFG.data_dir / "questions" / f"{dataset}_questions.txt"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing {q_path}. Run Step 2 first.")
    queries = extract_questions_from_text(q_path.read_text(encoding="utf-8"))
    if limit:
        queries = queries[:limit]

    index = SharedChunkIndex.load_or_build(dataset)
    out_path = CFG.outputs_dir / "answers" / f"{dataset}_rq_rag.json"
    existing = _load_existing(out_path)

    results: list[dict] = []
    latencies: list[float] = []
    print(f"[RQ-RAG] Running {len(queries)} queries on '{dataset}' (top_k={top_k})...", flush=True)
    sem = asyncio.Semaphore(8)
    results_map: dict[int, dict] = {}

    async def _run_one(idx: int, q: str) -> None:
        if q in existing and existing[q].get("result"):
            results_map[idx] = existing[q]
            return
        async with sem:
            t0 = asyncio.get_running_loop().time()
            try:
                refine_raw = await rag_llm_complete(
                    prompt=f"Original query: {q}\n\nReturn JSON with `sub_queries`:",
                    system_prompt=REFINE_SYSTEM,
                    temperature=0.2,
                    max_tokens=400,
                )
                sub_queries = _parse_sub_queries(refine_raw, fallback=q)
                search_queries = [q] + [sq for sq in sub_queries if sq.lower() != q.lower()]
                hits = await asyncio.to_thread(_rrf_retrieve, index, search_queries, top_k)
                context = "\n\n---\n\n".join(
                    f"[Chunk {rank + 1} | rrf={score:.4f}]\n{txt}"
                    for rank, (_, txt, score) in enumerate(hits)
                )
                ans_prompt = f"---Retrieved Chunks---\n{context}\n\n---Question---\n{q}\n\n---Answer---"
                ans = await rag_llm_complete(
                    prompt=ans_prompt,
                    system_prompt=ANSWER_SYSTEM,
                    temperature=0.0,
                )
                err = None
            except Exception as exc:
                ans, sub_queries, err = "", [], str(exc)
                print(f"  [ERROR] RQ-RAG q#{idx}: {err}", flush=True)
            dt = round(asyncio.get_running_loop().time() - t0, 3)

        results_map[idx] = {
            "query_id": idx,
            "query": q,
            "result": ans,
            "sub_queries": sub_queries,
            "latency_sec": dt,
            "error": err,
        }

    for start in range(0, len(queries), 16):
        batch = list(enumerate(queries[start : start + 16], start=start + 1))
        await asyncio.gather(*(_run_one(i, q) for i, q in batch))
        ordered = [results_map[i] for i in sorted(results_map)]
        save_json(ordered, out_path)
        avg_t = sum(x["latency_sec"] for x in ordered) / max(len(ordered), 1)
        print(f"  [{len(ordered)}/{len(queries)}] avg_latency={avg_t:.2f}s", flush=True)

    results = [results_map[i] for i in sorted(results_map)]
    latencies = [float(x["latency_sec"]) for x in results]

    save_json(
        {
            "dataset": dataset,
            "method": "rq_rag",
            "num_queries": len(results),
            "avg_query_time_sec": round(sum(latencies) / max(len(latencies), 1), 3),
        },
        CFG.outputs_dir / "benchmarks" / f"query_{dataset}_rq_rag.json",
    )
    print(f"[DONE] RQ-RAG results saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RQ-RAG baseline.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(run_rq_rag(args.dataset, args.top_k, args.limit))


if __name__ == "__main__":
    main()
