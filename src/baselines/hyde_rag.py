"""Baseline: HyDE — Hypothetical Document Embeddings (Gao et al., 2022).

Why implemented here:
  The original `texttron/hyde` repository (2022) relies on Pyserini (Java/Lucene), Contriever,
  and deprecated OpenAI `text-davinci-003`. Here we faithfully implement HyDE's two-stage
  algorithm using the exact same LLM (`deepseek-v4.1-flash-1017`), same `BAAI/bge-m3` embeddings,
  and same 1200-token chunk store as LightRAG for a 100% fair comparison.

Pipeline per query:
  1. Prompt LLM to generate a hypothetical passage answering the query.
  2. Embed the hypothetical passage and retrieve top-k real chunks from `SharedChunkIndex`.
  3. Generate the final grounded answer from the retrieved real chunks.

Usage:
    python src/baselines/hyde_rag.py --dataset mix
    python src/baselines/hyde_rag.py --dataset agriculture --top_k 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.baselines.chunk_store import SharedChunkIndex
from src.config import CFG, UNIFIED_RAG_SYSTEM_PROMPT, rag_llm_complete
from src.metrics_tracker import RAG_TRACKER, save_json
from src.step2_generate_queries import extract_questions_from_text

HYDE_GEN_SYSTEM = (
    "You are an expert domain writer. Write a detailed, informative passage that directly "
    "answers the user's question as if it appeared in an authoritative textbook."
)

ANSWER_SYSTEM = UNIFIED_RAG_SYSTEM_PROMPT


def _load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        return {x["query"]: x for x in items if isinstance(x, dict) and "query" in x}
    except Exception:
        return {}


async def run_hyde(dataset: str, top_k: int = 10, limit: int | None = None) -> None:
    q_path = CFG.data_dir / "questions" / f"{dataset}_questions.txt"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing {q_path}. Run Step 2 first.")
    queries = extract_questions_from_text(q_path.read_text(encoding="utf-8"))
    if limit:
        queries = queries[:limit]

    index = SharedChunkIndex.load_or_build(dataset)
    out_path = CFG.outputs_dir / "answers" / f"{dataset}_hyde.json"
    existing = _load_existing(out_path)

    results: list[dict] = []
    latencies: list[float] = []
    print(f"[HyDE] Running {len(queries)} queries on '{dataset}' (top_k={top_k})...", flush=True)
    sem = asyncio.Semaphore(8)
    results_map: dict[int, dict] = {}

    async def _run_one(idx: int, q: str) -> None:
        if q in existing and existing[q].get("result"):
            results_map[idx] = existing[q]
            return
        async with sem:
            t0 = asyncio.get_running_loop().time()
            try:
                hypo_prompt = f"Please write a comprehensive passage to answer the following question:\n\nQuestion: {q}\n\nPassage:"
                hypo_doc = await rag_llm_complete(
                    prompt=hypo_prompt,
                    system_prompt=HYDE_GEN_SYSTEM,
                    temperature=0.7,
                    max_tokens=512,
                )
                hits = await asyncio.to_thread(index.search, hypo_doc, top_k)
                context = "\n\n---\n\n".join(
                    f"[Chunk {rank + 1} | score={score:.4f}]\n{txt}"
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
                ans, hypo_doc, err = "", "", str(exc)
                print(f"  [ERROR] HyDE q#{idx}: {err}", flush=True)
            dt = round(asyncio.get_running_loop().time() - t0, 3)

        results_map[idx] = {
            "query_id": idx,
            "query": q,
            "result": ans,
            "hypothetical_doc": hypo_doc,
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
            "method": "hyde",
            "num_queries": len(results),
            "avg_query_time_sec": round(sum(latencies) / max(len(latencies), 1), 3),
        },
        CFG.outputs_dir / "benchmarks" / f"query_{dataset}_hyde.json",
    )
    print(f"[DONE] HyDE results saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HyDE baseline.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(run_hyde(args.dataset, args.top_k, args.limit))


if __name__ == "__main__":
    main()
