"""Step 1: Index UltraDomain unique contexts into LightRAG using Deploy Portal DeepSeek + local BGE-M3.

Records indexing time, token usage, API call count, storage footprint (MB), and graph statistics
(node/edge counts) for RQ3 analysis (Tables 3 & 7).

Usage:
    python src/step1_index_lightrag.py --dataset mix
    python src/step1_index_lightrag.py --dataset agriculture
    python src/step1_index_lightrag.py --dataset mix --limit 2   # smoke test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from src.config import CFG, create_lightrag_instance
from src.metrics_tracker import RAG_TRACKER, get_dir_size_mb, save_json


def _inspect_graph_stats(working_dir: Path) -> dict[str, int | float]:
    graphml = working_dir / "graph_chunk_entity_relation.graphml"
    if not graphml.exists():
        return {"nodes": 0, "edges": 0, "avg_degree": 0.0}
    try:
        import networkx as nx

        g = nx.read_graphml(graphml)
        n_nodes = g.number_of_nodes()
        n_edges = g.number_of_edges()
        avg_deg = round((2.0 * n_edges / n_nodes), 3) if n_nodes > 0 else 0.0
        return {"nodes": n_nodes, "edges": n_edges, "avg_degree": avg_deg}
    except Exception as exc:
        print(f"[WARN] Could not parse GraphML stats: {exc}")
        return {"nodes": 0, "edges": 0, "avg_degree": 0.0}


async def run_indexing(dataset: str, limit: int | None = None, working_dir: str | None = None) -> None:
    input_path = CFG.data_dir / "unique_contexts" / f"{dataset}_unique_contexts.json"
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Run `python src/step0_extract_contexts.py` first."
        )

    with open(input_path, "r", encoding="utf-8") as f:
        contexts: list[str] = json.load(f)

    if limit is not None and limit > 0:
        contexts = contexts[:limit]
        print(f"[INFO] Limiting indexing to first {len(contexts)} document(s) (smoke test).")

    wdir = Path(working_dir) if working_dir else (CFG.workspaces_dir / f"lightrag_{dataset}")
    rag = await create_lightrag_instance(wdir)

    RAG_TRACKER.reset()
    print(f"[Step 1] Indexing dataset='{dataset}' ({len(contexts)} docs) -> {wdir}")
    print(f"         LLM='{CFG.rag_model}' (<= {CFG.rag_rps_limit} req/s), Embedding='{CFG.embedding_model}'")

    t0 = time.perf_counter()
    batch_size = 5
    try:
        with RAG_TRACKER.measure_span() as usage:
            for start in range(0, len(contexts), batch_size):
                batch = contexts[start : start + batch_size]
                end = start + len(batch)
                b_t0 = time.perf_counter()
                await rag.ainsert(batch)
                b_dt = time.perf_counter() - b_t0
                snap = RAG_TRACKER.snapshot()
                print(
                    f"  [{end}/{len(contexts)}] batch done in {b_dt:.1f}s | "
                    f"cum_calls={snap.api_calls}, cum_tokens={snap.total_tokens:,}",
                    flush=True,
                )
    finally:
        await rag.finalize_storages()

    total_sec = round(time.perf_counter() - t0, 2)
    storage_mb = get_dir_size_mb(wdir)
    graph_stats = _inspect_graph_stats(wdir)

    report = {
        "dataset": dataset,
        "num_docs": len(contexts),
        "llm_model": CFG.rag_model,
        "embedding_model": CFG.embedding_model,
        "chunk_size": CFG.chunk_size,
        "max_gleaning": CFG.max_gleaning,
        "working_dir": str(wdir),
        "elapsed_sec": total_sec,
        "storage_mb": storage_mb,
        "graph_stats": graph_stats,
        "usage": usage.to_dict(),
    }

    out_path = CFG.outputs_dir / "benchmarks" / f"index_lightrag_{dataset}.json"
    save_json(report, out_path)
    print(f"[DONE] LightRAG indexing complete in {total_sec}s | storage={storage_mb} MB | graph={graph_stats}")
    print(f"       Saved metrics -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Index dataset into LightRAG.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g. mix, agriculture).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max docs to index (for smoke test).")
    parser.add_argument("--working_dir", type=str, default=None, help="Override LightRAG working directory.")
    args = parser.parse_args()
    asyncio.run(run_indexing(args.dataset, args.limit, args.working_dir))


if __name__ == "__main__":
    main()
