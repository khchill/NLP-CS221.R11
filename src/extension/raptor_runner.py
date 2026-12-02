"""3-Point Extension: RAPTOR — Recursive Abstractive Processing for Tree-Organized Retrieval
(Sarthi et al., ICLR 2024, https://github.com/parthsarthi03/raptor).

Uses the cloned official `third_party/raptor` implementation directly by supplying three
clean adapters conforming to RAPTOR's abstract interfaces:
  1. `LocalBGEEmbeddingModel(BaseEmbeddingModel)` -> exact same `BAAI/bge-m3` model
  2. `DeployPortalSummarizationModel(BaseSummarizationModel)` -> `deepseek-ai/deepseek-v4.1-flash-1017`
  3. `DeployPortalQAModel(BaseQAModel)` -> `deepseek-ai/deepseek-v4.1-flash-1017`

Records tree build time, tree layer statistics, storage MB, token usage, and query latency
for direct head-to-head comparison against LightRAG (Graph vs. Tree RAG).

Usage:
    python src/extension/raptor_runner.py --dataset mix --action all
    python src/extension/raptor_runner.py --dataset agriculture --action all
    python src/extension/raptor_runner.py --dataset mix --action all --limit_docs 2 --limit_queries 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from src.config import (
    CFG,
    RAPTOR_DIR,
    UNIFIED_RAG_SYSTEM_PROMPT,
    embed_texts_sync,
    rag_llm_complete_sync,
)
from src.metrics_tracker import RAG_TRACKER, get_dir_size_mb, save_json
from src.step2_generate_queries import extract_questions_from_text

if str(RAPTOR_DIR) not in sys.path:
    sys.path.insert(0, str(RAPTOR_DIR))

from raptor import (  # noqa: E402
    BaseEmbeddingModel,
    BaseQAModel,
    BaseSummarizationModel,
    RetrievalAugmentation,
    RetrievalAugmentationConfig,
)


class LocalBGEEmbeddingModel(BaseEmbeddingModel):
    """RAPTOR Embedding adapter sharing the exact `BAAI/bge-m3` model used by LightRAG."""

    def create_embedding(self, text: str):
        vec = embed_texts_sync([text])[0]
        return vec.tolist()


class DeployPortalSummarizationModel(BaseSummarizationModel):
    """RAPTOR cluster summarization adapter using rate-limited DeepSeek on Deploy Portal."""

    def summarize(self, context: str, max_tokens: int = 200):
        prompt = (
            "Write a clear, comprehensive summary of the following text cluster, "
            "preserving all key entities, concepts, relationships, and factual details:\n\n"
            f"{context}"
        )
        return rag_llm_complete_sync(
            prompt=prompt,
            system_prompt="You are an expert academic summarizer.",
            max_tokens=max(max_tokens, 250),
            temperature=0.0,
        )


class DeployPortalQAModel(BaseQAModel):
    """RAPTOR QA adapter aligned identically with UNIFIED_RAG_SYSTEM_PROMPT."""

    def answer_question(self, context: str, question: str):
        prompt = f"---Context---\n{context}\n\n---Question---\n{question}\n\n---Answer---"
        return rag_llm_complete_sync(
            prompt=prompt,
            system_prompt=UNIFIED_RAG_SYSTEM_PROMPT,
            temperature=0.0,
        )


def _build_raptor_config() -> RetrievalAugmentationConfig:
    return RetrievalAugmentationConfig(
        embedding_model=LocalBGEEmbeddingModel(),
        summarization_model=DeployPortalSummarizationModel(),
        qa_model=DeployPortalQAModel(),
        tb_max_tokens=int(os.getenv("RAPTOR_TB_MAX_TOKENS", str(CFG.chunk_size))),
        tb_num_layers=int(os.getenv("RAPTOR_TB_NUM_LAYERS", "5")),
        tb_threshold=float(os.getenv("RAPTOR_TB_THRESHOLD", "0.5")),
        tb_top_k=int(os.getenv("RAPTOR_TB_TOP_K", "5")),
        tb_summarization_length=int(os.getenv("RAPTOR_TB_SUMMARIZATION_LENGTH", "200")),
        tr_top_k=int(os.getenv("RAPTOR_TB_TOP_K", "10")),
    )


def build_tree(dataset: str, limit_docs: int | None = None) -> Path:
    ctx_path = CFG.data_dir / "unique_contexts" / f"{dataset}_unique_contexts.json"
    if not ctx_path.exists():
        raise FileNotFoundError(f"Missing {ctx_path}. Run Step 0 first.")

    docs: list[str] = json.loads(ctx_path.read_text(encoding="utf-8"))
    if limit_docs:
        docs = docs[:limit_docs]
        print(f"[RAPTOR] Smoke-test mode: using first {len(docs)} document(s).")

    corpus_text = "\n\n".join(docs)
    tree_dir = CFG.workspaces_dir / f"raptor_{dataset}"
    tree_dir.mkdir(parents=True, exist_ok=True)
    tree_path = tree_dir / "raptor_tree.pkl"

    print(f"[RAPTOR] Building recursive summary tree for '{dataset}' ({len(docs)} docs)...")
    ra = RetrievalAugmentation(config=_build_raptor_config())

    with RAG_TRACKER.measure_span() as usage:
        ra.add_documents(corpus_text)

    ra.save(str(tree_path))
    storage_mb = get_dir_size_mb(tree_dir)

    tree = ra.tree
    layer_counts = {
        str(layer): len(nodes) for layer, nodes in getattr(tree, "layer_to_nodes", {}).items()
    }
    report = {
        "dataset": dataset,
        "method": "raptor",
        "num_docs": len(docs),
        "llm_model": CFG.rag_model,
        "embedding_model": CFG.embedding_model,
        "num_layers": getattr(tree, "num_layers", 0),
        "total_nodes": len(getattr(tree, "all_nodes", {})),
        "leaf_nodes": len(getattr(tree, "leaf_nodes", {})),
        "layer_to_node_counts": layer_counts,
        "storage_mb": storage_mb,
        "usage": usage.to_dict(),
        "tree_path": str(tree_path),
    }
    save_json(report, CFG.outputs_dir / "benchmarks" / f"index_raptor_{dataset}.json")
    print(
        f"[DONE] RAPTOR tree built in {usage.elapsed_sec:.1f}s | layers={report['num_layers']} | "
        f"nodes={report['total_nodes']} (leaves={report['leaf_nodes']}) | storage={storage_mb} MB"
    )
    return tree_path


def query_tree(dataset: str, limit_queries: int | None = None, top_k: int = 10) -> None:
    tree_path = CFG.workspaces_dir / f"raptor_{dataset}" / "raptor_tree.pkl"
    if not tree_path.exists():
        raise FileNotFoundError(f"Missing {tree_path}. Run `--action build` first.")

    q_path = CFG.data_dir / "questions" / f"{dataset}_questions.txt"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing {q_path}. Run Step 2 first.")

    queries = extract_questions_from_text(q_path.read_text(encoding="utf-8"))
    if limit_queries:
        queries = queries[:limit_queries]

    ra = RetrievalAugmentation(config=_build_raptor_config(), tree=str(tree_path))
    out_path = CFG.outputs_dir / "answers" / f"{dataset}_raptor.json"

    existing: dict[str, dict] = {}
    if out_path.exists():
        try:
            existing = {x["query"]: x for x in json.loads(out_path.read_text(encoding="utf-8"))}
        except Exception:
            pass

    from concurrent.futures import ThreadPoolExecutor, as_completed

    results_map: dict[int, dict] = {}
    pending: list[tuple[int, str]] = []
    for idx, q in enumerate(queries, start=1):
        if q in existing and existing[q].get("result"):
            results_map[idx] = existing[q]
        else:
            pending.append((idx, q))

    print(
        f"[RAPTOR] Answering {len(queries)} queries on '{dataset}' "
        f"(cached={len(results_map)}, pending={len(pending)}, top_k={top_k})...",
        flush=True,
    )

    def _run_one(item: tuple[int, str]) -> dict:
        idx, q = item
        t0 = time.perf_counter()
        try:
            ans = ra.answer_question(question=q, top_k=top_k, collapse_tree=True)
            err = None
        except Exception as exc:
            ans, err = "", str(exc)
            print(f"  [ERROR] RAPTOR q#{idx}: {err}", flush=True)
        dt = round(time.perf_counter() - t0, 3)
        return {
            "query_id": idx,
            "query": q,
            "result": ans,
            "method": "raptor",
            "latency_sec": dt,
            "error": err,
        }

    done_count = len(results_map)
    if pending:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_run_one, item) for item in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                results_map[rec["query_id"]] = rec
                done_count += 1
                if done_count % 10 == 0 or done_count == len(queries):
                    ordered = [results_map[i] for i in sorted(results_map)]
                    save_json(ordered, out_path)
                    avg_t = sum(x["latency_sec"] for x in ordered) / max(len(ordered), 1)
                    print(f"  [{done_count}/{len(queries)}] avg_latency={avg_t:.2f}s", flush=True)

    results = [results_map[i] for i in sorted(results_map)]
    latencies = [float(x["latency_sec"]) for x in results]
    save_json(results, out_path)

    save_json(
        {
            "dataset": dataset,
            "method": "raptor",
            "num_queries": len(results),
            "avg_query_time_sec": round(sum(latencies) / max(len(latencies), 1), 3),
        },
        CFG.outputs_dir / "benchmarks" / f"query_{dataset}_raptor.json",
    )
    print(f"[DONE] RAPTOR answers saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & query RAPTOR (3-point extension).")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--action", choices=["build", "query", "all"], default="all")
    parser.add_argument("--limit_docs", type=int, default=None)
    parser.add_argument("--limit_queries", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    if args.action in ("build", "all"):
        build_tree(args.dataset, args.limit_docs)
    if args.action in ("query", "all"):
        query_tree(args.dataset, args.limit_queries, args.top_k)


if __name__ == "__main__":
    main()
