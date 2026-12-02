"""Baseline: Microsoft GraphRAG Runner (Edge et al., 2024) — GraphRAG v3.3.0 schema.

Configured for Deploy Portal `deepseek-ai/deepseek-v4.1-flash-1017` + Local `BAAI/bge-m3` server
(`http://127.0.0.1:8001/v1`) so all baselines share identical LLM & embedding space.

Prerequisites:
  1. `graphrag` installed (automatically detects `.venv_graphrag/bin/graphrag` or PATH).
  2. Start local embedding server in a separate terminal:
       `python -m src.local_embed_server`

Usage:
    python -m src.baselines.graphrag_runner --dataset mix --action all
    python -m src.baselines.graphrag_runner --dataset agriculture --action all
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from src.config import CFG, PROJECT_ROOT
from src.metrics_tracker import get_dir_size_mb, save_json
from src.step2_generate_queries import extract_questions_from_text

SETTINGS_YAML_V3_TEMPLATE = """### Auto-generated Microsoft GraphRAG 3.x settings for NLP-CS221.R11
completion_models:
  default_completion_model:
    model_provider: openai
    model: {rag_model}
    api_base: {rag_base_url}
    auth_method: api_key
    api_key: {rag_api_key}
    call_args:
      extra_body:
        enable_thinking: false
      timeout: 180
    rate_limit:
      type: sliding_window
      period_in_seconds: 1
      requests_per_period: {rps_int}
    retry:
      type: exponential_backoff
      max_retries: 8

embedding_models:
  default_embedding_model:
    model_provider: openai
    model: {embed_model}
    api_base: {embed_base_url}
    auth_method: api_key
    api_key: local-embed-key
    retry:
      type: exponential_backoff
      max_retries: 5

input:
  type: text

chunking:
  type: tokens
  size: {chunk_size}
  overlap: {chunk_overlap}
  encoding_model: cl100k_base

input_storage:
  type: file
  base_dir: "input"

output_storage:
  type: file
  base_dir: "output"

reporting:
  type: file
  base_dir: "logs"

cache:
  type: json
  storage:
    type: file
    base_dir: "cache"

vector_store:
  type: lancedb
  db_uri: output/lancedb

embed_text:
  embedding_model_id: default_embedding_model

extract_graph:
  completion_model_id: default_completion_model
  prompt: "prompts/extract_graph.txt"
  entity_types: [organization, person, geo, event]
  max_gleanings: {max_gleaning}

summarize_descriptions:
  completion_model_id: default_completion_model
  prompt: "prompts/summarize_descriptions.txt"
  max_length: 500

extract_graph_nlp:
  text_analyzer:
    extractor_type: regex_english

cluster_graph:
  max_cluster_size: 10

extract_claims:
  enabled: false
  completion_model_id: default_completion_model
  prompt: "prompts/extract_claims.txt"
  description: "Any claims or facts that could be relevant to information discovery."
  max_gleanings: 1

community_reports:
  completion_model_id: default_completion_model
  graph_prompt: "prompts/community_report_graph.txt"
  text_prompt: "prompts/community_report_text.txt"
  max_length: 1000
  max_input_length: 8000

snapshots:
  graphml: false
  embeddings: false

local_search:
  completion_model_id: default_completion_model
  embedding_model_id: default_embedding_model
  prompt: "prompts/local_search_system_prompt.txt"

global_search:
  completion_model_id: default_completion_model
  map_prompt: "prompts/global_search_map_system_prompt.txt"
  reduce_prompt: "prompts/global_search_reduce_system_prompt.txt"
  knowledge_prompt: "prompts/global_search_knowledge_system_prompt.txt"
  max_context_tokens: 12000

drift_search:
  completion_model_id: default_completion_model
  embedding_model_id: default_embedding_model
  prompt: "prompts/drift_search_system_prompt.txt"
  reduce_prompt: "prompts/drift_search_reduce_prompt.txt"

basic_search:
  completion_model_id: default_completion_model
  embedding_model_id: default_embedding_model
  prompt: "prompts/basic_search_system_prompt.txt"
"""


def _ensure_graphrag_cli() -> str:
    for cand in [
        PROJECT_ROOT / ".venv_graphrag" / "bin" / "graphrag",
        PROJECT_ROOT / ".venv_graphrag" / "Scripts" / "graphrag.exe",
    ]:
        if cand.exists():
            return str(cand)
    cli = shutil.which("graphrag")
    if cli:
        return cli
    raise RuntimeError(
        "Microsoft `graphrag` CLI not found. Install it in `.venv_graphrag` with: `pip install graphrag`."
    )


def prepare_workspace(dataset: str, limit: int | None = None) -> Path:
    cli = _ensure_graphrag_cli()
    ctx_path = CFG.data_dir / "unique_contexts" / f"{dataset}_unique_contexts.json"
    if not ctx_path.exists():
        raise FileNotFoundError(f"Missing {ctx_path}. Run Step 0 first.")

    docs: list[str] = json.loads(ctx_path.read_text(encoding="utf-8"))
    if limit:
        docs = docs[:limit]

    root = CFG.workspaces_dir / f"graphrag_{dataset}"
    root.mkdir(parents=True, exist_ok=True)

    # Initialize default prompt templates if missing
    if not (root / "prompts").exists():
        subprocess.run(
            [cli, "init", "--root", str(root), "--force"],
            input="\n\n\n\n\n\n\n\n\n\n",
            text=True,
            capture_output=True,
            check=True,
        )

    inp_dir = root / "input"
    inp_dir.mkdir(parents=True, exist_ok=True)
    for i, doc in enumerate(docs, start=1):
        (inp_dir / f"doc_{i:04d}.txt").write_text(doc, encoding="utf-8")

    embed_url = (
        CFG.embedding_api_base_url
        if CFG.embedding_provider == "api" and CFG.embedding_api_base_url
        else f"http://{CFG.local_embed_host}:{CFG.local_embed_port}/v1"
    )

    yaml_text = SETTINGS_YAML_V3_TEMPLATE.format(
        rag_base_url=CFG.rag_base_url,
        rag_api_key=CFG.rag_api_key,
        rag_model=CFG.rag_model,
        rps_int=max(1, int(CFG.rag_rps_limit)),
        embed_base_url=embed_url,
        embed_model=CFG.embedding_model,
        chunk_size=CFG.chunk_size,
        chunk_overlap=CFG.chunk_overlap,
        max_gleaning=CFG.max_gleaning,
    )
    (root / "settings.yaml").write_text(yaml_text, encoding="utf-8")
    (root / ".env").write_text(f"GRAPHRAG_API_KEY={CFG.rag_api_key}\n", encoding="utf-8")

    print(f"[GraphRAG] Prepared {len(docs)} documents & v3 settings.yaml in {root}")
    print(f"           Embedding endpoint: {embed_url}")
    return root


def run_index(dataset: str) -> None:
    cli = _ensure_graphrag_cli()
    root = CFG.workspaces_dir / f"graphrag_{dataset}"
    if not (root / "settings.yaml").exists():
        prepare_workspace(dataset)

    print(f"[GraphRAG] Running `{cli} index --root {root}` ...")
    t0 = time.perf_counter()
    subprocess.run([cli, "index", "--root", str(root)], check=True)
    elapsed = round(time.perf_counter() - t0, 2)
    storage_mb = get_dir_size_mb(root / "output")

    report = {
        "dataset": dataset,
        "method": "graphrag",
        "elapsed_sec": elapsed,
        "storage_mb": storage_mb,
        "root": str(root),
    }
    save_json(report, CFG.outputs_dir / "benchmarks" / f"index_graphrag_{dataset}.json")
    print(f"[DONE] GraphRAG indexing finished in {elapsed}s | storage={storage_mb} MB")


def run_query(
    dataset: str,
    method: str = "global",
    community_level: int = 0,
    limit: int | None = None,
    workers: int = 4,
) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cli = _ensure_graphrag_cli()
    root = CFG.workspaces_dir / f"graphrag_{dataset}"
    q_path = CFG.data_dir / "questions" / f"{dataset}_questions.txt"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing {q_path}. Run Step 2 first.")

    queries = extract_questions_from_text(q_path.read_text(encoding="utf-8"))
    if limit:
        queries = queries[:limit]

    out_path = CFG.outputs_dir / "answers" / f"{dataset}_graphrag.json"
    existing: dict[str, dict] = {}
    if out_path.exists():
        try:
            existing = {x["query"]: x for x in json.loads(out_path.read_text(encoding="utf-8"))}
        except Exception:
            pass

    results_map: dict[int, dict] = {}
    pending: list[tuple[int, str]] = []
    for idx, q in enumerate(queries, start=1):
        if q in existing and existing[q].get("result"):
            results_map[idx] = existing[q]
        else:
            pending.append((idx, q))

    print(
        f"[GraphRAG] Running {len(queries)} queries (method={method}, level={community_level}, "
        f"workers={workers}, cached={len(results_map)}, pending={len(pending)})...",
        flush=True,
    )

    def _run_one(item: tuple[int, str]) -> dict:
        idx, q = item
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                cli,
                "query",
                "--root",
                str(root),
                "--method",
                method,
                "--community-level",
                str(community_level),
                q,
            ],
            capture_output=True,
            text=True,
        )
        dt = round(time.perf_counter() - t0, 3)

        ans = proc.stdout.strip()
        marker = "Search Response:"
        if marker in ans:
            ans = ans.split(marker, 1)[-1].strip()
        err = None if proc.returncode == 0 else proc.stderr.strip()
        if err:
            print(f"  [ERROR] GraphRAG q#{idx}: {err[:200]}", flush=True)
        return {
            "query_id": idx,
            "query": q,
            "result": ans,
            "method": f"graphrag_{method}",
            "community_level": community_level,
            "latency_sec": dt,
            "error": err,
        }

    done_count = len(results_map)
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_run_one, item) for item in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                results_map[rec["query_id"]] = rec
                done_count += 1
                if done_count % 5 == 0 or done_count == len(queries):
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
            "method": "graphrag",
            "community_level": community_level,
            "num_queries": len(results),
            "avg_query_time_sec": round(sum(latencies) / max(len(latencies), 1), 3),
            "storage_mb": get_dir_size_mb(root / "output"),
        },
        CFG.outputs_dir / "benchmarks" / f"query_{dataset}_graphrag.json",
    )
    print(f"[DONE] GraphRAG results saved -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare, index, and query Microsoft GraphRAG 3.x baseline.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--action", choices=["prepare", "index", "query", "all"], default="prepare")
    parser.add_argument("--method", choices=["global", "local"], default="global")
    parser.add_argument("--community_level", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.action in ("prepare", "all"):
        prepare_workspace(args.dataset, args.limit)
    if args.action in ("index", "all"):
        run_index(args.dataset)
    if args.action in ("query", "all"):
        run_query(args.dataset, args.method, args.community_level, args.limit, args.workers)


if __name__ == "__main__":
    main()
