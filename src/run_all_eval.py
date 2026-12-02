"""Convenience orchestrator: run all Table 1, Table 2 (Ablation), and RAPTOR (3-point) evaluations.

Automatically skips any pair whose answer JSON does not exist yet so you can run
incrementally after each baseline completes.

Usage:
    python src/run_all_eval.py --dataset mix --swap --judge glm
    python src/run_all_eval.py --dataset agriculture --swap --judge glm
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from src.config import CFG
from src.eval_llm_judge import run_evaluation

DEFAULT_PAIRS = [
    # Table 1: Baselines vs Full LightRAG (hybrid)
    ("naive", "lightrag_hybrid"),
    ("rq_rag", "lightrag_hybrid"),
    ("hyde", "lightrag_hybrid"),
    ("graphrag", "lightrag_hybrid"),
    # Table 2: Ablation variants vs NaiveRAG reference
    ("naive", "lightrag_local"),      # -High
    ("naive", "lightrag_global"),     # -Low
    ("naive", "lightrag_no_origin"),  # -Origin
    # 3-Point Extension: RAPTOR (ICLR 2024) head-to-head
    ("raptor", "lightrag_hybrid"),
    ("naive", "raptor"),
]


async def main_async(dataset: str, swap: bool, judge: str, limit: int | None) -> None:
    ans_dir = CFG.outputs_dir / "answers"
    for m1, m2 in DEFAULT_PAIRS:
        p1 = ans_dir / f"{dataset}_{m1}.json"
        p2 = ans_dir / f"{dataset}_{m2}.json"
        if not p1.exists() or not p2.exists():
            print(f"[SKIP] {dataset}: {m1} vs {m2} (missing {p1.name if not p1.exists() else p2.name})")
            continue
        await run_evaluation(
            dataset=dataset,
            m1_name=m1,
            r1_path=p1,
            m2_name=m2,
            r2_path=p2,
            swap=swap,
            judge_backend=judge,
            limit=limit,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all pairwise LLM-as-a-Judge evaluations.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--swap", action="store_true", default=True)
    parser.add_argument("--no-swap", dest="swap", action="store_false")
    parser.add_argument("--judge", choices=["glm", "deepseek"], default="glm")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(main_async(args.dataset, args.swap, args.judge, args.limit))


if __name__ == "__main__":
    main()
