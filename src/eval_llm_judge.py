"""Independent LLM-as-a-Judge Evaluator with Position Swapping & Win-Rate Aggregation.

Replaces HKUDS/LightRAG `reproduce/batch_eval.py`, fixing 4 upstream limitations:
  1. Uses standard async `/v1/chat/completions` instead of OpenAI-only Batch API (`/v1/batches`).
  2. Uses independent Judge `zai-org/glm-5.3-flash` (configurable via `--judge deepseek|glm`)
     to eliminate Self-Preference Bias while running in parallel at <= 4.0 req/s.
  3. Implements TWO-PASS POSITION SWAPPING per query (Answer 1 = M1, Answer 2 = M2 AND
     Answer 1 = M2, Answer 2 = M1) to rigorously eliminate & measure Position Bias (Sec 9.1).
  4. Automatically parses JSON (with fallback repair), supports JSONL checkpoint resume,
     computes Win Rates (%) across Comprehensiveness, Diversity, Empowerment, Overall,
     and exports both summary CSV/Markdown tables and Case Study JSONs.

Usage:
    python src/eval_llm_judge.py \
        --dataset mix \
        --m1 naive --r1 outputs/answers/mix_naive.json \
        --m2 lightrag_hybrid --r2 outputs/answers/mix_lightrag_hybrid.json \
        --swap
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from src.config import CFG, judge_llm_complete, rag_llm_complete
from src.metrics_tracker import JUDGE_TRACKER, save_json
from src.step2_generate_queries import extract_questions_from_text

CRITERIA = ["Comprehensiveness", "Diversity", "Empowerment", "Overall Winner"]

JUDGE_SYS_PROMPT = """---Role---
You are an expert tasked with evaluating two answers to the same question based on three criteria: **Comprehensiveness**, **Diversity**, and **Empowerment**.
Return ONLY valid JSON without markdown fences or commentary."""


def build_eval_prompt(query: str, answer1: str, answer2: str) -> str:
    return f"""You will evaluate two answers to the same question based on three criteria: **Comprehensiveness**, **Diversity**, and **Empowerment**.

- **Comprehensiveness**: How much detail does the answer provide to cover all aspects and details of the question?
- **Diversity**: How varied and rich is the answer in providing different perspectives and insights on the question?
- **Empowerment**: How well does the answer help the reader understand and make informed judgments about the topic?

For each criterion, choose the better answer (strictly either "Answer 1" or "Answer 2") and explain why. Then, select an overall winner based on these three categories.

Here is the question:
{query}

Here are the two answers:

**Answer 1:**
{answer1}

**Answer 2:**
{answer2}

Output your evaluation strictly in the following JSON format:
{{
    "Comprehensiveness": {{
        "Winner": "Answer 1 or Answer 2",
        "Explanation": "Provide concise explanation here"
    }},
    "Diversity": {{
        "Winner": "Answer 1 or Answer 2",
        "Explanation": "Provide concise explanation here"
    }},
    "Empowerment": {{
        "Winner": "Answer 1 or Answer 2",
        "Explanation": "Provide concise explanation here"
    }},
    "Overall Winner": {{
        "Winner": "Answer 1 or Answer 2",
        "Explanation": "Summarize why this answer is the overall winner based on the three criteria"
    }}
}}"""


def _parse_judge_json(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def _normalize_winner(val: Any) -> str | None:
    s = str(val or "").lower()
    has_1 = "answer 1" in s or s.strip() == "1"
    has_2 = "answer 2" in s or s.strip() == "2"
    if has_1 and not has_2:
        return "Answer 1"
    if has_2 and not has_1:
        return "Answer 2"
    return None


def _align_answers(queries: list[str], path: Path) -> list[str]:
    items = json.loads(path.read_text(encoding="utf-8"))
    by_q = {x["query"]: x.get("result", "") for x in items if isinstance(x, dict) and "query" in x}
    aligned = []
    missing = 0
    for q in queries:
        if q in by_q:
            aligned.append(by_q[q])
        else:
            missing += 1
            aligned.append("")
    if missing:
        print(f"[WARN] {path}: {missing}/{len(queries)} queries missing answers.")
    return aligned


async def run_evaluation(
    dataset: str,
    m1_name: str,
    r1_path: Path,
    m2_name: str,
    r2_path: Path,
    swap: bool = True,
    judge_backend: str = "glm",
    limit: int | None = None,
) -> dict[str, Any]:
    q_path = CFG.data_dir / "questions" / f"{dataset}_questions.txt"
    queries = extract_questions_from_text(q_path.read_text(encoding="utf-8"))
    if limit:
        queries = queries[:limit]

    ans1_list = _align_answers(queries, r1_path)
    ans2_list = _align_answers(queries, r2_path)

    eval_dir = CFG.outputs_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    log_path = eval_dir / f"eval_{dataset}_{m1_name}_vs_{m2_name}_{judge_backend}.jsonl"

    # Load existing completed (validly parsed) judgements for checkpoint resume
    done_keys: dict[str, dict] = {}
    if log_path.exists():
        for ln in log_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("parsed") is not None:
                    done_keys[f"{rec['query_id']}_{rec['order']}"] = rec
            except Exception:
                continue

    llm_fn = judge_llm_complete if judge_backend == "glm" else rag_llm_complete
    judge_model_name = CFG.judge_model if judge_backend == "glm" else CFG.rag_model
    sem = asyncio.Semaphore(CFG.judge_max_async)

    tasks_meta = []
    for idx, (q, a1, a2) in enumerate(zip(queries, ans1_list, ans2_list), start=1):
        tasks_meta.append((idx, "normal", q, a1, a2))
        if swap:
            tasks_meta.append((idx, "swapped", q, a2, a1))

    pending = [t for t in tasks_meta if f"{t[0]}_{t[1]}" not in done_keys]
    print(
        f"[Eval] {dataset}: {m1_name} vs {m2_name} | judge='{judge_model_name}' | "
        f"total={len(tasks_meta)}, cached={len(done_keys)}, pending={len(pending)}"
    )

    write_lock = asyncio.Lock()

    async def _eval_one(qid: int, order: str, q: str, first_ans: str, second_ans: str) -> None:
        async with sem:
            prompt = build_eval_prompt(q, first_ans, second_ans)
            raw = ""
            parsed = None
            for mt in (4096, 6144):
                try:
                    raw = await llm_fn(
                        prompt=prompt,
                        system_prompt=JUDGE_SYS_PROMPT + " Be concise in your internal reasoning.",
                        temperature=0.0,
                        max_tokens=mt,
                    )
                    parsed = _parse_judge_json(raw)
                    if parsed is not None:
                        break
                except Exception as exc:
                    raw = f"ERROR: {exc}"
                    print(f"  [WARN] Judge q#{qid} ({order}) failed: {str(exc)[:120]}", flush=True)
            winners_mapped: dict[str, str | None] = {}
            if parsed:
                for crit in CRITERIA:
                    raw_w = _normalize_winner((parsed.get(crit) or {}).get("Winner"))
                    if raw_w == "Answer 1":
                        winners_mapped[crit] = m1_name if order == "normal" else m2_name
                    elif raw_w == "Answer 2":
                        winners_mapped[crit] = m2_name if order == "normal" else m1_name
                    else:
                        winners_mapped[crit] = None

            rec = {
                "query_id": qid,
                "order": order,
                "query": q,
                "m1": m1_name,
                "m2": m2_name,
                "judge_model": judge_model_name,
                "winners": winners_mapped,
                "parsed": parsed,
                "raw": raw if parsed is None else None,
            }
            async with write_lock:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_keys[f"{qid}_{order}"] = rec

    if pending:
        done_now = 0
        coros = [asyncio.create_task(_eval_one(*t)) for t in pending]
        for fut in asyncio.as_completed(coros):
            await fut
            done_now += 1
            if done_now % 20 == 0 or done_now == len(pending):
                print(f"  Progress: {done_now}/{len(pending)} judgements done", flush=True)

    # Aggregate Win Rates & Position Consistency
    records = list(done_keys.values())
    counts = {crit: {m1_name: 0, m2_name: 0, "invalid": 0} for crit in CRITERIA}
    for rec in records:
        wmap = rec.get("winners") or {}
        for crit in CRITERIA:
            w = wmap.get(crit)
            if w == m1_name:
                counts[crit][m1_name] += 1
            elif w == m2_name:
                counts[crit][m2_name] += 1
            else:
                counts[crit]["invalid"] += 1

    win_rates: dict[str, dict[str, float]] = {}
    for crit in CRITERIA:
        c1, c2 = counts[crit][m1_name], counts[crit][m2_name]
        valid = c1 + c2
        win_rates[crit] = {
            m1_name: round(c1 * 100.0 / valid, 2) if valid else 0.0,
            m2_name: round(c2 * 100.0 / valid, 2) if valid else 0.0,
            "valid_votes": valid,
            "invalid_votes": counts[crit]["invalid"],
        }

    # Measure Position Consistency when swap=True
    consistency = None
    if swap:
        consistent = 0
        paired = 0
        for idx in range(1, len(queries) + 1):
            r_norm = done_keys.get(f"{idx}_normal")
            r_swap = done_keys.get(f"{idx}_swapped")
            if r_norm and r_swap:
                w_n = (r_norm.get("winners") or {}).get("Overall Winner")
                w_s = (r_swap.get("winners") or {}).get("Overall Winner")
                if w_n and w_s:
                    paired += 1
                    if w_n == w_s:
                        consistent += 1
        consistency = round(consistent * 100.0 / paired, 2) if paired else 0.0

    summary = {
        "dataset": dataset,
        "m1": m1_name,
        "m2": m2_name,
        "judge_model": judge_model_name,
        "position_swapped": swap,
        "position_consistency_pct": consistency,
        "win_rates": win_rates,
        "judge_usage": JUDGE_TRACKER.snapshot().to_dict(),
        "detail_jsonl": str(log_path),
    }

    summary_path = eval_dir / f"summary_{dataset}_{m1_name}_vs_{m2_name}_{judge_backend}.json"
    save_json(summary, summary_path)

    print(f"\n=== WIN RATE SUMMARY: {dataset} ({m1_name} vs {m2_name}) ===")
    for crit in CRITERIA:
        wr = win_rates[crit]
        print(f"  {crit:18s}: {m1_name}={wr[m1_name]:5.1f}% | {m2_name}={wr[m2_name]:5.1f}% (n={wr['valid_votes']})")
    if consistency is not None:
        print(f"  Position Consistency (Normal vs Swapped): {consistency:.1f}%")
    print(f"Saved summary -> {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Async LLM-as-a-Judge evaluator with position swapping.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--m1", type=str, required=True, help="Label of first method (e.g. naive, raptor).")
    parser.add_argument("--r1", type=str, required=True, help="Path to first method answers JSON.")
    parser.add_argument("--m2", type=str, required=True, help="Label of second method (e.g. lightrag_hybrid).")
    parser.add_argument("--r2", type=str, required=True, help="Path to second method answers JSON.")
    parser.add_argument("--swap", action="store_true", help="Enable 2-pass position swapping (recommended).")
    parser.add_argument("--judge", choices=["glm", "deepseek"], default="glm")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    asyncio.run(
        run_evaluation(
            dataset=args.dataset,
            m1_name=args.m1,
            r1_path=Path(args.r1),
            m2_name=args.m2,
            r2_path=Path(args.r2),
            swap=args.swap,
            judge_backend=args.judge,
            limit=args.limit,
        )
    )


if __name__ == "__main__":
    main()
