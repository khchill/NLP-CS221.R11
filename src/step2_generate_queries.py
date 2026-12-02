"""Step 2: Generate 125 high-level evaluation queries per dataset (Paper Section 9.1 & Figure 4).

Adapted from HKUDS/LightRAG `reproduce/Step_2.py`:
  - Uses Deploy Portal `deepseek-ai/deepseek-v4.1-flash-1017` instead of hardcoded OpenAI `gpt-4o`.
  - Uses `tiktoken` (cl100k_base) instead of downloading GPT-2 tokenizer weights unnecessarily.
  - Supports customizable user/task/question counts (default 5 x 5 x 5 = 125).

Usage:
    python src/step2_generate_queries.py --dataset mix
    python src/step2_generate_queries.py --dataset agriculture
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from src.config import CFG, rag_llm_complete


def get_doc_summary_window(context: str, enc: Any, tot_tokens: int = 2000) -> str:
    """Extract representative start+end token windows matching `reproduce/Step_2.py`."""
    tokens = enc.encode(context, disallowed_special=())
    half = tot_tokens // 2
    if len(tokens) < 2 * (1000 + half):
        selected = tokens[:tot_tokens]
    else:
        selected = tokens[1000 : 1000 + half] + tokens[-(1000 + half) : -1000]
    return enc.decode(selected)


def build_query_gen_prompt(
    total_description: str,
    num_users: int = 5,
    num_tasks: int = 5,
    num_questions: int = 5,
) -> str:
    return f"""Given the following description of a dataset:

{total_description}

Please identify {num_users} potential users who would engage with this dataset. For each user, list {num_tasks} tasks they would perform with this dataset. Then, for each (user, task) combination, generate {num_questions} questions that require a high-level understanding of the entire dataset.

Output the results strictly in the following structure (do not omit any question; generate exactly {num_users * num_tasks * num_questions} questions in total):
- User 1: [user description]
    - Task 1: [task description]
        - Question 1: [question text]
        - Question 2: [question text]
        ...
        - Question {num_questions}: [question text]
    - Task 2: [task description]
        ...
    - Task {num_tasks}: [task description]
- User 2: [user description]
    ...
- User {num_users}: [user description]
    ...
"""


def extract_questions_from_text(text: str) -> list[str]:
    cleaned = text.replace("**", "")
    return [q.strip() for q in re.findall(r"-\s*Question\s+\d+:\s*(.+)", cleaned) if q.strip()]


async def generate_queries(
    dataset: str,
    num_users: int = 5,
    num_tasks: int = 5,
    num_questions: int = 5,
    max_context_tokens: int = 24000,
) -> None:
    input_path = CFG.data_dir / "unique_contexts" / f"{dataset}_unique_contexts.json"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {input_path}. Run Step 0 first.")

    with open(input_path, "r", encoding="utf-8") as f:
        contexts: list[str] = json.load(f)

    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    per_doc_tokens = max(300, min(2000, max_context_tokens // max(len(contexts), 1)))
    summaries = [get_doc_summary_window(ctx, enc, tot_tokens=per_doc_tokens) for ctx in contexts]
    total_description = "\n\n---\n\n".join(summaries)

    # Guard total description length against model context window
    desc_tokens = enc.encode(total_description, disallowed_special=())
    if len(desc_tokens) > max_context_tokens:
        total_description = enc.decode(desc_tokens[:max_context_tokens])

    expected_total = num_users * num_tasks * num_questions
    prompt = build_query_gen_prompt(total_description, num_users, num_tasks, num_questions)
    print(
        f"[Step 2] Generating {expected_total} queries for '{dataset}' using '{CFG.rag_model}' "
        f"(summary context={min(len(desc_tokens), max_context_tokens):,} tokens)..."
    )

    result = await rag_llm_complete(prompt=prompt, temperature=0.3, max_tokens=8192)
    questions = extract_questions_from_text(result)

    # If the model truncated output before reaching expected_total, generate remaining in user chunks
    if len(questions) < expected_total and num_users > 1:
        print(
            f"[INFO] Single-shot produced {len(questions)}/{expected_total} queries; "
            "generating per-user to guarantee exact count..."
        )
        chunks = []
        for u in range(1, num_users + 1):
            sub_prompt = f"""Given the following description of a dataset:

{total_description}

Identify potential User #{u} (distinct from previous generic users) who would engage with this dataset. List {num_tasks} tasks this user would perform, and for each task generate {num_questions} unique questions requiring high-level understanding of the entire dataset.

Output strictly in this format:
- User {u}: [user description]
    - Task 1: [task description]
        - Question 1: [question]
        ...
        - Question {num_questions}: [question]
    ...
    - Task {num_tasks}: [task description]
"""
            sub_res = await rag_llm_complete(prompt=sub_prompt, temperature=0.4, max_tokens=4096)
            chunks.append(sub_res.strip())
        result = "\n\n".join(chunks)
        questions = extract_questions_from_text(result)

    out_dir = CFG.data_dir / "questions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset}_questions.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(result)

    print(f"[DONE] Extracted {len(questions)} questions -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Generate high-level evaluation queries.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (mix, agriculture, ...)")
    parser.add_argument("--num_users", type=int, default=5)
    parser.add_argument("--num_tasks", type=int, default=5)
    parser.add_argument("--num_questions", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(generate_queries(args.dataset, args.num_users, args.num_tasks, args.num_questions))


if __name__ == "__main__":
    main()
