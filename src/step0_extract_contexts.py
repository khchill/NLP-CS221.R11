"""Step 0: Extract unique `context` entries from UltraDomain JSONL files.

Adapted from HKUDS/LightRAG `reproduce/Step_0.py` with dataset statistics reporting.

Input format (`data/raw/<dataset>.jsonl`):
    Each line is a JSON object containing at least `{"context": "..."}`.

Output format (`data/unique_contexts/<dataset>_unique_contexts.json`):
    A JSON list of unique document strings: `["doc 1...", "doc 2...", ...]`.
"""

import argparse
import glob
import json
import os
from pathlib import Path


def extract_unique_contexts(input_dir: str, output_dir: str, datasets: list[str] | None = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    jsonl_files = sorted(glob.glob(os.path.join(input_dir, "*.jsonl")))
    if datasets:
        allowed = {f"{d}.jsonl" for d in datasets}
        jsonl_files = [p for p in jsonl_files if os.path.basename(p) in allowed]

    if not jsonl_files:
        raise FileNotFoundError(f"No matching .jsonl files found in {input_dir}")

    print(f"Found {len(jsonl_files)} JSONL file(s) to process.")
    summary = {}

    for file_path in jsonl_files:
        filename = os.path.basename(file_path)
        name, _ = os.path.splitext(filename)
        output_path = os.path.join(output_dir, f"{name}_unique_contexts.json")

        unique_contexts: dict[str, None] = {}
        total_lines = 0
        decode_errors = 0

        with open(file_path, "r", encoding="utf-8") as infile:
            for line_num, line in enumerate(infile, start=1):
                line = line.strip()
                if not line:
                    continue
                total_lines += 1
                try:
                    obj = json.loads(line)
                    ctx = obj.get("context")
                    if ctx and ctx not in unique_contexts:
                        unique_contexts[ctx] = None
                except json.JSONDecodeError as exc:
                    decode_errors += 1
                    print(f"  [WARN] {filename}:{line_num} JSON error: {exc}")

        contexts_list = list(unique_contexts.keys())
        total_chars = sum(len(c) for c in contexts_list)
        approx_words = sum(len(c.split()) for c in contexts_list)

        with open(output_path, "w", encoding="utf-8") as outfile:
            json.dump(contexts_list, outfile, ensure_ascii=False, indent=2)

        summary[name] = {
            "raw_rows": total_lines,
            "unique_docs": len(contexts_list),
            "total_chars": total_chars,
            "approx_words": approx_words,
            "decode_errors": decode_errors,
            "output_path": output_path,
        }
        print(
            f"[OK] {name}: {total_lines} rows -> {len(contexts_list)} unique docs "
            f"(~{approx_words:,} words) -> {output_path}"
        )

    stats_path = Path(output_dir) / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved dataset statistics to {stats_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract unique contexts from UltraDomain JSONL.")
    parser.add_argument("-i", "--input_dir", type=str, default="data/raw")
    parser.add_argument("-o", "--output_dir", type=str, default="data/unique_contexts")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional subset names (e.g. mix agriculture). Default: all .jsonl files.",
    )
    args = parser.parse_args()
    extract_unique_contexts(args.input_dir, args.output_dir, args.datasets)


if __name__ == "__main__":
    main()
