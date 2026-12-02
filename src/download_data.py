"""Download UltraDomain datasets from HuggingFace (TommyChien/UltraDomain).

Uses streaming HTTP with redirect support, timeouts, and automatic resume fallback
so large LFS files (e.g. agriculture.jsonl 66.8MB, legal.jsonl 100.5MB) download reliably
on both Windows and Linux.

Usage:
    python src/download_data.py --datasets mix agriculture
    python src/download_data.py --datasets mix agriculture cs legal
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HF_BASE_URL = "https://huggingface.co/datasets/TommyChien/UltraDomain/resolve/main"
SUPPORTED_DATASETS = ["mix", "agriculture", "cs", "legal"]


def download_file(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[SKIP] {dest} already exists ({size_mb:.2f} MB)")
        return

    print(f"[DOWNLOAD] {url} -> {dest}")
    tmp_dest = dest.with_suffix(dest.suffix + ".part")

    # Prefer curl if available (handles HF CDN redirects & resume cleanly on Linux/Windows 10+)
    curl_bin = shutil.which("curl")
    if curl_bin:
        cmd = [curl_bin, "-L", "--fail", "--retry", "3", "--connect-timeout", "30", "-C", "-", "-o", str(tmp_dest), url]
        subprocess.run(cmd, check=True)
        os.replace(tmp_dest, dest)
        print(f"[DONE] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
        return

    # Pure-Python fallback with explicit timeout & User-Agent
    req = urllib.request.Request(url, headers={"User-Agent": "NLP-CS221-LightRAG/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_dest, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = done * 100.0 / total
                    sys.stdout.write(
                        f"\r  {done / 1048576:6.2f} / {total / 1048576:6.2f} MB ({pct:5.1f}%)"
                    )
                    sys.stdout.flush()
        print()
        os.replace(tmp_dest, dest)
        print(f"[DONE] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
    except Exception as exc:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download UltraDomain JSONL files from HuggingFace."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["mix", "agriculture"],
        choices=SUPPORTED_DATASETS,
        help="Subsets to download (default: mix agriculture).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/raw",
        help="Destination directory for raw .jsonl files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing downloaded files.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    for ds in args.datasets:
        url = f"{HF_BASE_URL}/{ds}.jsonl"
        download_file(url, out_dir / f"{ds}.jsonl", force=args.force)


if __name__ == "__main__":
    main()
