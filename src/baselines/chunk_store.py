"""Shared dense chunk retriever reusing LightRAG's exact 1200-token chunks & BAAI/bge-m3 embeddings.

This ensures 100% fair comparison between NaiveRAG, HyDE, RQ-RAG, and LightRAG:
identical chunk boundaries, identical embedding space, identical LLM backbone.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import tiktoken

from src.config import CFG, embed_texts_sync


class SharedChunkIndex:
    """In-memory cosine similarity retriever aligned with LightRAG's chunk store."""

    def __init__(self, texts: list[str], embeddings: np.ndarray, ids: list[str]) -> None:
        self.texts = texts
        self.ids = ids
        # Ensure L2 normalized float32 matrix
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.matrix = (embeddings / norms).astype(np.float32)

    @classmethod
    def load_or_build(cls, dataset: str, working_dir: Path | None = None) -> "SharedChunkIndex":
        wdir = working_dir or (CFG.workspaces_dir / f"lightrag_{dataset}")
        cache_npz = CFG.workspaces_dir / f"shared_chunks_{dataset}.npz"
        cache_json = CFG.workspaces_dir / f"shared_chunks_{dataset}.json"

        # 1) Reuse pre-cached shared chunk index if available
        if cache_npz.exists() and cache_json.exists():
            meta = json.loads(cache_json.read_text(encoding="utf-8"))
            mat = np.load(cache_npz)["embeddings"]
            if len(meta["texts"]) == mat.shape[0] and mat.shape[1] == CFG.embedding_dim:
                print(f"[SharedChunkIndex] Loaded cached index ({len(meta['texts'])} chunks) from {cache_npz}")
                return cls(meta["texts"], mat, meta["ids"])

        # 2) Prefer extracting exact chunks from LightRAG workspace if already indexed
        kv_chunks = wdir / "kv_store_text_chunks.json"
        vdb_chunks = wdir / "vdb_chunks.json"
        if kv_chunks.exists():
            raw_kv = json.loads(kv_chunks.read_text(encoding="utf-8"))
            ids = list(raw_kv.keys())
            texts = [raw_kv[k].get("content", "") for k in ids]
            embeddings = None

            # Try decoding NanoVectorDB base64 matrix directly to save re-embedding time
            if vdb_chunks.exists():
                try:
                    raw_vdb = json.loads(vdb_chunks.read_text(encoding="utf-8"))
                    dim = int(raw_vdb.get("embedding_dim", CFG.embedding_dim))
                    b64 = raw_vdb.get("matrix", "")
                    entries = raw_vdb.get("data", [])
                    if b64 and entries and dim == CFG.embedding_dim:
                        mat = np.frombuffer(base64.b64decode(b64), dtype=np.float32).reshape(-1, dim)
                        id_to_row = {e.get("__id__"): i for i, e in enumerate(entries)}
                        if all(cid in id_to_row for cid in ids):
                            embeddings = np.vstack([mat[id_to_row[cid]] for cid in ids])
                            print(f"[SharedChunkIndex] Reused {len(ids)} exact embeddings from {vdb_chunks}")
                except Exception as exc:
                    print(f"[WARN] Could not decode {vdb_chunks} directly ({exc}); re-embedding chunks...")

            if embeddings is None:
                print(f"[SharedChunkIndex] Embedding {len(texts)} LightRAG chunks with '{CFG.embedding_model}'...")
                embeddings = embed_texts_sync(texts)
        else:
            # 3) Fallback: chunk directly from unique_contexts with exact 1200/100 token params
            ctx_path = CFG.data_dir / "unique_contexts" / f"{dataset}_unique_contexts.json"
            if not ctx_path.exists():
                raise FileNotFoundError(f"Missing {ctx_path}. Run Step 0 first.")
            docs: list[str] = json.loads(ctx_path.read_text(encoding="utf-8"))
            enc = tiktoken.get_encoding("cl100k_base")
            texts, ids = [], []
            step = max(CFG.chunk_size - CFG.chunk_overlap, 1)
            for doc_i, doc in enumerate(docs):
                toks = enc.encode(doc, disallowed_special=())
                for start in range(0, len(toks), step):
                    chunk_txt = enc.decode(toks[start : start + CFG.chunk_size])
                    if chunk_txt.strip():
                        ids.append(f"doc{doc_i}_c{start}")
                        texts.append(chunk_txt)
            print(f"[SharedChunkIndex] Built & embedding {len(texts)} chunks (size={CFG.chunk_size})...")
            embeddings = embed_texts_sync(texts)

        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, embeddings=embeddings.astype(np.float32))
        cache_json.write_text(json.dumps({"ids": ids, "texts": texts}, ensure_ascii=False), encoding="utf-8")
        return cls(texts, embeddings, ids)

    def search(self, query_text: str, top_k: int = 10) -> list[tuple[str, str, float]]:
        q_vec = embed_texts_sync([query_text])[0]
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        scores = self.matrix @ q_vec
        k = min(top_k, len(self.texts))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self.ids[i], self.texts[i], float(scores[i])) for i in top_idx]
