"""Lightweight OpenAI-compatible local Embedding Server backed by `BAAI/bge-m3`.

Thread-safe serialized GPU execution with bounded batch size prevents CUDA OOM
when Microsoft GraphRAG sends concurrent `/v1/embeddings` requests.

Usage:
  python -m src.local_embed_server
  # Endpoint: http://127.0.0.1:8001/v1/embeddings
"""

from __future__ import annotations

import threading
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import CFG, get_local_st_model

app = FastAPI(title="Local BGE-M3 OpenAI-Compatible Embedding Server")
_GPU_LOCK = threading.Lock()


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None


@app.on_event("startup")
def _warmup() -> None:
    if CFG.embedding_provider == "local":
        get_local_st_model()


@app.get("/health")
def health() -> dict[str, str | int]:
    return {
        "status": "ok",
        "model": CFG.embedding_model,
        "dim": CFG.embedding_dim,
    }


@app.post("/v1/embeddings")
def create_embeddings(req: EmbeddingRequest) -> dict:
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    # Guard against empty strings or extreme token lengths causing VRAM spikes
    cleaned = [(t.replace("\n", " ").strip()[:8000] or " ") for t in texts]

    model = get_local_st_model()
    with _GPU_LOCK, torch.inference_mode():
        vecs = model.encode(
            cleaned,
            batch_size=4,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    data = [
        {"object": "embedding", "index": i, "embedding": vec.tolist()}
        for i, vec in enumerate(vecs)
    ]
    return {
        "object": "list",
        "data": data,
        "model": req.model or CFG.embedding_model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    print(
        f"Starting Local Embedding Server ({CFG.embedding_model}, dim={CFG.embedding_dim}) "
        f"at http://{CFG.local_embed_host}:{CFG.local_embed_port}/v1/embeddings",
        flush=True,
    )
    uvicorn.run(app, host=CFG.local_embed_host, port=CFG.local_embed_port)
