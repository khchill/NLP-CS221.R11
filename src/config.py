"""Central configuration for Deploy Portal LLMs (DeepSeek + GLM), Rate Limiter, and Embeddings.

Supports:
  - RAG LLM   : deepseek-ai/deepseek-v4.1-flash-1017 (Rate-limited <= 4.0 req/s)
  - Judge LLM : zai-org/glm-5.3-flash                (Rate-limited <= 4.0 req/s)
  - Embedding : Local GPU/CPU HuggingFace BAAI/bge-m3 (1024-dim, free) OR OpenAI-compatible API
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI, RateLimitError, APITimeoutError, APIConnectionError

from src.metrics_tracker import JUDGE_TRACKER, RAG_TRACKER, MetricsTracker

# Ensure third_party/LightRAG is importable even before `pip install -e`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIGHTRAG_DIR = PROJECT_ROOT / "third_party" / "LightRAG"
RAPTOR_DIR = PROJECT_ROOT / "third_party" / "raptor"
for p in (LIGHTRAG_DIR, RAPTOR_DIR):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _env_str(key: str, default: str) -> str:
    val = os.getenv(key)
    return val.strip() if val and val.strip() else default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ProjectConfig:
    # Deploy Portal — RAG LLM
    rag_base_url: str = _env_str("RAG_LLM_BASE_URL", "https://api.deepseek.com/v1")
    rag_api_key: str = _env_str("RAG_LLM_API_KEY", "")
    rag_model: str = _env_str("RAG_LLM_MODEL", "deepseek-ai/deepseek-v4.1-flash-1017")
    rag_rps_limit: float = _env_float("RAG_LLM_RPS_LIMIT", 4.0)
    rag_max_async: int = _env_int("RAG_LLM_MAX_ASYNC", 4)

    # Deploy Portal — Independent Judge LLM
    judge_base_url: str = _env_str("JUDGE_LLM_BASE_URL", _env_str("RAG_LLM_BASE_URL", "https://api.deepseek.com/v1"))
    judge_api_key: str = _env_str("JUDGE_LLM_API_KEY", _env_str("RAG_LLM_API_KEY", ""))
    judge_model: str = _env_str("JUDGE_LLM_MODEL", "zai-org/glm-5.3-flash")
    judge_rps_limit: float = _env_float("JUDGE_LLM_RPS_LIMIT", 4.0)
    judge_max_async: int = _env_int("JUDGE_LLM_MAX_ASYNC", 4)

    llm_timeout: int = _env_int("LLM_TIMEOUT", 120)
    llm_max_retries: int = _env_int("LLM_MAX_RETRIES", 5)

    # Embedding
    embedding_provider: str = _env_str("EMBEDDING_PROVIDER", "local").lower()
    embedding_model: str = _env_str("EMBEDDING_MODEL", "BAAI/bge-m3")
    embedding_dim: int = _env_int("EMBEDDING_DIM", 1024)
    embedding_max_tokens: int = _env_int("EMBEDDING_MAX_TOKEN_SIZE", 8192)
    embedding_device: str = _env_str("EMBEDDING_DEVICE", "auto")
    embedding_fp16: bool = _env_bool("EMBEDDING_FP16", True)
    embedding_batch_size: int = _env_int("EMBEDDING_BATCH_SIZE", 16)
    embedding_api_base_url: str = _env_str("EMBEDDING_API_BASE_URL", "")
    embedding_api_key: str = _env_str("EMBEDDING_API_KEY", "")

    local_embed_host: str = _env_str("LOCAL_EMBED_HOST", "127.0.0.1")
    local_embed_port: int = _env_int("LOCAL_EMBED_PORT", 8001)

    # Paper Hyperparameters (Section 9.1)
    chunk_size: int = _env_int("CHUNK_SIZE", 1200)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP_TOKEN_SIZE", 100)
    max_gleaning: int = _env_int("ENTITY_EXTRACT_MAX_GLEANING", 1)
    top_k: int = _env_int("TOP_K", 60)
    chunk_top_k: int = _env_int("CHUNK_TOP_K", 20)
    max_total_tokens: int = _env_int("MAX_TOTAL_TOKENS", 30000)

    # Paths
    data_dir: Path = PROJECT_ROOT / _env_str("DATA_DIR", "data")
    workspaces_dir: Path = PROJECT_ROOT / _env_str("WORKSPACES_DIR", "workspaces")
    outputs_dir: Path = PROJECT_ROOT / _env_str("OUTPUTS_DIR", "outputs")


CFG = ProjectConfig()


class AsyncRateLimiter:
    """Smooth pacing rate limiter ensuring requests stay strictly below Deploy Portal's 5 req/s cap."""

    def __init__(self, rps: float) -> None:
        self._min_interval = 1.0 / max(rps, 0.1)
        self._lock: asyncio.Lock | None = None
        self._loop_id: int | None = None
        self._next_allowed: float = 0.0

    def _get_lock(self) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        if self._lock is None or self._loop_id != loop_id:
            self._lock = asyncio.Lock()
            self._loop_id = loop_id
        return self._lock

    async def acquire(self) -> None:
        async with self._get_lock():
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_allowed = max(now, self._next_allowed) + self._min_interval


class SyncRateLimiter:
    """Thread-safe pacing rate limiter for synchronous callers (e.g. RAPTOR)."""

    def __init__(self, rps: float) -> None:
        self._min_interval = 1.0 / max(rps, 0.1)
        self._lock = threading.Lock()
        self._next_allowed: float = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_allowed = max(now, self._next_allowed) + self._min_interval


_RAG_ASYNC_LIMITER = AsyncRateLimiter(CFG.rag_rps_limit)
_JUDGE_ASYNC_LIMITER = AsyncRateLimiter(CFG.judge_rps_limit)
_RAG_SYNC_LIMITER = SyncRateLimiter(CFG.rag_rps_limit)

_LOCAL_EMBED_MODEL = None
_LOCAL_EMBED_LOCK = threading.Lock()


def _resolve_device() -> str:
    if CFG.embedding_device != "auto":
        return CFG.embedding_device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_local_st_model():
    """Lazily load and cache SentenceTransformer model (e.g. BAAI/bge-m3 on RTX 3070)."""
    global _LOCAL_EMBED_MODEL
    if _LOCAL_EMBED_MODEL is not None:
        return _LOCAL_EMBED_MODEL
    with _LOCAL_EMBED_LOCK:
        if _LOCAL_EMBED_MODEL is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = _resolve_device()
            model_kwargs = {}
            if device == "cuda" and CFG.embedding_fp16:
                model_kwargs["torch_dtype"] = torch.float16
            print(
                f"[Embedding] Loading local model '{CFG.embedding_model}' on device='{device}' "
                f"(fp16={device == 'cuda' and CFG.embedding_fp16})..."
            )
            _LOCAL_EMBED_MODEL = SentenceTransformer(
                CFG.embedding_model,
                device=device,
                model_kwargs=model_kwargs,
            )
    return _LOCAL_EMBED_MODEL


def embed_texts_sync(texts: list[str]) -> np.ndarray:
    """Compute L2-normalized embeddings synchronously (shared by LightRAG, RAPTOR, baselines, GraphRAG server)."""
    if not texts:
        return np.zeros((0, CFG.embedding_dim), dtype=np.float32)

    cleaned = [t.replace("\n", " ") if isinstance(t, str) else str(t) for t in texts]

    if CFG.embedding_provider == "api":
        client = OpenAI(
            api_key=CFG.embedding_api_key or CFG.rag_api_key,
            base_url=CFG.embedding_api_base_url or CFG.rag_base_url,
            timeout=CFG.llm_timeout,
        )
        all_vecs = []
        for i in range(0, len(cleaned), CFG.embedding_batch_size):
            batch = cleaned[i : i + CFG.embedding_batch_size]
            resp = client.embeddings.create(model=CFG.embedding_model, input=batch)
            all_vecs.extend([d.embedding for d in resp.data])
        return np.asarray(all_vecs, dtype=np.float32)

    model = get_local_st_model()
    vecs = model.encode(
        cleaned,
        batch_size=CFG.embedding_batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)


async def embed_texts_async(texts: list[str]) -> np.ndarray:
    """Async wrapper running local/API embeddings in a worker thread so the event loop stays responsive."""
    return await asyncio.to_thread(embed_texts_sync, texts)


def _build_messages(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    return messages


def _strip_lightrag_internal_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter LightRAG-internal kwargs that OpenAI-compatible chat completions reject."""
    internal_keys = {
        "hashing_kv",
        "keyword_extraction",
        "enable_cot",
        "token_tracker",
        "_priority",
        "stream",
    }
    return {k: v for k, v in kwargs.items() if k not in internal_keys and v is not None}


async def _chat_complete_async(
    *,
    base_url: str,
    api_key: str,
    model: str,
    limiter: AsyncRateLimiter,
    tracker: MetricsTracker,
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, str]] | None = None,
    extra_body: dict[str, Any] | None = None,
    **kwargs: Any,
) -> str:
    if not api_key or "your-" in api_key.lower():
        raise ValueError(
            "API key is not configured. Please set RAG_LLM_API_KEY / JUDGE_LLM_API_KEY in `.env`."
        )

    messages = _build_messages(prompt, system_prompt, history_messages)
    api_kwargs = _strip_lightrag_internal_kwargs(kwargs)
    if extra_body:
        api_kwargs["extra_body"] = extra_body

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=CFG.llm_timeout,
        max_retries=0,
    )

    last_err: Exception | None = None
    try:
        for attempt in range(1, CFG.llm_max_retries + 1):
            await limiter.acquire()
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    **api_kwargs,
                )
                usage = getattr(resp, "usage", None)
                tracker.record(
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
                    calls=1,
                )
                if not getattr(resp, "choices", None):
                    raise RuntimeError("Empty choices returned by LLM API")
                content = resp.choices[0].message.content or ""
                return content
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_err = exc
                backoff = min(2.0 ** attempt, 30.0)
                print(
                    f"[WARN] LLM transient error ({type(exc).__name__}), "
                    f"retry {attempt}/{CFG.llm_max_retries} in {backoff:.1f}s..."
                )
                await asyncio.sleep(backoff)
            except Exception as exc:
                last_err = exc
                err_s = str(exc)
                status = getattr(exc, "status_code", None)
                is_transient = (
                    status in (408, 429, 500, 502, 503, 504)
                    or any(code in err_s for code in ("408", "429", "500", "502", "503", "504", "Empty choices"))
                )
                if attempt < CFG.llm_max_retries and is_transient:
                    backoff = min(2.0 ** attempt, 30.0)
                    print(
                        f"[WARN] LLM transient status/error ({type(exc).__name__}: {err_s[:80]}), "
                        f"retry {attempt}/{CFG.llm_max_retries} in {backoff:.1f}s..."
                    )
                    await asyncio.sleep(backoff)
                else:
                    tracker.record(calls=1, error=True)
                    raise
    finally:
        await client.close()

    tracker.record(calls=1, error=True)
    raise RuntimeError(f"LLM call failed after {CFG.llm_max_retries} attempts: {last_err}")


async def rag_llm_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, str]] | None = None,
    keyword_extraction: bool = False,
    **kwargs: Any,
) -> str:
    """Async RAG LLM function using Deploy Portal `deepseek-ai/deepseek-v4.1-flash-1017`."""
    return await _chat_complete_async(
        base_url=CFG.rag_base_url,
        api_key=CFG.rag_api_key,
        model=CFG.rag_model,
        limiter=_RAG_ASYNC_LIMITER,
        tracker=RAG_TRACKER,
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        extra_body={"enable_thinking": False},
        **kwargs,
    )


async def judge_llm_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, str]] | None = None,
    **kwargs: Any,
) -> str:
    """Async Judge LLM function using Deploy Portal `zai-org/glm-5.3-flash`."""
    return await _chat_complete_async(
        base_url=CFG.judge_base_url,
        api_key=CFG.judge_api_key,
        model=CFG.judge_model,
        limiter=_JUDGE_ASYNC_LIMITER,
        tracker=JUDGE_TRACKER,
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


def rag_llm_complete_sync(
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
) -> str:
    """Synchronous rate-limited RAG LLM helper (used by RAPTOR adapters)."""
    if not CFG.rag_api_key or "your-" in CFG.rag_api_key.lower():
        raise ValueError("Please set RAG_LLM_API_KEY in `.env`.")

    client = OpenAI(
        api_key=CFG.rag_api_key,
        base_url=CFG.rag_base_url,
        timeout=CFG.llm_timeout,
        max_retries=0,
    )
    messages = _build_messages(prompt, system_prompt)
    req_kwargs: dict[str, Any] = {
        "model": CFG.rag_model,
        "messages": messages,
        "temperature": temperature,
        "extra_body": {"enable_thinking": False},
    }
    if max_tokens is not None:
        req_kwargs["max_tokens"] = max_tokens

    last_err: Exception | None = None
    for attempt in range(1, CFG.llm_max_retries + 1):
        _RAG_SYNC_LIMITER.acquire()
        try:
            resp = client.chat.completions.create(**req_kwargs)
            usage = getattr(resp, "usage", None)
            RAG_TRACKER.record(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
                calls=1,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:
            last_err = exc
            backoff = min(2.0 ** attempt, 30.0)
            print(f"[WARN] Sync LLM retry {attempt}/{CFG.llm_max_retries}: {exc}")
            time.sleep(backoff)

    RAG_TRACKER.record(calls=1, error=True)
    raise RuntimeError(f"Sync LLM call failed: {last_err}")


# Unified grounded synthesis prompt shared identically across LightRAG (all modes),
# NaiveRAG, HyDE, RQ-RAG, and RAPTOR to eliminate prompt-strictness & verbosity bias.
UNIFIED_RAG_SYSTEM_PROMPT = """---Role---
You are an expert AI assistant tasked with answering complex questions using the provided retrieved knowledge context.

---Goal---
Generate a comprehensive, diverse, empowering, and well-structured response in multiple Markdown paragraphs that directly answers the user's question by synthesizing all relevant facts, themes, entities, and relationships present in the provided **Context**.

---Instructions---
1. Ground your answer in the provided **Context**. Synthesize insights across all relevant parts of the context to give a thorough and nuanced explanation.
2. If specific exact phrasing from the question does not appear verbatim, still synthesize the closest relevant concepts, themes, and evidence present in the context while noting any gaps transparently.
3. Organize the answer clearly with Markdown headings and concise bullet points where helpful. Keep the response focused, informative, and well-proportioned (roughly 350-550 words).
"""


async def create_lightrag_instance(working_dir: str | Path):
    """Instantiate and initialize a LightRAG instance aligned with Paper Section 9.1."""
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc

    wdir = Path(working_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    rag = LightRAG(
        working_dir=str(wdir),
        llm_model_func=rag_llm_complete,
        llm_model_name=CFG.rag_model,
        llm_model_max_async=CFG.rag_max_async,
        max_parallel_insert=4,
        chunk_token_size=CFG.chunk_size,
        chunk_overlap_token_size=CFG.chunk_overlap,
        entity_extract_max_gleaning=CFG.max_gleaning,
        top_k=CFG.top_k,
        chunk_top_k=CFG.chunk_top_k,
        max_total_tokens=CFG.max_total_tokens,
        embedding_func=EmbeddingFunc(
            embedding_dim=CFG.embedding_dim,
            max_token_size=CFG.embedding_max_tokens,
            func=embed_texts_async,
        ),
    )
    await rag.initialize_storages()
    return rag
