"""Apertus client for the Keera gateway: OpenAI-compatible chat completions with disk cache, retry and concurrency.

The cache lives in `.cache/llm`, keyed on model, max tokens and messages. Temperature is 0.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
from pathlib import Path
from typing import Callable

from common.paths import CACHE_DIR, ROOT

log = logging.getLogger("relevance")  # keeps the logger name the relevance stage always used

GATEWAY_URL = "https://gateway.keera.ch/api/v1"
MODEL = "apertus-v1-5-70b"  # "apertus-v1-5-8b" for fast dev runs
MAX_TOKENS = 800


def cache_key(model: str, messages: list[dict], max_tokens: int = MAX_TOKENS) -> str:
    payload = json.dumps([model, max_tokens, messages], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class LLMClient:
    """OpenAI-compatible Chat Completions client with disk cache, retry and concurrency.

    `transport(payload) -> (status, headers, body_dict)` is injectable so tests need no network.
    Without a custom transport one `httpx.Client` is shared by all threads of the run, close it
    with `close()` or use the client as a context manager.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = MODEL,
        base_url: str = GATEWAY_URL,
        cache_dir: Path = CACHE_DIR,
        concurrency: int = 16,
        max_retries: int = 6,
        timeout: float = 180.0,
        transport: Callable[[dict], tuple[int, dict, dict]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.timeout = timeout
        self._transport = transport or self._http_transport
        self._sleep = sleep
        self._http = None
        self.stats = {"cache_hits": 0, "calls": 0, "retries": 0, "failures": 0}
        self.last_rate_limit: dict[str, str] = {}
        self.rate_limit_seen: dict[str, dict] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def _http_transport(self, payload: dict) -> tuple[int, dict, dict]:
        import httpx

        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=self.timeout, limits=httpx.Limits(max_connections=self.concurrency + 4)
                )
            http = self._http
        r = http.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            body = r.json()
        except ValueError:
            body = {}
        return r.status_code, dict(r.headers), body

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _record_rate_limit(self, headers: dict) -> None:
        rl = {k: v for k, v in headers.items() if k.lower().startswith("x-ratelimit")}
        if not rl:
            return
        log.info("rate limit: %s", rl)
        with self._lock:
            self.last_rate_limit = rl
            for k, v in rl.items():
                e = self.rate_limit_seen.setdefault(k.lower(), {"last": v, "min": None, "max": None})
                e["last"] = v
                try:
                    f = float(v)
                except ValueError:
                    continue
                e["min"] = f if e["min"] is None else min(e["min"], f)
                e["max"] = f if e["max"] is None else max(e["max"], f)

    def _write_cache(self, path: Path, content: str) -> None:
        """Atomic write: a crash or parallel reader never sees a partial file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps({"content": content}, ensure_ascii=False))
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def complete(self, messages: list[dict], max_tokens: int = MAX_TOKENS) -> str:
        """Return the assistant text for `messages`, from cache when available."""
        key = cache_key(self.model, messages, max_tokens)
        path = self._cache_path(key)
        if path.exists():
            try:
                content = json.loads(path.read_text())["content"]
            except (ValueError, KeyError, OSError):
                log.warning("unreadable cache entry %s, refetching", path.name)
            else:
                with self._lock:
                    self.stats["cache_hits"] += 1
                return content
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                status, headers, body = self._transport(payload)
            except Exception as exc:  # timeouts, connection errors
                status, headers, body = 599, {}, {"error": str(exc)}
            self._record_rate_limit(headers)
            content = None
            if status == 200:
                try:
                    content = body["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError, TypeError):
                    status = 598  # 200 without choices is a transient gateway fault
            if content is not None:
                self._write_cache(path, content)
                with self._lock:
                    self.stats["calls"] += 1
                return content
            retryable = status == 429 or status >= 500
            if not retryable or attempt == self.max_retries:
                raise RuntimeError(f"LLM call failed: HTTP {status} {str(body)[:200]}")
            with self._lock:
                self.stats["retries"] += 1
            wait = delay
            ra = headers.get("Retry-After") or headers.get("retry-after")
            if ra and str(ra).replace(".", "", 1).isdigit():
                wait = max(wait, float(ra))
            self._sleep(wait * random.uniform(0.75, 1.25))
            delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def rate_limit_summary(self) -> dict[str, dict]:
        """Last, min and max value per `X-RateLimit-*` header seen during the run (empty if none)."""
        return dict(self.rate_limit_seen)


def load_api_key() -> str | None:
    """`KEERA_API_KEY` from the environment or the repo `.env`, or None."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return os.environ.get("KEERA_API_KEY") or None


def _cache_miss(payload: dict) -> tuple[int, dict, dict]:
    raise RuntimeError("cache miss")


def make_client(model: str | None = None, concurrency: int = 8, cls: type | None = None, cache_only: bool = False, **kw):
    """Client for the Keera gateway. `LLM_NAME`, `LLM_BASE_URL`, `LLM_API_KEY` override the defaults.

    With `cache_only=True` no key is needed and no request is ever sent: a call that is not in the disk cache raises
    `RuntimeError("LLM call failed: HTTP 599 ... cache miss")` at once. Notebooks use it to run from the cache.
    """
    if cache_only:
        return (cls or LLMClient)(api_key="cache-only", model=model or os.environ.get("LLM_NAME") or MODEL,
                                  concurrency=concurrency, max_retries=0, transport=_cache_miss, **kw)
    key = os.environ.get("LLM_API_KEY") or load_api_key()
    if not key:
        raise SystemExit("no API key: set LLM_API_KEY or KEERA_API_KEY (see .env.example)")
    return (cls or LLMClient)(
        api_key=key,
        model=model or os.environ.get("LLM_NAME") or MODEL,
        base_url=os.environ.get("LLM_BASE_URL") or GATEWAY_URL,
        concurrency=concurrency,
        timeout=kw.pop("timeout", 300.0),
        **kw,
    )
