"""Politeness primitives.

A scraper that hammers an endpoint gets the whole project blocked, so limiting
is built into the client rather than left to each adapter to remember. Per-host
buckets, because one slow platform should not throttle requests to another.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx

from .config import settings

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


@dataclass
class TokenBucket:
    """Classic token bucket. Thread-safe so a pool can share one."""

    rate_per_second: float
    capacity: float = 1.0
    _tokens: float = field(default=1.0, init=False)
    _last: float = field(default_factory=time.monotonic, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def acquire(self) -> float:
        """Block until a token is available. Returns the seconds waited."""
        with self._lock:
            now = time.monotonic()
            self._tokens = min(
                self.capacity, self._tokens + (now - self._last) * self.rate_per_second
            )
            self._last = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return 0.0
            deficit = 1.0 - self._tokens
            wait = deficit / self.rate_per_second if self.rate_per_second > 0 else 0.0
            self._tokens = 0.0
            self._last = now + wait
        time.sleep(wait)
        return wait


class HostLimiter:
    """One bucket per host."""

    def __init__(self, rate_per_second: float | None = None) -> None:
        self.rate = rate_per_second or settings.requests_per_second
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def wait(self, url: str) -> float:
        host = urlparse(url).netloc or "default"
        with self._lock:
            bucket = self._buckets.get(host)
            if bucket is None:
                bucket = TokenBucket(self.rate)
                self._buckets[host] = bucket
        return bucket.acquire()


class PoliteClient:
    """httpx wrapper with rate limiting, retries and an honest User-Agent.

    Backoff honours ``Retry-After`` when a server sends it. Jitter is added so a
    fleet of these does not synchronise into a thundering herd — the failure mode
    that turns a polite client into an accidental load test.
    """

    def __init__(
        self,
        *,
        rate_per_second: float | None = None,
        max_retries: int = 3,
        timeout: float = 20.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.limiter = HostLimiter(rate_per_second)
        self.max_retries = max_retries
        base_headers = {"User-Agent": settings.user_agent}
        base_headers.update(headers or {})
        self._client = httpx.Client(timeout=timeout, headers=base_headers)

    def request(self, method: str, url: str, **kwargs) -> httpx.Response:
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self.limiter.wait(url)
            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt == self.max_retries:
                    raise
                self._sleep(attempt, None)
                continue

            if response.status_code in RETRY_STATUS and attempt < self.max_retries:
                log.warning(
                    "%s %s -> %s (attempt %d/%d)",
                    method,
                    url,
                    response.status_code,
                    attempt + 1,
                    self.max_retries,
                )
                self._sleep(attempt, response.headers.get("Retry-After"))
                continue

            return response

        raise last_error or RuntimeError(f"{method} {url} failed after retries")

    def get(self, url: str, **kwargs) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs) -> httpx.Response:
        return self.request("POST", url, **kwargs)

    def _sleep(self, attempt: int, retry_after: str | None) -> None:
        if retry_after:
            try:
                time.sleep(min(60.0, float(retry_after)))
                return
            except ValueError:
                pass
        backoff = min(30.0, (2**attempt)) + random.uniform(0, 0.5)
        time.sleep(backoff)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> PoliteClient:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
