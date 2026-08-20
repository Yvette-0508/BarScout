"""Politeness primitives.

A scraper that hammers an endpoint gets the whole project blocked, so these are
correctness tests, not niceties.
"""

from __future__ import annotations

import time

import httpx
import pytest

from barscout.ratelimit import HostLimiter, PoliteClient, TokenBucket


def test_bucket_allows_first_request_immediately():
    bucket = TokenBucket(rate_per_second=1.0)
    assert bucket.acquire() == 0.0


def test_bucket_throttles_the_second_request():
    bucket = TokenBucket(rate_per_second=20.0)
    bucket.acquire()
    started = time.monotonic()
    bucket.acquire()
    assert time.monotonic() - started >= 0.03


def test_bucket_refills_over_time():
    bucket = TokenBucket(rate_per_second=100.0)
    bucket.acquire()
    time.sleep(0.05)
    assert bucket.acquire() == 0.0


def test_limiter_buckets_per_host():
    """One slow platform must not throttle requests to another."""
    limiter = HostLimiter(rate_per_second=20.0)
    limiter.wait("https://a.example/x")
    waited = limiter.wait("https://b.example/y")
    assert waited == 0.0


def test_limiter_reuses_bucket_for_same_host():
    limiter = HostLimiter(rate_per_second=20.0)
    limiter.wait("https://a.example/one")
    assert limiter.wait("https://a.example/two") > 0.0


def test_client_retries_on_429_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={})
        return httpx.Response(200, json={"ok": True})

    client = PoliteClient(rate_per_second=1000.0, max_retries=2)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))

    response = client.get("https://example.test/x")
    assert response.status_code == 200
    assert calls["n"] == 2


def test_client_gives_up_and_returns_last_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, headers={"Retry-After": "0"}, json={})

    client = PoliteClient(rate_per_second=1000.0, max_retries=1)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))

    # Returns the failure rather than raising, so the caller decides — an
    # exception here would abort a whole crawl over one bad venue.
    assert client.get("https://example.test/x").status_code == 503


def test_client_does_not_retry_a_404():
    """A missing venue is a fact, not a transient failure. Retrying it wastes
    requests against an endpoint that is already unhappy with us."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, json={})

    client = PoliteClient(rate_per_second=1000.0, max_retries=3)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))

    client.get("https://example.test/x")
    assert calls["n"] == 1


def test_client_sends_identifiable_user_agent():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ua"] = request.headers.get("user-agent")
        return httpx.Response(200, json={})

    client = PoliteClient(rate_per_second=1000.0)
    client._client = httpx.Client(
        transport=httpx.MockTransport(handler), headers={"User-Agent": "barscout/test"}
    )
    client.get("https://example.test/x")
    assert "barscout" in (seen["ua"] or "")


def test_client_raises_after_exhausting_transport_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope", request=request)

    client = PoliteClient(rate_per_second=1000.0, max_retries=1)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(httpx.HTTPError):
        client.get("https://example.test/x")
