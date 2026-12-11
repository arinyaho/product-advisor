"""Provider failures, billing bounds and explicit external processing authorization."""
from lightrag.utils import is_truncated_response

import asyncio
import json

import httpx
import pytest

from company_context.context import Models, ReplyRefused


def config():
    return {"external_provider": "openrouter", "chat_url": "https://openrouter.ai/api/v1", "embedding_url": "https://openrouter.ai/api/v1", "chat_model": "synthetic", "embedding_model": "synthetic", "dimensions": 2}


def test_budget_refuses_dispatch_and_failed_request_is_not_replayed(monkeypatch, tmp_path):
    calls = []
    async def fail(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("private provider response must not escape")
    monkeypatch.setattr(httpx.AsyncClient, "post", fail)
    async def run():
        provider = Models(config(), budget=.01)
        with pytest.raises(RuntimeError):
            await provider.embed(["synthetic text"])
        assert calls == []
        provider = Models(config(), receipts=tmp_path / "receipts.jsonl")
        for _ in range(2):
            with pytest.raises(RuntimeError) as error:
                await provider.embed(["synthetic text"])
            assert "private provider response" not in str(error.value)
        assert calls == [True]
        receipts = [json.loads(line) for line in (tmp_path / "receipts.jsonl").read_text().splitlines()]
        assert [row["status"] for row in receipts] == ["pending_cost_unknown", "failed_cost_unknown"]
        assert [row["call"] for row in receipts] == [1, 1]
        assert "synthetic text" not in json.dumps(receipts)
        restarted = Models(config(), receipts=tmp_path / "receipts.jsonl")
        assert restarted.failed and restarted.calls == 1
        with pytest.raises(RuntimeError):
            await restarted.embed(["do not replay"])
        assert calls == [True]
    asyncio.run(run())


def test_embedding_response_membership_and_actual_usage(monkeypatch, tmp_path):
    payloads = []
    async def post(self, url, **kwargs):
        payloads.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={"data": [{"index": 1, "embedding": [0., 1.]}, {"index": 0, "embedding": [1., 0.]}], "usage": {"cost": .001}})
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    async def run():
        provider = Models(config(), receipts=tmp_path / "receipts.jsonl")
        result = await provider.embed(["first source", "second source"])
        assert result.tolist() == [[1., 0.], [0., 1.]]
        assert payloads[0]["input"] == ["first source", "second source"]
        assert provider.spend.cost == pytest.approx(.001)
    asyncio.run(run())


def test_truncated_extraction_is_rejected(monkeypatch, tmp_path):
    async def post(self, url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [{"finish_reason": "length", "message": {"content": "partial graph"}}]})
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    async def run():
        provider = Models(config(), receipts=tmp_path / "receipts.jsonl")
        with pytest.raises(RuntimeError, match="truncated"):
            await provider.extract("synthetic input")
        assert provider.failed
        assert provider.calls == 1
        restarted = Models(config(), receipts=tmp_path / "receipts.jsonl")
        assert restarted.failed
        with pytest.raises(RuntimeError, match="no automatic replay"):
            await restarted.extract("do not replay")
    asyncio.run(run())


def test_reviewed_failure_retains_its_reserved_cost_and_original_receipt(tmp_path):
    path = tmp_path / "receipts.jsonl"
    failed = {"call": 1, "status": "failed_cost_unknown", "charged_or_estimated_usd": .02}
    path.write_text(json.dumps(failed) + "\n")
    assert Models(config(), receipts=path).failed
    reviewed = {**failed, "status": "reviewed_failure_cost_reserved", "operator_review": "Independent diagnostic succeeded; authorize one new query attempt."}
    with path.open("a") as stream:
        stream.write(json.dumps(reviewed) + "\n")
    reopened = Models(config(), receipts=path, budget=.03)
    assert not reopened.failed
    assert reopened.spend.cost == pytest.approx(.02)
    assert reopened.calls == 1
    with pytest.raises(RuntimeError, match="limit"):
        reopened.reserve("synthetic", "/embeddings", .02)
    assert json.loads(path.read_text().splitlines()[0]) == failed


def test_chat_fallback_keeps_model_price_ceiling_and_actual_usage(monkeypatch, tmp_path):
    value = config()
    ceiling = {"model": "synthetic", "context_tokens": 1_000_000, "max_price": {"prompt": .5, "completion": 2.5, "request": 0}, "cache_multiplier": 2}
    value["cost_ceiling"] = {"chat": ceiling}
    payloads = []

    async def post(self, url, **kwargs):
        payloads.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [{"finish_reason": "stop", "message": {"content": "complete"}}], "usage": {"cost": .001}})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    provider = Models(value, receipts=tmp_path / "receipts")
    assert asyncio.run(provider.extract("synthetic")) == "complete"
    assert len(payloads) == 1
    assert payloads[0]["model"] == "synthetic"
    assert payloads[0]["provider"] == {"max_price": ceiling["max_price"], "allow_fallbacks": True, "require_parameters": True}
    assert payloads[0]["max_tokens"] == 8192
    restored = Models(value, receipts=tmp_path / "receipts")
    assert restored.spend.cost == pytest.approx(.001) and not restored.failed


def test_http_error_retains_only_safe_diagnostics_and_still_stops_replay(monkeypatch, tmp_path):
    calls = []

    async def post(self, url, **kwargs):
        calls.append(True)
        return httpx.Response(429, request=httpx.Request("POST", url), headers={"Retry-After": "60", "X-RateLimit-Limit": "100", "X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1795708800000", "X-Private": "private-header"}, json={"error": {"message": "private-message", "metadata": {"error_type": "rate_limit_exceeded", "limit_source": "openrouter_in_flight_budget", "reason": "in_flight_budget_exhausted", "provider_code": "private-code", "flagged_input": "private-input"}}})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    provider = Models(config(), receipts=tmp_path / "receipts")
    with pytest.raises(RuntimeError, match="Configured model request failed"):
        asyncio.run(provider.extract("synthetic"))
    rows = [json.loads(line) for line in provider.receipts.read_text().splitlines()]
    assert [row["status"] for row in rows] == ["pending_cost_unknown", "failed_cost_unknown"]
    assert rows[-1]["http_status"] == 429 and rows[-1]["error_type"] == "HTTPStatusError"
    assert rows[-1]["failure_metadata"] == {"retry-after": 60, "x-ratelimit-limit": 100, "x-ratelimit-remaining": 0, "x-ratelimit-reset": 1795708800000, "error_type": "rate_limit_exceeded", "limit_source": "openrouter_in_flight_budget", "reason": "in_flight_budget_exhausted", "provider_code_present": True}
    assert "private-" not in provider.receipts.read_text()
    restored = Models(config(), receipts=provider.receipts)
    assert restored.failed and restored.spend.cost == .1
    with pytest.raises(RuntimeError, match="no automatic replay"):
        asyncio.run(restored.extract("do not replay"))
    assert calls == [True]


@pytest.mark.parametrize("body, expected", [(b"not json", {}), (b"[]", {}), (b'{"error": null}', {}), (b'{"error": {"metadata": []}}', {}), (b'{"error": {"metadata": {"provider_code": 42}}}', {"provider_code_present": True}), (b'{"error": {"metadata": {"error_type": ["private"], "limit_source": "private-limit", "reason": "private-reason", "provider_code": {"private": true}}}}', {"provider_code_present": True})])
def test_malformed_error_diagnostics_do_not_mask_failure_or_leak(monkeypatch, tmp_path, body, expected):
    async def post(self, url, **kwargs):
        return httpx.Response(429, request=httpx.Request("POST", url), headers={"Retry-After": "private-header", "X-RateLimit-Limit": "9" * 100, "X-RateLimit-Remaining": "-1", "X-RateLimit-Reset": "NaN"}, content=body)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    provider = Models(config(), receipts=tmp_path / "receipts")
    with pytest.raises(RuntimeError, match="Configured model request failed"):
        asyncio.run(provider.extract("synthetic"))
    row = json.loads(provider.receipts.read_text().splitlines()[-1])
    assert row["status"] == "failed_cost_unknown" and row["error_type"] == "HTTPStatusError"
    assert row["charged_or_estimated_usd"] == .1
    if expected:
        assert row["failure_metadata"] == expected
    else:
        assert "failure_metadata" not in row
    assert "private" not in provider.receipts.read_text()


@pytest.mark.parametrize(
    "statuses, retry_after, budget, expected_waits, expected_outcomes",
    [
        ([429, 200], "45", .05, [1, 45], ["rate_limited_cost_reserved", "completed"]),
        ([429] * 5, None, .12, [1, 30, 60, 120, 240], ["rate_limited_cost_reserved"] * 4 + ["failed_cost_unknown"]),
        ([429], "241", .05, [1], ["failed_cost_unknown"]),
        ([429], None, .03, [1, 30], ["rate_limited_cost_reserved"]),
    ],
)
def test_ingestion_embedding_429_uses_bounded_paid_retries(
    monkeypatch, tmp_path, statuses, retry_after, budget, expected_waits, expected_outcomes
):
    requests, waits, authorizations = [], [], []

    async def post(self, url, **kwargs):
        requests.append(kwargs["json"]["input"])
        status = statuses[len(requests) - 1]
        headers = {"Retry-After": retry_after} if retry_after else {}
        return httpx.Response(
            status, request=httpx.Request("POST", url), headers=headers,
            json={"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}], "usage": {"cost": .001}},
        )

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    provider = Models(
        config(), receipts=tmp_path / "receipts", budget=budget,
        authorize=lambda: authorizations.append(True), ingestion=True,
    )
    inputs = ["first source", "second source"]
    if statuses[-1] == 200:
        assert asyncio.run(provider.embed(inputs)).tolist() == [[1., 0.], [0., 1.]]
    else:
        with pytest.raises(RuntimeError):
            asyncio.run(provider.embed(inputs))
    receipts = [json.loads(line) for line in provider.receipts.read_text().splitlines()]
    assert requests == [inputs] * len(statuses)
    expected_authorizations = len(statuses) + (budget == .03)
    assert len(authorizations) == expected_authorizations
    assert waits == expected_waits
    assert [row["status"] for row in receipts[1::2]] == expected_outcomes
    assert [row["call"] for row in receipts[1::2]] == list(range(1, len(statuses) + 1))
    restored = Models(config(), receipts=provider.receipts)
    expected_cost = sum(.001 if status == 200 else .02 for status in statuses)
    assert restored.spend.cost == pytest.approx(expected_cost)
    assert restored.failed == (expected_outcomes[-1] == "failed_cost_unknown")


def test_embedding_429_retry_rechecks_source_access(monkeypatch, tmp_path):
    authorized, requests = True, []

    def authorize():
        if not authorized:
            raise PermissionError

    async def post(self, url, **kwargs):
        requests.append(kwargs["json"]["input"])
        return httpx.Response(429, request=httpx.Request("POST", url))

    async def sleep(delay):
        nonlocal authorized
        if delay >= 30:
            authorized = False

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    provider = Models(config(), receipts=tmp_path / "receipts", authorize=authorize, ingestion=True)
    with pytest.raises(RuntimeError, match="Source access changed"):
        asyncio.run(provider.embed(["authorized before backoff"]))
    assert requests == [["authorized before backoff"]]
    assert provider.saw_access_denial


@pytest.mark.parametrize("local_status", [200, 503])
def test_embedding_429_uses_local_fallback_without_cloud_credentials(
    monkeypatch, tmp_path, local_status
):
    value = {**config(), "embedding_fallback_url": "http://127.0.0.1:8772/v1"}
    key = tmp_path / "fake-key"
    key.write_text("synthetic-test-value")
    value["embedding_key_file"] = str(key)
    requests, access_checks, waits = [], [], []
    inputs = ["second source", "first source"]
    response = {"data": [{"index": 1, "embedding": [1, 0]}, {"index": 0, "embedding": [0, 1]}]}

    async def post(self, url, **kwargs):
        requests.append((url, kwargs.get("headers", {}), kwargs["json"]))
        request = httpx.Request("POST", url)
        if len(requests) == 1:
            headers = {"Retry-After": "300"} if local_status == 200 else {}
            return httpx.Response(429, request=request, headers=headers)
        if url.startswith("http://127.0.0.1:"):
            return httpx.Response(local_status, request=request, json=response)
        return httpx.Response(200, request=request, json=response)

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    receipts = tmp_path / "receipts"
    provider = Models(value, receipts=receipts, authorize=lambda: access_checks.append(True), ingestion=True)
    assert asyncio.run(provider.embed(inputs)).tolist() == [[0., 1.], [1., 0.]]
    remote = "https://openrouter.ai/api/v1/embeddings"
    paths = [remote, "http://127.0.0.1:8772/v1/embeddings"]
    if local_status == 503:
        paths.append(remote)
    assert [request[0] for request in requests] == paths
    assert requests[0][1] == {"Authorization": "Bearer synthetic-test-value"}
    assert requests[1][1] == {}
    assert requests[1][2] == {"model": "synthetic", "input": inputs}
    assert len(access_checks) == len(paths)
    assert waits == ([1] if local_status == 200 else [1, 30])
    rows = [json.loads(line) for line in receipts.read_text().splitlines()]
    assert rows[1]["status"] == "rate_limited_cost_reserved"
    assert rows[1]["local_fallback"] == ("completed" if local_status == 200 else "HTTPStatusError")
    assert rows[1]["charged_or_estimated_usd"] == .02
    assert not Models(value, receipts=receipts).failed


def test_a_paced_embedding_call_ends_within_its_call_seconds(monkeypatch, tmp_path):
    value = {**config(), "embedding_fallback_url": "http://127.0.0.1:8772/v1"}
    elapsed = 0

    async def post(self, url, **kwargs):
        # Every answer arrives at the end of its timeout: the primary's 429 and the local fallback's 503.
        nonlocal elapsed
        elapsed += kwargs.get("timeout", self.timeout.read)
        status = 503 if url.startswith("http://127.0.0.1:") else 429
        return httpx.Response(status, request=httpx.Request("POST", url), headers={"Retry-After": "240"})

    async def sleep(delay):
        nonlocal elapsed
        elapsed += delay

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    provider = Models(value, receipts=tmp_path / "receipts", authorize=lambda: None, ingestion=True)
    with pytest.raises(RuntimeError):
        asyncio.run(provider.embed(["synthetic input"]))
    assert elapsed == provider.call_seconds("embedding") == 1891


def test_embedding_fallback_accepts_any_administrator_endpoint():
    value = {**config(), "embedding_fallback_url": "https://backup.example.com/v1/"}
    assert Models(value).embedding_fallback_url == "https://backup.example.com/v1"


@pytest.mark.parametrize(
    "finish, content, refusal, retry",
    [
        ("error", "private partial response", None, True),
        ("stop", "  ", None, True),
        ("length", "private partial response", None, True),
        ("content_filter", "", None, False),
        ("stop", "", "private refusal", False),
    ],
)
def test_authorized_chat_retries_only_transient_incomplete_responses(
    monkeypatch, tmp_path, finish, content, refusal, retry
):
    calls, waits, authorizations = [], [], []

    async def post(self, url, **kwargs):
        calls.append(kwargs["json"]["messages"])
        choice = {"finish_reason": finish, "message": {"content": content, "refusal": refusal}}
        if len(calls) == 2:
            choice = {"finish_reason": "stop", "native_finish_reason": "STOP", "message": {"content": "complete graph"}}
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [choice], "usage": {"cost": .001, "completion_tokens": 4},
        })

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    ledger = tmp_path / "receipts"
    model = Models(config(), receipts=ledger, budget=.21, authorize=lambda: authorizations.append(True), ingestion=True)
    if retry:
        assert asyncio.run(model.extract("exact synthetic query")) == "complete graph"
    else:
        with pytest.raises(RuntimeError, match="empty or truncated"):
            asyncio.run(model.extract("exact synthetic query"))
    expected = [{"role": "user", "content": "exact synthetic query"}]
    assert calls == [expected] * (2 if retry else 1)
    assert len(authorizations) == len(calls)
    assert waits == ([5] if retry else [])
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert rows[1]["finish_reason"] == finish
    assert rows[1]["has_content"] == bool(content.strip())
    assert rows[1]["refusal_present"] == bool(refusal)
    assert "private" not in ledger.read_text()
    assert rows[1]["status"] == ("chat_retry_cost_reserved" if retry else "invalid_response")
    restored = Models(config(), receipts=ledger)
    assert restored.failed is not retry
    assert restored.spend.cost == pytest.approx(.101 if retry else .001)


def test_chat_retry_rechecks_budget_and_stops_after_one_retry(monkeypatch, tmp_path):
    calls = []

    async def post(self, url, **kwargs):
        calls.append(kwargs["json"]["messages"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "error", "message": {"content": "partial"}}],
            "usage": {"cost": .001},
        })

    async def sleep(delay):
        assert delay == 5

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    for budget, after in ((.15, 1), (.21, 2)):
        calls.clear()
        model = Models(config(), budget=budget, receipts=tmp_path / str(budget), authorize=lambda: None, ingestion=True)
        with pytest.raises(RuntimeError):
            asyncio.run(model.extract("same initial request"))
        assert calls == [[{"role": "user", "content": "same initial request"}]] * after


def test_chat_http_429_does_not_enter_embedding_retry(monkeypatch, tmp_path):
    async def post(self, url, **kwargs):
        return httpx.Response(429, request=httpx.Request("POST", url))

    waits = []

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    ledger = tmp_path / "receipts"
    provider = Models(config(), receipts=ledger, authorize=lambda: None, ingestion=True)
    with pytest.raises(RuntimeError, match="Configured model request failed"):
        asyncio.run(provider.extract("synthetic"))
    assert waits == []
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [row["status"] for row in rows] == ["pending_cost_unknown", "failed_cost_unknown"]
    assert rows[-1]["endpoint"] == "/chat/completions" and rows[-1]["http_status"] == 429


@pytest.mark.parametrize("cloud_status, local_status", [(200, None), (429, 200), (429, 503)])
def test_serving_embedding_has_no_ingestion_delay_or_cloud_retries(
    monkeypatch, tmp_path, cloud_status, local_status
):
    routes, waits = [], []
    cloud = "https://openrouter.ai/api/v1/embeddings"
    local = "http://127.0.0.1:8772/v1/embeddings"

    async def post(self, url, **kwargs):
        routes.append(url)
        status = cloud_status if url == cloud else local_status
        return httpx.Response(status, request=httpx.Request("POST", url), json={
            "data": [{"index": 0, "embedding": [1, 0]}], "usage": {"cost": .001},
        })

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    provider = Models(
        {**config(), "embedding_fallback_url": "http://127.0.0.1:8772/v1"},
        receipts=tmp_path / "receipts", budget=1,
    )
    provider.authorize = lambda: None
    if local_status == 503:
        with pytest.raises(RuntimeError, match="Configured model request failed"):
            asyncio.run(provider.embed(["synthetic search"]))
    else:
        assert asyncio.run(provider.embed(["synthetic search"])).tolist() == [[1., 0.]]
    assert routes == ([cloud] if cloud_status == 200 else [cloud, local])
    assert waits == []


@pytest.mark.parametrize("choice", [
    {"finish_reason": "stop"},
    {"finish_reason": "stop", "message": {"content": [{"type": "refusal", "refusal": "private refusal"}]}},
    {"finish_reason": "stop", "native_finish_reason": "overloaded_error", "message": {"content": "private partial"}},
    {"finish_reason": "stop", "native_finish_reason": "MAX_TOKENS", "message": {"content": "private partial"}},
    {"finish_reason": "stop", "native_finish_reason": {"code": "overloaded_error"}, "message": {"content": "private partial"}},
])
def test_ambiguous_stop_or_refusal_never_succeeds_or_retries(monkeypatch, tmp_path, choice):
    calls = []

    async def post(self, url, **kwargs):
        calls.append(kwargs["json"]["messages"])
        selected = choice if len(calls) == 1 else {"finish_reason": "stop", "message": {"content": "valid retry"}}
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [selected], "usage": {"cost": .001},
        })

    async def sleep(delay):
        pass

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    ledger = tmp_path / "receipts"
    provider = Models(config(), receipts=ledger, authorize=lambda: None, ingestion=True)
    with pytest.raises(RuntimeError, match="empty or truncated"):
        asyncio.run(provider.extract("synthetic"))
    assert calls == [[{"role": "user", "content": "synthetic"}]]
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert rows[-1]["status"] == "invalid_response"
    assert "private" not in ledger.read_text()


def test_unknown_external_provider_is_rejected():
    with pytest.raises(ValueError, match="external_provider"):
        Models({**config(), "external_provider": "openroutr"})


def test_model_client_never_follows_redirects_or_reads_proxy_env(monkeypatch):
    seen = {}
    real = httpx.AsyncClient
    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs, transport=httpx.MockTransport(lambda request: httpx.Response(302, headers={"Location": "https://elsewhere.example/"})))
    monkeypatch.setattr(httpx, "AsyncClient", spy)
    with pytest.raises(RuntimeError):
        asyncio.run(Models(config()).embed(["synthetic text"]))
    assert seen["follow_redirects"] is False and seen["trust_env"] is False


@pytest.mark.parametrize("model, thinking, budget", [
    ("claude-haiku-5-5", {"type": "disabled"}, 16384), ("claude-opus-5-5", None, 8192)])
def test_extraction_turns_off_haiku_thinking_and_raises_its_output_budget_on_the_anthropic_api(
        monkeypatch, model, thinking, budget):
    payloads = []

    async def post(self, url, **kwargs):
        payloads.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "stop", "message": {"content": "complete graph"}}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    value = {**config(), "chat_url": "https://api.anthropic.com/v1", "chat_model": model}
    del value["external_provider"]
    assert asyncio.run(Models(value).extract("synthetic input")) == "complete graph"
    assert payloads[0].get("thinking") == thinking
    assert payloads[0]["max_tokens"] == budget


@pytest.mark.parametrize("finishes, cut_off, result", [
    (["length", "stop"], "first record\nsecond rec", "complete graph"),
    (["length", "length"], "first record\nsecond rec", "first record"),
    (["length", "length"], "first rec", None),
])
def test_a_graph_build_asks_once_more_when_an_extraction_is_cut_off_then_keeps_its_complete_lines(
        monkeypatch, tmp_path, finishes, cut_off, result):
    calls, waits = [], []

    async def post(self, url, **kwargs):
        calls.append(url)
        finish = finishes[len(calls) - 1]
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [
            {"finish_reason": finish, "message": {"content": "complete graph" if finish == "stop" else cut_off}}]})

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    value = {**config(), "chat_url": "https://api.anthropic.com/v1", "chat_model": "claude-haiku-5-5"}
    del value["external_provider"]
    model = Models(value, receipts=tmp_path / "receipts", ingestion=True)
    if result:
        output = asyncio.run(model.extract("synthetic input"))
        assert output == result
        assert is_truncated_response(output) is (result == "first record")
    else:
        with pytest.raises(RuntimeError, match="empty or truncated"):
            asyncio.run(model.extract("synthetic input"))
    assert (len(calls), waits, model.failed) == (2, [5], result is None)
    rows = [json.loads(line) for line in (tmp_path / "receipts").read_text().splitlines()]
    assert rows[-1].get("cut_off_reply_used", False) is (result == "first record")


@pytest.mark.parametrize("replies, result", [(["timeout", "stop"], "complete graph"), (["timeout", "timeout"], None)])
def test_a_graph_build_asks_once_more_when_an_extraction_times_out(monkeypatch, tmp_path, replies, result):
    calls, waits = [], []

    async def post(self, url, **kwargs):
        calls.append(url)
        if replies[len(calls) - 1] == "timeout":
            raise httpx.ReadTimeout("synthetic", request=httpx.Request("POST", url))
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [
            {"finish_reason": "stop", "message": {"content": "complete graph"}}]})

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    value = {**config(), "chat_url": "https://api.anthropic.com/v1", "chat_model": "claude-haiku-5-5"}
    del value["external_provider"]
    model = Models(value, receipts=tmp_path / "receipts", ingestion=True)
    if result:
        assert asyncio.run(model.extract("synthetic input")) == result
    else:
        with pytest.raises(RuntimeError):
            asyncio.run(model.extract("synthetic input"))
    assert (len(calls), waits, model.failed) == (2, [5], result is None)


def test_a_source_call_answered_empty_after_its_retry_fails_only_that_call(monkeypatch, tmp_path):
    async def post(self, url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [{"finish_reason": "stop", "message": {"content": ""}}]})
    async def wait(seconds):
        pass
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(asyncio, "sleep", wait)
    async def run():
        provider = Models(config(), receipts=tmp_path / "receipts.jsonl", ingestion=True)
        with pytest.raises(ReplyRefused):
            await provider.extract("synthetic input", source_call=True)
        assert not provider.failed
        assert not Models(config(), receipts=tmp_path / "receipts.jsonl").failed
    asyncio.run(run())
