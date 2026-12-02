import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from company_context import private_slack_graph as graph


def record():
    return {"source_id": "slack:1", "source_type": "slack", "url": "https://example.slack.com/archives/C123/p123",
            "title": "Synthetic", "text": "A synthetic message", "author": None, "record_kind": "source",
            "collected_at": "2026-01-01T00:00:00+00:00", "updated_at": None, "occurred_at": None,
            "slack_conversation": {"id": "C123", "is_im": False, "is_mpim": False, "is_private": False}}


def test_only_authorized_slack_sources_and_canonical_links():
    payload = {"revision": "a" * 64, "records": [record()]}
    graph.snapshot(payload)
    for url in ("https://example.slack.com/archives/D123/p123", "https://evil.example/archives/C123/p123",
                "https://example.slack.com/archives/C123/p123?x=1"):
        payload["records"][0]["url"] = url
        with pytest.raises(ValueError):
            graph.snapshot(payload)
    payload["records"][0] = record()
    payload["records"][0]["slack_conversation"]["is_private"] = True
    with pytest.raises(ValueError):
        graph.snapshot(payload)


def test_output_sources_come_only_from_snapshot():
    corpus = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [record()]}))
    result = {"graph": [{"kind": "entity", "name": "Example", "description": "Derived", "sources": [
        {"url": record()["url"], "title": "untrusted"}, {"url": "https://evil.example", "title": "evil"}]}],
        "results": [{"url": record()["url"], "title": "untrusted", "text": "Original"}]}
    safe = graph.safe_results(result, corpus)
    assert safe["graph"][0]["sources"] == [{"url": record()["url"], "title": "Synthetic"}]
    assert safe["results"][0]["title"] == "Synthetic"


def test_fixed_chat_reasoning_option():
    models = graph.LocalModels(graph.CONFIG.copy())
    with patch.object(graph.context.Models, "request", new_callable=AsyncMock) as request:
        asyncio.run(models.request("chat", "/chat/completions", {"model": "fixed"}))
        assert request.await_args.args[2]["reasoning_effort"] == "none"


def test_failed_build_leaves_no_ready_candidate(tmp_path):
    async def fail(*args, **kwargs):
        (tmp_path / "index").mkdir()
        raise RuntimeError("synthetic sensitive details")
    with patch.object(graph.context, "build", side_effect=fail):
        with pytest.raises(RuntimeError):
            asyncio.run(graph.build(tmp_path, {"revision": "a" * 64, "records": [record()]}))
    assert not (tmp_path / "index").exists()
    assert not (tmp_path / "ready.json").exists()
