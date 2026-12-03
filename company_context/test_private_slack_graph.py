import asyncio
import json
from io import StringIO
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from company_context import private_slack_graph as graph
from company_context.test_native import SyntheticModels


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


def test_build_failure_reports_only_failure_category_and_last_progress(tmp_path):
    async def fail(_source, index, models, **_kwargs):
        index.mkdir()
        (index / "progress.json").write_text('{"completed_sources": 1, "total_sources": 2}')
        models.record_receipt({"call": 1, "status": "failed_cost_unknown", "error_type": "ReadTimeout"})
        raise RuntimeError("private diagnostic")

    with patch.object(graph.context, "build", side_effect=fail):
        with pytest.raises(graph.BuildFailure) as raised:
            asyncio.run(graph.build(tmp_path, {"revision": "a" * 64, "records": [record()]}))
    assert raised.value.result == {"error": "local_model_timeout", "processed_count": 1, "total_count": 2}
    assert not (tmp_path / "index").exists()


def published_generation(path, rows):
    path.mkdir(mode=0o700)
    index = path / "index"
    index.mkdir(mode=0o700)
    workspace = index / "index" / "company-context"
    workspace.mkdir(mode=0o700, parents=True)
    (path / "ready.json").write_text("{}")
    prior = {"principal": "private-slack-owner", "records": rows}
    (index / "ready.json").write_text(json.dumps({"snapshot": graph.context.digest(prior)}))
    (index / "snapshot.json").write_text(json.dumps(prior))
    return path


def test_batch_reuses_verified_generation_and_preserves_unchanged_record_identity(tmp_path):
    original = record()
    edited = {**record(), "source_id": "slack:2", "url": "https://example.slack.com/archives/C123/p124"}
    previous = published_generation(tmp_path / "previous", [original, edited])
    edited = {**edited, "text": "Changed body", "collected_at": "2026-02-01T00:00:00+00:00"}
    refreshed = {**original, "collected_at": edited["collected_at"]}
    added = {**record(), "source_id": "slack:3", "url": "https://example.slack.com/archives/C123/p125"}
    candidate = tmp_path / "candidate"
    candidate.mkdir(mode=0o700)
    graph_store = SimpleNamespace(get_all_nodes=AsyncMock(return_value=[]), get_all_edges=AsyncMock(return_value=[]))
    rag = SimpleNamespace(chunk_entity_relation_graph=graph_store)
    corpus = SimpleNamespace(records=[original, edited, added], chunks=[1, 2, 3])
    with patch.object(graph.context, "build", new_callable=AsyncMock) as build, \
            patch.object(graph.context, "open_index", AsyncMock(return_value=(corpus, rag))), \
            patch.object(graph.context, "close_engine", new_callable=AsyncMock):
        result = asyncio.run(graph.build_batch(candidate, {"revision": "a" * 64,
                             "records": [refreshed, edited, added], "previous": str(previous)}))
    assert build.await_args.args[0]["records"] == [original, edited, added]
    assert build.await_args.kwargs["previous"] == previous / "index"
    assert result["source_count"] == 3
    assert json.loads((candidate / "ready.json").read_text()) == result


@pytest.mark.parametrize("kind", ("relative", "self", "outside", "symlink", "unready", "tampered", "public"))
def test_batch_rejects_unverified_previous_generation(tmp_path, kind):
    candidate = tmp_path / "candidate"
    candidate.mkdir(mode=0o700)
    previous = published_generation(tmp_path / "previous", [record()])
    if kind == "relative":
        previous = previous.name
    elif kind == "self":
        previous = candidate
    elif kind == "outside":
        previous = previous / "index"
    elif kind == "symlink":
        link = tmp_path / "symlink"
        link.symlink_to(previous, target_is_directory=True)
        previous = link
    elif kind == "unready":
        (previous / "ready.json").unlink()
    elif kind == "tampered":
        (previous / "index" / "snapshot.json").write_text(json.dumps({"records": []}))
    elif kind == "public":
        previous.chmod(0o755)
    with patch.object(graph.context, "build", new_callable=AsyncMock) as build:
        with pytest.raises(ValueError):
            asyncio.run(graph.build_batch(candidate, {"revision": "a" * 64,
                                 "records": [record()], "previous": str(previous)}))
    build.assert_not_awaited()
    assert not (candidate / "index").exists()


def test_failed_batch_does_not_touch_previous_generation(tmp_path):
    previous = published_generation(tmp_path / "previous", [record()])
    before = (previous / "index" / "snapshot.json").read_bytes()
    candidate = tmp_path / "candidate"
    candidate.mkdir(mode=0o700)

    async def fail(source, index, models, *, previous):
        index.mkdir()
        raise RuntimeError("synthetic failure")

    with patch.object(graph.context, "build", side_effect=fail):
        with pytest.raises(RuntimeError):
            asyncio.run(graph.build_batch(candidate, {"revision": "a" * 64,
                                 "records": [record()], "previous": str(previous)}))
    assert (previous / "ready.json").is_file()
    assert (previous / "index" / "snapshot.json").read_bytes() == before
    assert not (candidate / "index").exists()
    assert not (candidate / "ready.json").exists()


def test_cli_dispatches_build_batch(tmp_path, monkeypatch):
    payload = {"revision": "a" * 64, "records": [record()]}
    monkeypatch.setattr(sys, "argv", ["private_slack_graph", "--root", str(tmp_path), "build-batch"])
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(payload)))
    monkeypatch.setattr(graph.os, "umask", lambda _: None)
    with patch.object(graph, "build_batch", new_callable=AsyncMock, return_value={"source_count": 1}) as batch:
        assert graph.main() == {"source_count": 1}
    batch.assert_awaited_once_with(tmp_path, payload)


def test_cli_help_advertises_build_batch_to_callers():
    process = subprocess.run([sys.executable, "-B", graph.__file__, "--help"],
                             check=True, capture_output=True, text=True)
    assert "{build,build-batch,search}" in process.stdout


def test_native_batch_reopens_previous_and_extracts_only_new_source(tmp_path):
    prompts = []

    class Models(SyntheticModels):
        def __init__(self, *args, **kwargs):
            self.calls = 0

        async def extract(self, prompt, *args, **kwargs):
            prompts.append(prompt)
            return await super().extract(prompt, *args, **kwargs)

    async def run():
        original = {**record(), "text": "Original accepted pilot proposal"}
        refreshed = {**original, "collected_at": "2026-02-01T00:00:00+00:00"}
        added = {**record(), "source_id": "slack:2", "url": "https://example.slack.com/archives/C123/p124",
                 "text": "New pilot approval decision"}
        previous, candidate = tmp_path / "batch-1", tmp_path / "batch-2"
        previous.mkdir(mode=0o700)
        candidate.mkdir(mode=0o700)
        first = await graph.build_batch(previous, {"revision": "a" * 64, "records": [original]})
        assert first["source_count"] == 1
        assert any(original["text"] in prompt for prompt in prompts)
        prompts.clear()
        second = await graph.build_batch(candidate, {"revision": "b" * 64,
                                         "records": [refreshed, added], "previous": str(previous)})
        assert second["source_count"] == 2
        assert any(added["text"] in prompt for prompt in prompts)
        assert all(original["text"] not in prompt for prompt in prompts)
        for root, records in ((previous, [original]), (candidate, [original, added])):
            result = await graph.search(root, {"query": "Pilot evaluation"})
            assert {row["url"] for row in result["results"]} == {row["url"] for row in records}

    with patch.object(graph, "LocalModels", Models):
        asyncio.run(run())
