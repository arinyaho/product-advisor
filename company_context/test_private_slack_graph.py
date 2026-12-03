import asyncio
import json
from io import StringIO
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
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
    assert "{build,build-batch,search,profile}" in process.stdout
    assert "--model-settings-root" in process.stdout


def test_configured_profile_returns_only_public_identity_and_gates_external(tmp_path, monkeypatch):
    root, candidate = tmp_path / "settings", tmp_path / "candidate"
    root.mkdir(mode=0o700)
    openrouter = graph.private_textbooks.OPENROUTER
    local = graph.private_textbooks.LOCAL_OLLAMA
    monkeypatch.setenv("PRODUCT_ADVISOR_MODEL_BASES", f"{local},{openrouter}")
    configured = {**graph.private_textbooks.OPENROUTER_DEFAULT, "embedding_backup_url": local,
                  "chat_key": "synthetic secret one", "embedding_key": "synthetic secret two"}
    graph.private_textbooks.write(root / "settings.json", configured)
    cli = [sys.executable, "-B", graph.__file__, "--root", str(candidate), "--model-settings-root", str(root)]
    failure = subprocess.run([*cli, "profile"], capture_output=True, text=True)
    assert failure.returncode == 1
    assert json.loads(failure.stdout) == {"error": "graph_external_models_disabled"}
    allowed = subprocess.run([*cli, "--permit-external-models", "profile"],
                             check=True, capture_output=True, text=True)
    body = json.loads(allowed.stdout)
    assert list(body) == ["profile_id"]
    assert len(body["profile_id"]) == 64
    assert "secret" not in allowed.stdout


def test_build_pins_profile_and_search_uses_frozen_models(tmp_path):
    settings_root, candidate = tmp_path / "settings", tmp_path / "candidate"
    settings_root.mkdir(mode=0o700)
    candidate.mkdir(mode=0o700)
    settings_file = settings_root / "settings.json"
    settings = {**graph.CONFIG, "embedding_key": "synthetic-embedding"}
    graph.private_textbooks.write(settings_file, settings)
    profile = graph.configured_profile(settings_root, False)
    request = {"revision": "a" * 64, "records": [record()], "profile_id": profile[0]}
    graph_store = SimpleNamespace(get_all_nodes=AsyncMock(return_value=[]), get_all_edges=AsyncMock(return_value=[]))
    rag = SimpleNamespace(chunk_entity_relation_graph=graph_store)
    corpus = SimpleNamespace(records={"slack:1": record()}, chunks=[1])
    with patch.object(graph.context, "build", new_callable=AsyncMock) as build, \
            patch.object(graph.context, "open_index", AsyncMock(return_value=(corpus, rag))) as open_index, \
            patch.object(graph.context, "search", AsyncMock(return_value={"retrieval": {"status": "ready"}})), \
            patch.object(graph.context, "close_engine", new_callable=AsyncMock):
        result = asyncio.run(graph.build_batch(candidate, request, profile=profile))
        assert isinstance(build.await_args.args[2], graph.ConfiguredModels)
        assert result["profile_id"] == profile[0]
        graph.private_textbooks.write(settings_file, {**settings, "embedding_key": "rotated-credential"})
        changed = graph.configured_profile(settings_root, False)
        assert changed[0] != profile[0]
        with pytest.raises(graph.ModelSettingsFailure, match="graph_model_profile_changed"):
            asyncio.run(graph.build_batch(tmp_path / "second", request, profile=changed))
        build.assert_awaited_once()
        assert asyncio.run(graph.search(candidate, {"query": "Original evidence"})) == {"graph": [], "results": []}
        model = open_index.await_args.args[1]
        assert model.config["embedding_model"] == settings["embedding_model"]
        assert model.config["dimensions"] == settings["dimensions"]
        assert graph.Path(model.config["embedding_key_file"]).read_text() == "synthetic-embedding"
    assert (candidate / "model-config.json").stat().st_mode & 0o777 == 0o600
    assert "synthetic-embedding" not in (candidate / "model-config.json").read_text()


def test_search_rejects_external_generation_when_permission_is_disabled(tmp_path, monkeypatch):
    openrouter = graph.private_textbooks.OPENROUTER
    monkeypatch.setenv("PRODUCT_ADVISOR_MODEL_BASES", openrouter)
    settings = graph.private_textbooks.OPENROUTER_DEFAULT
    profile = graph.context.digest(graph.approved_model_fields(settings, True))
    graph.private_textbooks.write(tmp_path / "ready.json", {"profile_id": profile})
    graph.private_textbooks.write(tmp_path / "model-config.json", settings)
    with patch.object(graph.context, "open_index", new_callable=AsyncMock) as open_index:
        with pytest.raises(graph.ModelSettingsFailure, match="graph_external_models_disabled"):
            asyncio.run(graph.search(tmp_path, {"query": "Synthetic decision"}))
    open_index.assert_not_awaited()


def test_frozen_search_profile_retains_embedding_backup_without_retaining_chat_key(tmp_path, monkeypatch):
    openrouter, local = graph.private_textbooks.OPENROUTER, graph.private_textbooks.LOCAL_OLLAMA
    monkeypatch.setenv("PRODUCT_ADVISOR_MODEL_BASES", f"{local},{openrouter}")
    config = {**graph.private_textbooks.OPENROUTER_DEFAULT, "dimensions": 2, "embedding_backup_url": local}
    fields = graph.approved_model_fields(config, True)
    profile = graph.context.digest({"models": fields, "settings_revision": "test"})
    credentials = tmp_path / "model-credentials"
    credentials.mkdir(mode=0o700)
    key = credentials / "embedding.key"
    key.write_text("synthetic-provider-key")
    key.chmod(0o600)
    graph.private_textbooks.write(tmp_path / "model-config.json", {
        **config, "embedding_key_file": str(key), "settings_revision": "test",
    })
    model_type, frozen = graph.frozen_model(tmp_path, {"profile_id": profile}, True)
    assert "chat_key_file" not in frozen
    models = model_type(frozen)
    requests = []

    async def post(url, json, headers):
        requests.append((url, json, headers))
        request = httpx.Request("POST", url)
        if url.startswith(openrouter):
            return httpx.Response(429, request=request, json={"error": {}})
        return httpx.Response(200, request=request, json={"data": [{"index": 0, "embedding": [1, 2]}]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        embedding = asyncio.run(models.embed(["Synthetic question"]))
    assert embedding.tolist() == [[1, 2]]
    assert [url for url, _, _ in requests] == [openrouter + "/embeddings", local + "/embeddings"]
    assert requests[0][2] == {"Authorization": "Bearer synthetic-provider-key"}
    assert "provider" not in requests[-1][1]
    assert requests[-1][2] == {}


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
