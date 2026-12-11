"""Exercise native graph/vector stores and real MCP protocol with synthetic model replies."""

import asyncio
import json
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from lightrag import LightRAG
from starlette.testclient import TestClient

from company_context import context
from company_context.context import CallRefused, Corpus, build, close_engine, digest, engine, open_index, search
from company_context.server import create_app
from company_context.test_context import corpus, record


class SyntheticModels:
    config = {"chat_model": "synthetic", "embedding_model": "synthetic", "dimensions": 4}
    calls = 0
    active_calls = frozenset()
    cut_off_replies = 0
    failed = False

    def __init__(self):
        self.spend = SimpleNamespace(cost=0)

    async def embed(self, texts):
        self.calls += 1
        return np.asarray([[1., .1, .1, .1] for _ in texts], dtype=np.float32)

    async def extract(self, prompt, system_prompt=None, **kwargs):
        self.calls += 1
        return "entity<|#|>Example Organization<|#|>Organization<|#|>An organization evaluating a pilot.\nentity<|#|>Pilot<|#|>Event<|#|>A completed trial.\nrelation<|#|>Example Organization<|#|>Pilot<|#|>evaluation<|#|>The organization evaluated the pilot.\n<|COMPLETE|>"


def test_default_entity_types_and_extraction_prompt_are_not_overridden(tmp_path):
    async def run():
        rag = engine(tmp_path, SyntheticModels(), building=True)
        await rag.initialize_storages()
        try:
            assert rag.entity_extract_max_gleaning == 1
            assert rag.entity_extract_max_records == 100
            config = rag._build_global_config()
            assert not config.get("addon_params", {}).get("entity_types")
        finally:
            await close_engine(rag)
    asyncio.run(run())


@pytest.mark.parametrize("failure", [OSError("closing failed"), asyncio.CancelledError()])
def test_a_build_whose_engine_fails_to_close_leaves_no_index_a_search_opens(tmp_path, monkeypatch, failure):
    async def fail(self):
        raise failure

    async def run():
        models = SyntheticModels()
        directory = tmp_path / "candidate"
        monkeypatch.setattr(LightRAG, "finalize_storages", fail)
        with pytest.raises(type(failure)):
            await build(corpus([record(text="The pilot evaluation was completed.")]).snapshot, directory, models)
        monkeypatch.undo()
        with pytest.raises(FileNotFoundError):
            await open_index(directory, models)
    asyncio.run(run())


def test_a_build_is_not_marked_finished_while_its_engine_closes(tmp_path, monkeypatch):
    """A process killed while the engine closes leaves a candidate that recovery resumes, not one marked finished."""
    directory = tmp_path / "candidate"
    marked = []
    close = context.close_engine

    async def closing(rag):
        marked.append((directory / "ready.json").exists())
        await close(rag)

    monkeypatch.setattr(context, "close_engine", closing)
    asyncio.run(build(corpus([record(text="The pilot evaluation was completed.")]).snapshot, directory, SyntheticModels()))
    assert marked == [False]
    assert (directory / "ready.json").is_file()


def test_native_build_reopen_and_retrieve_preserve_two_source_identities(tmp_path):
    async def run():
        models = SyntheticModels()
        original = "  The pilot &amp; evaluation were completed.\n\n"
        value = corpus([record(text=original), record("meeting-2", author="Second author", text=original)])
        directory = tmp_path / "snapshot"
        ready = await build(value.snapshot, directory, models)
        assert ready["source_count"] == 2
        reopened, rag = await open_index(directory, models)
        try:
            for mode in ("naive", "mix"):
                result = await search(reopened, rag, "Pilot evaluation", mode, 20)
                assert result["retrieval"]["status"] == "ready", result
                assert {r["source_id"] for r in result["results"]} == {"meeting-1", "meeting-2"}, result
                assert {r["author"] for r in result["results"]} == {"Test representative", "Second author"}
                assert all(r["text"] == original for r in result["results"])
                if mode == "mix":
                    assert {r["name"] for r in result["graph"] if r["kind"] == "entity"} == {"Example Organization", "Pilot"}
                    assert {s["source_id"] for r in result["graph"] for s in r["sources"]} == {"meeting-1", "meeting-2"}
                    for row in result["graph"]:
                        for source in row["sources"]:
                            assert reopened.read(**source["read_source"])["text"] == original
                else:
                    assert result["graph"] == []
        finally:
            await close_engine(rag)
        modified = json.loads((directory / "snapshot.json").read_text())
        modified["records"][0]["text"] = "tampered"
        (directory / "snapshot.json").write_text(json.dumps(modified))
        with pytest.raises(ValueError, match="differs"):
            await open_index(directory, models)
    asyncio.run(run())


def test_incremental_candidate_removes_deleted_sources_without_mutating_active_index(tmp_path):
    async def run():
        models = SyntheticModels()
        first = corpus([record(), record("deleted"), record("edited", text="Earlier position.")])
        original = tmp_path / "original"
        await build(first.snapshot, original, models)
        next_snapshot = corpus([record(), record("edited", text="Revised position.")])
        candidate = tmp_path / "candidate"
        await build(next_snapshot.snapshot, candidate, models, original)
        reopened, rag = await open_index(candidate, models)
        try:
            removed = set(first.native_chunks) - set(reopened.native_chunks)
            assert removed
            assert all(row is None for row in await rag.text_chunks.get_by_ids(list(removed)))
            result = await search(reopened, rag, "Pilot evaluation", "mix", 20)
            assert {r["source_id"] for r in result["results"]} == {"meeting-1", "edited"}
            assert all(s["source_id"] != "deleted" for row in result["graph"] for s in row["sources"])
        finally:
            await close_engine(rag)
        untouched, rag = await open_index(original, models)
        try:
            assert set(untouched.records) == {"meeting-1", "deleted", "edited"}
            assert untouched.records["edited"]["text"] == "Earlier position."
        finally:
            await close_engine(rag)
    asyncio.run(run())


def parse_rpc(response):
    response.raise_for_status()
    if response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")][-1]


def tool_result(response):
    result = response["result"]
    assert not result.get("isError"), result
    return result.get("structuredContent") or json.loads(next(c["text"] for c in result["content"] if c["type"] == "text"))


def test_real_mcp_calls_authentication_rotation_and_source_read(tmp_path):
    from company_context.test_graph_context import native_id

    token = "synthetic-test-token-not-a-secret-1234"
    token_file = tmp_path / "token"
    token_file.write_text(token)
    token_file.chmod(0o600)
    value = corpus()
    chunk = next(iter(value.chunks.values()))
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value={"metadata": {"query_mode": "mix"}, "data": {"chunks": [{"content": value.render(chunk)}], "entities": [{"entity_name": "Pilot", "description": "A pilot, not a purchase.", "source_id": native_id(value, chunk)}]}}), tokenizer=SimpleNamespace(encode=list))
    with TestClient(create_app(value, rag, token_file)) as client:
        payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        assert client.post("/mcp", json=payload).status_code == 401
        headers = {"Authorization": "Bearer " + token, "Accept": "application/json, text/event-stream"}
        ambiguous = [("Authorization", "Bearer invalid"), *headers.items()]
        rejected = client.post("/mcp", headers=ambiguous, json=payload)
        assert rejected.status_code == 401
        assert rejected.headers["www-authenticate"] == "Bearer"
        response = parse_rpc(client.post("/mcp", headers=headers, json=payload))
        assert {t["name"] for t in response["result"]["tools"]} == {"company_index_status", "search_company_context", "get_company_source"}
        payload.update(method="tools/call", params={"name": "search_company_context", "arguments": {"query": "Pilot purchase outcome"}})
        response = parse_rpc(client.post("/mcp", headers=headers, json=payload))
        assert not response["result"].get("isError")
        content = tool_result(response)
        assert content["results"][0]["source_id"] == "meeting-1"
        assert content["graph"][0]["description"] == "A pilot, not a purchase."
        handle = content["graph"][0]["sources"][0]["read_source"]
        assert handle == {"chunk_id": chunk["chunk_id"]}
        payload["params"] = {"name": "get_company_source", "arguments": handle}
        response = parse_rpc(client.post("/mcp", headers=headers, json=payload))
        assert tool_result(response)["text"] == record()["text"]
        token_file.write_text("rotated-synthetic-token-not-a-secret-1234")
        assert client.post("/mcp", headers=headers, json=payload).status_code == 401


@pytest.mark.parametrize("building", [False, True])
def test_embedding_worker_allows_response_within_model_request_timeout(monkeypatch, tmp_path, building):
    original_wait_for = asyncio.wait_for

    async def scaled_wait_for(awaitable, timeout):
        # Exercise the real queue's deadlines without spending minutes on a slow response.
        return await original_wait_for(awaitable, timeout / 1000 if timeout is not None and timeout >= 30 else timeout)

    class SlowModels(SyntheticModels):
        async def embed(self, texts):
            await asyncio.sleep(.09)
            return await super().embed(texts)

    monkeypatch.setattr(asyncio, "wait_for", scaled_wait_for)

    async def run():
        rag = engine(tmp_path, SlowModels(), building=building)
        try:
            result = await rag.embedding_func(["slow synthetic response"])
            assert result.tolist() == np.asarray([[1., .1, .1, .1]], dtype=np.float32).tolist()
        finally:
            await close_engine(rag)
    asyncio.run(run())


@pytest.mark.parametrize("building, expected_workers", [(True, 1), (False, 4)])
@pytest.mark.parametrize("parallelism", [4, 16])
def test_embedding_pacing_only_serializes_openrouter_ingestion(tmp_path, building, expected_workers, parallelism):
    class AuthorizedModels(SyntheticModels):
        config = {**SyntheticModels.config, "external_provider": "openrouter"}
        ingestion = True

        def authorize(self):
            pass

    async def run():
        rag = engine(tmp_path, AuthorizedModels(), building=building, parallelism=parallelism)
        try:
            assert rag.embedding_func_max_async == expected_workers
            assert rag.llm_model_max_async == parallelism
            assert rag.default_embedding_timeout > 600 if building else rag.default_embedding_timeout == 180
        finally:
            await close_engine(rag)

    asyncio.run(run())


def test_parallel_build_extends_legacy_index_and_overlaps_extraction(tmp_path):
    class ConcurrentModels(SyntheticModels):
        active = peak = 0

        async def extract(self, *args, **kwargs):
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(.01)
                return await super().extract(*args, **kwargs)
            finally:
                self.active -= 1

    async def run():
        original = tmp_path / "legacy"
        candidate = tmp_path / "next"
        models = ConcurrentModels()
        rows = [record("existing", text="Original evidence.")]
        await build(corpus(rows).snapshot, original, models)
        rows.extend(record(str(i), text=f"Distinct evidence {i}. \n") for i in range(4))
        expected = corpus(rows)
        await build(expected.snapshot, candidate, models, original, parallelism=4)
        assert models.peak == 4
        rows.append(record("serial", text="A later document from a serial worker."))
        serial = tmp_path / "serial"
        expected = corpus(rows)
        await build(expected.snapshot, serial, models, candidate)
        reopened, rag = await open_index(serial, models)
        try:
            assert reopened.records == expected.records
            assert set(reopened.chunks) == set(expected.chunks)
            for mode in ("naive", "mix"):
                result = await search(reopened, rag, "Pilot evaluation", mode, 20)
                assert result["retrieval"]["actual_mode"] == mode
                assert {row["source_id"] for row in result["results"]} == set(expected.records)
        finally:
            await close_engine(rag)

    asyncio.run(run())


def resumed(value):
    return {**value.snapshot, "collection": {**value.snapshot.get("collection", {}), "resumed_from": value.version}}


def test_a_build_killed_after_a_document_is_processed_resumes_with_that_document(tmp_path):
    checkpoint, killed = tmp_path / "checkpoint", tmp_path / "killed"
    expected = corpus([record("completed", text="Preserve this completed document."), record("retry", text="Retry this unique document.")])
    workspace = checkpoint / "index" / ("company-" + digest(str((checkpoint / "index").resolve()))[:20])

    class KilledModels(SyntheticModels):
        def __init__(self):
            super().__init__()
            self.extracted = set()

        async def extract(self, prompt, *args, **kwargs):
            if "Retry this unique document" in prompt:
                self.extracted.add("retry")
                if not killed.exists():
                    for _ in range(200):
                        status = workspace / "kv_store_doc_status.json"
                        rows = json.loads(status.read_text()) if status.is_file() else {}
                        if rows.get(expected.document_ids["completed"], {}).get("status") == "processed":
                            break
                        await asyncio.sleep(.05)
                    shutil.copytree(checkpoint, killed)
            if "Preserve this completed document" in prompt:
                self.extracted.add("completed")
            return await super().extract(prompt, *args, **kwargs)

    async def run():
        models = KilledModels()
        await build(expected.snapshot, checkpoint, models, parallelism=2)
        shutil.rmtree(checkpoint)
        killed.rename(checkpoint)
        models.extracted.clear()
        candidate = tmp_path / "candidate"
        await build(resumed(expected), candidate, models, parallelism=2, resume=checkpoint)
        assert models.extracted == {"retry"}
        reopened, rag = await open_index(candidate, models)
        try:
            result = await search(reopened, rag, "Pilot evaluation", "mix", 20)
            assert {row["source_id"] for row in result["results"]} == {"completed", "retry"}
        finally:
            await close_engine(rag)

    asyncio.run(run())


def test_a_parallel_build_whose_model_call_failed_resumes_to_every_document(tmp_path):
    class FailingModels(SyntheticModels):
        interrupted = True

        async def embed(self, texts):
            if self.failed:
                raise CallRefused("A previous request failed")
            return await super().embed(texts)

        async def extract(self, prompt, *args, **kwargs):
            if "Retry this unique document" in prompt and self.interrupted:
                await asyncio.sleep(1)
                self.failed = True
                raise RuntimeError("Synthetic rate limit")
            return await super().extract(prompt, *args, **kwargs)

    async def run():
        models = FailingModels()
        expected = corpus([record("completed", text="Preserve this completed document."), record("retry", text="Retry this unique document.")])
        checkpoint, candidate = tmp_path / "checkpoint", tmp_path / "candidate"
        with pytest.raises(ValueError, match="Model processing failed"):
            await build(expected.snapshot, checkpoint, models, parallelism=2)
        models.interrupted = models.failed = False
        await build(resumed(expected), candidate, models, parallelism=2, resume=checkpoint)
        reopened, rag = await open_index(candidate, models)
        try:
            result = await search(reopened, rag, "Pilot evaluation", "mix", 20)
            assert {row["source_id"] for row in result["results"]} == {"completed", "retry"}
        finally:
            await close_engine(rag)

    asyncio.run(run())


@pytest.mark.parametrize("mixed_checkpoint", [False, True])
def test_index_resume_preserves_completed_documents_and_publishes_exact_membership(tmp_path, mixed_checkpoint):
    class InterruptedModels(SyntheticModels):
        interrupted = True
        failed = False
        extracted = set()

        async def extract(self, prompt, *args, **kwargs):
            if "Retry this unique document" in prompt:
                self.extracted.add("retry")
                if self.interrupted:
                    self.failed = True
                    raise RuntimeError("Synthetic rate limit")
            if "Preserve this completed document" in prompt:
                self.extracted.add("completed")
            return await super().extract(prompt, *args, **kwargs)

    async def run():
        models = InterruptedModels()
        expected = corpus([record("completed", text="Preserve this completed document."), record("retry", text="Retry this unique document.")])
        expected = Corpus({**expected.snapshot, "collection": {"indexed_sources": 1}})
        previous = None
        if mixed_checkpoint:
            previous = tmp_path / "serial"
            await build(corpus([expected.records["completed"]]).snapshot, previous, models)
        checkpoint = tmp_path / "checkpoint"
        with pytest.raises(ValueError, match="Model processing failed"):
            await build(expected.snapshot, checkpoint, models, previous, parallelism=2)
        workspace = "company-" + digest(str((checkpoint / "index").resolve()))[:20]
        status_path = checkpoint / "index" / workspace / "kv_store_doc_status.json"
        original_status = status_path.read_bytes()
        states = json.loads(original_status)
        assert {key for key, value in states.items() if value["status"] == "processed"} == {expected.document_ids["completed"]}
        models.interrupted = models.failed = False
        models.extracted.clear()
        changed = corpus([record("completed", text="Changed evidence."), record("retry", text="Retry this unique document.")])
        with pytest.raises(ValueError, match="snapshot"):
            await build(changed.snapshot, tmp_path / "changed", models, parallelism=2, resume=checkpoint)
        candidate = tmp_path / "candidate"
        resumed_snapshot = {**expected.snapshot, "collection": {**expected.snapshot.get("collection", {}), "resumed_from": expected.version}}
        different_metadata = {**resumed_snapshot, "collection": {**resumed_snapshot["collection"], "indexed_sources": True}}
        with pytest.raises(ValueError, match="snapshot differs"):
            await build(different_metadata, tmp_path / "wrong-metadata", models, parallelism=2, resume=checkpoint)
        other_models = SyntheticModels()
        other_models.config = {**models.config, "embedding_model": "different-model-same-dimensions"}
        with pytest.raises(ValueError, match="checkpoint index configuration"):
            await build(resumed_snapshot, tmp_path / "wrong-model", other_models, parallelism=2, resume=checkpoint)
        assert not (tmp_path / "wrong-model").exists()
        await build(resumed_snapshot, candidate, models, parallelism=2, resume=checkpoint)
        assert models.extracted == {"retry"}
        assert status_path.read_bytes() == original_status
        assert not (checkpoint / "ready.json").exists()
        reopened, rag = await open_index(candidate, models)
        try:
            assert reopened.records == expected.records
            result = await search(reopened, rag, "Pilot evaluation", "mix", 20)
            assert {row["source_id"] for row in result["results"]} == {"completed", "retry"}
        finally:
            await close_engine(rag)

    asyncio.run(run())
