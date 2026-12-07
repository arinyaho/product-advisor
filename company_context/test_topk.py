"""Search returns up to 100 results and answer packs LightRAG's mix context within its token budgets, on a native index with synthetic replies."""

import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from company_context import context
from company_context.context import InvalidQuery, build, close_engine, open_index, search
from company_context.test_context import corpus, record
from company_context.test_native import SyntheticModels

SOURCES = 130


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    directory = tmp_path_factory.mktemp("topk") / "snapshot"
    rows = [record(f"meeting-{n}", text=f"Pilot evaluation note {n}. " + "The pilot was reviewed with the customer. " * 20) for n in range(SOURCES)]
    asyncio.run(build(corpus(rows).snapshot, directory, SyntheticModels()))
    return directory


def run_with(index, work):
    async def run():
        opened, rag = await open_index(index, SyntheticModels())
        try:
            return await work(opened, rag)
        finally:
            await close_engine(rag)
    return asyncio.run(run())


@pytest.mark.parametrize("mode", ("mix", "naive"))
def test_search_returns_100_results_in_fused_order_and_refuses_101(index, mode):
    async def work(opened, rag):
        found = await search(opened, rag, "Pilot evaluation", mode, 100)
        with pytest.raises(InvalidQuery):
            await search(opened, rag, "Pilot evaluation", mode, 101)
        return found
    found = run_with(index, work)
    assert found["retrieval"]["status"] == "ready"
    assert len(found["results"]) == 100 and len({row["chunk_id"] for row in found["results"]}) == 100
    top = {row["chunk_id"]: row["matched"] for row in found["results"]}
    assert all(row["matched"] for row in found["results"]) and top


def test_a_search_of_20_still_returns_the_first_20_of_the_same_order(index):
    async def work(opened, rag):
        return [[row["chunk_id"] for row in (await search(opened, rag, "Pilot evaluation", "mix", k))["results"]] for k in (20, 100)]
    short, long = run_with(index, work)
    assert short == long[:20]


def tokens(rag, text):
    return len(rag.tokenizer.encode(text))


async def sent_request(opened, rag):
    packed = await context.pack_context(opened, rag, "Pilot evaluation")
    models = SimpleNamespace(config={"chat_model": "chat", "answer_model": "answerer"}, request=AsyncMock(return_value="NO_ANSWER"))
    await context.write_answer(models, "Pilot evaluation", packed["context"], {row["chunk_id"]: n for n, row in enumerate(packed["results"], 1)})
    (kind, endpoint, payload), = [call.args for call in models.request.await_args_list]
    return payload, packed


def test_the_answer_context_holds_entities_relations_and_chunks_within_the_budgets_and_no_more(index, monkeypatch):
    monkeypatch.setattr(context, "ANSWER_ENTITY_TOKENS", 12)
    monkeypatch.setattr(context, "ANSWER_RELATION_TOKENS", 12)
    monkeypatch.setattr(context, "ANSWER_TOTAL_TOKENS", 3000)

    async def work(opened, rag):
        payload, packed = await sent_request(opened, rag)
        return payload, packed, tokens(rag, "".join(message["content"] for message in payload["messages"])), \
            {key: tokens(rag, "\n".join(re.findall(rf'^\{{"{key}".*$', packed["context"], re.M))) for key in ("entity", "entity1")}
    payload, packed, sent, parts = run_with(index, work)
    assert 0 < len(packed["results"]) < SOURCES and sent <= 3000
    assert len(packed["graph"]) == 0 and "Pilot" not in packed["context"].split("Document Chunks")[0]
    assert parts == {"entity": 0, "entity1": 0}


def test_the_default_budgets_fill_the_context_with_more_chunks(index):
    async def work(opened, rag):
        payload, packed = await sent_request(opened, rag)
        return payload, packed, tokens(rag, packed["context"])
    payload, packed, used = run_with(index, work)
    assert len(packed["results"]) > 20 and used <= context.ANSWER_TOTAL_TOKENS
    assert all(row["chunk_id"] in payload["messages"][1]["content"] for row in packed["results"])
    assert (context.ANSWER_ENTITY_TOKENS, context.ANSWER_RELATION_TOKENS, context.ANSWER_TOTAL_TOKENS) == (6000, 8000, 30000)


def test_the_graph_search_passes_its_k_and_shows_every_result_it_asked_for():
    from company_context import private_slack_graph as graph
    from company_context.test_private_slack_graph import record as graph_record

    rows = [{"url": graph_record()["url"], "title": "x", "text": f"Passage {n}", "chunk_id": f"c{n}", "matched": []} for n in range(60)]
    opened = SimpleNamespace(records={"slack:1": graph_record()}, chunks=[1], principal=graph.SLACK_PRINCIPAL)
    found = {"retrieval": {"status": "ready"}, "graph": [], "results": rows}
    search_mock = AsyncMock(return_value=found)
    from unittest.mock import patch
    import tempfile, pathlib
    root = pathlib.Path(tempfile.mkdtemp())
    settings = {**graph.private_textbooks.OPENROUTER_DEFAULT, "answer_model": "vendor/answerer", "chat_key": "fake", "embedding_key": "fake"}
    graph.private_textbooks.write(root / "settings.json", settings)
    profile = graph.configured_profile(root)
    graph.private_textbooks.write(root / "ready.json", {"profile_id": profile[0]})
    graph.private_textbooks.write(root / "model-config.json", graph.approved_model_fields(settings))
    with patch.object(graph.context, "open_index", AsyncMock(return_value=(opened, SimpleNamespace()))), \
            patch.object(graph.context, "search", search_mock), patch.object(graph.context, "close_engine", new_callable=AsyncMock):
        shown = asyncio.run(graph.search(root, {"query": "Pilot evaluation", "k": 60}, profile=profile))
        asyncio.run(graph.search(root, {"query": "Pilot evaluation"}, profile=profile))
    assert len(shown["results"]) == 60
    assert [call.args[3:] for call in search_mock.await_args_list] == [("mix", 60), ("mix", 10)]
