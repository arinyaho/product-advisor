import asyncio
import json
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from company_context import context
from company_context import private_slack_graph as graph
from company_context.context import InvalidQuery, build, close_engine, open_index, search
from company_context.test_context import corpus, record
from company_context.slack_snapshot import source_record
from company_context.test_native import SyntheticModels
from company_context.test_private_slack_graph import record as graph_record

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
    assert payload["messages"][1]["content"] == "Question: Pilot evaluation\n\nContext:\n" + packed["context"]
    return payload, packed


def section(rag, packed, key):
    lines = re.findall(rf'^\{{"{key}".*$', packed["context"], re.M)
    return lines, tokens(rag, "\n".join(lines))


def test_the_answer_context_holds_entities_relations_and_chunks_within_the_budgets_and_no_more(index, monkeypatch):
    monkeypatch.setattr(context, "DEFAULT_MAX_ENTITY_TOKENS", 60)
    monkeypatch.setattr(context, "DEFAULT_MAX_RELATION_TOKENS", 60)
    monkeypatch.setattr(context, "DEFAULT_MAX_TOTAL_TOKENS", 3000)

    async def work(opened, rag):
        payload, packed = await sent_request(opened, rag)
        return packed, tokens(rag, "".join(message["content"] for message in payload["messages"])), section(rag, packed, "entity"), section(rag, packed, "entity1")
    packed, sent, (entities, entity_tokens), (relations, relation_tokens) = run_with(index, work)
    assert 0 < len(packed["results"]) < SOURCES and sent <= 3000
    assert entities and relations and entity_tokens <= 60 and relation_tokens <= 60


def test_budgets_too_small_for_one_entity_or_relation_leave_them_out(index, monkeypatch):
    monkeypatch.setattr(context, "DEFAULT_MAX_ENTITY_TOKENS", 5)
    monkeypatch.setattr(context, "DEFAULT_MAX_RELATION_TOKENS", 5)

    async def work(opened, rag):
        packed = await context.pack_context(opened, rag, "Pilot evaluation")
        return section(rag, packed, "entity")[0], section(rag, packed, "entity1")[0], packed["graph"]
    assert run_with(index, work) == ([], [], [])


def test_the_default_budgets_fill_the_context_with_more_chunks(index):
    async def work(opened, rag):
        payload, packed = await sent_request(opened, rag)
        return payload, packed, tokens(rag, packed["context"])
    payload, packed, used = run_with(index, work)
    assert len(packed["results"]) > 20 and used <= context.DEFAULT_MAX_TOTAL_TOKENS
    assert all(row["chunk_id"] in payload["messages"][1]["content"] for row in packed["results"])
    assert (context.DEFAULT_MAX_ENTITY_TOKENS, context.DEFAULT_MAX_RELATION_TOKENS, context.DEFAULT_MAX_TOTAL_TOKENS) == (6000, 8000, 30000)


def settings_root(path):
    path.mkdir(mode=0o700)
    settings = {**graph.private_textbooks.OPENROUTER_DEFAULT, "answer_model": "vendor/answerer", "chat_key": "fake", "embedding_key": "fake"}
    graph.private_textbooks.write(path / "settings.json", settings)
    return settings


def test_the_graph_search_passes_its_k_and_shows_every_result_it_asked_for(tmp_path):
    rows = [{"url": graph_record()["url"], "title": "x", "text": f"Passage {n}", "chunk_id": f"c{n}", "matched": []} for n in range(60)]
    opened = SimpleNamespace(records={"slack:1": graph_record()}, chunks=[1], principal=graph.SLACK_PRINCIPAL)
    found = {"retrieval": {"status": "ready"}, "graph": [], "results": rows}
    search_mock = AsyncMock(return_value=found)
    settings = settings_root(tmp_path / "settings")
    profile = graph.configured_profile(tmp_path / "settings")
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    graph.private_textbooks.write(root / "ready.json", {"profile_id": profile[0]})
    graph.private_textbooks.write(root / "model-config.json", graph.approved_model_fields(settings))
    with patch.object(graph.context, "open_index", AsyncMock(return_value=(opened, SimpleNamespace()))), \
            patch.object(graph.context, "search", search_mock), patch.object(graph.context, "close_engine", new_callable=AsyncMock):
        shown = asyncio.run(graph.search(root, {"query": "Pilot evaluation", "k": 60}, profile=profile))
        asyncio.run(graph.search(root, {"query": "Pilot evaluation"}, profile=profile))
    assert len(shown["results"]) == 60
    assert [call.args[3:] for call in search_mock.await_args_list] == [("mix", 60), ("mix", 10)]


@pytest.mark.parametrize("k", (0, 101, "5", True))
def test_the_graph_search_refuses_a_k_out_of_range_as_invalid_query(tmp_path, k):
    assert graph_cli(tmp_path, "search", {"query": "valid query", "k": k}) == {"error": "invalid_query"}


@pytest.mark.parametrize("command", ("search", "answer"))
@pytest.mark.parametrize("query", ("a", None, 7, "x" * 9000))
def test_the_graph_command_refuses_a_query_the_search_rule_refuses_as_invalid_query(tmp_path, command, query):
    assert graph_cli(tmp_path, command, {"query": query}) == {"error": "invalid_query"}


def graph_cli(tmp_path, command, request):
    settings_root(tmp_path / "settings")
    run = subprocess.run([sys.executable, "-B", graph.__file__, "--root", str(tmp_path / "generation"), "--model-settings-root", str(tmp_path / "settings"), command],
                         input=json.dumps(request), capture_output=True, text=True)
    assert run.returncode == 1
    return json.loads(run.stdout)


def test_the_graph_answer_takes_no_k(tmp_path):
    settings = settings_root(tmp_path / "settings")
    profile = graph.configured_profile(tmp_path / "settings")
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    graph.private_textbooks.write(root / "ready.json", {"profile_id": profile[0]})
    graph.private_textbooks.write(root / "model-config.json", graph.approved_model_fields(settings))
    opened = SimpleNamespace(records={"slack:1": graph_record()}, chunks=[1], principal=graph.SLACK_PRINCIPAL)
    empty = {"retrieval": {"status": "ready"}, "graph": [], "results": [], "context": ""}
    with patch.object(graph.context, "open_index", AsyncMock(return_value=(opened, SimpleNamespace()))), \
            patch.object(graph.context, "pack_context", AsyncMock(return_value=empty)), patch.object(graph.context, "close_engine", new_callable=AsyncMock):
        reply = asyncio.run(graph.answer(root, {"query": "Pilot evaluation", "k": 101}, profile=profile))
    assert reply["status"] == "insufficient"


def test_the_answer_prompt_survives_str_format_unchanged():
    from string import Formatter
    assert [field for _, field, _, _ in Formatter().parse(context.ANSWER_PROMPT) if field is not None] == []
    assert context.ANSWER_PROMPT.format(context_data="", response_type="x", user_prompt="") == context.ANSWER_PROMPT


def stub(reply):
    rag = SimpleNamespace(aquery_llm=AsyncMock(return_value=reply), tokenizer=None)
    return SimpleNamespace(records={"slack:1": 1}, version="v", by_content={}), rag


def test_an_empty_context_is_told_from_a_failed_query_by_its_shape():
    empty = {"status": "failure", "message": "whatever LightRAG words it", "data": {"entities": [], "relationships": [], "chunks": [], "references": []},
             "metadata": {"query_mode": "mix"}, "llm_response": {"content": "", "llm_generated": False}}
    packed = asyncio.run(context.pack_context(*stub(empty), "Pilot evaluation"))
    assert packed["retrieval"]["status"] == "ready" and packed["results"] == [] and packed["context"] == ""
    no_results = {"status": "failure", "message": "x", "data": {}, "metadata": {"failure_reason": "no_results", "mode": "mix"}, "llm_response": {"content": "", "llm_generated": False}}
    assert asyncio.run(context.pack_context(*stub(no_results), "Pilot evaluation"))["retrieval"]["status"] == "ready"
    failed = {"status": "failure", "message": "Query failed: boom", "data": {}, "metadata": {}, "llm_response": {"content": None, "llm_generated": False}}
    assert asyncio.run(context.pack_context(*stub(failed), "Pilot evaluation"))["retrieval"]["status"] != "ready"


@pytest.mark.parametrize("mode", ("mix", "naive"))
def test_a_full_native_list_of_100_reaches_search_on_slack_chunks_of_real_size(tmp_path, mode):
    channel_info = {"id": "C001", "name": "pilot", "is_im": False, "is_mpim": False, "is_private": False, "is_member": True}
    korean = "고객과 함께 파일럿 결과를 검토하고 다음 단계를 논의했습니다. "
    rows = []
    for thread in range(40):
        base = 1790000000 + thread * 100000
        messages = [{"ts": f"{base + n}.000100", "user": f"U{n}", "text": f"파일럿 평가 {thread}번 스레드 {n}번 메시지. " + korean * 5} for n in range(40)]
        rows.append(source_record("T1", "https://workspace.slack.com/", channel_info, "thread", messages[0]["ts"], messages, "2026-11-26T00:00:00+00:00"))
    value = corpus(rows)
    assert len(value.chunks) >= 100
    directory = tmp_path / "snapshot"
    asyncio.run(build(value.snapshot, directory, SyntheticModels()))

    async def work(opened, rag):
        native = rag.aquery_data
        listed = []

        async def spy(*args, **kwargs):
            listed.append(await native(*args, **kwargs))
            return listed[-1]
        rag.aquery_data = spy
        found = await search(opened, rag, "파일럿 평가", mode, 100)
        return found, listed, [tokens(rag, rendered) for rendered in opened.by_content]
    found, (raw,), sizes = run_with(directory, work)
    assert max(sizes) > 2800
    assert len(raw["data"]["chunks"]) == 100 and len(found["results"]) == 100


@pytest.mark.parametrize("mode", ("mix", "naive"))
def test_no_token_budget_shortens_the_native_list_of_escape_dense_chunks_or_for_a_long_query(tmp_path, mode):
    rows = [record(f"dense-{n}", text=f"파일럿 {n} " + "\t\\" * 790) for n in range(110)]
    directory = tmp_path / "snapshot"
    asyncio.run(build(corpus(rows).snapshot, directory, SyntheticModels()))

    async def work(opened, rag):
        native = rag.aquery_data
        listed = []

        async def spy(*args, **kwargs):
            listed.append(await native(*args, **kwargs))
            return listed[-1]
        rag.aquery_data = spy
        await search(opened, rag, "파일럿", mode, 100)
        await search(opened, rag, "파일럿 " + "\U00020000" * 3900, mode, 100)
        return [len(raw["data"]["chunks"]) for raw in listed], max(tokens(rag, json.dumps({"reference_id": "", "content": rendered}, ensure_ascii=False)) for rendered in opened.by_content), max(len(rendered.encode()) for rendered in opened.by_content)
    counts, most_tokens, most_bytes = run_with(directory, work)
    assert most_tokens > most_bytes * 1.2
    assert counts == [100, 100]
