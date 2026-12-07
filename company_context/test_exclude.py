import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from lightrag import operate
from lightrag.utils import make_relation_chunk_key

from company_context import context, keywords
from company_context import private_slack_graph as graph
from company_context.context import build, close_engine, open_index, pack_context, search
from company_context.test_context import corpus, record
from company_context.test_graph_context import native_id
from company_context.test_native import SyntheticModels
from company_context.test_private_slack_graph import record as graph_record
from company_context.test_topk import settings_root

PILOTS = 30
KEPT_SOURCE_IDS = 5


class TwoTopicModels(SyntheticModels):
    """Pilot chunks give the pilot entities and relation; Zebracorp chunks give their own."""

    async def extract(self, prompt, system_prompt=None, **kwargs):
        # The gleaning call carries the chunk in its history.
        if "Zebracorp contract" not in prompt + json.dumps(kwargs.get("history_messages", [])):
            return await super().extract(prompt, system_prompt, **kwargs)
        self.calls += 1
        return "entity<|#|>Zebracorp<|#|>Organization<|#|>A supplier.\nentity<|#|>Supply contract<|#|>Document<|#|>A signed contract.\nrelation<|#|>Zebracorp<|#|>Supply contract<|#|>signing<|#|>Zebracorp signed the supply contract.\n<|COMPLETE|>"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    directory = tmp_path_factory.mktemp("exclude") / "snapshot"
    rows = [record(f"meeting-{n}", text=f"Pilot evaluation note {n}. The pilot was reviewed with the customer.") for n in range(PILOTS)]
    rows += [record(f"zebra-{n}", text=f"Zebracorp contract {n}. The pilot evaluation was signed off.") for n in range(3)]
    # The graph stores only the first few sources of a record, as LightRAG does past 200; its chunk tracking keeps them all.
    engine = context.engine
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(context, "engine", lambda *args, **options: engine(
            *args, max_source_ids_per_entity=KEPT_SOURCE_IDS, max_source_ids_per_relation=KEPT_SOURCE_IDS, **options))
        asyncio.run(build(corpus(rows).snapshot, directory, TwoTopicModels()))
    return directory


def run_with(index, work):
    async def run():
        opened, rag = await open_index(index, TwoTopicModels())
        try:
            return await work(opened, rag)
        finally:
            await close_engine(rag)
    return asyncio.run(run())


async def hidden_pilot_source(opened, rag):
    """A pilot source that every pilot graph record cites but none shows."""
    node = await rag.chunk_entity_relation_graph.get_node("Pilot")
    edge = await rag.chunk_entity_relation_graph.get_edge("Example Organization", "Pilot")
    shown = set(node["source_id"].split("<SEP>")) | set(edge["source_id"].split("<SEP>"))
    tracked = (await rag.entity_chunks.get_by_id("Pilot"))["chunk_ids"]
    assert len(shown) <= 2 * KEPT_SOURCE_IDS < len(tracked) == PILOTS
    assert len((await rag.relation_chunks.get_by_id(make_relation_chunk_key("Example Organization", "Pilot")))["chunk_ids"]) == PILOTS
    return next(opened.native_chunks[key]["source_id"] for key in tracked if key not in shown)


def names(graph):
    return {row.get("name") or frozenset((row["source"], row["target"])) for row in graph}


def test_a_search_leaves_out_an_excluded_source_and_every_graph_record_citing_it_even_unshown(index):
    async def work(opened, rag):
        excluded = await hidden_pilot_source(opened, rag)
        return excluded, await search(opened, rag, "Pilot evaluation", "mix", 32, exclude=[excluded, "no-such-source"]), await search(opened, rag, "Pilot evaluation", "mix", 33)
    excluded, found, everything = run_with(index, work)
    assert {"Pilot", "Example Organization"} <= names(everything["graph"])
    assert len(found["results"]) == 32 and excluded not in {row["source_id"] for row in found["results"]}
    assert names(found["graph"]) == {"Zebracorp", "Supply contract", frozenset(("Zebracorp", "Supply contract"))}


def test_graph_candidates_refill_past_excluded_records_as_if_they_did_not_exist(index, monkeypatch):
    # One candidate slot (40 in production) for entities and one for relationships, both taken by Zebracorp records citing zebra-0.
    native = context.native_param
    monkeypatch.setattr(context, "native_param", lambda *args, **limits: replace(native(*args, **limits), top_k=1))

    async def work(opened, rag):
        return await search(opened, rag, "Pilot evaluation", "mix", 10), await search(opened, rag, "Pilot evaluation", "mix", 10, exclude=["zebra-0"])
    everything, found = run_with(index, work)
    assert names(everything["graph"]) == {"Zebracorp", "Supply contract", frozenset(("Zebracorp", "Supply contract"))}
    assert names(found["graph"]) == {"Pilot", "Example Organization", frozenset(("Example Organization", "Pilot"))}


def test_a_relationship_endpoint_citing_an_excluded_source_lends_it_no_type():
    value = corpus([record(), record("meeting-2")])
    shown, hidden = (native_id(value, chunk) for chunk in value.chunks.values())
    raw = {"metadata": {"query_mode": "mix"}, "data": {"chunks": [], "entities": [], "relationships": [
        {"src_id": "의료 과제", "tgt_id": "김민수", "keywords": "유형:담당", "description": "김민수가 PM이다.", "source_id": shown}]}}
    nodes = {"의료 과제": {"entity_type": "project", "source_id": shown}, "김민수": {"entity_type": "person", "source_id": shown}}
    # The project's type came from both sources, though its graph node lists only the first.
    tracked = {"의료 과제": {"chunk_ids": [shown, hidden]}, "김민수": {"chunk_ids": [shown]}}
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value=raw), tokenizer=SimpleNamespace(encode=list),
                          chunk_entity_relation_graph=SimpleNamespace(get_nodes_batch=AsyncMock(side_effect=lambda names: {name: nodes[name] for name in names})),
                          entity_chunks=SimpleNamespace(get_by_ids=AsyncMock(side_effect=lambda names: [tracked[name] for name in names])))

    def relation(exclude):
        row, = asyncio.run(search(value, rag, "의료 과제 담당자", k=1, exclude=exclude))["graph"]
        return row["relation_types"], row["source"], row["target"], row["directed"]
    assert relation([]) == (["담당"], "김민수", "의료 과제", True)
    assert relation(["meeting-2"]) == ([], "의료 과제", "김민수", False)


def test_excluded_chunks_leave_every_list_before_it_is_cut(index, monkeypatch):
    monkeypatch.setattr(context, "CHUNK_TOP_K", 10)
    monkeypatch.setattr(keywords, "LIST_LIMIT", 10)

    async def work(opened, rag):
        native, listed = rag.aquery_data, []

        async def spy(*args, **kwargs):
            listed.append(await native(*args, **kwargs))
            return listed[-1]
        rag.aquery_data = spy
        await search(opened, rag, "Pilot evaluation", "mix", 10)
        first = [opened.by_content[hit["content"]]["source_id"] for hit in listed[0]["data"]["chunks"]]
        keyword = keywords.search(opened.keyword_index, "Pilot evaluation", opened.people)[0]
        excluded = list(dict.fromkeys(first[:5] + [opened.chunks[key]["source_id"] for key in keyword[:5]]))
        found = await search(opened, rag, "Pilot evaluation", "mix", 10, exclude=excluded)
        held = [opened.by_content[hit["content"]]["source_id"] for hit in listed[1]["data"]["chunks"]]
        lists = keywords.search(opened.keyword_index, "Pilot evaluation", opened.people, {key for source in excluded for key in opened.source_chunks[source]})
        return excluded, found, held, [[opened.chunks[key]["source_id"] for key in found_list] for found_list in lists]
    excluded, found, held, lists = run_with(index, work)
    assert len(held) == 10 and not set(held) & set(excluded)
    assert all(len(found_list) == 10 and not set(found_list) & set(excluded) for found_list in lists)
    assert len(found["results"]) == 10 and not {row["source_id"] for row in found["results"]} & set(excluded)


def lines(context_text, key):
    return [json.loads(line) for line in context_text.splitlines() if line.startswith('{"' + key + '"')]


def test_an_answer_context_holds_no_chunk_entity_or_relationship_of_an_excluded_source(index):
    async def work(opened, rag):
        excluded = await hidden_pilot_source(opened, rag)
        return opened, excluded, await pack_context(opened, rag, "Pilot evaluation", exclude=[excluded]), await pack_context(opened, rag, "Pilot evaluation")
    opened, excluded, packed, everything = run_with(index, work)
    removed = opened.source_chunks[excluded]
    assert any(key in everything["context"] for key in removed)
    assert {"Pilot", "Example Organization"} <= {row["entity"] for row in lines(everything["context"], "entity")}
    assert packed["retrieval"]["status"] == "ready" and packed["results"]
    assert not any(key in packed["context"] for key in removed)
    assert {row["entity"] for row in lines(packed["context"], "entity")} == {"Zebracorp", "Supply contract"}
    assert [{row["entity1"], row["entity2"]} for row in lines(packed["context"], "entity1")] == [{"Zebracorp", "Supply contract"}]
    assert excluded not in {row["source_id"] for row in packed["results"]}
    assert names(packed["graph"]) == {"Zebracorp", "Supply contract", frozenset(("Zebracorp", "Supply contract"))}


def test_without_exclude_search_and_answer_context_match_lightrag_unwrapped(index, monkeypatch):
    async def work(opened, rag):
        return (await search(opened, rag, "Pilot evaluation", "mix", 33), await search(opened, rag, "Pilot evaluation", "naive", 33),
                await pack_context(opened, rag, "Pilot evaluation"))
    wrapped = run_with(index, work)
    monkeypatch.setattr(operate, "_get_vector_context", context.LIGHTRAG_VECTOR_CONTEXT)
    monkeypatch.setattr(operate, "_perform_kg_search", context.LIGHTRAG_GRAPH_SEARCH)
    assert run_with(index, work) == wrapped


def generation(tmp_path):
    settings = settings_root(tmp_path / "settings")
    profile = graph.configured_profile(tmp_path / "settings")
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    graph.private_textbooks.write(root / "ready.json", {"profile_id": profile[0]})
    graph.private_textbooks.write(root / "model-config.json", graph.approved_model_fields(settings))
    return root, profile


@pytest.mark.parametrize("command, engine_call", (("search", "search"), ("answer", "pack_context")))
def test_the_graph_commands_pass_exclude_to_the_engine_and_refuse_one_that_is_not_a_list_of_ids(tmp_path, command, engine_call):
    root, profile = generation(tmp_path)
    opened = SimpleNamespace(records={"slack:1": graph_record()}, chunks=[1], principal=graph.SLACK_PRINCIPAL)
    empty = AsyncMock(return_value={"retrieval": {"status": "ready"}, "graph": [], "results": [], "context": ""})
    run = getattr(graph, command)
    open_index = AsyncMock(return_value=(opened, SimpleNamespace()))
    with patch.object(graph.context, "open_index", open_index), \
            patch.object(graph.context, engine_call, empty), patch.object(graph.context, "close_engine", new_callable=AsyncMock):
        asyncio.run(run(root, {"query": "Pilot evaluation", "exclude": ["slack:1", "gone"]}, profile=profile))
        asyncio.run(run(root, {"query": "Pilot evaluation"}, profile=profile))
        for exclude in ("slack:1", [1], None):
            with pytest.raises(graph.context.InvalidQuery):
                asyncio.run(run(root, {"query": "Pilot evaluation", "exclude": exclude}, profile=profile))
    assert [call.kwargs["exclude"] for call in empty.await_args_list] == [["slack:1", "gone"], []]
    assert open_index.await_count == 2
