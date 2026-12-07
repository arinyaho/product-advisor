"""Graph navigation must retain original sources without replacing chunk evidence."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock


from company_context.context import search
from company_context.test_context import corpus, record


def native_id(value, chunk):
    return next(key for key, row in value.native_chunks.items() if row is chunk)


def test_graph_connects_original_sources_outside_top_chunks_without_declaring_override():
    value = corpus([record(text="A proposed paid pilot for customer North."), record("meeting-2", text="North is now on hold. South has a separate grant.", record_kind="summary", derived_from=["https://example.com/meeting"])])
    first, second = value.chunks.values()
    raw = {"metadata": {"query_mode": "mix"}, "data": {
        "chunks": [{"content": value.render(first)}],
        "entities": [{"entity_name": "North", "entity_type": "organization", "description": "North discussed a pilot and was later placed on hold.", "source_id": native_id(value, first) + "<SEP>" + native_id(value, second)}],
        "relationships": [{"src_id": "North", "tgt_id": "Pilot", "description": "The proposal is not payment.", "source_id": native_id(value, first)}],
    }}
    store = SimpleNamespace(get_nodes_batch=AsyncMock(return_value={"Pilot": {"entity_type": "event"}}))
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value=raw), tokenizer=SimpleNamespace(encode=list), chunk_entity_relation_graph=store)
    result = asyncio.run(search(value, rag, "Which opportunity changed?", k=1))
    assert [{k: v for k, v in r.items() if k != "matched"} for r in result["results"]] == [value.read(first["chunk_id"])]
    assert result["results"][0]["matched"] == [{"retrieval": "native", "rank": 1}, {"retrieval": "graph", "rank": 1}]
    entity, relation = result["graph"]
    assert entity["name"] == "North" and relation["target"] == "Pilot" and relation["relation_types"] == []
    assert {r["source_id"] for r in entity["sources"]} == {"meeting-1", "meeting-2"}
    ref = next(r for r in entity["sources"] if r["source_id"] == "meeting-2")
    assert ref["record_kind"] == "summary" and ref["derived_from"] == ["https://example.com/meeting"]
    assert ref["occurred_at"] == second["occurred_at"]
    assert ref["read_source"] == {"chunk_id": second["chunk_id"]}
    assert value.read(**ref["read_source"])["text"] == second["text"]
    assert entity["evidence_status"] == "model_derived_requires_original_source_review"
    assert "supersedes" not in json.dumps(result)


def test_graph_budget_skips_oversized_descriptions_but_keeps_chunks_and_reports_omissions():
    value = corpus();chunk = next(iter(value.chunks.values()))
    rows = [{"entity_name": "Oversized", "description": "x" * 20000, "source_id": native_id(value, chunk)}, {"entity_name": "Small", "description": "A concise description.", "source_id": native_id(value, chunk)}]
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value={"metadata": {"query_mode": "mix"}, "data": {"chunks": [{"content": value.render(chunk)}], "entities": rows}}), tokenizer=SimpleNamespace(encode=list))
    result = asyncio.run(search(value, rag, "Current pilot status"))
    assert [r["name"] for r in result["graph"]] == ["Small"]
    assert [{k: v for k, v in r.items() if k != "matched"} for r in result["results"]] == [value.read(chunk["chunk_id"])]
    assert result["graph_coverage"]["omitted"] == 1
    assert result["graph_coverage"]["tokens"] <= 6000


def test_graph_unknown_provenance_is_explicit_and_naive_does_not_return_graph():
    value = corpus();chunk = next(iter(value.chunks.values()))
    raw = {"metadata": {"query_mode": "mix"}, "data": {"chunks": [], "entities": [{"entity_name": "Partial", "description": "A derived claim.", "source_id": native_id(value, chunk) + "<SEP>not-in-snapshot"}, {"entity_name": "Untraceable", "description": "Unsupported", "source_id": "not-in-snapshot"}]}}
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value=raw), tokenizer=SimpleNamespace(encode=list))
    result = asyncio.run(search(value, rag, "Pilot context"))
    assert [r["name"] for r in result["graph"]] == ["Partial"]
    assert result["graph"][0]["unresolved_source_count"] == 1
    assert result["graph_coverage"]["untraceable"] == 1
    assert result["evidence_status"] == "candidates_require_source_review"
    raw["metadata"]["query_mode"] = "naive"
    result = asyncio.run(search(value, rag, "Pilot context", mode="naive"))
    assert result["graph"] == []


def test_graph_relations_carry_their_ontology_type_and_direction_without_reordering():
    value = corpus();chunk = next(iter(value.chunks.values()))
    source = native_id(value, chunk)
    raw = {"metadata": {"query_mode": "mix"}, "data": {
        "chunks": [{"content": value.render(chunk)}],
        "entities": [{"entity_name": "김민수", "entity_type": "person", "description": "PM", "source_id": source}],
        "relationships": [
            {"src_id": "의료 과제", "tgt_id": "김민수", "keywords": "PM,유형:담당", "description": "김민수가 PM이다.", "source_id": source},
            {"src_id": "가온", "tgt_id": "의료 과제", "keywords": "유형:담당", "description": "Mistyped.", "source_id": source},
            {"src_id": "A", "tgt_id": "B", "keywords": "유형:사용", "description": "Products.", "source_id": source},
        ],
    }}
    nodes = {"의료 과제": {"entity_type": "project"}, "가온": {"entity_type": "organization"}, "A": {"entity_type": "product"}, "B": {"entity_type": "product"}}
    store = SimpleNamespace(get_nodes_batch=AsyncMock(side_effect=lambda names: {name: nodes.get(name) for name in names}))
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value=raw), tokenizer=SimpleNamespace(encode=list), chunk_entity_relation_graph=store)
    result = asyncio.run(search(value, rag, "의료 과제 담당자", k=1))
    relations = [row for row in result["graph"] if row["kind"] == "relationship"]
    assert [(r["relation_types"], r["source"], r["target"], r["directed"]) for r in relations] == [
        (["담당"], "김민수", "의료 과제", True), ([], "가온", "의료 과제", False), (["사용"], "A", "B", False)]
    assert [r["description"] for r in relations] == ["김민수가 PM이다.", "Mistyped.", "Products."]
    assert "김민수" not in store.get_nodes_batch.await_args.args[0]
