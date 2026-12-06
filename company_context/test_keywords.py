"""Each generation's keyword index and its fusion with the graph result."""

import asyncio
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

from company_context import keywords
from company_context.context import build, close_engine, open_index, search
from company_context.test_context import corpus, record
from company_context.test_native import SyntheticModels
from company_context.test_people import business, document, slack


def test_query_words_lose_one_trailing_korean_particle():
    assert keywords.words("김민수가 제안서를, 회의 ‘SecuVault’에서는 과제의 CKKS?") == ["김민수", "제안서", "회의", "SecuVault", "과제", "CKKS"]
    assert keywords.words("?? -- 의") == []


def test_reciprocal_rank_fusion_cuts_each_list_and_keeps_graph_order_among_ties():
    assert keywords.fuse([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]
    assert keywords.fuse([["a", "b"], ["b", "a"]]) == ["a", "b"]
    assert keywords.fuse([[], [str(n) for n in range(60)]])[-1] == "49"


def written(tmp_path, value):
    path = tmp_path / "keywords.sqlite"
    keywords.write(value, path)
    return path


def test_publish_writes_the_index_and_chunk_people(tmp_path):
    value = business([slack(), document()])
    path = written(tmp_path, value)
    with sqlite3.connect(path) as db:
        rows = set(db.execute("SELECT chunk_id, person_id, name, role FROM chunk_people"))
        people = dict(db.execute("SELECT m.chunk_id, c.people FROM chunks c JOIN chunk_meta m ON m.rowid = c.rowid"))
    assert rows == {(chunk, row["person_id"], row["name"], row["role"]) for chunk, rows in value.chunk_people.items() for row in rows}
    slack_chunk = next(key for key, c in value.chunks.items() if c["source_id"] == "meeting-1")
    assert set(people[slack_chunk].split()) >= {"김민수", "minsu", "박지은", "jieun", "지은", "외부", "손님"}


def test_keyword_lists_take_prefixes_fall_back_to_any_word_and_list_a_named_persons_chunks(tmp_path):
    records = [document(source_id="drive:a", url="https://drive.google.com/file/d/a/view", text="스마트시티 제안서 작성", person_id="U1", occurred_at="2026-01-01T00:00:00+00:00"),
               document(source_id="drive:b", url="https://drive.google.com/file/d/b/view", text="회의록 정리", person_id="U1", occurred_at="2026-03-01T00:00:00+00:00"),
               document(source_id="drive:c", url="https://drive.google.com/file/d/c/view", text="스마트시티 예산", person_id="U2")]
    value = business(records)
    path = written(tmp_path, value)
    chunk = {c["source_id"]: key for key, c in value.chunks.items()}
    lists = keywords.search(path, "스마트시티의 제안서는", value.people)
    assert lists == [[chunk["drive:a"], chunk["drive:c"]]]
    lists = keywords.search(path, "minsu가 쓴 문서", value.people)
    assert lists[-1] == [chunk["drive:b"], chunk["drive:a"]]
    lists = keywords.search(path, "김민수 제안서", value.people)
    assert lists == [[chunk["drive:a"], chunk["drive:b"]], [chunk["drive:a"], chunk["drive:b"]]]


def graph_rag(value, chunks):
    raw = {"metadata": {"query_mode": "mix"}, "data": {"chunks": [{"content": value.render(value.chunks[key])} for key in chunks]}}
    return SimpleNamespace(aquery_data=AsyncMock(side_effect=lambda query, param: {**raw, "metadata": {"query_mode": param.mode}}))


def test_search_fuses_graph_and_keyword_chunks_in_mix_and_naive(tmp_path):
    records = [record("graph-only", text="Pilot evaluation notes"), record("both", text="Budget owner approved"), record("keyword-only", text="Budget spreadsheet")]
    value = corpus(records)
    value.keyword_index = written(tmp_path, value)
    chunk = {c["source_id"]: key for key, c in value.chunks.items()}
    rag = graph_rag(value, [chunk["graph-only"], chunk["both"]])
    for mode in ("mix", "naive"):
        result = asyncio.run(search(value, rag, "Budget", mode, 5))
        assert result["retrieval"]["keyword_index"] == "ready"
        assert [r["source_id"] for r in result["results"]] == ["both", "graph-only", "keyword-only"]
        assert result["results"][2] == value.read(chunk["keyword-only"])


def test_a_generation_without_the_index_searches_graph_only_and_says_so():
    value = corpus([record("graph-only", text="Pilot"), record("other", text="Budget")])
    rag = graph_rag(value, [next(iter(value.chunks))])
    result = asyncio.run(search(value, rag, "Budget", "mix", 5))
    assert result["retrieval"]["keyword_index"] == "absent"
    assert [r["source_id"] for r in result["results"]] == ["graph-only"]


def test_built_generations_carry_a_checked_index(tmp_path):
    async def run():
        models = SyntheticModels()
        value = business([slack(), document()])
        directory = tmp_path / "generation"
        ready = await build(value.snapshot, directory, models)
        assert ready["keyword_index"] == "keywords.sqlite"
        reopened, rag = await open_index(directory, models)
        try:
            assert reopened.keyword_index == directory / "keywords.sqlite"
            result = await search(reopened, rag, "박지은 검토", "naive", 5)
            assert result["retrieval"]["keyword_index"] == "ready"
            assert result["results"][0]["source_id"] == "meeting-1"
        finally:
            await close_engine(rag)
        with sqlite3.connect(directory / "keywords.sqlite") as db:
            db.execute("DELETE FROM chunk_meta WHERE rowid = 1")
        try:
            await open_index(directory, models)
        except ValueError as error:
            assert "keyword" in str(error)
        else:
            raise AssertionError("A keyword index that differs from the snapshot must not open")
        (directory / "keywords.sqlite").unlink()
        try:
            await open_index(directory, models)
        except ValueError as error:
            assert "keyword" in str(error)
        else:
            raise AssertionError("A generation built with a keyword index must keep it")
    asyncio.run(run())



def test_newest_first_uses_message_times_and_tolerates_unvalidated_span_times():
    assert keywords.chunk_time({"messages": [{"occurred_at": "2026-01-02T00:00:00+00:00"}, {"occurred_at": "garbled"}],
                                "occurred_at": None, "collected_at": "2026-01-01T00:00:00+00:00"}) == 1767312000.0
    assert keywords.chunk_time({"messages": [{"occurred_at": None}], "occurred_at": None, "updated_at": None,
                                "collected_at": "2026-01-01T00:00:00+00:00"}) == 1767225600.0
