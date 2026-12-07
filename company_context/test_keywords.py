import asyncio
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading
import unicodedata
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from company_context import keywords
from company_context.context import build, close_engine, open_index, search
from company_context.sync import publish
from company_context.test_context import corpus, record
from company_context.test_native import SyntheticModels
from company_context.test_people import business, document, slack


def test_query_words_lose_one_trailing_korean_particle():
    assert [stem for _, stem in keywords.split("김민수가 제안서를, 회의 ‘SecuVault’에서는 과제의 CKKS?")] == ["김민수", "제안서", "회의", "SecuVault", "과제", "CKKS"]
    assert keywords.split("?? -- 의") == []


def test_reciprocal_rank_fusion_cuts_each_list_and_keeps_graph_order_among_ties():
    assert keywords.fuse([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]
    assert keywords.fuse([["a", "b"], ["b", "a"]]) == ["a", "b"]
    assert keywords.fuse([[], [str(n) for n in range(150)]])[-1] == "99"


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
    assert set(people[slack_chunk].split()) >= {"김민수", "minsu", "김예은", "yeeun", "지은", "외부", "손님"}


def test_keyword_lists_take_prefixes_fall_back_to_any_word_and_list_a_named_persons_chunks(tmp_path):
    records = [document(source_id="drive:a", url="https://drive.google.com/file/d/a/view", text="스마트시티 제안서 작성", person_id="U1", occurred_at="2026-01-01T00:00:00+00:00"),
               document(source_id="drive:b", url="https://drive.google.com/file/d/b/view", text="회의록 정리", person_id="U1", occurred_at="2026-03-01T00:00:00+00:00"),
               document(source_id="drive:c", url="https://drive.google.com/file/d/c/view", text="스마트시티 예산", person_id="U2")]
    value = business(records)
    path = written(tmp_path, value)
    chunk = {c["source_id"]: key for key, c in value.chunks.items()}
    lists = keywords.search(path, "스마트시티의 제안서는", value.people)
    assert lists == [[chunk["drive:a"], chunk["drive:c"]]]
    lists = keywords.search(path, "minsu", value.people)
    assert lists[-1] == [chunk["drive:b"], chunk["drive:a"]]
    lists = keywords.search(path, "김민수 제안서", value.people)
    assert lists == [[chunk["drive:a"]], [chunk["drive:a"]]]
    assert keywords.search(path, "스마트시티의 제안서는", value.people, {chunk["drive:a"]}) == [[chunk["drive:c"]]]
    assert keywords.search(path, "minsu", value.people, {chunk["drive:b"]})[-1] == [chunk["drive:a"]]
    assert keywords.search(path, "김민수 제안서", value.people, {chunk["drive:a"]}) == [[], []]


def named(number, person, text, **changes):
    return document(source_id=f"drive:{number}", url=f"https://drive.google.com/file/d/{number}/view", text=text, person_id=person, **changes)


def source_ids(value, keys):
    return [value.chunks[key]["source_id"] for key in keys]


def test_a_name_with_a_topic_lists_only_that_persons_chunks_on_the_topic(tmp_path):
    records = [named(f"lunch{n}", "U1", f"점심 메뉴 {n}", occurred_at=f"2026-02-{n + 1:02d}T00:00:00+00:00") for n in range(20)]
    records += [named("budget", "U1", "예산 초안"), *(named(f"plan{n}", "U2", f"2027 예산 계획 {n}") for n in range(5))]
    value = business(records)
    path = written(tmp_path, value)
    for query in ("김민수 예산", "김민수님의 예산"):
        words, person = (source_ids(value, keys) for keys in keywords.search(path, query, value.people))
        assert person == ["drive:budget"]
        assert words[0] == "drive:budget" and not any(source.startswith("drive:lunch") for source in words)
    graph = [key for key, c in value.chunks.items() if c["source_id"].startswith("drive:plan")]
    fused = source_ids(value, keywords.fuse([graph, *keywords.search(path, "김민수 예산", value.people)]))
    assert fused[0] == "drive:budget" and not any(source.startswith("drive:lunch") for source in fused)


def test_directory_names_match_with_honorifics_particles_and_spacing_but_not_as_a_prefix(tmp_path):
    people = {"U1": {"name": "김 민수", "aliases": ["민수"]}, "U3": {"name": "이가", "aliases": []},
              "U4": {"name": "홍길은", "aliases": []}, "U5": {"name": "Minsu Kim (Lab)", "aliases": []}}
    value = business([named(person.lower(), person, "일정 공유") for person in people], people)
    path = written(tmp_path, value)

    def person(query):
        lists = keywords.search(path, query, value.people)
        return source_ids(value, lists[1]) if len(lists) > 1 else []

    for query in ("김민수님이 말한 일정", "민수씨", "민수씨가", "김 민수의 일정", "김민수가"):
        assert person(query) == ["drive:u1"], query
    assert person("홍길은") == person("홍길은이") == ["drive:u4"]
    assert person("이가가") == ["drive:u3"]
    assert person("Minsu Kim (Lab)") == ["drive:u5"]
    assert person("김민수진") == person("홍길은님은요") == []


def test_a_word_and_its_particle_free_stem_are_searched_as_prefixes_while_a_directory_name_stays_whole(tmp_path):
    value = business([named("a", "U1", "예산에서 빠진 항목"), named("b", "U1", "회의록 정리"), named("c", "U1", "김예훈 보고서"), named("d", "U2", "일정")],
                     {"U1": {"name": "김민수", "aliases": []}, "U2": {"name": "김예은", "aliases": []}})
    path = written(tmp_path, value)
    assert source_ids(value, keywords.search(path, "예산을", value.people)[0]) == ["drive:a"]
    assert source_ids(value, keywords.search(path, "회의를", value.people)[0]) == ["drive:b"]
    assert source_ids(value, keywords.search(path, "김예은이", value.people)[0]) == ["drive:d"]


def test_queries_titles_and_names_match_in_either_unicode_form(tmp_path):
    nfd = lambda text: unicodedata.normalize("NFD", text)
    value = business([named("a", "U2", "내용 없음", title=nfd("스마트시티 제안서.docx"))], {"U2": {"name": nfd("김예은"), "aliases": []}})
    path = written(tmp_path, value)
    for query in ("스마트시티 제안서", nfd("스마트시티 제안서")):
        assert source_ids(value, keywords.search(path, query, value.people)[0]) == ["drive:a"]
    for query in ("김예은 문서", nfd("김예은 문서")):
        assert source_ids(value, keywords.search(path, query, value.people)[1]) == []
        assert source_ids(value, keywords.search(path, query.split()[0], value.people)[1]) == ["drive:a"]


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
        assert {k: v for k, v in result["results"][2].items() if k != "matched"} == value.read(chunk["keyword-only"])


def test_each_result_says_which_retrievals_found_it_and_its_rank_in_each(tmp_path):
    records = [record("graph-only", text="Pilot evaluation notes"), record("both", text="Budget owner approved"), record("keyword-only", text="Budget spreadsheet")]
    value = corpus(records)
    value.keyword_index = written(tmp_path, value)
    chunk = {c["source_id"]: key for key, c in value.chunks.items()}
    rag = graph_rag(value, [chunk["graph-only"], chunk["both"]])
    result = asyncio.run(search(value, rag, "Budget", "mix", 5))
    text = keywords.search(value.keyword_index, "Budget", value.people)[0]
    matched = {r["source_id"]: r["matched"] for r in result["results"]}
    assert matched["graph-only"] == [{"retrieval": "mix", "rank": 1}]
    assert matched["both"] == [{"retrieval": "mix", "rank": 2}, {"retrieval": "keyword_text", "rank": text.index(chunk["both"]) + 1}]
    assert matched["keyword-only"] == [{"retrieval": "keyword_text", "rank": text.index(chunk["keyword-only"]) + 1}]


def test_the_engine_list_is_named_by_the_mode_it_ran(tmp_path):
    value = corpus([record("a", text="Budget owner")])
    value.keyword_index = written(tmp_path, value)
    result = asyncio.run(search(value, graph_rag(value, list(value.chunks)), "Budget", "naive", 5))
    assert [m["retrieval"] for m in result["results"][0]["matched"]] == ["naive", "keyword_text"]


def test_a_directory_person_list_is_reported_as_keyword_people(tmp_path):
    value = business([named("a", "U1", "예산 보고"), named("b", "U2", "예산 일정")], {"U1": {"name": "김민수", "aliases": []}, "U2": {"name": "김예은", "aliases": []}})
    value.keyword_index = written(tmp_path, value)
    result = asyncio.run(search(value, graph_rag(value, []), "김민수 예산", "naive", 5))
    names = {r["source_id"]: [m["retrieval"] for m in r["matched"]] for r in result["results"]}
    assert names["drive:a"] == ["keyword_text", "keyword_people"]


def test_a_keyword_failure_degrades_to_the_graph_result_and_says_so(tmp_path):
    value = corpus([record("graph-only", text="Pilot"), record("other", text="Budget")])
    rag = graph_rag(value, [next(iter(value.chunks))])
    stale = corpus([record("elsewhere", text="Budget")])
    keywords.write(stale, tmp_path / "stale.sqlite")
    for index in (tmp_path / "absent.sqlite", tmp_path / "stale.sqlite"):
        value.keyword_index = index
        result = asyncio.run(search(value, rag, "Budget", "mix", 5))
        assert result["retrieval"]["status"] == "ready"
        assert result["retrieval"]["keyword_index"] == "failed" and result["retrieval"]["keyword_error_type"]
        assert [r["source_id"] for r in result["results"]] == ["graph-only"]


def test_keyword_search_runs_off_the_event_loop(tmp_path, monkeypatch):
    value = corpus([record("graph-only", text="Pilot")])
    value.keyword_index = written(tmp_path, value)
    threads = []
    monkeypatch.setattr(keywords, "search", lambda *args: threads.append(threading.current_thread()) or [])
    asyncio.run(search(value, graph_rag(value, list(value.chunks)), "Pilot", "naive", 5))
    assert threads and threads[0] is not threading.main_thread()


def test_concurrent_writers_leave_one_complete_index(tmp_path):
    value = business([slack(), document()])
    path = tmp_path / "keywords.sqlite"
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: keywords.write(value, path), range(16)))
    keywords.check(path, value)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["keywords.sqlite", "keywords.sqlite.lock"]


def test_a_write_removes_what_killed_writers_left_behind(tmp_path):
    value = business([slack(), document()])
    path = tmp_path / "keywords.sqlite"
    for orphan in ("keywords.sqlite.k1.partial", "keywords.sqlite.k1.partial-journal", "keywords.sqlite.k2.partial"):
        (tmp_path / orphan).write_bytes(b"")
    keywords.write(value, path)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["keywords.sqlite", "keywords.sqlite.lock"]


def test_opening_a_generation_without_the_index_writes_it_from_the_stored_corpus(tmp_path):
    async def run():
        models = SyntheticModels()
        directory = tmp_path / "generation"
        await build(business([slack(), document()]).snapshot, directory, models)
        (directory / "keywords.sqlite").unlink()
        calls = models.calls
        reopened, rag = await open_index(directory, models)
        try:
            assert (directory / "keywords.sqlite").is_file() and models.calls == calls
            result = await search(reopened, rag, "김예은 검토", "naive", 5)
            assert result["retrieval"]["keyword_index"] == "ready"
        finally:
            await close_engine(rag)
        (directory / "keywords.sqlite").unlink()
        directory.chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                await open_index(directory, models)
        finally:
            directory.chmod(0o700)
    asyncio.run(run())


def test_a_served_generation_keeps_reading_its_own_files_after_current_moves(tmp_path):
    def budget(number, text):
        return document(source_id=f"drive:d{number}", url=f"https://drive.google.com/file/d/d{number}/view", text=text)

    async def run():
        models = SyntheticModels()
        await build(business([budget(1, "예산 검토 회의")]).snapshot, tmp_path / "A", models)
        await build(business([budget(1, "예산 검토 회의"), budget(2, "예산 증액 요청")]).snapshot, tmp_path / "B", models)
        publish(tmp_path / "A", tmp_path / "current")
        served, rag = await open_index(tmp_path / "current", models)
        try:
            publish(tmp_path / "B", tmp_path / "current")
            result = await search(served, rag, "예산 증액", "naive", 5)
            assert result["retrieval"]["status"] == "ready" and result["retrieval"]["keyword_index"] == "ready"
            assert [r["source_id"] for r in result["results"]] == ["drive:d1"]
        finally:
            await close_engine(rag)
    asyncio.run(run())


def test_built_generations_carry_a_checked_index(tmp_path):
    async def run():
        models = SyntheticModels()
        value = business([slack(), document()])
        directory = tmp_path / "generation"
        await build(value.snapshot, directory, models)
        reopened, rag = await open_index(directory, models)
        try:
            assert reopened.keyword_index == directory.resolve() / "keywords.sqlite"
            result = await search(reopened, rag, "김예은 검토", "naive", 5)
            assert result["retrieval"]["keyword_index"] == "ready"
            assert result["results"][0]["source_id"] == "meeting-1"
        finally:
            await close_engine(rag)
        with sqlite3.connect(directory / "keywords.sqlite") as db:
            db.execute("DELETE FROM chunk_meta WHERE rowid = 1")
        with pytest.raises(ValueError, match="keyword"):
            await open_index(directory, models)
    asyncio.run(run())


def test_newest_first_uses_message_times_and_tolerates_unvalidated_span_times():
    assert keywords.chunk_time({"messages": [{"occurred_at": "2026-01-02T00:00:00+00:00"}, {"occurred_at": "garbled"}],
                                "occurred_at": None, "collected_at": "2026-01-01T00:00:00+00:00"}) == 1767312000.0
    assert keywords.chunk_time({"messages": [{"occurred_at": None}], "occurred_at": None, "updated_at": None,
                                "collected_at": "2026-01-01T00:00:00+00:00"}) == 1767225600.0
