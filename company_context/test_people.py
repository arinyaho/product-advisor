import asyncio
import json
import sqlite3
import unicodedata

import pytest

from company_context import keywords
from company_context.context import Corpus, build, digest
from company_context.test_context import record
from company_context.test_native import SyntheticModels

PEOPLE = {"U1": {"name": "김민수", "aliases": ["minsu"]}, "U2": {"name": "홍길동", "aliases": ["gildong", "길동"]}}


def spans(*authors):
    text, rows = "", []
    for position, (person, body) in enumerate(authors):
        block = f"[2026-10-01T00:0{position}:00+00:00] {body}\n"
        row = {"ts": f"1.{position}", "url": f"https://workspace.slack.com/archives/C001/p1{position}", "occurred_at": f"2026-10-01T00:0{position}:00+00:00",
               "updated_at": None, "start": len(text), "end": len(text) + len(block)}
        row.update({"person_id": person} if person in PEOPLE else {"person_id": None, "author": person})
        rows.append(row)
        text += block
    return {"message_spans": rows, "text": text, "chunking": "slack-messages-v1", "thread_ts": None}


def business(records, people=PEOPLE):
    return Corpus({"principal": "reader", "extraction_profile": "business", "people": people, "records": records})


def slack(**changes):
    row = record(**spans(("U1", "제안서 초안 공유합니다. <@U2> 검토 부탁해요. <@U9>"), ("외부 손님", "확인했습니다."), (None, "bot")))
    del row["author"]
    return {**row, "person_id": None, "author": None, **changes}


def document(**changes):
    row = record("drive:doc", source_type="docs", url="https://drive.google.com/file/d/doc/view", text="가" * 4000)
    del row["slack_conversation"], row["author"]
    return {**row, "person_id": "U2", **changes}


def test_business_records_and_spans_must_name_their_author_by_person_id():
    business([slack(), document()])
    with pytest.raises(ValueError, match="person_id"):
        business([record()])
    old = slack()
    old["message_spans"][0] = {k: v for k, v in old["message_spans"][0].items() if k != "person_id"} | {"author": "U1"}
    with pytest.raises(ValueError, match="person_id"):
        business([old])
    for invalid in (document(person_id="U404"), document(author="김민수"), {**slack(), "author": 3},
                    {k: v for k, v in slack().items() if k != "author"}):
        with pytest.raises(ValueError):
            business([invalid])
    for people in ({"U1": {"name": "", "aliases": []}}, {"U1": {"name": "김민수", "aliases": [""]}}, {"U1": {"name": "김민수"}}, []):
        with pytest.raises(ValueError):
            business([slack(person_id=None)], people)


def test_headers_carry_only_the_real_name_and_aliases_stay_out_of_identity():
    value = business([slack(), document()])
    renamed = business([slack(), document()], {**PEOPLE, "U2": {"name": "홍길동", "aliases": ["새 별명"]}, "U3": {"name": "새 사람", "aliases": []}})
    assert value.document_ids == renamed.document_ids
    assert value.native_chunks.keys() == renamed.native_chunks.keys()
    chunk = next(c for c in value.chunks.values() if c["source_id"] == "meeting-1")
    header = value.render(chunk).split("\n\n", 1)[0]
    assert "김민수" in header and "외부 손님" in header
    assert "U1" not in header and "minsu" not in header and "person_id" not in header
    assert [m["author"] for m in chunk["messages"]] == ["김민수", "외부 손님", None]
    assert all(c["author"] == "홍길동" for c in value.chunks.values() if c["source_id"] == "drive:doc")
    real_name_changed = business([slack(), document()], {**PEOPLE, "U2": {"name": "홍길동B", "aliases": []}})
    assert real_name_changed.document_ids["drive:doc"] != value.document_ids["drive:doc"]
    assert real_name_changed.document_ids["meeting-1"] != value.document_ids["meeting-1"]
    unrelated = business([document()], {**PEOPLE, "U1": {"name": "김민수B", "aliases": []}})
    assert unrelated.document_ids["drive:doc"] == business([document()]).document_ids["drive:doc"]


def test_directory_mentions_render_as_real_names_for_the_models_and_keywords_while_reads_keep_the_original(tmp_path):
    row = slack()
    row["text"] = row["text"].replace("<@U9>", "<@U9> <@U1|kim>")
    row["message_spans"][0]["end"] += len(" <@U1|kim>")
    for span in row["message_spans"][1:]:
        span["start"] += len(" <@U1|kim>")
        span["end"] += len(" <@U1|kim>")
    value = business([row])
    chunk = next(iter(value.chunks.values()))
    body = value.render(chunk).split("\n\n", 1)[1]
    assert "@홍길동 검토" in body and "<@U9> @김민수" in body and "<@U2>" not in body
    assert "<@U2>" in chunk["text"] and value.read(chunk["chunk_id"])["text"] == chunk["text"]
    keywords.write(value, tmp_path / "keywords.sqlite")
    with sqlite3.connect(tmp_path / "keywords.sqlite") as db:
        assert "@홍길동" in db.execute("SELECT text FROM chunks").fetchone()[0]


def test_only_referenced_directory_entries_are_kept_and_stored(tmp_path):
    people = {**PEOPLE, "U3": {"name": "김철수", "aliases": []}}
    value = business([slack()], people)
    assert value.people.keys() == value.snapshot["people"].keys() == {"U1", "U2"}
    assert value.version == digest(value.snapshot) == business([slack()]).version
    asyncio.run(build(value.snapshot | {"people": people}, tmp_path / "generation", SyntheticModels()))
    assert json.loads((tmp_path / "generation" / "snapshot.json").read_text())["people"].keys() == {"U1", "U2"}


def test_directory_names_are_nfc_and_aliases_too_short_or_naming_another_person_are_dropped():
    people = {"U1": {"name": unicodedata.normalize("NFD", "김민수"), "aliases": ["m", "홍길동", "minsu", unicodedata.normalize("NFD", "민수")]},
              "U2": {"name": "홍길동", "aliases": []}}
    value = business([document(person_id="U1"), document(source_id="drive:2", url="https://drive.google.com/file/d/2/view")], people)
    assert value.people["U1"] == {"name": "김민수", "aliases": ["minsu", "민수"]}
    assert next(iter(value.chunks.values()))["author"] == "김민수"


def test_chunk_people_hold_span_authors_document_authors_and_slack_mentions():
    value = business([slack(), document()])
    slack_chunk = next(key for key, c in value.chunks.items() if c["source_id"] == "meeting-1")
    assert value.chunk_people[slack_chunk] == [
        {"person_id": "U1", "name": "김민수", "role": "author"},
        {"person_id": None, "name": "외부 손님", "role": "author"},
        {"person_id": "U2", "name": "홍길동", "role": "mentioned"},
    ]
    documents = [key for key, c in value.chunks.items() if c["source_id"] == "drive:doc"]
    assert len(documents) == 3
    assert all(value.chunk_people[key] == [{"person_id": "U2", "name": "홍길동", "role": "author"}] for key in documents)


def test_snapshots_without_a_profile_keep_the_author_name_shape_and_identity():
    old = Corpus({"principal": "reader", "records": [record()]})
    assert next(iter(old.chunks.values()))["author"] == "Test representative"
    assert "person_id" not in json.dumps(next(iter(old.chunks.values())))
    assert list(old.chunk_people.values()) == [[{"person_id": None, "name": "Test representative", "role": "author"}]]


def test_a_business_build_sends_the_ontology_examples_and_the_authors_real_name(tmp_path):
    prompts = []

    class Capturing(SyntheticModels):
        async def extract(self, prompt, system_prompt=None, **kwargs):
            prompts.append((system_prompt or "", prompt))
            return await super().extract(prompt, system_prompt, **kwargs)

    value = business([document(text="스마트시티 사업 제안서를 공유합니다.")])
    asyncio.run(build(value.snapshot, tmp_path / "generation", Capturing()))
    system, user = prompts[0]
    assert "유형:발주" in system and "한빛정보진흥원" in system and "<Input Text>" in system
    assert "홍길동" in user and "U2" not in user and "gildong" not in user


def test_a_thread_roots_mentions_render_in_the_metadata_a_later_chunk_carries():
    row = record("thread-1", **spans(("U1", "<@U2> 확인 부탁해요 " + "가" * 3000), ("U1", "나" * 3000)))
    del row["author"]
    row.update(person_id=None, author=None, thread_ts="1.0")
    value = business([row])
    later = [chunk for chunk in value.chunks.values() if "root_context" in chunk]
    assert later and "<@U2>" in later[0]["root_context"]["text"]
    header = value.render(later[0]).split("\n\n", 1)[0]
    assert "@홍길동 확인" in header and "<@U2>" not in header
    assert "<@U2>" in value.read(later[0]["chunk_id"])["root_context"]["text"]
