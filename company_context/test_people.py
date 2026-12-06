"""People come from the snapshot's directory: records name authors by person_id and chunks name them by real name."""

import asyncio
import json

import pytest

from company_context.context import Corpus, build
from company_context.test_context import record
from company_context.test_native import SyntheticModels

PEOPLE = {"U1": {"name": "김민수", "aliases": ["minsu"]}, "U2": {"name": "박지은", "aliases": ["jieun", "지은"]}}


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
    renamed = business([slack(), document()], {**PEOPLE, "U2": {"name": "박지은", "aliases": ["새 별명"]}, "U3": {"name": "새 사람", "aliases": []}})
    assert value.document_ids == renamed.document_ids
    assert value.native_chunks.keys() == renamed.native_chunks.keys()
    chunk = next(c for c in value.chunks.values() if c["source_id"] == "meeting-1")
    header = value.render(chunk).split("\n\n", 1)[0]
    assert "김민수" in header and "외부 손님" in header
    assert "U1" not in header and "minsu" not in header and "person_id" not in header
    assert [m["author"] for m in chunk["messages"]] == ["김민수", "외부 손님", None]
    assert all(c["author"] == "박지은" for c in value.chunks.values() if c["source_id"] == "drive:doc")
    real_name_changed = business([slack(), document()], {**PEOPLE, "U2": {"name": "박지은B", "aliases": []}})
    assert real_name_changed.document_ids["drive:doc"] != value.document_ids["drive:doc"]
    assert real_name_changed.document_ids["meeting-1"] == value.document_ids["meeting-1"]


def test_chunk_people_hold_span_authors_document_authors_and_slack_mentions():
    value = business([slack(), document()])
    slack_chunk = next(key for key, c in value.chunks.items() if c["source_id"] == "meeting-1")
    assert value.chunk_people[slack_chunk] == [
        {"person_id": "U1", "name": "김민수", "role": "author"},
        {"person_id": None, "name": "외부 손님", "role": "author"},
        {"person_id": "U2", "name": "박지은", "role": "mentioned"},
    ]
    documents = [key for key, c in value.chunks.items() if c["source_id"] == "drive:doc"]
    assert len(documents) == 3
    assert all(value.chunk_people[key] == [{"person_id": "U2", "name": "박지은", "role": "author"}] for key in documents)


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
    assert "박지은" in user and "U2" not in user and "jieun" not in user
