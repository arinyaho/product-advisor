import asyncio
import errno
import gc
import importlib.util
import inspect
import itertools
from io import StringIO
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace
import unicodedata
from unittest.mock import AsyncMock, patch

import httpx
from lightrag.utils import TruncatedResponse
import pytest
import tiktoken

from company_context import private_slack_graph as graph, project_claims as claims
from company_context.test_native import SyntheticModels
from company_context.test_private_slack_graph import (SETTINGS, profile, record,  # noqa: F401 (profile is a fixture)
                                                      workspace_document)

FORMAL = "제조 문서 검색 플랫폼 개발사업"
SHORT = "제조 문서 과제"
NAMED = f"{FORMAL}(이하 {SHORT})은 가온소프트가 주관한다."
PERIOD = "사업기간: 2026.04.01 ~ 2028.12.31"
WHOLE = {"start": "2026-04-01", "end": "2028-12-31"}
DOCUMENT = workspace_document("drive") | {"title": "사업 공고문", "text": f"{NAMED} 가온소프트 내부 단가는 공개하지 않는다. {PERIOD}"}
THREAD = record() | {"title": "#일정 thread", "text": f"내일 {SHORT} 회의 자료를 공유합니다."}


PROJECTS = ((FORMAL, FORMAL, "Project"), (SHORT, SHORT, "Project"))


def chat(reply, entities=PROJECTS):
    sent = {"extraction": [], "claims": [], "most": 0}
    active = 0

    class Models(SyntheticModels):
        failure_code = failure_detail = None
        source_failure_details = {}

        def __init__(self, *args, **kwargs):
            self.calls = 0

        async def extract(self, prompt, system_prompt=None, **kwargs):
            nonlocal active
            self.calls += 1
            if (system_prompt or "").startswith(claims.PROMPT):
                sent["claims"].append(prompt)
                active += 1
                sent["most"] = max(sent["most"], active)
                await asyncio.sleep(0)
                active -= 1
                return reply(prompt, system_prompt)
            sent["extraction"].append(prompt)
            rows = [f"entity<|#|>{name}<|#|>{kind}<|#|>{name}은 사업이다." for needle, name, kind in entities if needle in prompt]
            return "\n".join(rows + ["<|COMPLETE|>"])

    return Models, sent


def stating(*stated):
    def reply(window, system_prompt):
        parts = re.split(r"^\[chunk ([0-9]+)\]$", window, flags=re.MULTILINE)
        lines = [json.dumps({"chunk": int(number), "project": project, "attribute": attribute, "value": value,
                             "quote": quote, **({"unit_quote": unit[0]} if unit else {})}, ensure_ascii=False)
                 for project, attribute, value, quote, *unit in stated for number, text in zip(parts[1::2], parts[2::2])
                 if quote in text and project in system_prompt]
        return "\n".join(lines) or "NONE"
    return reply


FUNDED = (FORMAL, "participant_org", {"name": "가온소프트", "role": "주관"}, NAMED)
HOSTED = f"{SHORT}는 가온소프트가 주관한다."
HOSTED_FUNDED = (SHORT, "participant_org", {"name": "가온소프트", "role": "주관"}, HOSTED)
JOINED_CLAIMS = (FUNDED, (FORMAL, "formal_name", FORMAL, NAMED), (FORMAL, "total_period", WHOLE, PERIOD),
                 (FORMAL, "alias", SHORT, NAMED))
JOINED = stating(*JOINED_CLAIMS)


def stage():
    return claims.stage(SyntheticModels.config)


def build(tmp_path, name, records, models, profile, previous=None, parallelism=1, **fields):
    root = tmp_path / name
    root.mkdir(mode=0o700)
    request = {"revision": "a" * 64, "build": "build-1", "records": records, **({"previous": str(previous)} if previous else {}), **fields}
    with patch.object(graph, "ConfiguredModels", models):
        return root, asyncio.run(graph.build_batch(root, request, profile=profile, workspace_sources=True, parallelism=parallelism))


def listed(root, models, profile, exclude=(), joined=None):
    request = {"exclude": list(exclude), **({"joined": joined} if joined is not None else {})}
    with patch.object(graph, "ConfiguredModels", models):
        return graph.projects(root, request, profile=profile, workspace_sources=True)


def shown(row, urls=None, **value):
    """A value or conflict as `projects` shows it, its key taken from its value's fields."""
    stated = {field: part for field, part in value.items() if field not in ("attribute", "quote", "unit_quote")}
    if "name" in value:
        value["own"] = False
    return {**value, "key": claims.value_key(stated.get("value") if list(stated) == ["value"] else stated),
            "urls": urls or [row["url"]], "url": row["url"], "title": row["title"]}


def source(row, document=None):
    return {"url": row["url"], "title": row["title"], "document": document and document | {
        "key": claims.value_key({"kind": document["kind"], "date": document["date"]})}}


def unstated(names, *sources):
    return {"names": names, "participation": None, "formal_name": None, "period": None, "aliases": [], "client": None, "sector": None, "kind": None,
            "total_budget": None, "org_budgets": [], "annual_budgets": [], "deadlines": [], "participant_orgs": [],
            "researchers": [], "performers": [], "manager": None, "conflicts": [], "sources": [source(row) for row in sources]}


def about(root, models, profile, name=FORMAL):
    [project] = [project for project in listed(root, models, profile)["projects"] if name in project["names"]]
    return project


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_document_and_a_thread_naming_it_by_its_stated_short_name_give_one_project_with_quoted_values(
        tmp_path, profile, parallelism):
    models, _ = chat(JOINED)
    root, _ = build(tmp_path, "generation", [DOCUMENT, THREAD], models, profile, parallelism=parallelism)
    assert listed(root, models, profile) == {
        "claim_stage": stage(), "stage_current": True, "pending_sources": 0, "unreadable_sources": 0, "failed_sources": [],
        "evidence_attributes": list(claims.EVIDENCE), "projects": [unstated(sorted([FORMAL, SHORT]), DOCUMENT, THREAD) | {
            "formal_name": shown(DOCUMENT, value=FORMAL, quote=NAMED), "period": shown(DOCUMENT, **WHOLE, quote=PERIOD),
            "aliases": [shown(DOCUMENT, value=SHORT, quote=NAMED)],
            "participant_orgs": [shown(DOCUMENT, name="가온소프트", role="주관", quote=NAMED)]}], "ocr_only": []}


def test_projects_answers_from_what_the_build_wrote_without_opening_the_graph(tmp_path, profile):
    models, _ = chat(JOINED)
    root, _ = build(tmp_path, "generation", [DOCUMENT, THREAD], models, profile)
    before = listed(root, models, profile, exclude=[THREAD["source_id"]], joined=[[FORMAL, SHORT]])
    with patch.object(graph.context, "open_index", AsyncMock(side_effect=AssertionError("projects opened the graph"))):
        assert listed(root, models, profile, exclude=[THREAD["source_id"]], joined=[[FORMAL, SHORT]]) == before


def built_through_the_command_line(tmp_path, monkeypatch, capsys):
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(JOINED(prompt, system)))
    run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]})
    return run, tmp_path / "generations" / "generation-1"


def test_projects_of_a_generation_built_before_the_build_wrote_its_list_fails_with_a_code_and_opens_nothing(
        tmp_path, monkeypatch, capsys):
    run, root = built_through_the_command_line(tmp_path, monkeypatch, capsys)
    (root / "project-evidence.json").unlink(missing_ok=True)
    with patch.object(graph.context, "open_index", AsyncMock(side_effect=AssertionError("projects opened the graph"))), \
            pytest.raises(SystemExit):
        run("projects", "generation-1", {})
    assert json.loads(capsys.readouterr().out) == {"error": "project_evidence_missing"}


def test_a_build_whose_projects_list_fails_publishes_its_graph_and_its_list_answers_with_a_code(tmp_path, monkeypatch, capsys):
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(JOINED(prompt, system)))
    with patch.object(graph.project_claims, "evidence", AsyncMock(side_effect=RuntimeError("synthetic"))):
        try:
            built = run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]})
        except SystemExit:
            built = None
    assert built is not None and json.loads(built)["source_count"] == 2
    assert "project_evidence\nRuntimeError" in (tmp_path / "generations" / graph.FAILURE_LOG).read_text()
    with pytest.raises(SystemExit):
        run("projects", "generation-1", {})
    assert json.loads(capsys.readouterr().out) == {"error": "project_evidence_missing"}


@pytest.mark.parametrize("enabled", (True, False))
def test_projects_leaves_the_garbage_collector_as_it_found_it(tmp_path, profile, enabled):
    models, _ = chat(JOINED)
    root, _ = build(tmp_path, "generation", [DOCUMENT, THREAD], models, profile)
    (gc.enable if enabled else gc.disable)()
    try:
        listed(root, models, profile)
        assert gc.isenabled() == enabled
    finally:
        gc.enable()


def test_a_list_file_of_another_format_answers_like_a_missing_one_until_the_next_build_writes_it(tmp_path, monkeypatch, capsys):
    run, root = built_through_the_command_line(tmp_path, monkeypatch, capsys)
    shown_projects = run("projects", "generation-1", {})
    written = json.loads((root / "project-evidence.json").read_text())
    written.pop("format", None)
    graph.private_textbooks.write(root / "project-evidence.json", written)
    with pytest.raises(SystemExit):
        run("projects", "generation-1", {})
    assert json.loads(capsys.readouterr().out) == {"error": "project_evidence_missing"}
    run("build-batch", "generation-2", {"revision": "a" * 64, "build": "build-2", "records": [DOCUMENT, THREAD],
                                        "previous": str(root)})
    assert run("projects", "generation-2", {}) == shown_projects


def test_a_period_on_a_page_that_does_not_name_the_project_is_found(tmp_path, profile):
    document = DOCUMENT | {"text": f"{NAMED} 공고문".ljust(graph.context.CHUNK_CHARACTERS) + PERIOD}
    models, sent = chat(stating(FUNDED, (FORMAL, "total_period", WHOLE, PERIOD)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert listed(root, models, profile)["projects"][0]["period"] == shown(document, **WHOLE, quote=PERIOD)
    assert len(sent["claims"]) == 2


def test_a_project_whose_sources_state_no_client_funder_or_contract_is_not_listed(tmp_path, profile):
    models, _ = chat(stating())
    root, _ = build(tmp_path, "generation", [THREAD], models, profile)
    assert listed(root, models, profile) == {"claim_stage": stage(), "stage_current": True, "pending_sources": 0,
                                            "unreadable_sources": 0, "failed_sources": [],
                                            "evidence_attributes": list(claims.EVIDENCE), "projects": [], "ocr_only": []}


FIRST_YEAR = {"start": "2026-04-01", "end": "2026-12-31"}


@pytest.mark.parametrize(("quote", "value", "kept"), (
    ("1차년도: 2026.04.01 ~ 2026.12.31", FIRST_YEAR, False),
    ("1차연도 사업기간: 2026.04.01 ~ 2026.12.31", FIRST_YEAR, False),
    ("1차 년도 사업기간: 2026.04.01 ~ 2026.12.31", FIRST_YEAR, False),
    ("당해 연도 연구기간: 2026.4.1.~2026.12.31.", FIRST_YEAR, False),
    ("1차년도 사업기간: 2026.04.01 ~ 2026.12.31 (총괄책임자 김가온)", FIRST_YEAR, False),
    ("1차년도: 2026.04.01 ~ 2026.12.31, 총사업비 5억원", FIRST_YEAR, False),
    ("2년차 수행기간 2027.01.01 ~ 2027.12.31 전체회의는 분기마다 연다.", {"start": "2027-01-01", "end": "2027-12-31"}, False),
    ("총 사업기간: 2026.04.01 ~ 2028.12.31 (1차년도 2026.04.01 ~ 2026.12.31)", WHOLE, True),
    ("전체 연구 기간은 2026.04.01 ~ 2028.12.31이며 2년차부터 확대한다.", WHOLE, True),
))
def test_a_period_of_one_year_is_not_a_total_period(tmp_path, profile, quote, value, kept):
    document = DOCUMENT | {"text": f"{NAMED} {quote}"}
    models, _ = chat(stating(FUNDED, (FORMAL, "total_period", value, quote)))
    root, built = build(tmp_path, "generation", [document], models, profile)
    periods = [project["period"] for project in listed(root, models, profile)["projects"] if FORMAL in project["names"]]
    assert periods == [shown(document, **value, quote=quote) if kept else None]
    assert built["claims_dropped"] == (0 if kept else 2)


@pytest.mark.parametrize(("quote", "kept"), (
    ("사업기간: 2026-4 ~ 2028-12", True),
    ("사업기간은 2026년 4월부터 2028년 12월까지이다.", True),
    ("사업기간：２０２６．４．１～２０２８．１２．３１", True),
    ("2026년 착수, 4개 기관이 2028년까지 12개 과제를 수행한다.", False),
    ("2026년 4개 기관이 참여하여 2028년 12개 과제를 완료한다.", False),
))
def test_a_total_period_needs_the_year_and_month_of_each_end_as_a_pair_in_its_quote(tmp_path, profile, quote, kept):
    document = DOCUMENT | {"text": f"{NAMED} {quote}"}
    models, _ = chat(stating(FUNDED, (FORMAL, "total_period", WHOLE, quote)))
    root, built = build(tmp_path, "generation", [document], models, profile)
    periods = [project["period"] for project in listed(root, models, profile)["projects"] if FORMAL in project["names"]]
    assert periods == [shown(document, **WHOLE, quote=unicodedata.normalize("NFKC", quote)) if kept else None]
    assert built["claims_dropped"] == (0 if kept else 2)


@pytest.mark.parametrize("claim", (
    {"quote": f"{FORMAL}은 2027년에 끝난다."},
    {"project": "가온소프트 협력 과제", "attribute": "alias", "value": "가온소프트"},
    {"chunk": 2},
    {"value": "개발사업", "quote": "개발사업(이하"},
    {"value": "제조 문서 플랫폼 사업"},
    {"attribute": "total_period", "value": WHOLE},
    {"attribute": "total_period", "value": {"start": "2028-12-31", "end": "2026-04-01"}, "quote": PERIOD},
    {"attribute": "budget"},
    {"attribute": "client", "value": "미래기술진흥원"},
    {"attribute": "sector", "value": "government"},
    {"attribute": "kind", "value": "consulting"},
    {"attribute": "participant_org", "value": {"name": "가온소프트", "role": "후원"}},
    {"attribute": "participant_org", "value": "가온소프트"},
    {"attribute": "researcher",
     "value": {"name": "가온소프트", "org": "가온소프트", "role": "연구원", "rate": None, "start": None, "end": None}},
    {"attribute": "deadline", "value": {"date": "2028-12-30", "what": "사업기간"}, "quote": PERIOD},
    {"attribute": "deadline", "value": {"date": "2028-12-31", "what": "최종보고서"}, "quote": PERIOD},
    {"attribute": "document", "value": {"kind": "report", "date": None}},
), ids=("quote not in the chunk", "project not listed", "chunk not in the window", "quote under 8 characters",
        "name not in the quote", "period not in the quote", "start after end", "unknown attribute",
        "client not in the quote", "sector outside its values", "kind outside its values", "organization role outside its values",
        "organization not an object", "researcher role outside its values", "deadline date not in the quote",
        "deadline subject not in the quote", "document kind outside its values"))
def test_a_claim_that_fails_a_check_is_dropped(tmp_path, profile, claim):
    stated = {"chunk": 1, "project": FORMAL, "attribute": "formal_name", "value": FORMAL, "quote": NAMED} | claim
    models, _ = chat(lambda window, system_prompt: "\n".join([json.dumps(stated, ensure_ascii=False),
                                                               stating(FUNDED)(window, system_prompt)]))
    root, built = build(tmp_path, "generation", [DOCUMENT], models, profile)
    assert built["claims_dropped"] == 2
    assert listed(root, models, profile)["projects"] == [unstated([FORMAL], DOCUMENT) | {
        "participant_orgs": [shown(DOCUMENT, name="가온소프트", role="주관", quote=NAMED)]}]


def test_an_excluded_document_contributes_no_value_and_a_project_only_it_names_leaves(tmp_path, profile):
    thread = THREAD | {"text": f"{THREAD['text']} {HOSTED}"}
    models, _ = chat(stating(*JOINED_CLAIMS, (SHORT, "formal_name", FORMAL, NAMED), HOSTED_FUNDED))
    root, _ = build(tmp_path, "generation", [DOCUMENT, thread], models, profile)
    assert listed(root, models, profile, exclude=[DOCUMENT["source_id"]])["projects"] == [unstated([SHORT], thread) | {
        "participant_orgs": [shown(thread, name="가온소프트", role="주관", quote=HOSTED)]}]


@pytest.mark.parametrize(("constant", "changed", "reads"), (("PROMPT", claims.PROMPT + "\n", 4), ("CODE", "0" * 64, 0)),
                         ids=("a changed prompt reads every source", "changed code checks the stored replies"))
def test_a_changed_claim_stage_reruns_only_the_stage(tmp_path, profile, monkeypatch, constant, changed, reads):
    models, sent = chat(JOINED)
    first, built = build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    assert len(sent["claims"]) == 4
    sent["extraction"].clear()
    sent["claims"].clear()
    second, _ = build(tmp_path, "generation-2", [DOCUMENT, THREAD], models, profile, previous=first)
    assert (sent["extraction"], sent["claims"]) == ([], [])
    monkeypatch.setattr(claims, constant, changed)
    third, rerun = build(tmp_path, "generation-3", [DOCUMENT, THREAD], models, profile, previous=second)
    assert sent["extraction"] == [] and len(sent["claims"]) == reads
    assert rerun["profile_id"] == built["profile_id"] and rerun["claim_stage"] == stage() != built["claim_stage"]
    assert listed(second, models, profile)["stage_current"] is False
    assert listed(third, models, profile)["stage_current"] is True


def test_sources_over_the_chunk_budget_wait_for_the_next_batch_apart_from_the_records_left(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)
    models, sent = chat(JOINED)
    first, built = build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    assert len(built["indexed"]) + built["remaining"] == 2
    assert (built["remaining"], built["claims_remaining"]) == (0, 1)
    assert (len(sent["claims"]), listed(first, models, profile)["pending_sources"]) == (2, 1)
    second, rest = build(tmp_path, "generation-2", [DOCUMENT, THREAD], models, profile, previous=first)
    assert (rest["remaining"], rest["claims_remaining"], rest["claims_error"]) == (0, 0, None)
    assert (len(sent["claims"]), listed(second, models, profile)["pending_sources"]) == (4, 0)


def test_a_changed_stage_keeps_a_sources_old_claims_until_it_is_read_again(tmp_path, profile, monkeypatch):
    thread = THREAD | {"text": HOSTED}
    models, sent = chat(stating(*JOINED_CLAIMS, HOSTED_FUNDED))
    first, _ = build(tmp_path, "generation-1", [thread, DOCUMENT], models, profile)
    before = listed(first, models, profile)["projects"]
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)
    second, built = build(tmp_path, "generation-2", [thread, DOCUMENT], models, profile, previous=first)
    assert listed(second, models, profile) == {"claim_stage": stage(), "stage_current": False, "pending_sources": 1,
                                              "unreadable_sources": 0, "failed_sources": [],
                                              "evidence_attributes": list(claims.EVIDENCE), "projects": before, "ocr_only": []}
    assert (len(sent["claims"]), built["claims_remaining"]) == (6, 1)
    third, built = build(tmp_path, "generation-3", [thread, DOCUMENT], models, profile, previous=second,
                         accept_canary=built["claims_canary"]["reading"])
    assert (len(sent["claims"]), built["claims_remaining"]) == (8, 0)
    assert listed(third, models, profile) == {"claim_stage": stage(), "stage_current": True, "pending_sources": 0,
                                             "unreadable_sources": 0, "failed_sources": [],
                                             "evidence_attributes": list(claims.EVIDENCE), "projects": before, "ocr_only": []}


def test_a_change_to_the_checks_alone_checks_the_stored_replies_again_with_no_model_call(tmp_path, profile, monkeypatch):
    models, sent = chat(JOINED)
    monkeypatch.setattr(claims, "MIN_QUOTE", 100)  # A check that drops every claim of these sources.
    first, built = build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    assert (listed(first, models, profile)["projects"], built["claims_dropped"], len(sent["claims"])) == ([], 8, 4)
    monkeypatch.setattr(claims, "MIN_QUOTE", 8)
    monkeypatch.setattr(claims, "CODE", "0" * 64)  # What the edit to the file gives.
    second, rerun = build(tmp_path, "generation-2", [DOCUMENT, THREAD], models, profile, previous=first)
    assert (len(sent["claims"]), rerun["claims_remaining"], rerun["claims_dropped"]) == (4, 0, 0)
    assert about(second, models, profile)["period"] == shown(DOCUMENT, **WHOLE, quote=PERIOD)


def test_a_check_only_batch_journals_each_source_it_checks_again_and_counts_it_in_progress(tmp_path, monkeypatch, capsys):
    asked, seen, store = [], [], tmp_path / "generations" / graph.CLAIM_STORE
    progress = tmp_path / "generations" / "generation-2" / "index" / "progress.json"

    def claim(prompt, system):
        asked.append(prompt)
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    run("build-batch", "generation-1", batch)
    earlier = {source: entry["stage"] for source, entry in claims.load(store)["entries"].items()}
    asked.clear()
    monkeypatch.setattr(claims, "CODE", "0" * 64)  # What an edit to a check gives.
    checks = claims.claims_of

    def stopping(corpus, source, names, replies):
        if seen:  # A stopped batch removes its candidate, so the progress is read before it stops.
            seen.append(json.loads(progress.read_text()).get("rechecked_sources"))
            raise Stopped
        seen.append(source)
        return checks(corpus, source, names, replies)

    monkeypatch.setattr(claims, "claims_of", stopping)
    with pytest.raises(Stopped):
        run("build-batch", "generation-2", batch)
    first, counted = seen
    held = claims.load(store)["entries"]
    assert {source for source, entry in held.items() if entry["stage"] != earlier[source]} == {first}
    assert counted == 1
    monkeypatch.setattr(claims, "claims_of", checks)
    reply = json.loads(run("build-batch", "generation-3", batch))
    assert (reply["claims_remaining"], asked) == (0, [])


def test_another_chat_model_reads_every_source_again(tmp_path, profile):
    models, sent = chat(JOINED)
    first, _ = build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    other = type("Other", (models,), {"config": {**models.config, "chat_model": "other"}})
    build(tmp_path, "generation-2", [DOCUMENT, THREAD], other, profile, previous=first)
    assert len(sent["claims"]) == 8


def test_a_rebuild_from_scratch_reuses_the_stored_claims(tmp_path, profile):
    models, sent = chat(JOINED)
    first, _ = build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    second, _ = build(tmp_path, "generation-2", [DOCUMENT, THREAD], models, profile)
    assert len(sent["claims"]) == 4
    assert listed(second, models, profile) == listed(first, models, profile)
    assert (tmp_path / graph.CLAIM_STORE).stat().st_mode & 0o777 == 0o600


def test_a_build_batch_that_does_not_read_claims_writes_no_claims_and_only_drops_the_sources_it_no_longer_holds(tmp_path, profile):
    models, sent = chat(JOINED)
    first, _ = build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    store = tmp_path / graph.CLAIM_STORE
    held = json.loads(store.read_text())
    second, _ = build(tmp_path, "generation-2", [THREAD], models, profile, previous=first, read_claims=False)
    assert not (second / graph.CLAIMS).exists() and len(sent["claims"]) == 4
    assert json.loads(store.read_text()) == held | {"entries": {THREAD["source_id"]: held["entries"][THREAD["source_id"]]},
                                                    "folded": []}
    assert PERIOD not in store.read_text()
    third, _ = build(tmp_path, "generation-3", [DOCUMENT, THREAD], models, profile, previous=second)
    assert len(sent["claims"]) == 6
    assert listed(third, models, profile)["projects"][0]["period"] == listed(first, models, profile)["projects"][0]["period"]


def test_a_build_batch_that_does_not_read_claims_shows_no_quote_from_text_an_edit_removed(tmp_path, profile):
    models, _ = chat(JOINED)
    first, _ = build(tmp_path, "generation-1", [DOCUMENT], models, profile)
    assert listed(first, models, profile)["projects"][0]["period"]["quote"] == PERIOD
    edited = DOCUMENT | {"text": f"{NAMED} 기간은 비공개로 바꾸었다."}
    second, _ = build(tmp_path, "generation-2", [edited], models, profile, previous=first, read_claims=False)
    assert listed(second, models, profile) == {"claim_stage": None, "stage_current": True, "pending_sources": 1,
                                               "unreadable_sources": 0, "failed_sources": [],
                                               "evidence_attributes": list(claims.EVIDENCE), "projects": [], "ocr_only": []}


@pytest.mark.parametrize("value", ("false", 0, None))
def test_a_read_claims_that_is_not_true_or_false_is_refused_before_any_model_call(tmp_path, profile, value):
    models, sent = chat(JOINED)
    with pytest.raises(ValueError, match="read_claims"):
        build(tmp_path, "generation-1", [DOCUMENT], models, profile, read_claims=value)
    assert sent["extraction"] == []


def test_the_claims_store_is_written_through_a_partial_file_the_caller_knows(tmp_path, profile, monkeypatch):
    renamed, replace = [], os.replace
    monkeypatch.setattr(os, "replace", lambda source, target: renamed.append((Path(source).name, Path(target).name))
                        or replace(source, target))
    models, _ = chat(JOINED)
    build(tmp_path, "generation", [DOCUMENT], models, profile)
    assert {pair for pair in renamed if pair[1] == graph.CLAIM_STORE} == {(graph.CLAIM_STORE + ".partial", graph.CLAIM_STORE)}


@pytest.mark.parametrize("leftover", (".partial", ".journal"))
def test_store_files_a_crash_left_with_a_loose_mode_are_0600_once_written(tmp_path, profile, leftover):
    store, answers = tmp_path / graph.CLAIM_STORE, [2]
    left = store.with_name(store.name + leftover)
    left.write_text("")
    left.chmod(0o644)

    def reply(window, system_prompt):
        if answers[0] == 0:
            raise Stopped
        answers[0] -= 1
        return JOINED(window, system_prompt)

    def loose():
        return [path.name for path in (store, store.with_name(store.name + ".journal"))
                if path.exists() and path.stat().st_mode & 0o777 != 0o600]

    models, _ = chat(reply)
    with pytest.raises(Stopped):
        build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    assert loose() == []
    answers[0] = 2
    build(tmp_path, "generation-2", [DOCUMENT, THREAD], models, profile)
    assert store.exists() and loose() == []


def test_a_source_the_request_no_longer_holds_leaves_the_claims_store(tmp_path, profile):
    models, _ = chat(JOINED)
    first, _ = build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    assert NAMED in (tmp_path / graph.CLAIM_STORE).read_text()
    build(tmp_path, "generation-2", [THREAD], models, profile, previous=first)
    assert NAMED not in (tmp_path / graph.CLAIM_STORE).read_text()


def test_the_windows_of_a_long_source_are_read_at_once_up_to_the_parallelism(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(claims, "WINDOW_CHARACTERS", 1)
    document = DOCUMENT | {"text": NAMED.ljust(graph.context.CHUNK_CHARACTERS) + PERIOD}
    models, sent = chat(JOINED)
    root, _ = build(tmp_path, "generation", [document], models, profile, parallelism=2)
    assert (len(sent["claims"]), sent["most"]) == (4, 2)
    [project] = listed(root, models, profile)["projects"]
    assert (project["formal_name"], project["period"]) == (shown(document, value=FORMAL, quote=NAMED),
                                                           shown(document, **WHOLE, quote=PERIOD))


def test_a_reply_inside_a_code_fence_is_read(tmp_path, profile):
    models, _ = chat(lambda window, system_prompt: f"```json\n{JOINED(window, system_prompt)}\n```")
    root, _ = build(tmp_path, "generation", [DOCUMENT], models, profile)
    reply = listed(root, models, profile)
    assert reply["unreadable_sources"] == 0
    assert reply["projects"][0]["formal_name"] == shown(DOCUMENT, value=FORMAL, quote=NAMED)


KEY = "synthetic-api-key"
UNQUOTED = ("내부 단가", "회의 자료")


def answered(content, finish="stop"):
    return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"content": content}}]})


def served(tmp_path, monkeypatch, capsys, claim, parallelism=1):
    settings = tmp_path / "settings"
    settings.mkdir(mode=0o700)
    graph.private_textbooks.write(settings / "settings.json", {**SETTINGS, "chat_key": KEY, "embedding_key": KEY})

    async def post(url, json, headers):
        if url.endswith("/embeddings"):
            vectors = [[1.0] + [0.1] * (SETTINGS["dimensions"] - 1) for _ in json["input"]]
            response = httpx.Response(
                200, json={"data": [{"index": number, "embedding": vector} for number, vector in enumerate(vectors)]})
        else:
            system = next((message["content"] for message in json["messages"] if message["role"] == "system"), "")
            prompt = json["messages"][-1]["content"]
            rows = [f"entity<|#|>{name}<|#|>Project<|#|>{name}은 사업이다." for name in (FORMAL, SHORT) if name in prompt]
            response = (claim(prompt, system) if system.startswith(claims.PROMPT)
                        else answered("\n".join(rows + ["<|COMPLETE|>"])))
            if inspect.isawaitable(response):
                response = await response
        response.request = httpx.Request("POST", url)
        return response

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    monkeypatch.setattr(graph.os, "umask", lambda _: None)
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)

    def run(command, name, request):
        monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(request, ensure_ascii=False)))
        args = SimpleNamespace(root=str(tmp_path / "generations" / name), model_settings_root=str(settings),
                               parallelism=parallelism, workspace_sources=True, command=command)
        with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
            graph.cli(args)
        return capsys.readouterr().out

    return run


def test_a_failed_claim_call_publishes_the_batch_and_neither_replies_nor_the_log_hold_a_key_or_unquoted_text(
        tmp_path, monkeypatch, capsys):
    asked, failing = [], [True]

    def claim(prompt, system):
        if failing[0] and THREAD["text"] in prompt:
            asked.append("failed")
            return httpx.Response(503, json={"error": {"message": prompt + "Bearer " + KEY, "metadata": {"raw": prompt}}})
        asked.append("read")
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    generations = tmp_path / "generations"
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    built = run("build-batch", "generation-1", batch)
    reply = json.loads(built)
    assert (reply["remaining"], reply["claims_remaining"], reply["claims_error"]) == (0, 1, "local_model_http_error")
    assert (generations / "generation-1" / "ready.json").is_file() and asked == ["read"] * 2 + ["failed"] * (graph.RETRIES + 1)
    shown_projects = run("projects", "generation-1", {"exclude": []})
    [project] = json.loads(shown_projects)["projects"]
    assert project["formal_name"] == shown(DOCUMENT, value=FORMAL, quote=NAMED)
    assert json.loads(shown_projects)["pending_sources"] == 1
    log = (generations / graph.FAILURE_LOG).read_text()
    assert "local_model_http_error" in log and '"endpoint": "/chat/completions"' in log
    for text in (built, shown_projects, log):
        assert KEY not in text and not any(part in text for part in UNQUOTED)

    failing[0] = False
    reply = json.loads(run("build-batch", "generation-2", batch | {"previous": str(generations / "generation-1")}))
    assert (reply["claims_remaining"], reply["claims_error"], asked[graph.RETRIES + 3:]) == (0, None, ["read"] * 2)
    assert json.loads(run("projects", "generation-2", {}))["pending_sources"] == 0


@pytest.mark.parametrize("status, keyed, refusal", [
    (401, True, {"claims_http_status": 401, "claims_model_role": "chat", "claims_key_source": "saved"}),
    (503, True, {"claims_http_status": 503, "claims_model_role": "chat", "claims_key_source": "saved"}),
    (401, False, {"claims_http_status": 401, "claims_model_role": "chat", "claims_key_source": "none"}),
    (600, True, {})])
def test_a_claim_stage_the_endpoint_stopped_answers_the_status_role_and_key_of_the_refused_call(
        tmp_path, monkeypatch, capsys, status, keyed, refusal):
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: httpx.Response(status, json={"error": {}}))
    if not keyed:
        settings = tmp_path / "settings" / "settings.json"
        graph.private_textbooks.write(settings, {key: value for key, value in json.loads(settings.read_text()).items()
                                                 if key != "chat_key"})
    reply = json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}))
    assert reply["claims_error"] == "local_model_http_error"
    assert {key: reply[key] for key in reply if key in ("claims_http_status", "claims_model_role", "claims_key_source")} == refusal


def test_the_profile_names_the_claim_stage_a_build_batch_runs_and_projects_compares(tmp_path, monkeypatch, capsys):
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(JOINED(prompt, system)))
    built = json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT]}))
    listed_now = json.loads(run("projects", "generation-1", {}))
    assert json.loads(run("profile", "generation-1", {}))["claim_stage"] == built["claim_stage"] == listed_now["claim_stage"]
    assert listed_now["stage_current"] is True


def test_a_build_batch_that_does_not_read_claims_asks_no_claim_and_writes_no_claims_store(tmp_path, monkeypatch, capsys):
    asked = []

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    generations, batch = tmp_path / "generations", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    reply = json.loads(run("build-batch", "generation-1", batch | {"read_claims": False}))
    assert {key: reply[key] for key in ("remaining", "claim_stage", "claims_dropped", "claims_remaining", "claims_error")} == {
        "remaining": 0, "claim_stage": None, "claims_dropped": 0, "claims_remaining": None, "claims_error": None}
    assert asked == [] and not list(generations.glob(graph.CLAIM_STORE + "*"))
    assert json.loads(run("projects", "generation-1", {}))["pending_sources"] == 2
    reply = json.loads(run("build-batch", "generation-2", batch | {"previous": str(generations / "generation-1")}))
    assert (sorted(asked), reply["claims_remaining"], reply["claims_error"]) == (["document"] * 2 + ["thread"] * 2, 0, None)


def unavailable():
    return httpx.Response(503, json={"error": {"message": "unavailable"}})


def test_a_source_whose_read_keeps_failing_leaves_the_other_sources_read(tmp_path, monkeypatch, capsys):
    reads = []

    def claim(prompt, system):
        reads.append("thread" if THREAD["text"] in prompt else "document")
        return unavailable() if reads[-1] == "thread" or reads.count("document") == 1 else answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch, previous = {"revision": "a" * 64, "build": "build-1", "records": [THREAD, DOCUMENT]}, {}
    for number in range(1, 5):
        built = json.loads(run("build-batch", f"generation-{number}", batch | previous))
        previous = {"previous": str(tmp_path / "generations" / f"generation-{number}")}
    assert (built["claims_remaining"], built["claims_error"]) == (1, "local_model_http_error")
    reply = json.loads(run("projects", "generation-4", {}))
    assert reply["pending_sources"] == 1
    assert reply["projects"][0]["formal_name"] == shown(DOCUMENT, value=FORMAL, quote=NAMED)


def after(tmp_path, number):
    return {"build": f"build-{number + 1}", "previous": str(tmp_path / "generations" / f"generation-{number}")}


def failing(source):
    return {"url": source["url"], "title": source["title"]}


def test_a_source_whose_read_failed_in_the_last_two_builds_is_named_with_its_failure_until_a_batch_reads_it(
        tmp_path, monkeypatch, capsys):
    reads, refusing = [], {"document": 2, "thread": 4}

    def claim(prompt, system):
        reads.append("thread" if THREAD["text"] in prompt else "document")
        if refusing[reads[-1]]:
            refusing[reads[-1]] -= 1
            # The document's reply is cut off, so the first batch's two failures differ, as an endpoint's would not.
            return answered('{"chunk": 1, "pro', "length") if reads[-1] == "document" else answered("", "content_filter")
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch, previous, named = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}, {}, []
    for number in range(1, 4):
        run("build-batch", f"generation-{number}", batch | previous)
        previous = after(tmp_path, number)
        named.append(json.loads(run("projects", f"generation-{number}", {}))["failed_sources"])
    assert reads == (["document"] * 2 + ["thread"] * 2) * 2 + ["thread"] * 2
    assert named == [[], [failing(THREAD) | {"error": "claim_reply_refused", "failed_reads": 2}], []]
    assert json.loads(run("projects", "generation-2", {"exclude": [THREAD["source_id"]]}))["failed_sources"] == []
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    assert json.loads(run("projects", "generation-2", {}))["failed_sources"] == []


async def until(condition, sleep=asyncio.sleep):
    for _ in range(1000):
        if condition():
            return
        await sleep(0)


def test_an_endpoint_failure_while_another_sources_call_waits_out_its_limit_names_neither_source(
        tmp_path, monkeypatch, capsys):
    failed, limited, finals, attempts = [], [], [], graph.RETRIES + 1

    async def claim(prompt, system):
        if THREAD["text"] in prompt:
            failed.append(prompt)
            # The last attempt fails once the other call is limited, so the limit's pause never delays an attempt.
            if len(failed) % attempts == 0:
                await until(lambda: len(limited) == len(failed) // attempts)
                finals.append(len(limited))
            return unavailable()
        await until(lambda: len(failed) == attempts * (len(limited) + 1))
        limited.append(prompt)
        return httpx.Response(429, headers={"Retry-After": "30"}, json={"error": {"message": "limited"}})

    run = served(tmp_path, monkeypatch, capsys, claim, parallelism=2)
    batch, previous = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}, {}
    for number in (1, 2):
        built = json.loads(run("build-batch", f"generation-{number}", batch | previous))
        previous = {"previous": str(tmp_path / "generations" / f"generation-{number}")}
        reply = json.loads(run("projects", f"generation-{number}", {}))
        assert (built["claims_error"], reply["failed_sources"], reply["pending_sources"]) == ("local_model_http_error", [], 2)
    # Each build's last attempt failed only after that build's call was limited.
    assert (len(limited), len(failed), finals) == (2, 2 * attempts, [1, 2])


@pytest.mark.parametrize("parallelism", (1, 2))
@pytest.mark.parametrize("count", (2, 3))
def test_an_endpoint_outage_over_several_batches_names_no_source(tmp_path, monkeypatch, capsys, parallelism, count):
    sent = []

    async def claim(prompt, system):
        sent.append(prompt)
        # Each attempt fails once the other attempts of its round are sent, so a round's calls are all in flight first.
        round_sent = -(-len(sent) // parallelism) * parallelism
        await until(lambda: len(sent) >= round_sent)
        return unavailable()

    run = served(tmp_path, monkeypatch, capsys, claim, parallelism=parallelism)
    batch, previous = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}, {}
    for number in range(1, count + 1):
        built = json.loads(run("build-batch", f"generation-{number}", batch | previous))
        previous = {"previous": str(tmp_path / "generations" / f"generation-{number}")}
        reply = json.loads(run("projects", f"generation-{number}", {}))
        assert (built["claims_error"], reply["failed_sources"], reply["pending_sources"]) == ("local_model_http_error", [], 2)
    assert len(sent) == count * parallelism * (graph.RETRIES + 1)


def test_a_one_chunk_reply_cut_off_before_its_first_line_fails_only_its_own_source(tmp_path, monkeypatch, capsys):
    asked = []

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        if asked[-1] == "document":
            return answered('{"chunk": 1, "project": "' + FORMAL[:5], "length")
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    built = json.loads(run("build-batch", "generation-1", batch))
    assert (sorted(asked), built["claims_remaining"]) == (["document"] * 2 + ["thread"] * 2, 0)
    run("build-batch", "generation-2", batch | after(tmp_path, 1))
    assert asked[4:] == ["document"] * 2
    assert json.loads(run("projects", "generation-2", {}))["failed_sources"] == [
        failing(DOCUMENT) | {"error": "claim_reply_cut_off", "failed_reads": 2}]


REFUSALS = (
    lambda: httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": None, "refusal": "No."}}]}),
    lambda: answered("", "content_filter"),
)


@pytest.mark.parametrize("refusal", REFUSALS, ids=("refusal", "content_filter"))
def test_a_source_the_model_refuses_in_two_builds_is_named_and_the_other_source_is_read(
        tmp_path, monkeypatch, capsys, refusal):
    asked = []

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        return refusal() if asked[-1] == "document" else answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    built = json.loads(run("build-batch", "generation-1", batch))
    assert (sorted(asked), built["claims_remaining"]) == (["document"] * 2 + ["thread"] * 2, 0)
    run("build-batch", "generation-2", batch | after(tmp_path, 1))
    assert json.loads(run("projects", "generation-2", {}))["failed_sources"] == [
        failing(DOCUMENT) | {"error": "claim_reply_refused", "failed_reads": 2}]


def test_a_reply_holding_a_lone_surrogate_fails_only_its_source_and_the_batch_publishes(tmp_path, monkeypatch, capsys):
    asked = []

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        # Half an emoji, which a chat server can send as a valid JSON escape and which no UTF-8 file can store.
        content = JOINED(prompt, system) + ("\n참고: 일정 확정 \ud83d" if asked[-1] == "document" else "")
        body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": content}}]}).encode()
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    built = json.loads(run("build-batch", "generation-1", batch))
    assert ("error" in built, built.get("claims_remaining"), built.get("claims_error")) == (False, 0, None)
    run("build-batch", "generation-2", batch | after(tmp_path, 1))
    assert sorted(asked) == ["document"] * 4 + ["thread"] * 2
    assert json.loads(run("projects", "generation-2", {}))["failed_sources"] == [
        failing(DOCUMENT) | {"error": "claim_reply_refused", "failed_reads": 2}]


def test_a_rejected_request_fails_only_its_source_and_another_sources_retry_after_a_timeout_is_sent(
        tmp_path, monkeypatch, capsys):
    calls, rejected = [], []

    async def claim(prompt, system):
        calls.append("thread" if THREAD["text"] in prompt else "document")
        if calls[-1] == "thread":
            await until(lambda: "document" in calls)
            rejected.append(prompt)
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        if calls.count("document") == 1:
            raise httpx.ReadTimeout("timed out")
        return answered(JOINED(prompt, system))

    async def waiting(delay, result=None):
        await until(lambda: rejected)

    monkeypatch.setattr(graph.context.asyncio, "sleep", waiting)
    run = served(tmp_path, monkeypatch, capsys, claim, parallelism=2)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    built = json.loads(run("build-batch", "generation-1", batch))
    assert (calls, built["claims_remaining"]) == (["document", "thread", "thread", "document", "document"], 0)
    run("build-batch", "generation-2", batch | after(tmp_path, 1))
    assert calls[5:] == ["thread"] * 2
    assert json.loads(run("projects", "generation-2", {}))["failed_sources"] == [
        failing(THREAD) | {"error": "claim_request_rejected", "failed_reads": 2}]
    store = json.loads((tmp_path / "generations" / graph.CLAIM_STORE).read_text())
    assert {source: failure["error"] for source, failure in store["failures"].items()} == {
        THREAD["source_id"]: "claim_request_rejected"}


def test_a_one_chunk_cutoff_fails_the_source_without_retrying_either_read(tmp_path, monkeypatch, capsys):
    cut, asked = [True], []

    def claim(prompt, system):
        asked.append(prompt)
        full = JOINED(prompt, system)
        return answered(full.rpartition("\n")[0] + '\n{"chunk": 1, "pro', "length") if cut[0] else answered(full)

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT]}
    built = json.loads(run("build-batch", "generation-1", batch))
    assert (built["claims_remaining"], built["claims_error"]) == (0, None)
    assert len(asked) == 2
    reply = json.loads(run("projects", "generation-1", {}))
    assert (reply["pending_sources"], reply["projects"], reply["failed_sources"]) == (1, [], [])
    built = json.loads(run("build-batch", "generation-2", batch | after(tmp_path, 1)))
    assert json.loads(run("projects", "generation-2", {}))["failed_sources"] == [
        {"url": DOCUMENT["url"], "title": DOCUMENT["title"], "error": "claim_reply_cut_off", "failed_reads": 2}]
    cut[0] = False
    built = json.loads(run("build-batch", "generation-3", batch | after(tmp_path, 2)))
    assert (built["claims_remaining"], built["claims_error"]) == (0, None)
    reply = json.loads(run("projects", "generation-3", {}))
    assert (reply["projects"][0]["period"], reply["failed_sources"]) == (shown(DOCUMENT, **WHOLE, quote=PERIOD), [])


def test_a_generation_and_failed_reads_of_an_earlier_stage_name_no_source_and_the_count_starts_again(
        tmp_path, monkeypatch, capsys):
    def claim(prompt, system):
        return answered(JOINED(prompt, system).rpartition("\n")[0] + '\n{"chunk": 1, "pro', "length")

    run = served(tmp_path, monkeypatch, capsys, claim)
    generations, batch, earlier = tmp_path / "generations", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT]}, "0" * 64
    run("build-batch", "generation-1", batch)
    run("build-batch", "generation-2", batch | after(tmp_path, 1))
    written = generations / "generation-2" / graph.PROJECT_EVIDENCE
    graph.private_textbooks.write(written, json.loads(written.read_text()) | {"claim_stage": earlier})
    store = generations / graph.CLAIM_STORE
    held = json.loads(store.read_text())
    for failure in held["failures"].values():
        failure["read"] = earlier
    store.write_text(json.dumps(held, ensure_ascii=False))
    assert json.loads(run("projects", "generation-2", {}))["failed_sources"] == []
    run("build-batch", "generation-3", batch | after(tmp_path, 2))
    assert json.loads(run("projects", "generation-3", {}))["failed_sources"] == []
    run("build-batch", "generation-4", batch | after(tmp_path, 3))
    assert json.loads(run("projects", "generation-4", {}))["failed_sources"] == [
        {"url": DOCUMENT["url"], "title": DOCUMENT["title"], "error": "claim_reply_cut_off", "failed_reads": 2}]


def test_a_batch_whose_unread_sources_failed_in_themselves_reports_no_claims_error_and_the_next_batch_reads_the_rest(
        tmp_path, monkeypatch, capsys):
    asked = []

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        if asked[-1] == asked[0]:
            return answered('{"chunk": 1, "project": "' + FORMAL[:5], "length")
        return answered(JOINED(prompt, system))

    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)
    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    built = json.loads(run("build-batch", "generation-1", batch))
    assert (len(asked), built["claims_remaining"], built["claims_error"]) == (2, 1, None)
    built = json.loads(run("build-batch", "generation-2", batch | {"previous": str(tmp_path / "generations" / "generation-1")}))
    assert (sorted(asked), built["claims_remaining"], built["claims_error"]) == (["document"] * 2 + ["thread"] * 2, 0, None)


def rejected():
    return httpx.Response(400, json={"error": {"message": "unsupported parameter", "type": "invalid_request_error"}})


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_build_whose_every_claim_call_is_rejected_names_no_source_and_reports_the_endpoint_and_a_rejected_call(
        tmp_path, monkeypatch, capsys, parallelism):
    def claim(prompt, system):
        return rejected()

    run = served(tmp_path, monkeypatch, capsys, claim, parallelism=parallelism)
    previous = {}
    for number in (1, 2):
        built = json.loads(run("build-batch", f"generation-{number}",
                               {"revision": "a" * 64, "build": f"build-{number}", "records": [DOCUMENT, THREAD]} | previous))
        previous = {"previous": str(tmp_path / "generations" / f"generation-{number}")}
        reply = json.loads(run("projects", f"generation-{number}", {}))
        assert (built["claims_error"], reply["failed_sources"], reply["pending_sources"]) == ("local_model_http_error", [], 2)
        assert "claims_http_status" not in built and "claims_model_role" not in built
    logged = [json.loads(line) for line in (tmp_path / "generations" / graph.FAILURE_LOG).read_text().splitlines()
              if line.startswith("{")]
    assert logged == [{"claims_error": "local_model_http_error", "judged_code": "claim_request_rejected", "judged_sources": 2,
                       "model_role": "chat", "key_source": "saved", "endpoint": "/chat/completions", "model": SETTINGS["chat_model"], "http_status": 400,
                       "error_type": "HTTPStatusError", "failure_metadata": {"provider_error_type": "invalid_request_error"}}] * 2


def test_each_batch_of_a_build_whose_every_claim_call_is_rejected_reports_the_endpoint_and_leaves_its_sources_waiting(
        tmp_path, monkeypatch, capsys):
    def claim(prompt, system):
        return rejected()

    run = served(tmp_path, monkeypatch, capsys, claim, parallelism=2)
    batch, previous, seen = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}, {}, []
    for number in (1, 2, 3):
        built = json.loads(run("build-batch", f"generation-{number}", batch | previous))
        previous = {"previous": str(tmp_path / "generations" / f"generation-{number}")}
        seen.append((built["claims_remaining"], built["claims_error"]))
    assert seen == [(2, "local_model_http_error")] * 3


@pytest.mark.parametrize("parallelism", (1, 3))
def test_an_endpoint_that_rejects_every_call_names_no_source_when_another_call_fails_at_the_endpoint(
        tmp_path, monkeypatch, capsys, parallelism):
    other = other_document(f"{SHORT} 착수 보고서를 올립니다.")
    asked = []

    async def claim(prompt, system):
        asked.append(next(row["title"] for row in (other, DOCUMENT, THREAD) if row["text"] in prompt))
        if THREAD["text"] in prompt:
            await until(lambda: DOCUMENT["title"] in asked and other["title"] in asked)
            return unavailable()
        return rejected()

    run = served(tmp_path, monkeypatch, capsys, claim, parallelism=parallelism)
    batch, previous, outcomes = {"revision": "a" * 64, "records": [DOCUMENT, THREAD, other]}, {"build": "build-1"}, []
    for number in (1, 2, 3):
        asked.clear()
        built = json.loads(run("build-batch", f"generation-{number}", batch | previous))
        previous = after(tmp_path, number)
        outcomes.append((built["claims_error"], json.loads(run("projects", f"generation-{number}", {}))["failed_sources"]))
    assert sorted(asked) == sorted([DOCUMENT["title"], other["title"]] * 2 + [THREAD["title"]] * (graph.RETRIES + 1))
    assert outcomes == [("local_model_http_error", [])] * 3


def test_a_batch_judged_the_endpoints_failure_records_no_failure_of_its_code_for_a_source_that_failed_before(
        tmp_path, monkeypatch, capsys):
    first, second = (other_document(f"{SHORT} 보고-{number}을 올립니다.", f"Other_File-{number}") for number in (1, 2))
    down = []

    def claim(prompt, system):
        if down:
            return rejected()
        return answered("", "content_filter") if DOCUMENT["text"] in prompt else answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    built = json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}))
    assert built["claims_error"] is None
    down.append(True)
    built = json.loads(run("build-batch", "generation-2",
                           {"revision": "b" * 64, "records": [DOCUMENT, THREAD, first, second]} | after(tmp_path, 1)))
    store = json.loads((tmp_path / "generations" / graph.CLAIM_STORE).read_text())
    assert (built["claims_error"], json.loads(run("projects", "generation-2", {}))["failed_sources"]) == (
        "local_model_http_error", [])
    assert (store["failures"][DOCUMENT["source_id"]]["error"], store["failures"][DOCUMENT["source_id"]]["failed_reads"]) == (
        "claim_reply_refused", 1)


def test_sources_that_fail_alike_while_another_is_read_each_count_a_failed_read(tmp_path, monkeypatch, capsys):
    other = other_document(f"{SHORT} 착수 보고서를 올립니다.")

    def claim(prompt, system):
        return answered(JOINED(prompt, system)) if other["text"] in prompt else answered("", "content_filter")

    run = served(tmp_path, monkeypatch, capsys, claim)
    built = json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD, other]}))
    assert (built["claims_remaining"], built["claims_error"]) == (0, None)
    store = json.loads((tmp_path / "generations" / graph.CLAIM_STORE).read_text())
    assert {source: (failure["error"], failure["failed_reads"]) for source, failure in store["failures"].items()} == {
        row["source_id"]: ("claim_reply_refused", 1) for row in (DOCUMENT, THREAD)}


def test_two_sources_left_unread_that_fail_alike_in_each_later_build_are_named_once_they_failed_in_two_builds(
        tmp_path, monkeypatch, capsys):
    other = other_document(f"{SHORT} 착수 보고서를 올립니다.")
    asked = []

    def claim(prompt, system):
        asked.append(next(row["title"] for row in (other, DOCUMENT, THREAD) if row["text"] in prompt))
        return answered(JOINED(prompt, system)) if other["text"] in prompt else answered('{"chunk": 1, "pro', "length")

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch, previous, outcomes = {"revision": "a" * 64, "records": [DOCUMENT, THREAD, other]}, {"build": "build-1"}, []
    for number in range(1, 4):
        built = json.loads(run("build-batch", f"generation-{number}", batch | previous))
        previous = after(tmp_path, number)
        outcomes.append((built["claims_error"], json.loads(run("projects", f"generation-{number}", {}))["failed_sources"]))
    assert sorted(asked[6:]) == sorted([DOCUMENT["title"], THREAD["title"]] * 4)
    assert outcomes == [(None, [])] + [
        (None, [failing(row) | {"error": "claim_reply_cut_off", "failed_reads": reads} for row in (DOCUMENT, THREAD)])
        for reads in (2, 3)]


def test_a_source_is_named_only_after_it_failed_in_two_builds_however_many_batches_each_ran(tmp_path, monkeypatch, capsys):
    asked = []

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        return answered("", "content_filter") if asked[-1] == "document" else answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    previous, named = {}, []
    for number, build_id in enumerate("aab", 1):
        run("build-batch", f"generation-{number}",
            {"revision": "a" * 64, "build": f"build-{build_id}", "records": [DOCUMENT, THREAD]} | previous)
        previous = {"previous": str(tmp_path / "generations" / f"generation-{number}")}
        named.append(json.loads(run("projects", f"generation-{number}", {}))["failed_sources"])
    assert asked.count("document") == 4
    assert named == [[], [], [failing(DOCUMENT) | {"error": "claim_reply_refused", "failed_reads": 2}]]


def test_a_later_batch_of_a_build_asks_again_no_source_that_failed_in_itself_in_that_build(tmp_path, monkeypatch, capsys):
    other = other_document(f"{SHORT} 착수 보고서를 올립니다.")
    asked = []

    def claim(prompt, system):
        asked.append(next(row["title"] for row in (other, DOCUMENT, THREAD) if row["text"] in prompt))
        return answered(JOINED(prompt, system)) if other["text"] in prompt else answered('{"chunk": 1, "pro', "length")

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD, other]}
    first = json.loads(run("build-batch", "generation-1", batch))
    second = json.loads(run("build-batch", "generation-2", batch | {"previous": str(tmp_path / "generations" / "generation-1")}))
    assert (second["claims_error"], asked[6:]) == (None, [])
    assert (first["claims_remaining"], first["claims_error"], second["claims_remaining"]) == (0, None, 0)
    reply = json.loads(run("projects", "generation-2", {}))
    assert (reply["pending_sources"], reply["failed_sources"]) == (2, [])


def test_a_source_that_failed_in_itself_leaves_claims_remaining_0_so_a_caller_calling_until_0_stops(
        tmp_path, monkeypatch, capsys):
    asked = []

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        return answered("", "content_filter") if asked[-1] == "document" else answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    first = json.loads(run("build-batch", "generation-1", batch))
    assert (first["claims_remaining"], first["claims_error"]) == (0, None)
    second = json.loads(run("build-batch", "generation-2", batch | {"previous": str(tmp_path / "generations" / "generation-1")}))
    assert (second["claims_remaining"], second["claims_error"], sorted(asked)) == (0, None, ["document"] * 2 + ["thread"] * 2)
    assert json.loads(run("projects", "generation-2", {}))["pending_sources"] == 1


def test_a_source_failing_in_builds_over_one_revision_is_named_after_the_second_build(tmp_path, monkeypatch, capsys):
    def claim(prompt, system):
        return answered("", "content_filter") if DOCUMENT["text"] in prompt else answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    previous, named = {}, []
    for number in range(1, 5):
        run("build-batch", f"generation-{number}",
            {"revision": "a" * 64, "build": f"build-{number}", "records": [DOCUMENT, THREAD]} | previous)
        previous = {"previous": str(tmp_path / "generations" / f"generation-{number}")}
        named.append(json.loads(run("projects", f"generation-{number}", {}))["failed_sources"])
    assert named == [[]] + [[failing(DOCUMENT) | {"error": "claim_reply_refused", "failed_reads": reads}] for reads in (2, 3, 4)]


@pytest.mark.parametrize("value", (None, "", "b" * 129, "build\n1", 7), ids=("missing", "empty", "long", "control", "number"))
def test_a_build_batch_without_a_build_id_is_refused_before_any_model_call(tmp_path, profile, value):
    models, sent = chat(JOINED)
    with pytest.raises(ValueError, match="build"):
        build(tmp_path, "generation-1", [DOCUMENT], models, profile, build=value)
    assert sent["extraction"] == []


def model_calls(path):
    return json.loads(path.read_text())["model_calls"]


def split(tmp_path, monkeypatch, capsys):
    progress, asked = tmp_path / "generations" / "generation-1" / "index" / "progress.json", []
    document = DOCUMENT | {"text": NAMED.ljust(graph.context.CHUNK_CHARACTERS) + PERIOD}

    def claim(prompt, system):
        asked.append((prompt.count("[chunk "), model_calls(progress)))
        full = JOINED(prompt, system)
        return answered(full.partition("\n")[0] + '\n{"chunk": 2, "pro', "length") if asked[-1][0] == 2 else answered(full)

    run = served(tmp_path, monkeypatch, capsys, claim)
    built = json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [document]}))
    assert (built["claims_remaining"], built["claims_error"]) == (0, None)
    return asked


def test_a_cut_off_window_is_asked_again_as_halves_at_once(tmp_path, monkeypatch, capsys):
    assert [chunks for chunks, _ in split(tmp_path, monkeypatch, capsys)] == [2, 1, 1] * 2


def test_each_reply_of_a_split_window_raises_model_calls(tmp_path, monkeypatch, capsys):
    asked = split(tmp_path, monkeypatch, capsys)
    seen = [calls for _, calls in asked]
    assert seen == sorted(set(seen)), asked


def test_the_build_batch_reply_counts_each_claim_call_the_endpoint_answered_under_the_claim_stage(tmp_path, monkeypatch, capsys):
    asked = []

    def claim(prompt, system):
        asked.append(prompt)
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    reply = json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}))
    assert reply["stages"]["chat_calls_in_claims"]["count"] == len(asked) == 4


def test_progress_counts_claim_calls_after_ready_and_between_sources(tmp_path, monkeypatch, capsys):
    index, between = tmp_path / "generations" / "generation-1" / "index", []

    def claim(prompt, system):
        if THREAD["text"] in prompt:
            between.append((model_calls(index / "ready.json"), model_calls(index / "progress.json")))
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]})
    [(ready, after_first), (_, after_second)] = between
    assert ready < after_first < after_second < model_calls(index / "progress.json")


def test_progress_rises_with_each_answered_claim_call_at_parallelism_2(tmp_path, monkeypatch, capsys):
    index, seen, started, sleep = tmp_path / "generations" / "generation-1" / "index", {}, [], asyncio.sleep

    def reported():
        return (index / "progress.json").exists() and model_calls(index / "progress.json") > model_calls(index / "ready.json")

    async def claim(prompt, system):
        started.append(prompt)
        # The document's call stays in flight until the thread's starts; the thread's answers once the document's is reported.
        for _ in range(2000):
            if (reported() if THREAD["text"] in prompt else len(started) >= 2):
                break
            await sleep(.005)
        if THREAD["text"] in prompt:
            seen["ready"], seen["after_first"] = model_calls(index / "ready.json"), model_calls(index / "progress.json")
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim, parallelism=2)
    assert json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}))[
        "claims_remaining"] == 0
    seen["after_stage"] = model_calls(index / "progress.json")
    assert seen["ready"] < seen["after_first"] < seen["after_stage"], seen


def test_a_batch_of_unchanged_records_writes_progress_with_the_generations_source_count(tmp_path, monkeypatch, capsys):
    seen, index = [], tmp_path / "generations" / "generation-2" / "index"

    def claim(prompt, system):
        if index.exists():
            written = index / "progress.json"
            seen.append((model_calls(index / "ready.json"), json.loads(written.read_text()) if written.exists() else None))
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}
    run("build-batch", "generation-1", batch)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    reply = json.loads(run("build-batch", "generation-2", batch | after(tmp_path, 1)))
    progress = {"completed_sources": 2, "total_sources": 2, "rechecked_sources": 2}
    assert seen == [(0, progress | {"model_calls": count}) for count in range(4)]
    assert json.loads((index / "progress.json").read_text()) == progress | {"model_calls": 4} | {
        key: value for key, value in reply.items() if key.startswith("claims_")}


class Stopped(BaseException):
    pass


def test_a_stopped_build_batch_keeps_the_claims_of_each_source_it_finished(tmp_path, monkeypatch, capsys):
    asked, stopping = [], [True]

    def claim(prompt, system):
        asked.append("thread" if THREAD["text"] in prompt else "document")
        if stopping[0] and asked[-1] == "thread":
            raise Stopped
        return answered(JOINED(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch, store = {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}, tmp_path / "generations" / graph.CLAIM_STORE
    with pytest.raises(Stopped):
        run("build-batch", "generation-1", batch)
    assert DOCUMENT["source_id"] in claims.load(store)["entries"]
    stopping[0] = False
    reply = json.loads(run("build-batch", "generation-2", batch))
    assert (reply["claims_remaining"], asked) == (0, ["document"] * 2 + ["thread"] * 3)


def test_a_build_batch_stopped_during_its_claim_stage_keeps_its_extraction_replies(tmp_path, profile):
    stopping = [True]

    def reply(window, system_prompt):
        if stopping[0]:
            raise Stopped
        return JOINED(window, system_prompt)

    models, sent = chat(reply)
    with pytest.raises(Stopped):
        build(tmp_path, "generation-1", [DOCUMENT, THREAD], models, profile)
    assert sent["extraction"] and sent["claims"]
    sent["extraction"].clear()
    stopping[0] = False
    build(tmp_path, "generation-2", [DOCUMENT, THREAD], models, profile)
    assert sent["extraction"] == []


def test_a_full_disk_while_the_stage_runs_fails_neither_the_batch_nor_its_claims(tmp_path, monkeypatch, capsys):
    opened, replace, full = os.open, os.replace, [True]

    def open_store(path, *args, **kwargs):
        name = Path(path).name
        if full[0] and name.startswith(graph.CLAIM_STORE) and not name.endswith(".lock"):
            full[0] = False
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
        return opened(path, *args, **kwargs)

    def replace_progress(source, target):
        if Path(target).name == "progress.json":
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(target))
        return replace(source, target)

    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(JOINED(prompt, system)))
    monkeypatch.setattr(os, "open", open_store)
    monkeypatch.setattr(os, "replace", replace_progress)
    reply = json.loads(run("build-batch", "generation-1", {"revision": "a" * 64, "build": "build-1", "records": [DOCUMENT, THREAD]}))
    assert (reply["claims_remaining"], reply["claims_error"], full[0]) == (0, None, False)
    assert set(claims.load(tmp_path / "generations" / graph.CLAIM_STORE)["entries"]) == {DOCUMENT["source_id"], THREAD["source_id"]}


def numbered_document(number):
    identity = f"Numbered_File-{number}"
    return DOCUMENT | {"source_id": f"drive:{identity}", "url": f"https://drive.google.com/file/d/{identity}/view",
                       "title": f"문서 {number}", "provider_scope": {**DOCUMENT["provider_scope"], "resource_id": identity},
                       "text": f"{FORMAL} 본문-{number}.".ljust(graph.context.CHUNK_CHARACTERS) + f"{PERIOD} 부록-{number}."}


@pytest.mark.parametrize("seed", range(6))
def test_a_batch_stopped_at_any_call_at_parallelism_3_keeps_exactly_the_sources_it_finished(tmp_path, profile, monkeypatch, seed):
    monkeypatch.setattr(claims, "WINDOW_CHARACTERS", 1)  # Two windows a document.
    rng, documents = random.Random(seed), [numbered_document(number) for number in range(5)]
    stop_at, state, returned, asked_again = rng.randrange(2, 20), {"started": 0, "stopping": True}, [], []

    def source_of(prompt):
        [number] = {int(found) for found in re.findall(r"(?:본문|부록)-([0-9]+)\.", prompt)}
        return documents[number]["source_id"]

    class Models(SyntheticModels):
        def __init__(self, *args, **kwargs):
            self.calls = 0

        async def extract(self, prompt, system_prompt=None, **kwargs):
            self.calls += 1
            if not (system_prompt or "").startswith(claims.PROMPT):
                return "\n".join([f"entity<|#|>{FORMAL}<|#|>Project<|#|>{FORMAL}은 사업이다."] * (FORMAL in prompt) + ["<|COMPLETE|>"])
            if not state["stopping"]:
                asked_again.append(source_of(prompt))
                return "NONE"
            state["started"] += 1
            if state["started"] == stop_at:
                raise Stopped
            await asyncio.sleep(rng.uniform(0, .02))
            returned.append(source_of(prompt))
            return "NONE"

    with pytest.raises(Stopped):
        build(tmp_path, "generation-1", documents, Models, profile, parallelism=3)
    finished = {source for source in returned if returned.count(source) == 4}
    held = claims.load(tmp_path / graph.CLAIM_STORE)
    assert (set(held["entries"]), held["failures"]) == (finished, {})
    state["stopping"] = False
    _, reply = build(tmp_path, "generation-2", documents, Models, profile, parallelism=3)
    assert reply["claims_remaining"] == 0
    assert sorted(asked_again) == sorted([row["source_id"] for row in documents if row["source_id"] not in finished] * 4)


def test_a_line_a_crash_cut_off_in_the_journal_loses_no_later_source(tmp_path, profile):
    records, store, calls, answers = [DOCUMENT, THREAD, other_document(f"{FORMAL} 착수 보고서")], tmp_path / graph.CLAIM_STORE, [], [2]

    def reply(window, system_prompt):
        calls.append(window)
        if answers[0] == 0:
            raise Stopped
        answers[0] -= 1
        return JOINED(window, system_prompt)

    models, _ = chat(reply)
    with pytest.raises(Stopped):
        build(tmp_path, "generation-1", records, models, profile)
    journal = store.with_name(store.name + ".journal")
    with journal.open("ab") as stream:
        stream.write(b'{"entries": {"slack:')
    answers[0] = 2
    with pytest.raises(Stopped):
        build(tmp_path, "generation-2", records, models, profile)
    assert len(claims.load(store)["entries"]) == 2
    calls.clear()
    answers[0] = 3
    build(tmp_path, "generation-3", records, models, profile)
    assert len(calls) == 2 and not journal.exists()


def test_storing_each_finished_source_writes_about_its_entry_not_the_whole_store(tmp_path):
    held = {"stage": "earlier", "documents": ["doc-held"], "names": ["P"], "unreadable_windows": 0,
            "claims": [{"source_id": "held", "chunk_id": "c", "project": "P", "attribute": "alias", "value": "가" * 20,
                        "quote": "가" * 200}] * 3}
    store, names = tmp_path / graph.CLAIM_STORE, [f"source-{number}" for number in range(50)]
    store.write_text(json.dumps({"entries": {f"held-{number}": held for number in range(500)}, "failures": {}}, ensure_ascii=False))
    corpus = SimpleNamespace(people={}, document_ids={name: "doc-" + name for name in names}, source_chunks={name: ["c-" + name] for name in names},
                             chunks={"c-" + name: {"text": "본문"} for name in names}, records={name: {} for name in names})

    async def get_by_ids(ids):
        return [{"entity_names": ["P"]} for _ in ids]

    class Models:
        failed, failure_code, config = False, None, SyntheticModels.config

        async def extract(self, text, system_prompt=None, **kwargs):
            return "NONE"

    def written():
        return int(re.search(r"^wchar: ([0-9]+)$", Path("/proc/self/io").read_text(), re.MULTILINE)[1])

    before = written()
    asyncio.run(claims.extract(corpus, SimpleNamespace(full_entities=SimpleNamespace(get_by_ids=get_by_ids)), Models(),
                               [{"id": "P", "entity_type": claims.PROJECT}], store, set(names) | set(json.loads(store.read_text())["entries"]),
                               8, lambda *_: None, "a" * 64))
    entry = len(json.dumps(claims.load(store)["entries"][names[0]], ensure_ascii=False).encode())
    assert written() - before <= store.stat().st_size + len(names) * 2 * entry


@pytest.mark.parametrize("fence", ["", "```", "```json"])
def test_array_reply_keeps_claims(tmp_path, profile, fence):
    def reply(window, system):
        rows = "[\n" + ",\n".join(JOINED(window, system).splitlines()) + "\n]"
        return f"{fence}\n{rows}\n```" if fence else rows

    models, sent = chat(reply)
    root, _ = build(tmp_path, "generation", [DOCUMENT], models, profile)
    [project] = listed(root, models, profile)["projects"]
    assert project["period"] == shown(DOCUMENT, **WHOLE, quote=PERIOD)
    assert len(sent["claims"]) == 2


@pytest.mark.parametrize("invalid", ["I'll read the chunks.", '{}\nWait—that line is invalid. Correcting:\n{}', '[{}, 1]'])
def test_invalid_window_discards_only_its_rows(invalid):
    corpus = SimpleNamespace(source_chunks={"doc": ["a", "b"]}, chunks={"a": {"text": NAMED}, "b": {"text": PERIOD}},
                             records={"doc": DOCUMENT}, people={})
    good = stating(FUNDED)("[chunk 1]\n" + NAMED, FORMAL)
    replies = [{"window": [1], "reply": good}, {"window": [2], "reply": invalid}]
    checked, dropped = claims.claims_of(corpus, "doc", [FORMAL], replies)
    assert [row["attribute"] for row in checked["claims"]] == ["participant_org"]
    assert (checked["unreadable_windows"], dropped) == (1, 0)
    assert claims.parse(invalid) is None


def test_projects_counts_a_partly_readable_source(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(claims, "WINDOW_CHARACTERS", 1)
    document = DOCUMENT | {"text": NAMED.ljust(graph.context.CHUNK_CHARACTERS) + PERIOD}
    models, _ = chat(lambda window, system: JOINED(window, system) if NAMED in window else "I'll read the chunks.")
    root, _ = build(tmp_path, "generation", [document], models, profile)
    evidence = json.loads((root / "project-evidence.json").read_text())
    assert evidence["format"] == 4
    entry = evidence["entries"][document["source_id"]]
    assert entry["status"] == "unreadable"
    assert "unreadable_windows" not in entry
    reply = listed(root, models, profile)
    assert (reply["unreadable_sources"], len(reply["projects"])) == (1, 1)
    assert listed(root, models, profile, exclude=[document["source_id"]])["unreadable_sources"] == 0


UNREADABLE_REPLIES = [
    '[{"value": NaN}]', '{}\n{"value": Infinity}', '{"value": -Infinity}',
    "", " \t\n", "```\n\n```", "```json\n \t\n```",
]


@pytest.mark.parametrize("reply", UNREADABLE_REPLIES)
def test_parse_rejects_unreadable_replies(reply):
    assert claims.parse(reply) is None


def test_two_reads_keep_both_values_and_replies(tmp_path, profile):
    quote = "나래랩이 공동으로 참여한다."
    other = (FORMAL, "participant_org", {"name": "나래랩", "role": "공동"}, quote)
    document = DOCUMENT | {"text": f"{NAMED} {quote}"}
    replies = iter([stating(FUNDED), stating(other)])
    models, sent = chat(lambda window, system: next(replies)(window, system))
    build(tmp_path, "generation", [document], models, profile)
    entry = claims.load(tmp_path / graph.CLAIM_STORE)["entries"][document["source_id"]]
    assert [row["value"] for row in entry["claims"]] == [FUNDED[2], other[2]]
    assert [item["window"] for item in entry["replies"]] == [[1], [1]]
    assert sent["claims"][0] == sent["claims"][1]


def test_two_reads_keep_identical_claim_once(tmp_path, profile):
    models, _ = chat(stating(FUNDED))
    build(tmp_path, "generation", [DOCUMENT], models, profile)
    entry = claims.load(tmp_path / graph.CLAIM_STORE)["entries"][DOCUMENT["source_id"]]
    assert [row["value"] for row in entry["claims"]] == [FUNDED[2]]
    assert len(entry["replies"]) == 2
    assert entry["replies"][0] == entry["replies"][1]


@pytest.mark.parametrize("second, unreadable", [("NONE", 0), ("invalid", 1)])
def test_two_reads_count_unreadable_windows(tmp_path, profile, second, unreadable):
    replies = iter(["invalid", "invalid", second, second])
    models, _ = chat(lambda window, system: next(replies))
    build(tmp_path, "generation", [DOCUMENT], models, profile)
    entry = claims.load(tmp_path / graph.CLAIM_STORE)["entries"][DOCUMENT["source_id"]]
    assert entry["unreadable_windows"] == unreadable
    assert [item["reply"] for item in entry["replies"]] == ["invalid", second]


@pytest.mark.parametrize("failed", [1, 2])
def test_two_reads_fail_the_source_if_either_fails(tmp_path, profile, failed):
    models, sent = chat(lambda window, system: TruncatedResponse("") if len(sent["claims"]) == failed else "NONE")
    build(tmp_path, "generation", [DOCUMENT], models, profile)
    held = claims.load(tmp_path / graph.CLAIM_STORE)
    assert DOCUMENT["source_id"] not in held["entries"]
    assert held["failures"][DOCUMENT["source_id"]]["error"] == "claim_reply_cut_off"
    assert len(sent["claims"]) == 2


@pytest.mark.parametrize("refused", [1, 2])
def test_two_reads_keep_the_source_refusal_and_report_the_endpoint_failure(tmp_path, profile, refused):
    def fail(prompt, system):
        if len(sent["claims"]) == refused:
            raise graph.context.ReplyRefused()
        return unreachable(prompt, system)

    models, sent = chat(fail)
    _, reply = build(tmp_path, "generation", [DOCUMENT], models, profile)
    held = claims.load(tmp_path / graph.CLAIM_STORE)
    assert held["failures"][DOCUMENT["source_id"]]["error"] == "claim_reply_refused"
    assert reply["claims_error"] == "local_extraction_failed"


def test_two_reads_change_the_read_stage(monkeypatch):
    before = claims.read_stage(SyntheticModels.config)
    monkeypatch.setattr(claims, "READS", 1)
    assert claims.read_stage(SyntheticModels.config) != before


@pytest.mark.parametrize("reply", UNREADABLE_REPLIES)
def test_unreadable_reply_remains_unreadable_after_one_retry(tmp_path, profile, reply):
    models, sent = chat(lambda window, system: reply)
    root, _ = build(tmp_path, "generation", [DOCUMENT], models, profile)
    assert len(sent["claims"]) == 4 and sent["claims"][0] == sent["claims"][1]
    assert listed(root, models, profile)["unreadable_sources"] == 1


@pytest.mark.parametrize("reply", ["NONE", "```\nNONE\n```", "[]"])
def test_explicit_empty_reply_needs_no_retry(tmp_path, profile, reply):
    assert claims.parse(reply) == []
    models, sent = chat(lambda window, system: reply)
    root, _ = build(tmp_path, "generation", [DOCUMENT], models, profile)
    assert len(sent["claims"]) == 2
    assert listed(root, models, profile)["unreadable_sources"] == 0


def test_an_unreadable_reply_is_retried_and_replaced(tmp_path, profile):
    models, sent = chat(lambda window, system: "I'll read the chunks." if len(sent["claims"]) == 1 else JOINED(window, system))
    root, _ = build(tmp_path, "generation", [DOCUMENT], models, profile)
    assert len(sent["claims"]) == 3 and sent["claims"][0] == sent["claims"][1]
    reply = listed(root, models, profile)
    assert reply["unreadable_sources"] == 0
    assert reply["projects"][0]["period"] == shown(DOCUMENT, **WHOLE, quote=PERIOD)


def test_a_second_unreadable_reply_is_stored_without_another_retry(tmp_path, profile):
    models, sent = chat(lambda window, system: f"사업기간은 문서에 없습니다. {len(sent['claims'])}")
    first, _ = build(tmp_path, "generation-1", [THREAD], models, profile)
    assert (listed(first, models, profile)["unreadable_sources"], len(sent["claims"])) == (1, 4)
    entry = claims.load(tmp_path / graph.CLAIM_STORE)["entries"][THREAD["source_id"]]
    assert [item["reply"].split()[-1] for item in entry["replies"]] == ["2", "4"]
    second, _ = build(tmp_path, "generation-2", [THREAD], models, profile, previous=first)
    assert (listed(second, models, profile)["unreadable_sources"], len(sent["claims"])) == (1, 4)


def test_two_projects_whose_claims_state_the_same_formal_name_are_one_project(tmp_path, profile):
    models, _ = chat(stating(FUNDED, (FORMAL, "formal_name", FORMAL, NAMED), (SHORT, "formal_name", FORMAL, NAMED)))
    root, _ = build(tmp_path, "generation", [DOCUMENT], models, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == [sorted([FORMAL, SHORT])]


ORDERED = "발주처: 미래기술진흥원"
EVIDENCE = {"client": ("미래기술진흥원", ORDERED),
            "participant_org": ({"name": "가온소프트", "role": "주관"}, "주관기관: 가온소프트"),
            "total_budget": (1_500_000_000, "총사업비: 15억원"),
            "org_budget": ({"name": "가온소프트", "amount": 900_000_000}, "가온소프트 연구개발비: 9억원"),
            "annual_budget": ({"year": 1, "start": None, "end": None, "amount": 500_000_000}, "1차년도 연구개발비: 5억원")}


@pytest.mark.parametrize("attribute", sorted(EVIDENCE))
def test_a_project_is_listed_once_a_source_states_its_client_a_participant_or_a_budget(tmp_path, profile, attribute):
    value, quote = EVIDENCE[attribute]
    document = DOCUMENT | {"text": f"{FORMAL} 안내. {quote}"}
    models, _ = chat(stating((FORMAL, attribute, value, quote)), entities=((FORMAL, FORMAL, "Project"),))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == [[FORMAL]]


def test_a_ticket_sprint_meeting_stage_or_file_with_no_client_participant_or_budget_is_not_listed(tmp_path, profile):
    stage, period = "2단계", "2단계: 2027.01 ~ 2028.12"
    manager, due = "ABC-1234 담당: 홍가온", "Sprint 12 회고 기한: 2027.03.31"
    names = ("ABC-1234", "Sprint 12", "Daily Scrum", stage, "착수보고_열지도_vF", "gaon/heatmap")
    document = DOCUMENT | {"text": f"{FORMAL} 안내. {ORDERED} {period} {manager} {due} Daily Scrum 착수보고_열지도_vF gaon/heatmap"}
    models, _ = chat(stating((FORMAL, "client", "미래기술진흥원", ORDERED),
                             (stage, "total_period", {"start": "2027-01-01", "end": "2028-12-31"}, period),
                             (stage, "formal_name", stage, period), ("ABC-1234", "manager", {"name": "홍가온", "org": None}, manager),
                             ("Sprint 12", "deadline", {"date": "2027-03-31", "what": "Sprint 12 회고"}, due)),
                     entities=((FORMAL, FORMAL, "Project"), *((name, name, "Project") for name in names)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == [[FORMAL]]


def test_names_that_differ_only_by_spacing_case_middle_dots_or_trailing_suffixes_are_one_project(tmp_path, profile):
    one = ("가온 열지도 구축", "가온 열지도 구축 사업", "가온열지도구축 과제", "가온 열지도 구축 계약", "가온 열지도 구축 용역",
           "가온 열지도 구축의 건", "가온 열지도 구축 용역 계약의 건")
    cased = ("Nuri PoC", "NURI PoC")
    dotted = ("가온·누리 실증", "가온ㆍ누리 실증", "가온・누리 실증", "가온‧누리 실증", "가온 누리 실증")
    names = (*one, *cased, *dotted)
    document = DOCUMENT | {"text": " / ".join(names) + f" {ORDERED}"}
    models, _ = chat(stating(*((name, "client", "미래기술진흥원", ORDERED) for name in names)),
                     entities=tuple((name, name, "Project") for name in names))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert sorted(project["names"] for project in listed(root, models, profile)["projects"]) == sorted(
        [sorted(one), sorted(cased), sorted(dotted)])


@pytest.mark.parametrize("name", ("사업", "과제", "PoC", "BMT", "MOU 사업", "본 사업", "본 과제", "해당 사업", "상기 과제", "이번 용역"))
def test_a_generic_name_with_a_client_is_not_listed(tmp_path, profile, name):
    quote = f"{name} 발주처: 미래기술진흥원"
    models, _ = chat(stating((name, "client", "미래기술진흥원", quote)), entities=((name, name, "Project"),))
    root, _ = build(tmp_path, "generation", [DOCUMENT | {"text": quote}], models, profile)
    assert listed(root, models, profile)["projects"] == []


@pytest.mark.parametrize(("attribute", "value", "quote"), (
    ("client", "미정", "발주처: 미정 (추후 공고)"), ("client", "없음", "발주처: 없음, 내부 검토용"),
    ("client", "TBD", "ABC-1234 client: TBD"), ("participant_org", {"name": "TBD", "role": "주관"}, "주관기관: TBD 로 둔다"),
    ("participant_org", {"name": "미정", "role": "수요처"}, "수요처: 미정 (협의 중)"), ("total_budget", 0, "총사업비: 0원"),
    ("org_budget", {"name": "미정", "amount": 100_000_000}, "| 미정 | 1억원 |"),
    ("participant_org", {"name": "○○대학교", "role": "공동"}, "공동연구기관: ○○대학교 (협약 후 기재)"),
    ("client", "OO부", "발주처: OO부 산하 전문기관"), ("org_budget", {"name": "XX기관", "amount": 100_000_000}, "| XX기관 | 1억원 |"),
    ("participant_org", {"name": FORMAL, "role": "수요처"}, f"| {FORMAL} | 수요처 | 1,200,000 |")),
    ids=("client 미정", "client 없음", "client TBD", "organization TBD", "organization 미정", "budget 0", "budget of 미정",
         "organization ○○", "client OO", "budget of XX", "organization named as the project itself"))
def test_a_client_participant_or_budget_that_names_none_is_no_evidence(tmp_path, profile, attribute, value, quote):
    document = DOCUMENT | {"text": f"{FORMAL} 안내. {quote}"}
    models, _ = chat(stating((FORMAL, attribute, value, quote)), entities=((FORMAL, FORMAL, "Project"),))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert listed(root, models, profile)["projects"] == []


@pytest.mark.parametrize("name", ("○○연구개발과제", "○○연구개발사업", "OO 실증사업", "XX기관 협력 과제", "ㅇㅇ 과제", "◯◯ 과제",
                                  "○ ○ 연구개발과제", "〇〇연구개발과제", "●●기관 협력 과제", "O O 기관 협력 과제",
                                  "제XX회 가온 박람회 운영 용역"))
def test_a_placeholder_name_of_a_form_is_not_listed(tmp_path, profile, name):
    quote = f"{name} 공동연구기관: 가온소프트"
    models, _ = chat(stating((name, "participant_org", {"name": "가온소프트", "role": "공동"}, quote)),
                     entities=((name, name, "Project"),))
    root, _ = build(tmp_path, "generation", [DOCUMENT | {"text": quote}], models, profile)
    assert listed(root, models, profile)["projects"] == []


def listed_names(tmp_path, profile, names, *stated, record=DOCUMENT):
    document = record | {"text": " / ".join(names) + f" {ORDERED} " + " ".join(claim[3] for claim in stated)}
    models, _ = chat(stating(*((name, "client", "미래기술진흥원", ORDERED) for name in names), *stated),
                     entities=tuple((name, name, "Project") for name in names))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    return sorted(project["names"] for project in listed(root, models, profile)["projects"])


def rows(tmp_path, profile, *stated):
    names = tuple(dict.fromkeys(claim[0] for claim in stated))
    document = DOCUMENT | {"text": " / ".join(names) + " " + " ".join(claim[3] for claim in stated)}
    models, _ = chat(stating(*stated), entities=tuple((name, name, "Project") for name in names))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    return sorted(project["names"] for project in listed(root, models, profile)["projects"])


def ordered(name, client):
    return name, "client", client, f"{name} 발주처: {client}"


def test_a_name_after_an_organization_and_a_slash_keeps_its_own_row(tmp_path, profile):
    names = ("AI 상담 PoC", "가온은행/AI 상담 PoC", "누리은행/AI 상담 PoC", "ML 플랫폼 구축", "AI/ML 플랫폼 구축", "25년 가온 실증",
             "24/25년 가온 실증")
    assert listed_names(tmp_path, profile, names) == sorted([name] for name in names)


def test_names_that_differ_only_by_a_suffix_spacing_or_a_middle_dot_are_one_row_whatever_their_clients(tmp_path, profile):
    assert rows(tmp_path, profile, ordered("하천 예측 과제", "미래기술진흥원"), ordered("하천예측 용역", "가온시청"),
                ordered("하천 예측 사업", "미래기술진흥원"), ordered("하천 예측 사업", "가온시청"),
                ordered("가온·누리 실증", "미래기술진흥원"), ordered("가온누리 실증", "가온시청")) == [
        ["가온·누리 실증", "가온누리 실증"], ["하천 예측 과제", "하천 예측 사업", "하천예측 용역"]]


def test_a_name_without_a_client_joins_alike_names_of_two_clients(tmp_path, profile):
    funded = ("하천 예측", "participant_org", {"name": "가온소프트", "role": "주관"}, "하천 예측 주관: 가온소프트")
    assert rows(tmp_path, profile, ordered("하천 예측 과제", "미래기술진흥원"), ordered("하천 예측 용역", "가온시청"),
                funded) == [["하천 예측", "하천 예측 과제", "하천 예측 용역"]]


def lasting(name, start, end):
    period = f"{name} 사업기간: {start.replace('-', '.')} ~ {end.replace('-', '.')}"
    return name, "total_period", {"start": start, "end": end}, period


def test_alike_names_whose_stated_periods_do_not_overlap_are_two_rows_and_a_name_alike_to_both_joins_neither(tmp_path, profile):
    apart = (ordered("가온 하천 관측 용역", "가온시청"), lasting("가온 하천 관측 용역", "2024-01-01", "2024-12-31"),
             ordered("가온 하천 관측 사업", "가온시청"), lasting("가온 하천 관측 사업", "2026-01-01", "2026-12-31"))
    for case in ("apart", "between", "overlapping"):
        (tmp_path / case).mkdir()
    assert rows(tmp_path / "apart", profile, *apart) == [["가온 하천 관측 사업"], ["가온 하천 관측 용역"]]
    assert rows(tmp_path / "between", profile, *apart, ordered("가온 하천 관측 계약 건", "가온시청")) == [
        ["가온 하천 관측 계약 건"], ["가온 하천 관측 사업"], ["가온 하천 관측 용역"]]
    overlapping = (ordered("가온 하천 관측 용역", "가온시청"), lasting("가온 하천 관측 용역", "2024-01-01", "2026-03-31"),
                   ordered("가온 하천 관측 사업", "미래기술진흥원"), lasting("가온 하천 관측 사업", "2026-01-01", "2026-12-31"),
                   ordered("가온 하천 관측 계약 건", "가온시청"))
    assert rows(tmp_path / "overlapping", profile, *overlapping) == [
        ["가온 하천 관측 계약 건", "가온 하천 관측 사업", "가온 하천 관측 용역"]]


def test_alike_names_are_grouped_by_their_periods_whatever_order_the_names_and_claims_come_in():
    stated = {"가온 관측 사업": ("2024-01-01", "2024-12-31"), "가온 관측 용역": ("2026-01-01", "2026-12-31"),
              "가온 관측 과제": ("2024-06-01", "2026-06-30"), "가온 관측": None, "누리 관측 사업": ("2024-01-01", "2024-12-31"),
              "누리 관측 용역": ("2026-01-01", "2026-12-31"), "누리 관측": None}
    found = [claims.filing(claims.Claim("docs:1", "chunk-1", name, "total_period", {"start": start, "end": end}, "기간"))
             for name, period in stated.items() if period for start, end in [period]]
    expected = [["가온 관측", "가온 관측 과제", "가온 관측 사업", "가온 관측 용역"], ["누리 관측"], ["누리 관측 사업"], ["누리 관측 용역"]]
    for seed in range(20):
        names, shuffled = list(stated), list(found)
        random.Random(seed).shuffle(names)
        random.Random(seed).shuffle(shuffled)
        assert claims.groups(names, shuffled, {"docs:1": names}, []) == expected


def test_formal_names_that_differ_only_by_a_suffix_join_whatever_their_clients(tmp_path, profile):
    formal = [(name, "formal_name", value, f"{name} 사업명: {value}") for name, value in
              (("누리 하천", "누리 하천 예측 과제"), ("가온 하천", "누리 하천 예측 용역"))]
    assert rows(tmp_path, profile, ordered("누리 하천", "미래기술진흥원"), ordered("가온 하천", "가온시청"), *formal) == [
        ["가온 하천", "누리 하천"]]


def test_a_middle_dot_between_two_digits_keeps_names_apart_and_a_bullet_is_a_middle_dot(tmp_path, profile):
    names = ("1·2공구 정비 사업", "12공구 정비 사업", "3·1공구 정비 사업", "31공구 정비 사업", "가온•누리 실증", "가온누리 실증",
             "1•2공구 정비 사업")
    assert listed_names(tmp_path, profile, names) == sorted([
        ["12공구 정비 사업"], ["31공구 정비 사업"], ["3·1공구 정비 사업"], sorted(["1·2공구 정비 사업", "1•2공구 정비 사업"]),
        sorted(["가온•누리 실증", "가온누리 실증"])])


def test_a_participant_named_as_the_project_before_a_suffix_other_than_사업_or_과제_is_evidence(tmp_path, profile):
    funded = ("가온소프트 계약", "participant_org", {"name": "가온소프트", "role": "주관"}, "가온소프트 계약 주관: 가온소프트")
    assert rows(tmp_path, profile, funded) == [["가온소프트 계약"]]


@pytest.mark.parametrize("name", ("Nuri PoC 2026", "Horizon 2020", "Smart City 2030", "Gaon Heatmap v2.0.1", "CES 2026 Gaon Pavilion",
                                  "Vision 2030 사업", "ISO 27001 과제", "GAON-X100 용역", "AX 1000", "K-City 5G 100", "Sprint 123",
                                  "N7 해상 관측 고도화 사업", "5G 특화망 실증", "B2B 정산 플랫폼 구축", "COVID-19 Response Platform",
                                  "[2차] GAON-2 해양 관측 과제", "IP 출원 지원 사업", "2024년도 가온 실증 공고 대응 용역", "가온 실증",
                                  "v2.0 플랫폼 고도화", "v3-1 정산 개편", "Q7.2 하천 관측", "Q7-2 해양 관측 과제", "x86-64 포팅 용역",
                                  "R2-1 수소 충전 실증 사업", "[GAONLAB] NARAE-7 Harbor Data Platform", "R2-1 수소 충전 실증 계약",
                                  "R2-1 수소 충전 실증 용역 계약의 건", "R2-1 수소 충전 실증 사업(2차)", "R2–1 수소 충전 실증 사업",
                                  "NOVA-21 [Phase 2] Harbor Response Platform", "x86-64 서버 이관 지원", "i9-13900 서버 구매",
                                  "H2-2026 수소도시 실증", "G20-2026 정상회의 지원", "K9-2 성능개량", "R2-1 수소 충전 실증",
                                  "K2-1 해상 관측 플랫폼 구축", "C1-1 가온센터 구축 사업단", "R2-1 수소 충전 실증 사업 [2차]",
                                  "R2-1 수소 충전 실증 사업(1단계)(2026)", "R2-1 수소 충전 실증 사업 2차년도", "B3-2 열지도 정합 검증",
                                  "WP3 가온 모듈 실증 사업 [2차]", "글로벌 IP 공동 출원 사업", "해외 특허 출원 과제", "누리청 전자출원 사업",
                                  "가온 실증 지원사업 공고 2026-12", "가온 플랫폼 구축 공고 제2026-15호", "누리부 공고 제2024-0123호",
                                  "가온 OA답변서 자동화 솔루션 구축", "가온 대리인수수료 지원사업", "가온 OA 답변서 작성 지원 용역",
                                  "등록료 납부 대행 용역", "NOVA-21 [Phase2] Harbor Response Platform", "ARGO-3 [KR] Harbor Data Platform",
                                  "HORIZON-2025 [EU] Data Space Pilot", "가온 특허 동향·분석 사업", "누리청 가온 센서 시범구매",
                                  "가온 OA 답변서 제출 지원 용역", "해외 특허 비용 지원사업", "IP 출원 2026 지원사업", "B-1 하천 관측 사업",
                                  "글로벌 IP 공동 출원 2026-2027", "누리청 해외 특허 출원 2026.03.01", "누리청 IP 출원 2026,2027",
                                  "가온 IP 공동 출원 2026-1234", "가온 지식재산 공동출원 제2026-12345호", "특허 출원 12,000,000",
                                  "가온 국제특허 출원 2026.01.01-2026.12.31", "가온 해외출원 1711234567", "누리시 미세먼지 배출원 2026-2027",
                                  "누리시 대기오염 배출원 20260315", "누리 산단 미세먼지 배출원 1711234567", "누리 산단 미세먼지 배출원",
                                  "누리청 중소기업 해외 특허 비용", "중소기업 해외 특허비용", "가온 표준특허 비용", "누리청 표준특허비용 건",
                                  "가온 해외 출원 견적", "누리 배출원 견적", "가온 다국어 번역문 제출", "가온 기술문서 번역문 제출",
                                  "누리청 KOA 답변서 제출", "K-9-2", "PCT 출원 PCT/KR2024/012345",
                                  "누리 2026 월드클래스 기업 해외 특허 비용", "누리청 2026년 3월 공고 중소기업 해외 특허 비용",
                                  "가온 제3 월성 단지 표준특허 비용", "가온 공동출원", "누리 방출원 2026-2027", "가온 검출원 견적",
                                  "유럽 특허 출원 EP22123456.1", "미국 특허 출원 No. 17/123456", "미국 특허 출원 (17/123456)"))
def test_a_name_with_a_word_that_is_not_a_number_is_listed(tmp_path, profile, name):
    assert listed_names(tmp_path, profile, [name]) == [[name]]


def test_a_numbered_name_with_a_formal_name_that_is_not_a_number_is_listed(tmp_path, profile):
    formal = ("KCT0009876", "formal_name", "가온 열지도 구축 사업", "KCT0009876 사업명: 가온 열지도 구축 사업")
    assert listed_names(tmp_path, profile, ["KCT0009876"], formal) == [["KCT0009876"]]


@pytest.mark.parametrize("name", ("10-2024-0123456", "10-2024-0123456 출원", "출원번호 10-2024-0123456", "10-2024-0123456 특허 출원료",
                                  "P24-0123KR", "ABC-1234", "KCT0009876", "NCT01234567", "1711234567", "과제고유번호 1711234567",
                                  "RS-2024-00123456", "RS-2024-00123456 과제", "출원번호: 10-2024-0123456",
                                  "특허 제10-1234567호"))
def test_a_name_that_is_only_a_patent_reference_jira_or_registry_number_is_not_listed(tmp_path, profile, name):
    assert listed_names(tmp_path, profile, [name]) == []


@pytest.mark.parametrize("name", ("가온 화분 급수 장치 특허 출원", "가온 화분 특허 출원 건", "10-2024-0123456 등록료 납부",
                                  "P24-0123KR 대리인수수료", "10-2024-0123456 OA 답변서", "공고 제2024-0124호", "공고번호 2024-0125",
                                  "WP3 가온 모듈 시제품 개발", "WP-2 가온 모듈 검증", "B3-2", "B3–2", "GAON-412",
                                  "미국특허출원 제17/123456호", "미국특허출원 17/123456호", "유럽 특허 출원 22 123 456.1 - 1234",
                                  "미국 출원 17/123456 등록료 납부 및 청구항 번역문 제출", "미국 출원 17/123456 RCE후 Final OA 답변서 제출",
                                  "특허 제10-2024-0123456호 출원 견적", "3월 국내, 해외 특허 비용", "미국출원 건", "가온 상표출원",
                                  "일본 분할출원", "미국출원", "국내출원", "미국 가출원", "가온 디자인출원 건", "누리 실용신안출원",
                                  "미국 계속출원 건", "우선권주장출원", "미국 특허-출원", "PCT-출원", "[특허]출원", "(미국)출원", "미국/출원",
                                  "공고 제2024-0124 호", "공고번호 : 2024-0125", "10-2024-0123456 OA-답변서", "공고 2024 - 0124",
                                  "공고 번호 : 제2024-0124호", "공고번호: 제 2024-0124 호", "10-2024-0123456 등록료-납부",
                                  "P24-0123KR 대리인-수수료", "10-2024-0123456 OA - 답변서"))
def test_a_name_of_patent_paperwork_an_announcement_number_a_work_package_or_a_ticket_key_is_not_listed(tmp_path, profile, name):
    assert listed_names(tmp_path, profile, [name]) == []


@pytest.mark.parametrize("name", ("누리샘", "가온", "NRX", "B-1", "K-9", "T-50", "F-35", "G-20", "M-1", "S-1", "K\u20119"))
def test_a_name_of_three_characters_or_fewer_is_listed_only_when_a_document_names_it(tmp_path, profile, name):
    assert listed_names(tmp_path, profile, [name], record=THREAD) == []
    (tmp_path / "document").mkdir()
    assert listed_names(tmp_path / "document", profile, [name]) == [[name]]


def test_a_short_name_is_listed_for_a_document_only_when_the_caller_may_read_that_document(tmp_path, profile):
    name, ordered = "누리샘", "누리샘 발주처: 미래기술진흥원"
    models, _ = chat(stating((name, "client", "미래기술진흥원", ordered)), entities=((name, name, "Project"),))
    root, _ = build(tmp_path, "generation", [THREAD | {"text": ordered}, DOCUMENT | {"text": f"{name} 착수 보고"}], models, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == [[name]]
    with patch.object(graph, "source_is_approved", lambda row, workspace_sources: row["source_type"] == "slack"):
        assert listed(root, models, profile)["projects"] == []


@pytest.mark.parametrize("name", ("누리샘", "B3-2", "공고 제2024-0123호"))
def test_a_name_that_names_no_사업_with_a_formal_name_that_does_is_listed(tmp_path, profile, name):
    formal = (name, "formal_name", "가온 열지도 구축 사업", f"{name} 사업명: 가온 열지도 구축 사업")
    assert listed_names(tmp_path, profile, [name], formal, record=THREAD) == [[name]]


@pytest.mark.parametrize(("name", "formal", "listed"), (("미국특허출원 제17/123456호", "가온 화분 자동 급수 장치", False),
                                                       ("AB-2026-12345678", "가온 열지도 구축 사업", True),
                                                       ("나래 해외출원", "2026년 나래 중소기업 해외출원 지원사업", True)))
def test_a_formal_name_lists_a_group_named_only_by_a_number_and_one_named_only_by_patent_paperwork_only_if_it_names_a_사업(
        tmp_path, profile, name, formal, listed):
    stated = (name, "formal_name", formal, f"{name} 명칭: {formal}")
    assert listed_names(tmp_path, profile, [name], stated) == ([[name]] if listed else [])


@pytest.mark.parametrize("numbered, name", (
    ("RS-2024-00123456", "누리샘"), ("1711234567", "누리샘"), ("K-9-2", "하천 관측 고도화"),
    ("계약번호 20261234567", "누리 하천 관측 고도화"), ("과제번호 : RS-2024-00123456", "누리샘"), ("(RS-2024-00123456)", "누리샘"),
    ("No. RS-2024-00123456", "누리샘"), ("연구개발과제번호 RS-2024-00123456", "하천 관측 고도화"),
    ("미국출원 제17/123456호", "하천 관측 고도화"), ("과제 번호 : RS-2024-00123456", "누리샘"),
    ("Project No. 1711234567", "하천 관측")))
def test_a_row_names_a_name_of_any_length_before_a_number_a_code_or_paperwork(tmp_path, profile, numbered, name):
    alias = (numbered, "alias", name, f"{numbered}({name})")
    assert listed_names(tmp_path, profile, (numbered, name), alias) == [[name, numbered]]


def test_a_row_names_a_code_before_a_bare_number(tmp_path, profile):
    name, aliases = "하천 관측 고도화", [(code, "alias", "하천 관측 고도화", f"{code}(하천 관측 고도화)") for code in ("1711234567", "T-50")]
    assert listed_names(tmp_path, profile, ("1711234567", "T-50", name), *aliases) == [[name, "T-50", "1711234567"]]


def test_a_formal_name_that_is_a_number_does_not_title_the_row(tmp_path, profile):
    numbered, name = "RS-2024-00123456", "하천 관측 고도화"
    formal = (name, "formal_name", numbered, f"{name} 과제번호: {numbered}")
    assert listed_names(tmp_path, profile, (numbered, name), formal) == [[name, numbered]]


def test_a_long_name_is_judged_in_linear_time():
    for length in (24_000, 100_000):
        name = ("3월 특허 출원 견적 특허 비용 " * length)[:length]
        started = time.perf_counter()
        claims.names_no_project(name, True)
        assert time.perf_counter() - started < 1


def test_a_long_work_package_name_with_bracketed_tails_is_judged_in_linear_time():
    started = time.perf_counter()
    claims.names_no_project("WP3 " + "()" * 50_000 + "x", True)
    assert time.perf_counter() - started < 1


def test_a_name_loses_the_same_bracketed_tail_as_an_end_anchored_pattern_strips():
    anchored = re.compile(r"(?:\([^()]*\)|\[[^\[\]]*\])+$")
    for length in range(8):
        for name in map("".join, itertools.product("()[]a", repeat=length)):
            assert claims.without_tail(name) == anchored.sub("", name), name


def test_a_row_names_its_formal_name_first_then_names_and_numbers_or_codes_last(tmp_path, profile):
    (tmp_path / "numbered").mkdir(), (tmp_path / "coded").mkdir()
    numbered = ("RS-2024-00123456", "하천 수위 예측 RS-2024-00123456", "가온 하천 수위 예측 과제")
    formal = ("RS-2024-00123456", "formal_name", "가온 하천 수위 예측 과제", "RS-2024-00123456 과제명: 가온 하천 수위 예측 과제")
    assert listed_names(tmp_path / "numbered", profile, numbered, formal) == [
        ["가온 하천 수위 예측 과제", "하천 수위 예측 RS-2024-00123456", "RS-2024-00123456"]]
    alias = ("B-1", "alias", "하천 관측 고도화", "B-1(하천 관측 고도화)")
    assert listed_names(tmp_path / "coded", profile, ("B-1", "하천 관측 고도화"), alias) == [["하천 관측 고도화", "B-1"]]


def test_a_name_that_is_only_a_과제번호_joins_the_row_carrying_it(tmp_path, profile):
    names = ("RS-2024-00123456", "하천 수위 예측 RS-2024-00123456")
    assert listed_names(tmp_path, profile, names) == [[names[1], names[0]]]


@pytest.mark.parametrize("name", ("HTTP 5xx 장애 대응 용역", "20XX 가온 박람회 운영 용역", "OO-Link 연동 용역", "○ 가온 실증 과제"))
def test_a_name_whose_xx_or_oo_is_part_of_a_word_or_whose_mark_is_one_bullet_is_listed(tmp_path, profile, name):
    assert listed_names(tmp_path, profile, [name]) == [[name]]


def test_names_that_carry_one_과제번호_or_differ_only_by_a_hyphen_are_one_project(tmp_path, profile):
    numbered = ("RS-2024-00123456 하천 수위 예측 기술 개발", "하천수위 예측 기술개발 RS-2024-00123456")
    hyphened = ("가온-누리 PoC", "가온누리 PoC")
    apart = ("RS-2024-00654321 가온 실증", "2026-04-01 착수 점검 과제", "2026-04-01 중간 점검 과제")
    assert listed_names(tmp_path, profile, (*numbered, *hyphened, *apart)) == sorted(
        [sorted(numbered), sorted(hyphened), *([name] for name in apart)])


@pytest.mark.parametrize("names", (
    ("RS\u20102024\u201000123456 하천 수위 예측 기술 개발", "하천수위 예측 기술개발 RS-2024-00123456"),
    ("RS\u20112024\u201100123456 하천 수위 예측 기술 개발", "하천수위 예측 기술개발 RS-2024-00123456"),
    ("RS\u20132024\u201300123456 하천 수위 예측 기술 개발", "하천수위 예측 기술개발 RS-2024-00123456"),
    ("RS\u22122024\u221200123456 하천 수위 예측 기술 개발", "하천수위 예측 기술개발 RS-2024-00123456"),
    ("하천수위예측-RS-2024-00123456", "하천 수위 예측 기술 개발 RS-2024-00123456"),
    ("2021-0-00123 가온 실증", "가온 실증 고도화 2021-0-00123"),
), ids=("hyphen U+2010", "non-breaking hyphen", "en dash", "minus sign", "after a Hangul name and a hyphen", "one digit between"))
def test_a_과제번호_joins_whatever_dash_writes_it_and_whatever_precedes_it(tmp_path, profile, names):
    assert listed_names(tmp_path, profile, names) == [sorted(names)]


@pytest.mark.parametrize("names", (
    ("2026-04-01-2026-06-30 가온전자 PoC", "2026-04-01-2026-06-30 나래랩 PoC"),
    ("20260401-20260630 가온전자 PoC", "20260401-20260630 나래랩 PoC"),
    ("가온 실증 (202604-202612)", "누리 실증 (202604-202612)"),
    ("2026-04-01-1차 착수 점검 과제", "2026-04-01-1차 보안 점검 용역"),
    ("가온전자 PoC (문의 02-1234-5678)", "나래랩 실증 (문의 02-1234-5678)"),
    ("가온 PoC 123-45-67890", "나래 PoC 123-45-67890"),
    ("3-1공구 건설 감리 용역", "31공구 건설 감리 용역"),
    ("가온 1-2차 실증", "가온 12차 실증"),
    ("가온 PoC 2-11", "가온 PoC 21-1"),
), ids=("a period of dates", "a period of compact dates", "a period of months", "a date and a round", "a phone number",
        "a business registration number", "a section", "a round", "a dash moved between digits"))
def test_names_sharing_a_date_a_period_or_a_phone_number_or_differing_by_a_dash_between_digits_stay_apart(
        tmp_path, profile, names):
    assert listed_names(tmp_path, profile, names) == sorted([name] for name in names)


@pytest.mark.parametrize("names", (
    ("3-1공구 건설 감리 용역", "3\u20131공구 건설 감리 용역"),
    ("가온 1-2 실증", "가온 1\u20102 실증"),
    ("1-2차 사업", "1\u22122차 사업"),
), ids=("en dash", "hyphen U+2010", "minus sign"))
def test_names_differing_only_in_the_dash_written_between_two_digits_are_one_project(tmp_path, profile, names):
    assert listed_names(tmp_path, profile, names) == [sorted(names)]


def test_a_name_carrying_two_과제번호_joins_by_neither(tmp_path, profile):
    names = ("RS-2024-00123456 하천 수위 예측", "RS-2024-00654321 가온 실증", "RS-2024-00123456·RS-2024-00654321 성과 교류회 용역")
    assert listed_names(tmp_path, profile, names) == sorted([name] for name in names)


@pytest.mark.parametrize("attribute", ("formal_name", "alias"))
def test_a_과제번호_in_a_formal_name_or_an_alias_joins_the_name_carrying_it(tmp_path, profile, attribute):
    names = ("하천 수위 예측", "RS-2024-00123456 과제")
    value = "하천 수위 예측 기술 개발(RS-2024-00123456)"
    quote = f"{names[0]}의 정식 명칭은 {value}이다."
    assert listed_names(tmp_path, profile, names, (names[0], attribute, value, quote)) == [list(names)]


@pytest.mark.parametrize("organization", (FORMAL.removesuffix("사업"), "제조-문서 검색 플랫폼 개발 과제", SHORT),
                         ids=("without its trailing 사업", "with a hyphen and 과제", "its alias"))
def test_an_organization_named_as_any_name_of_its_사업_is_dropped_and_lists_no_사업(tmp_path, profile, organization):
    row = f"| {organization} | 수요처 | 1,200,000 |"
    document = DOCUMENT | {"text": f"{NAMED} {row}"}
    models, _ = chat(stating((FORMAL, "alias", SHORT, NAMED),
                             (FORMAL, "participant_org", {"name": organization, "role": "수요처"}, row)),
                     entities=((FORMAL, FORMAL, "Project"),))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert listed(root, models, profile)["projects"] == []


def test_a_client_named_as_its_사업_is_kept_since_a_private_deal_can_bear_its_buyers_name(tmp_path, profile):
    quote = f"발주처: {FORMAL}"
    document = DOCUMENT | {"text": f"{FORMAL} 안내. {quote}"}
    models, _ = chat(stating((FORMAL, "client", FORMAL, quote)), entities=((FORMAL, FORMAL, "Project"),))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert about(root, models, profile)["client"]["value"] == FORMAL


@pytest.mark.parametrize("organization", ("○○대학교", SHORT, FORMAL.removesuffix("사업")),
                         ids=("a form's blank", "the 사업's alias", "the 사업's name"))
def test_a_researchers_organization_that_is_a_blank_or_the_사업_itself_is_null(tmp_path, profile, organization):
    row = f"| 홍가온 | {organization} | 참여연구원 |"
    researcher = {"name": "홍가온", "org": organization, "role": "참여", "rate": None, "start": None, "end": None}
    document = DOCUMENT | {"text": f"{NAMED} {row}"}
    models, _ = chat(stating(*JOINED_CLAIMS, (FORMAL, "researcher", researcher, row)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert [person["org"] for person in about(root, models, profile)["researchers"]] == [None]


@pytest.mark.parametrize("quote", ("입찰 가이드라인에 따른 총사업비는 15억원이다.", "입찰 가이드에 따른 총사업비는 15억원이다.",
                                   "총사업비 15억원 (입찰가산점 대상 사업)", "입찰 가점 기준: 총사업비 15억원 이상",
                                   "총사업비는 15억원이며 입찰 가격평가 비중은 20%이다.", "낙찰가 15억원으로 계약", "예정 가격 15억원",
                                   "제안 가치를 높인 총사업비 15억원", "제안 가중치 30%, 총사업비 15억원",
                                   "입찰 가격점수 20점, 총사업비 15억원"))
def test_a_total_budget_beside_a_bid_word_that_names_no_bid_is_kept(quote):
    assert kept("total_budget", 1_500_000_000, quote) == 1_500_000_000


@pytest.mark.parametrize("quote", ("입찰액 13억원", "입찰금 13억원으로 제출", "응찰가 13억원", "응찰가격 13억원", "제안가 13억원",
                                   "견적가: 13억원"))
def test_a_bid_price_by_any_bid_word_is_no_total_budget(quote):
    assert kept("total_budget", 1_300_000_000, quote) is None


def test_a_bid_price_whose_unit_header_names_the_bid_is_no_total_budget():
    assert kept("total_budget", 1_350_000_000, "| 가온소프트 | 1,350,000 |", "투찰금액(천원)") is None


@pytest.mark.parametrize(("attribute", "value"), (("org_budget", {"name": "가온소프트", "amount": 1_350_000_000}),
                                                ("annual_budget", {"year": 1, "start": None, "end": None, "amount": 1_350_000_000})))
def test_a_bid_price_is_no_organization_or_years_budget_either(attribute, value):
    assert kept(attribute, value, "1차년도 가온소프트 투찰가: 13억 5천만원") is None


def other_document(text, identity="Other_File-34", updated_at=None):
    return DOCUMENT | {"source_id": f"drive:{identity}", "url": f"https://drive.google.com/file/d/{identity}/view",
                       "title": "다른 문서", "text": text, "updated_at": updated_at,
                       "provider_scope": {**DOCUMENT["provider_scope"], "resource_id": identity}}


GRID, WATER, RIVER = "가온 열지도 구축 사업", "나래 수질 예측 플랫폼", "누리 하천 관측 고도화"
GRID_ORDERED, RIVER_ORDERED = ordered(GRID, "누리청"), ordered(RIVER, "다온시청")
GRID_JOINED = (GRID, "participant_org", {"name": "가온소프트", "role": "참여"}, f"{GRID} 참여기관: 가온소프트")


def carrying(identity="Carrying-1", note=""):
    return other_document(f"{GRID_ORDERED[3]}. {GRID_JOINED[3]}. {RIVER_ORDERED[3]}. {WATER} 협의 중.{note}", identity=identity)


def typing(water, reply):
    return chat(reply, entities=((GRID, GRID, "Project"), (RIVER, RIVER, "Project"), (WATER, WATER, water)))


def unreachable(prompt, system_prompt):
    raise RuntimeError("The endpoint is down.")


def clients(reply):
    return [(project["names"], project["client"] and project["client"]["value"]) for project in reply["projects"]]


def test_a_source_given_one_more_name_keeps_its_claims_and_is_read_first_until_its_new_read_replaces_them(
        tmp_path, profile, monkeypatch):
    document, water = carrying(), other_document(f"{WATER} 발주처: 나래시청.", identity="Water-2")
    models, _ = typing("Organization", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    assert clients(listed(first, models, profile)) == [([GRID], "누리청"), ([RIVER], "다온시청")]
    chunk_limit = claims.BATCH_CHUNKS
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)
    models, sent = typing("Project", unreachable)
    second, built = build(tmp_path, "generation-2", [water, document], models, profile, previous=first)
    assert [WATER in prompt and GRID in prompt for prompt in sent["claims"]] == [True, True]
    reply = listed(second, models, profile)
    assert clients(reply) == [([GRID], "누리청"), ([RIVER], "다온시청")]
    assert (reply["pending_sources"], built["claims_remaining"]) == (2, 2)
    monkeypatch.setattr(claims, "BATCH_CHUNKS", chunk_limit)
    models, _ = typing("Project", stating(GRID_JOINED, ordered(WATER, "나래시청")))
    third, built = build(tmp_path, "generation-3", [water, document], models, profile, previous=second)
    reply = listed(third, models, profile)
    assert (clients(reply), reply["pending_sources"], built["claims_remaining"]) == (
        [([GRID], None), ([WATER], "나래시청")], 0, 0)
    assert about(third, models, profile, GRID)["participant_orgs"] == [
        shown(document, name="가온소프트", role="참여", quote=GRID_JOINED[3])]


def test_a_source_whose_names_lose_one_keeps_only_the_claims_of_the_names_it_still_carries(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(claims, "MAX_NAMES", 2)  # Once WATER is a Project, the source's two names are GRID and WATER.
    document, water = carrying(), other_document(f"{WATER} 발주처: 나래시청.", identity="Water-2")
    models, _ = typing("Organization", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    assert clients(listed(first, models, profile)) == [([GRID], "누리청"), ([RIVER], "다온시청")]
    models, _ = typing("Project", unreachable)
    second, _ = build(tmp_path, "generation-2", [water, document], models, profile, previous=first)
    assert clients(listed(second, models, profile)) == [([GRID], "누리청")]


def test_a_code_only_stage_change_checks_a_kept_entry_again_while_its_source_still_waits(tmp_path, profile, monkeypatch):
    document, water = carrying(), other_document(f"{WATER} 발주처: 나래시청.", identity="Water-2")
    models, _ = typing("Organization", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    models, _ = typing("Project", unreachable)
    second, _ = build(tmp_path, "generation-2", [water, document], models, profile, previous=first)
    monkeypatch.setattr(claims, "CODE", "0" * 64)
    third, built = build(tmp_path, "generation-3", [water, document], models, profile, previous=second)
    reply = listed(third, models, profile)
    assert (reply["stage_current"], reply["pending_sources"], built["claims_remaining"]) == (True, 2, 2)
    assert clients(reply) == [([GRID], "누리청"), ([RIVER], "다온시청")]


def test_sources_whose_names_changed_are_read_before_never_read_ones_the_earliest_change_first(tmp_path, profile, monkeypatch):
    unread, earlier, later = (carrying(identity, f" {note} 문서.") for identity, note in (
        ("Carrying-0", "셋째"), ("Carrying-1", "첫"), ("Carrying-2", "둘째")))
    models, _ = typing("Project", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [unread, later, earlier], models, profile)
    store = tmp_path / graph.CLAIM_STORE
    held = json.loads(store.read_text())
    del held["entries"][unread["source_id"]]
    for source, changed in ((later["source_id"], "2026-02-01T00:00:00+00:00"), (earlier["source_id"], "2026-01-01T00:00:00+00:00")):
        held["entries"][source] |= {"names": [GRID, RIVER], "names_changed_at": changed}
    store.write_text(json.dumps(held, ensure_ascii=False))
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)
    models, sent = typing("Project", stating(GRID_ORDERED, RIVER_ORDERED))
    build(tmp_path, "generation-2", [unread, later, earlier], models, profile, previous=first)
    assert ["첫 문서" in prompt for prompt in sent["claims"]] == [True, True]


def test_a_source_read_again_after_its_names_changed_leaves_the_failed_sources(tmp_path, profile):
    document, water = carrying(), other_document(f"{WATER} 발주처: 나래시청.", identity="Water-2")
    models, _ = typing("Organization", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    models, _ = typing("Project", unreachable)
    second, _ = build(tmp_path, "generation-2", [water, document], models, profile, previous=first)
    store = tmp_path / graph.CLAIM_STORE
    held = json.loads(store.read_text())
    held["failures"][document["source_id"]] |= {"error": "claim_reply_cut_off", "failed_reads": 2, "build": "older"}
    store.write_text(json.dumps(held, ensure_ascii=False))
    models, _ = typing("Project", stating(GRID_JOINED, ordered(WATER, "나래시청")))
    third, _ = build(tmp_path, "generation-3", [water, document], models, profile, previous=second)
    fourth, _ = build(tmp_path, "generation-4", [water, document], models, profile, previous=third)
    assert listed(fourth, models, profile)["failed_sources"] == []


def test_a_source_waiting_for_a_new_prompt_keeps_the_claims_of_the_names_it_still_carries(tmp_path, profile, monkeypatch):
    document, water = carrying(), other_document(f"{WATER} 발주처: 나래시청.", identity="Water-2")
    models, _ = typing("Organization", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + " ")
    claims.save(tmp_path / graph.CLAIM_STORE, {}, {}, {document["source_id"]}, accepted=claims.read_stage(models.config))
    models, _ = typing("Project", unreachable)
    second, _ = build(tmp_path, "generation-2", [water, document], models, profile, previous=first)
    reply = listed(second, models, profile)
    assert (clients(reply), reply["stage_current"], reply["pending_sources"]) == (
        [([GRID], "누리청"), ([RIVER], "다온시청")], False, 2)


def test_a_source_whose_names_change_back_loses_the_time_they_changed(tmp_path, profile):
    document, water = carrying(), other_document(f"{WATER} 발주처: 나래시청.", identity="Water-2")
    models, _ = typing("Organization", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    models, _ = typing("Project", unreachable)
    second, _ = build(tmp_path, "generation-2", [water, document], models, profile, previous=first)
    store = tmp_path / graph.CLAIM_STORE
    assert "names_changed_at" in json.loads(store.read_text())["entries"][document["source_id"]]
    models, _ = typing("Organization", unreachable)
    build(tmp_path, "generation-3", [document], models, profile, previous=second)
    assert "names_changed_at" not in json.loads(store.read_text())["entries"][document["source_id"]]


def test_a_source_whose_names_change_back_keeps_its_failure_for_them(tmp_path, profile, monkeypatch):
    document, water = carrying(), other_document(f"{WATER} 발주처: 나래시청.", identity="Water-2")
    models, _ = typing("Organization", stating(GRID_ORDERED, RIVER_ORDERED))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + " ")
    claims.save(tmp_path / graph.CLAIM_STORE, {}, {}, {document["source_id"]}, accepted=claims.read_stage(models.config))
    models, _ = typing("Project", unreachable)
    second, _ = build(tmp_path, "generation-2", [water, document], models, profile, previous=first)
    store = tmp_path / graph.CLAIM_STORE
    held = json.loads(store.read_text())  # Two builds failed to read the source for its first names under the new prompt.
    source = document["source_id"]
    held["failures"][source] |= {"names": held["entries"][source]["names"], "error": "claim_reply_cut_off", "failed_reads": 2,
                                 "build": "older"}
    store.write_text(json.dumps(held, ensure_ascii=False))
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)  # A never-read source takes the batch, so this one waits.
    models, _ = typing("Organization", unreachable)
    third, _ = build(tmp_path, "generation-3", [carrying("Carrying-9"), document], models, profile, previous=second)
    assert [failed["failed_reads"] for failed in listed(third, models, profile)["failed_sources"]] == [2]


def test_a_source_cannot_join_or_rename_a_project_it_does_not_name(tmp_path, profile):
    poc = "신규 챗봇 PoC"
    renamed = f"{poc}(이하 제조문서)의 정식 명칭은 사내 챗봇 실증사업이다."
    later, led = "총 사업기간: 2030.01.01 ~ 2030.12.31", f"{poc}는 나래랩이 주관한다."
    named = DOCUMENT | {"text": f"{NAMED} {PERIOD}"}
    other = other_document(f"{renamed} {later} {led}")
    models, _ = chat(stating((SHORT, "formal_name", FORMAL, NAMED), (SHORT, "total_period", WHOLE, PERIOD),
                             (SHORT, "participant_org", {"name": "가온소프트", "role": "주관"}, NAMED),
                             (poc, "participant_org", {"name": "나래랩", "role": "주관"}, led),
                             (poc, "alias", "제조문서", renamed), (poc, "formal_name", "사내 챗봇 실증사업", renamed),
                             (poc, "total_period", {"start": "2030-01-01", "end": "2030-12-31"}, later)),
                     entities=((SHORT, SHORT, "Project"), (poc, poc, "Project")))
    root, _ = build(tmp_path, "generation", [named, other], models, profile)
    by_names = {tuple(project["names"]): project for project in listed(root, models, profile)["projects"]}
    assert set(by_names) == {(SHORT,), (poc,)}
    assert (by_names[(SHORT,)]["formal_name"], by_names[(SHORT,)]["period"]) == (
        shown(named, value=FORMAL, quote=NAMED), shown(named, **WHOLE, quote=PERIOD))


@pytest.mark.parametrize("names_both", (False, True))
def test_a_formal_name_joins_a_project_of_that_name_only_when_its_own_source_names_it(tmp_path, profile, names_both):
    ordered, renamed = "가온 열지도 구축은 누리시청이 발주한다.", "잡담 PoC의 정식 명칭은 가온 열지도 구축이다. 주관기관은 나래랩이다."
    models, _ = chat(stating(("가온 열지도 구축", "client", "누리시청", ordered),
                             ("잡담 PoC", "formal_name", "가온 열지도 구축", renamed),
                             ("잡담 PoC", "participant_org", {"name": "나래랩", "role": "주관"}, renamed)),
                     entities=(("가온 열지도 구축은", "가온 열지도 구축", "Project"), ("잡담 PoC", "잡담 PoC", "Project")))
    other = other_document(f"{renamed} {ordered}" if names_both else renamed)
    root, _ = build(tmp_path, "generation", [DOCUMENT | {"text": ordered}, other], models, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == (
        [["가온 열지도 구축", "잡담 PoC"]] if names_both else [["가온 열지도 구축"], ["잡담 PoC"]])


HEATMAP, SPELLED, LATIN = "가온 히트맵", "가온 히트맵 사업", "Gaon Heatmap"
HEATMAP_ORDERED, LATIN_LED = "가온 히트맵 사업은 누리시청이 발주한다.", "Gaon Heatmap은 나래랩이 주관한다."


def transliterated(tmp_path, profile):
    models, _ = chat(stating((HEATMAP, "client", "누리시청", HEATMAP_ORDERED),
                             (LATIN, "participant_org", {"name": "나래랩", "role": "주관"}, LATIN_LED)),
                     entities=(("가온 히트맵 사업은", SPELLED, "Project"), ("가온 히트맵", HEATMAP, "Project"),
                               (LATIN, LATIN, "Project")))
    first, second = DOCUMENT | {"text": HEATMAP_ORDERED}, other_document(LATIN_LED)
    root, _ = build(tmp_path, "generation", [first, second], models, profile)
    return root, models, first, second


def test_rows_an_administrator_joined_by_one_name_of_each_are_one_row_with_the_claims_of_both(tmp_path, profile):
    root, models, first, second = transliterated(tmp_path, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == [[LATIN], [HEATMAP, SPELLED]]
    [project] = listed(root, models, profile, joined=[[SPELLED, LATIN]])["projects"]
    assert project["names"] == [LATIN, HEATMAP, SPELLED]
    assert (project["client"], project["participant_orgs"]) == (
        shown(first, value="누리시청", quote=HEATMAP_ORDERED) | {"own": False}, [shown(second, name="나래랩", role="주관", quote=LATIN_LED)])


@pytest.mark.parametrize("joined", ([], [[SPELLED, "없는 사업"]], [["없는 사업", "다른 없는 사업"]], [[LATIN]], [[LATIN, LATIN]]))
def test_a_join_naming_fewer_than_two_listed_names_changes_no_row(tmp_path, profile, joined):
    root, models, _, _ = transliterated(tmp_path, profile)
    assert listed(root, models, profile, joined=joined) == listed(root, models, profile)


@pytest.mark.parametrize("joined", ("가온", {"가온": "나래"}, ["가온", "나래"], [["가온", 1]], [[None]], [["가온", ["나래"]]],
                                    [["가온", "x" * 1001]], [["가온", "나래"]] * 1001, [[str(number) for number in range(101)]]))
def test_a_joined_that_is_not_a_bounded_list_of_name_lists_is_refused(tmp_path, profile, joined):
    with pytest.raises(graph.context.InvalidQuery):
        graph.projects(tmp_path, {"exclude": [], "joined": joined}, profile=profile, workspace_sources=True)


def test_the_reply_names_the_attributes_whose_claims_keep_a_row_listed(tmp_path, profile):
    root, models, _, _ = transliterated(tmp_path, profile)
    assert listed(root, models, profile)["evidence_attributes"] == [
        "client", "participant_org", "performer", "total_budget", "org_budget", "annual_budget"]


def test_projects_that_each_call_their_project_사업_or_과제_do_not_join_through_a_project_named_과제(tmp_path, profile):
    first = "가온 열지도 구축 사업(이하 '사업'이라 한다)은 누리시청이 발주한다. 세부 과제는 따로 정한다."
    second = "나래 플랫폼 과제(이하 '과제'라 한다)는 미래기술진흥원이 지원한다."
    models, _ = chat(stating(("가온 열지도 구축 사업", "alias", "사업", first), ("가온 열지도 구축 사업", "client", "누리시청", first),
                             ("나래 플랫폼 과제", "alias", "과제", second), ("나래 플랫폼 과제", "client", "미래기술진흥원", second)),
                     entities=tuple((name, name, "Project") for name in ("가온 열지도 구축 사업", "나래 플랫폼 과제", "과제")))
    root, _ = build(tmp_path, "generation", [DOCUMENT | {"text": first}, other_document(second)], models, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == [
        ["가온 열지도 구축 사업"], ["나래 플랫폼 과제"]]


@pytest.mark.parametrize("formal", (False, True))
def test_projects_that_call_themselves_본_사업_and_본_과제_stay_apart_and_neither_word_is_listed(tmp_path, profile, formal):
    first = "스마트공장 구축사업(이하 본 사업)은 가온소프트가 주관한다."
    second = "의료 영상 판독 개발과제(이하 본 과제)는 나래랩이 주관한다."
    meeting = "본 사업 관련 회의 자료를 공유합니다. 주관기관은 다온랩입니다."
    attribute = "formal_name" if formal else "alias"
    models, _ = chat(stating(("스마트공장 구축", attribute, "본 사업", first), ("의료 영상 판독", attribute, "본 과제", second),
                             ("스마트공장 구축", "participant_org", {"name": "가온소프트", "role": "주관"}, first),
                             ("의료 영상 판독", "participant_org", {"name": "나래랩", "role": "주관"}, second),
                             ("본 사업", "participant_org", {"name": "다온랩", "role": "주관"}, meeting)),
                     entities=(("스마트공장", "스마트공장 구축", "Project"), ("의료 영상", "의료 영상 판독", "Project"),
                               ("본 사업", "본 사업", "Project"), ("본 과제", "본 과제", "Project")))
    root, _ = build(tmp_path, "generation", [DOCUMENT | {"text": first}, other_document(second),
                                             THREAD | {"text": meeting}], models, profile)
    assert [project["names"] for project in listed(root, models, profile)["projects"]] == [["스마트공장 구축"], ["의료 영상 판독"]]


@pytest.mark.parametrize("given", (
    ("가온 열지도 구축사업", "alias", "본 사업"), ("가온 열지도 구축사업", "formal_name", "본 사업"),
    ("본 사업", "formal_name", "가온 열지도 구축사업")))
def test_a_claim_under_본_사업_belongs_to_the_one_사업_its_own_source_calls_본_사업(tmp_path, profile, given):
    named = "가온 열지도 구축사업(이하 '본 사업'이라 한다)의 수행 계획을 정한다."
    ordered = "본 사업의 발주처는 누리시청이다."
    document = DOCUMENT | {"text": f"{named} {ordered}"}
    models, _ = chat(stating((*given, named), ("본 사업", "client", "누리시청", ordered)),
                     entities=(("가온 열지도", "가온 열지도 구축사업", "Project"), ("본 사업", "본 사업", "Project")))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert [(project["names"], project["client"]) for project in listed(root, models, profile)["projects"]] == [
        (["가온 열지도 구축사업"], shown(document, value="누리시청", quote=ordered) | {"own": False})]


def test_a_claim_under_본_사업_is_dropped_when_its_source_calls_two_사업_본_사업(tmp_path, profile):
    named = "가온 열지도 구축사업(이하 '본 사업')과 나래 플랫폼 과제(이하 '본 사업')를 함께 다룬다."
    ordered = "본 사업의 발주처는 누리시청이다."
    models, _ = chat(stating(("가온 열지도 구축사업", "alias", "본 사업", named), ("나래 플랫폼 과제", "alias", "본 사업", named),
                             ("본 사업", "client", "누리시청", ordered)),
                     entities=(("가온 열지도", "가온 열지도 구축사업", "Project"), ("나래 플랫폼", "나래 플랫폼 과제", "Project"),
                               ("본 사업", "본 사업", "Project")))
    root, _ = build(tmp_path, "generation", [DOCUMENT | {"text": f"{named} {ordered}"}], models, profile)
    assert listed(root, models, profile)["projects"] == []


@pytest.mark.parametrize("written", (f"「{FORMAL}」", f"『{FORMAL}』", f"《{FORMAL}》", f"㈜{FORMAL}", f"（주）{FORMAL}"))
def test_formal_names_written_with_brackets_or_a_company_mark_are_the_same_name(tmp_path, profile, written):
    quote = f"{written} 공고문입니다."
    document = DOCUMENT | {"text": f"{quote} {FORMAL} 안내. {NAMED}"}
    thread = THREAD | {"text": f"{SHORT} 관련: {FORMAL} 착수 회의"}
    models, _ = chat(stating(FUNDED, (FORMAL, "formal_name", written, quote), (SHORT, "formal_name", FORMAL, thread["text"])))
    root, _ = build(tmp_path, "generation", [document, thread], models, profile)
    assert [(project["names"], project["conflicts"]) for project in listed(root, models, profile)["projects"]] == [
        (sorted([FORMAL, SHORT]), [])]


def test_a_formal_name_that_differs_only_in_its_suffix_is_a_conflict(tmp_path, profile):
    other = "제조 문서 검색 플랫폼 개발과제"
    said = f"{other}(이하 {SHORT}) 착수 회의를 합니다."
    thread = THREAD | {"text": said}
    models, _ = chat(stating(FUNDED, (FORMAL, "formal_name", FORMAL, NAMED), (FORMAL, "alias", SHORT, NAMED),
                             (SHORT, "formal_name", other, said)))
    root, _ = build(tmp_path, "generation", [DOCUMENT, thread], models, profile)
    [project] = listed(root, models, profile)["projects"]
    assert project["formal_name"] == shown(DOCUMENT, value=FORMAL, quote=NAMED)
    assert project["conflicts"] == [shown(thread, attribute="formal_name", value=other, quote=said)]


def test_a_project_name_the_reply_writes_in_another_unicode_form_is_the_listed_one(tmp_path, profile):
    decomposed = unicodedata.normalize("NFD", FORMAL)
    stated = {"chunk": 1, "project": FORMAL, "attribute": "formal_name", "value": FORMAL, "quote": NAMED}
    funded = stated | {"attribute": "participant_org", "value": {"name": "가온소프트", "role": "주관"}}
    models, _ = chat(lambda window, system_prompt: "\n".join(json.dumps(row, ensure_ascii=False) for row in (stated, funded)),
                     entities=((FORMAL, decomposed, "Project"),))
    root, built = build(tmp_path, "generation", [DOCUMENT], models, profile)
    assert built["claims_dropped"] == 0
    assert listed(root, models, profile)["projects"][0]["formal_name"] == shown(DOCUMENT, value=FORMAL, quote=NAMED)


def test_the_most_formal_source_gives_the_value_and_a_different_one_is_a_conflict(tmp_path, profile):
    stated = "사업기간은 2026.05 ~ 2028.11 로 알고 있습니다."
    thread = THREAD | {"text": f"{SHORT} {stated}"}
    models, _ = chat(stating(*JOINED_CLAIMS, (SHORT, "total_period", {"start": "2026-05-01", "end": "2028-11-30"}, stated)))
    root, _ = build(tmp_path, "generation", [thread, DOCUMENT], models, profile)
    [project] = listed(root, models, profile)["projects"]
    assert project["period"] == shown(DOCUMENT, **WHOLE, quote=PERIOD)
    assert project["conflicts"] == [shown(thread, attribute="total_period", start="2026-05-01", end="2028-11-30", quote=stated)]


def test_an_edited_source_is_read_again(tmp_path, profile):
    models, sent = chat(JOINED)
    first, _ = build(tmp_path, "generation-1", [DOCUMENT], models, profile)
    edited = DOCUMENT | {"text": f"{NAMED} {PERIOD}"}
    second, _ = build(tmp_path, "generation-2", [edited], models, profile, previous=first)
    assert len(sent["claims"]) == 4
    assert listed(second, models, profile)["projects"][0]["formal_name"] == shown(edited, value=FORMAL, quote=NAMED)


def test_a_source_is_read_again_when_it_comes_to_name_another_project(tmp_path, profile):
    beta = "베타 플랫폼"
    stated, led = f"{beta}의 정식 명칭은 베타 데이터 플랫폼 구축사업이다.", f"{beta}은 나래랩이 주관한다."
    document = DOCUMENT | {"text": f"{NAMED} {stated} {led}"}
    # The document's extraction finds 베타 플랫폼 as a Product; two later threads find it as a Project, as the merged entity becomes.
    models, _ = chat(stating((FORMAL, "formal_name", FORMAL, NAMED), (beta, "formal_name", "베타 데이터 플랫폼 구축사업", stated),
                             (beta, "participant_org", {"name": "나래랩", "role": "주관"}, led)),
                     entities=((FORMAL, FORMAL, "Project"), (stated, beta, "Product"), (f"{beta} 과제", beta, "Project")))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    threads = [THREAD | {"source_id": f"slack:{number}", "url": f"https://example.slack.com/archives/C123/p12{number}",
                         "text": f"{beta} 과제 {text}"} for number, text in ((2, "착수 회의를 엽니다."), (3, "일정을 공유합니다."))]
    second, built = build(tmp_path, "generation-2", [document, *threads], models, profile, previous=first)
    assert built["claims_remaining"] == 0
    [project] = [project for project in listed(second, models, profile)["projects"] if beta in project["names"]]
    assert project["formal_name"] == shown(document, value="베타 데이터 플랫폼 구축사업", quote=stated)


TOTAL = "총사업비: 1,500,000천원"
THOUSANDS = "(단위: 천원)"
GAON = "가온소프트\t300,000\t300,000\t300,000\t900,000"
NARAE = "나래랩\t200,000\t200,000\t200,000\t600,000"
YEARS = (("2026.04.01", "2026.12.31"), ("2027.01.01", "2027.12.31"), ("2028.01.01", "2028.12.31"))
YEAR_ROWS = [f"{year}차년도\t{start}~{end}\t500,000" for year, (start, end) in enumerate(YEARS, 1)]
BUDGET = "\n".join([TOTAL, THOUSANDS, "기관명\t1차년도\t2차년도\t3차년도\t합계", GAON, NARAE, "연차\t기간\t사업비", *YEAR_ROWS])
LEAD = "1\t김가온\t가온소프트\t연구책임자\t2026-04-01~2028-12-31\t30"
MEMBERS = ("2\t이나래\t가온소프트\t참여연구원\t2026.04.01~2026.12.31\t50", "3\t박다솜\t나래랩\t참여연구원\t2027.01.01~2028.12.31\t20")
RESEARCHERS = "\n".join(["번호\t성명\t소속기관\t역할\t참여기간\t참여율(%)", LEAD, *MEMBERS])
PLAN = DOCUMENT | {"text": f"{NAMED}\n{BUDGET}\n{RESEARCHERS}"}


def flat(text):
    return " ".join(text.split())


def iso(dotted):
    return dotted.replace(".", "-")


def test_a_plan_with_a_budget_table_in_천원_gives_its_total_each_organizations_and_each_years_budget_in_원(tmp_path, profile):
    years = [{"year": year, "start": iso(start), "end": iso(end), "amount": 500_000_000} for year, (start, end) in enumerate(YEARS, 1)]
    models, _ = chat(stating((FORMAL, "total_budget", 1_500_000_000, TOTAL),
                             (FORMAL, "org_budget", {"name": "가온소프트", "amount": 900_000_000}, GAON, THOUSANDS),
                             (FORMAL, "org_budget", {"name": "나래랩", "amount": 600_000_000}, NARAE, THOUSANDS),
                             *((FORMAL, "annual_budget", value, row, THOUSANDS) for value, row in zip(years, YEAR_ROWS))))
    root, built = build(tmp_path, "generation", [PLAN], models, profile)
    project = about(root, models, profile)
    assert built["claims_dropped"] == 0
    assert project["total_budget"] == shown(PLAN, value=1_500_000_000, quote=TOTAL, unit_quote=None)
    assert project["org_budgets"] == [shown(PLAN, name="가온소프트", amount=900_000_000, quote=flat(GAON), unit_quote=THOUSANDS),
                                      shown(PLAN, name="나래랩", amount=600_000_000, quote=flat(NARAE), unit_quote=THOUSANDS)]
    assert project["annual_budgets"] == [shown(PLAN, **value, quote=flat(row), unit_quote=THOUSANDS)
                                         for value, row in zip(years, YEAR_ROWS)]


@pytest.mark.parametrize(("amount", "unit_quote", "kept"), (
    (900_000_000, THOUSANDS, True),
    (900_000, None, False),
    (900_000_000, None, False),
    (900_000, THOUSANDS, False),
    (900_000_000, "(단위: 백만원)", False),
    (900_000_000, "기관명", False),
    (900_000, "", False),
), ids=("converted by the stated unit", "in 원 beside a unit the window states", "converted without a unit",
        "unconverted beside a unit", "unit not in the window", "unit quote without a unit", "an empty unit quote is none"))
def test_a_table_number_is_converted_only_by_a_unit_its_window_states(tmp_path, profile, amount, unit_quote, kept):
    models, _ = chat(stating(FUNDED, (FORMAL, "org_budget", {"name": "가온소프트", "amount": amount}, GAON, unit_quote)))
    root, built = build(tmp_path, "generation", [PLAN], models, profile)
    assert about(root, models, profile)["org_budgets"] == (
        [shown(PLAN, name="가온소프트", amount=amount, quote=flat(GAON), unit_quote=unit_quote or None)] if kept else [])
    assert built["claims_dropped"] == (0 if kept else 2)


@pytest.mark.parametrize(("quote", "value", "kept"), (
    ("총사업비: 1,500,000천원", 1_500_000_000, True),
    ("총사업비는 15억원이다.", 1_500_000_000, True),
    ("총사업비 1.5억 원으로 확정", 150_000_000, True),
    ("총사업비: 1,500백만원", 1_500_000_000, True),
    ("총사업비: 1,500,000,000원", 1_500_000_000, True),
    ("총사업비 5,000만원으로 확정", 50_000_000, True),
    ("총사업비는 15억 3천만원이다.", 1_530_000_000, True),
    ("총사업비는 1억 2,500만원이다.", 125_000_000, True),
    ("총사업비: 1,500,000", 1_500_000, True),
    ("총사업비 15억 규모입니다", 1_500_000_000, True),
    ("예산은 5천만 정도로 잡았다", 50_000_000, True),
    ("단가는 3천 5백원이다", 3_500, True),
    ("총사업비 3천 5백만원으로 확정", 35_000_000, True),
    ("총사업비 15억 3천 규모", 1_500_000_000, False),
    ("총사업비는 3천 정도", 3_000, False),
    ("단가는 5백 3천원이다", 3_500, False),
    ("총사업비는 15억 3천만원이다.", 1_500_000_000, False),
    ("투찰가: 13억 5천만원", 1_350_000_000, False),
    ("입찰가격 13.5억원으로 제출", 1_350_000_000, False),
    ("입찰 금액은 13억원", 1_300_000_000, False),
    ("13억원에 투찰했습니다", 1_300_000_000, False),
    ("입찰 공고의 총사업비는 15억원이다.", 1_500_000_000, True),
    ("총사업비: 1,500,000", 1_500_000_000, False),
    ("총사업비: 1,500,000천원", 1_400_000_000, False),
    ("총사업비: 1,500,000천원", "1,500,000천원", False),
    ("2026.04.01 착수, 총사업비 미정", 1_000_000, False),
))
def test_a_total_budget_is_kept_only_when_the_quote_writes_it_in_원_or_with_its_unit(tmp_path, profile, quote, value, kept):
    document = DOCUMENT | {"text": f"{NAMED} {quote}"}
    models, _ = chat(stating(FUNDED, (FORMAL, "total_budget", value, quote)))
    root, built = build(tmp_path, "generation", [document], models, profile)
    assert about(root, models, profile)["total_budget"] == (
        shown(document, value=value, quote=quote, unit_quote=None) if kept else None)
    assert built["claims_dropped"] == (0 if kept else 2)


@pytest.mark.parametrize(("row", "year", "kept"), (
    (YEAR_ROWS[2], 3, True),
    (YEAR_ROWS[2], 7, False),
    ("2027년(2차)\t500,000", 2, True),
    ("2027년\t500,000", 2, False),
    ("2년 차\t500,000", 2, True),
    ("2년 차에 500,000원", 2, True),
    ("26년 차기 사업 예산\t500,000", 26, False),
    ("26년\t500,000", 26, False),
    ("2026년도(1차)\t500,000", 1, True),
    ("1차(2026)\t500,000", 1, True),
), ids=("N차년도", "a year the row does not state", "a calendar year with its 연차", "a calendar year alone",
        "N년 차 spaced", "N년 차 before a particle", "a two-digit year before 차기", "a two-digit year alone",
        "a 년도 with its 연차", "a 연차 with its calendar year"))
def test_a_years_budget_is_kept_only_when_its_quote_states_the_연차(tmp_path, profile, row, year, kept):
    document = DOCUMENT | {"text": f"{NAMED}\n{row}"}
    value = {"year": year, "start": None, "end": None, "amount": 500_000}
    models, _ = chat(stating(FUNDED, (FORMAL, "annual_budget", value, row)))
    root, built = build(tmp_path, "generation", [document], models, profile)
    assert about(root, models, profile)["annual_budgets"] == (
        [shown(document, **value, quote=flat(row), unit_quote=None)] if kept else [])
    assert built["claims_dropped"] == (0 if kept else 2)


@pytest.mark.parametrize(("attribute", "value", "quote"), (
    ("org_budget", {"name": "가온소프트", "amount": 950_000_000}, GAON),
    ("annual_budget", {"year": 1, "start": None, "end": None, "amount": 5_000_000}, YEAR_ROWS[0]),
    ("researcher", {"name": "김가온", "org": "가온소프트", "role": "책임", "rate": 35, "start": None, "end": None}, LEAD),
    ("researcher", {"name": "김가온", "org": "가온소프트", "role": "책임", "rate": 31, "start": None, "end": None}, LEAD),
    ("researcher", {"name": "박다솜", "org": "나래랩", "role": "참여", "rate": 200, "start": None, "end": None}, f"{MEMBERS[1]}0"),
), ids=("organization amount", "year amount", "rate", "rate only in a date", "rate over 100"))
def test_an_amount_or_rate_the_quote_does_not_state_is_dropped(tmp_path, profile, attribute, value, quote):
    document = PLAN | {"text": f"{PLAN['text']}0"}
    models, _ = chat(stating(FUNDED, (FORMAL, attribute, value, quote)))
    root, built = build(tmp_path, "generation", [document], models, profile)
    assert built["claims_dropped"] == 2
    assert about(root, models, profile) == unstated([FORMAL], document) | {
        "participant_orgs": [shown(document, name="가온소프트", role="주관", quote=NAMED)]}


def test_a_researcher_table_gives_one_researcher_per_row_with_role_rate_and_period(tmp_path, profile):
    people = [{"name": "김가온", "org": "가온소프트", "role": "책임", "rate": 30, "start": "2026-04-01", "end": "2028-12-31"},
              {"name": "이나래", "org": "가온소프트", "role": "참여", "rate": 50, "start": "2026-04-01", "end": "2026-12-31"},
              {"name": "박다솜", "org": "나래랩", "role": "참여", "rate": 20, "start": "2027-01-01", "end": "2028-12-31"}]
    rows = (LEAD, *MEMBERS)
    models, _ = chat(stating(FUNDED, *((FORMAL, "researcher", person, row) for person, row in zip(people, rows))))
    root, built = build(tmp_path, "generation", [PLAN], models, profile)
    assert built["claims_dropped"] == 0
    assert about(root, models, profile)["researchers"] == [shown(PLAN, **person, quote=flat(row)) for person, row in zip(people, rows)]


def test_a_documents_client_sector_kind_and_participants_are_quoted(tmp_path, profile):
    ordered, partners = "발주처: 미래기술진흥원 (국가연구개발사업)", "주관기관: 가온소프트, 공동연구기관: 나래랩"
    document = DOCUMENT | {"text": f"{NAMED} {ordered} {partners}"}
    models, _ = chat(stating((FORMAL, "client", "미래기술진흥원", ordered), (FORMAL, "sector", "public", ordered),
                             (FORMAL, "kind", "rnd", ordered), (FORMAL, "participant_org", {"name": "가온소프트", "role": "주관"}, partners),
                             (FORMAL, "participant_org", {"name": "나래랩", "role": "공동"}, partners)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    project = about(root, models, profile)
    assert [project[field] for field in ("client", "sector", "kind", "participant_orgs")] == [
        shown(document, value="미래기술진흥원", quote=ordered) | {"own": False}, shown(document, value="public", quote=ordered),
        shown(document, value="rnd", quote=ordered),
        [shown(document, name="가온소프트", role="주관", quote=partners), shown(document, name="나래랩", role="공동", quote=partners)]]


def test_a_thread_states_a_deadline_and_a_document_stating_another_date_gives_the_value_and_a_conflict(tmp_path, profile):
    due, said = "중간보고서 제출 기한: 2027.06.30", "중간보고서는 2027년 7월 15일까지 내기로 했습니다."
    document, thread = DOCUMENT | {"text": f"{NAMED} {due}"}, THREAD | {"text": f"{SHORT} {said}"}
    models, _ = chat(stating(*JOINED_CLAIMS, (FORMAL, "deadline", {"date": "2027-06-30", "what": "중간보고서"}, due),
                             (SHORT, "deadline", {"date": "2027-07-15", "what": "중간보고서"}, said)))
    root, _ = build(tmp_path, "generation", [thread, document], models, profile)
    project = about(root, models, profile)
    assert project["deadlines"] == [shown(document, date="2027-06-30", what="중간보고서", quote=due)]
    assert project["conflicts"] == [shown(thread, attribute="deadline", date="2027-07-15", what="중간보고서", quote=said)]


SUBMITTED, WRITTEN = "제안서 제출일: 2026. 7. 15.", "협약 사업계획서 작성일: 2026년 6월 1일"


def test_a_proposal_and_an_agreement_plan_giving_one_researcher_two_rates_are_told_apart_by_document_kind_and_date(
        tmp_path, profile):
    submitted, written = SUBMITTED, WRITTEN
    proposed, agreed = LEAD.replace("\t30", "\t40"), LEAD
    proposal = DOCUMENT | {"text": f"{FORMAL} 사업 제안서\n{submitted}\n{proposed}", "updated_at": "2026-12-05T00:00:00+00:00"}
    plan = other_document(f"{NAMED}\n{FORMAL} 협약 사업계획서\n{written}\n{agreed}")
    person = {"name": "김가온", "org": "가온소프트", "role": "책임", "start": "2026-04-01", "end": "2028-12-31"}
    models, _ = chat(stating(FUNDED, (FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, submitted),
                             (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, written),
                             (FORMAL, "researcher", person | {"rate": 40}, proposed), (FORMAL, "researcher", person | {"rate": 30}, agreed)))
    root, _ = build(tmp_path, "generation", [proposal, plan], models, profile)
    project = about(root, models, profile)
    assert project["researchers"] == [shown(plan, **person, rate=30, quote=flat(agreed))]
    assert project["conflicts"] == [shown(proposal, attribute="researcher", **person, rate=40, quote=flat(proposed))]
    assert sorted(project["sources"], key=lambda row: row["title"]) == [
        source(plan, {"kind": "agreement_plan", "date": "2026-06-01", "quote": written}),
        source(proposal, {"kind": "proposal", "date": "2026-07-15", "quote": flat(submitted)})]


def test_of_two_documents_of_one_kind_the_later_dated_gives_the_value(tmp_path, profile):
    first, second, before, after = "변경 승인일: 2027. 2. 1.", "변경 승인일: 2027. 9. 1.", "총사업비: 1,400,000천원", "총사업비: 1,300,000천원"
    earlier = DOCUMENT | {"text": f"{FORMAL} 변경 승인\n{first}\n{before}", "updated_at": "2026-12-05T00:00:00+00:00"}
    later = other_document(f"{FORMAL} 변경 승인\n{second}\n{after}")
    models, _ = chat(stating((FORMAL, "document", {"kind": "change_approval", "date": "2027-02-01"}, first),
                             (FORMAL, "document", {"kind": "change_approval", "date": "2027-09-01"}, second),
                             (FORMAL, "total_budget", 1_400_000_000, before), (FORMAL, "total_budget", 1_300_000_000, after)))
    root, _ = build(tmp_path, "generation", [earlier, later], models, profile)
    project = about(root, models, profile)
    assert project["total_budget"] == shown(later, value=1_300_000_000, quote=after, unit_quote=None)
    assert project["conflicts"] == [shown(earlier, attribute="total_budget", value=1_400_000_000, quote=before, unit_quote=None)]


def test_a_documents_kind_outranks_a_more_formal_source_type(tmp_path, profile):
    agreed, proposed, signed, submitted = "총사업비: 1,300,000천원", "총사업비: 1,500,000천원", "협약일: 2026. 6. 1.", SUBMITTED
    agreement = workspace_document("notion") | {"title": "협약서", "text": f"{FORMAL} 협약서\n{signed}\n{agreed}"}
    proposal = DOCUMENT | {"text": f"{FORMAL} 사업 제안서\n{submitted}\n{proposed}"}
    models, _ = chat(stating((FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, signed),
                             (FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, submitted),
                             (FORMAL, "total_budget", 1_300_000_000, agreed), (FORMAL, "total_budget", 1_500_000_000, proposed)))
    root, _ = build(tmp_path, "generation", [proposal, agreement], models, profile)
    project = about(root, models, profile)
    assert project["total_budget"] == shown(agreement, value=1_300_000_000, quote=agreed, unit_quote=None)
    assert project["conflicts"] == [shown(proposal, attribute="total_budget", value=1_500_000_000, quote=proposed, unit_quote=None)]


def test_a_documents_kind_ranks_its_claims_about_every_project_it_names(tmp_path, profile):
    beta, written, submitted = "베타 데이터 사업", WRITTEN, SUBMITTED
    agreed, proposed = "베타 데이터 사업 총사업비: 1,300,000천원", "베타 데이터 사업 총사업비: 1,500,000천원"
    plan = other_document(f"{FORMAL} 협약 사업계획서\n{written}\n{agreed}")
    proposal = DOCUMENT | {"text": f"{beta} 사업 제안서\n{submitted}\n{proposed}", "updated_at": "2026-12-05T00:00:00+00:00"}
    models, _ = chat(stating((FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, written),
                             (beta, "document", {"kind": "proposal", "date": "2026-07-15"}, submitted),
                             (beta, "total_budget", 1_300_000_000, agreed), (beta, "total_budget", 1_500_000_000, proposed)),
                     entities=((FORMAL, FORMAL, "Project"), (beta, beta, "Project")))
    root, _ = build(tmp_path, "generation", [proposal, plan], models, profile)
    project = about(root, models, profile, beta)
    assert project["total_budget"] == shown(plan, value=1_300_000_000, quote=agreed, unit_quote=None)
    assert source(plan, {"kind": "agreement_plan", "date": "2026-06-01", "quote": written}) in project["sources"]


def test_the_highest_ranked_source_keeps_all_its_rows_of_a_key_and_lower_sources_rows_of_it_are_conflicts(tmp_path, profile):
    submitted, written = SUBMITTED, WRITTEN
    proposed = "1\t김가온\t가온소프트\t연구책임자\t2026-04-01~2028-12-31\t40"
    agreed = ("1\t김가온\t가온소프트\t연구책임자\t2026-04-01~2026-12-31\t30",
              "2\t김가온\t가온소프트\t연구책임자\t2027-01-01~2028-12-31\t20",
              "3\t김가온\t나래랩\t참여연구원\t2027-01-01~2028-12-31\t10")
    reports = ("연차보고서 제출: 2027.02.28", "연차보고서 제출: 2028.02.28")
    proposal = DOCUMENT | {"text": f"{FORMAL} 사업 제안서\n{submitted}\n{proposed}"}
    plan = other_document("\n".join([NAMED, f"{FORMAL} 협약 사업계획서", written, *agreed, *reports]))
    lead = {"name": "김가온", "org": "가온소프트", "role": "책임"}
    people = [lead | {"rate": 30, "start": "2026-04-01", "end": "2026-12-31"},
              lead | {"rate": 20, "start": "2027-01-01", "end": "2028-12-31"},
              {"name": "김가온", "org": "나래랩", "role": "참여", "rate": 10, "start": "2027-01-01", "end": "2028-12-31"}]
    due = [{"date": "2027-02-28", "what": "연차보고서"}, {"date": "2028-02-28", "what": "연차보고서"}]
    models, _ = chat(stating(FUNDED, (FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, submitted),
                             (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, written),
                             (FORMAL, "researcher", lead | {"rate": 40, "start": "2026-04-01", "end": "2028-12-31"}, proposed),
                             *((FORMAL, "researcher", person, row) for person, row in zip(people, agreed)),
                             *((FORMAL, "deadline", value, row) for value, row in zip(due, reports))))
    root, _ = build(tmp_path, "generation", [proposal, plan], models, profile)
    project = about(root, models, profile)
    assert project["researchers"] == [shown(plan, **person, quote=flat(row)) for person, row in zip(people, agreed)]
    assert project["deadlines"] == [shown(plan, **value, quote=row) for value, row in zip(due, reports)]
    assert project["conflicts"] == [shown(proposal, attribute="researcher", **lead, rate=40, start="2026-04-01", end="2028-12-31",
                                          quote=flat(proposed))]


@pytest.mark.parametrize(("attribute", "field", "rows"), (
    ("org_budget", "org_budgets", (({"name": "가온소프트", "amount": 900_000_000}, GAON, THOUSANDS),
                                   ({"name": "가온소프트", "amount": 800_000_000}, "가온소프트 사업비는 8억원이다.", None))),
    ("participant_org", "participant_orgs", (({"name": "가온소프트", "role": "주관"}, "주관기관: 가온소프트", None),
                                             ({"name": "가온소프트", "role": "공동"}, "공동연구기관: 가온소프트", None))),
    ("annual_budget", "annual_budgets", (
        ({"year": 1, "start": "2026-04-01", "end": "2026-12-31", "amount": 500_000_000}, YEAR_ROWS[0], THOUSANDS),
        ({"year": 1, "start": None, "end": None, "amount": 400_000_000}, "1차년도 사업비는 4억원이다.", None))),
))
def test_one_source_gives_one_row_of_an_organization_or_a_year_and_another_value_of_it_is_a_conflict(
        tmp_path, profile, attribute, field, rows):
    document = PLAN | {"text": "\n".join([PLAN["text"], *(quote for _, quote, _ in rows)])}
    models, _ = chat(stating(*((FORMAL, attribute, value, quote, *((unit,) if unit else ())) for value, quote, unit in rows)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    first, second = [shown(document, **value, quote=flat(quote), **({"unit_quote": unit} if attribute in claims.AMOUNTS else {}))
                     for value, quote, unit in rows]
    project = about(root, models, profile)
    assert project[field] == [first]
    assert project["conflicts"] == [{"attribute": attribute, **second}]


def test_a_researcher_table_without_an_organization_column_gives_one_researcher_per_person(tmp_path, profile):
    rows = ("1\t김가온\t연구책임자\t30", "2\t이나래\t참여연구원\t50")
    document = DOCUMENT | {"text": "\n".join([NAMED, "투입인력", "번호\t성명\t역할\t참여율(%)", *rows])}
    people = [{"name": "김가온", "org": None, "role": "책임", "rate": 30, "start": None, "end": None},
              {"name": "이나래", "org": None, "role": "참여", "rate": 50, "start": None, "end": None}]
    models, _ = chat(stating(FUNDED, *((FORMAL, "researcher", person, row) for person, row in zip(people, rows))))
    root, built = build(tmp_path, "generation", [document], models, profile)
    assert built["claims_dropped"] == 0
    assert about(root, models, profile)["researchers"] == [shown(document, **person, quote=flat(row))
                                                           for person, row in zip(people, rows)]


def test_a_message_that_reads_as_a_change_approval_ranks_below_a_document(tmp_path, profile):
    submitted, proposed = SUBMITTED, "총사업비: 1,500,000천원"
    approved, changed = "변경 승인이 2027년 2월 1일 났습니다.", "총사업비는 13억원으로 바뀝니다."
    proposal = DOCUMENT | {"text": f"{NAMED}\n{submitted}\n{proposed}"}
    thread = THREAD | {"text": f"{SHORT} {approved} {changed}"}
    models, _ = chat(stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, submitted),
                             (FORMAL, "total_budget", 1_500_000_000, proposed),
                             (SHORT, "document", {"kind": "change_approval", "date": "2027-02-01"}, approved),
                             (SHORT, "total_budget", 1_300_000_000, changed)))
    root, _ = build(tmp_path, "generation", [thread, proposal], models, profile)
    project = about(root, models, profile)
    assert project["total_budget"] == shown(proposal, value=1_500_000_000, quote=proposed, unit_quote=None)
    assert project["conflicts"] == [shown(thread, attribute="total_budget", value=1_300_000_000, quote=changed, unit_quote=None)]
    assert source(thread) in project["sources"]


DUE = "중간보고서는 6월 30일까지 제출해 주세요."


@pytest.mark.parametrize(("written", "claimed", "date"), (
    ("2027-05-10T09:00:00+09:00", "2027-06-30", "2027-06-30"),
    ("2027-07-02T09:00:00+09:00", "2027-06-30", "2028-06-30"),
    ("2027-06-30T09:00:00+09:00", "2026-06-30", "2027-06-30"),
), ids=("later this year", "passed this year", "on the day, whatever year the reply writes"))
def test_a_threads_deadline_without_a_year_takes_the_first_such_day_from_its_message(tmp_path, profile, written, claimed, date):
    thread = THREAD | {"text": f"{SHORT} {DUE} {HOSTED}", "occurred_at": written}
    models, _ = chat(stating(HOSTED_FUNDED, (SHORT, "deadline", {"date": claimed, "what": "중간보고서"}, DUE)))
    root, built = build(tmp_path, "generation", [thread], models, profile)
    assert built["claims_dropped"] == 0
    assert about(root, models, profile, SHORT)["deadlines"] == [shown(thread, date=date, what="중간보고서", quote=DUE)]


def test_a_deadline_without_a_year_takes_the_date_of_the_message_that_writes_it(tmp_path, profile):
    first, second = f"[2027-05-10T00:00:00+00:00]\n{SHORT} 착수 회의를 합니다. {HOSTED}\n\n", f"[2027-07-02T00:00:00+00:00]\n{DUE}\n\n"
    spans = [{"ts": ts, "author": "가온", "person_id": None, "url": f"{THREAD['url']}{number}", "occurred_at": at, "updated_at": None,
              "start": start, "end": start + len(text)}
             for number, (ts, at, start, text) in enumerate((("1.0", "2027-05-10T00:00:00+00:00", 0, first),
                                                              ("2.0", "2027-07-02T00:00:00+00:00", len(first), second)))]
    thread = THREAD | {"text": first + second, "occurred_at": spans[0]["occurred_at"], "message_spans": spans,
                       "chunking": "slack-messages-v1"}
    models, _ = chat(stating(HOSTED_FUNDED, (SHORT, "deadline", {"date": "2027-06-30", "what": "중간보고서"}, DUE)))
    root, _ = build(tmp_path, "generation", [thread], models, profile)
    assert about(root, models, profile, SHORT)["deadlines"] == [shown(thread, date="2028-06-30", what="중간보고서", quote=DUE)]


@pytest.mark.parametrize(("quote", "date", "kept"), (
    ("중간보고서 마감 27.6.30 입니다", "2027-06-30", True),
    ("중간보고서 마감 2027.6.30 입니다", "2027-06-30", True),
    (DUE, "2027-06-30", False),
    ("중간보고서는 3.2 항목 10.1.1 절을 따른다", "2010-01-01", False),
    ("중간보고서는 1.10.1.1 을 따른다", "2010-01-01", False),
    ("중간보고서는 10.1.1.2 를 따른다", "2010-01-01", False),
    ("중간보고서 27.6.30 조사 결과 제출", "2027-06-30", True),
    ("중간보고서 27.6.30 장비 납품 기한", "2027-06-30", True),
    ("중간보고서는 10.1.1절, 3.2항을 따른다", "2010-01-01", False),
), ids=("two digits of the year", "four digits of the year", "no year", "a section number before 절",
        "the last segments of a section number", "the first segments of a section number",
        "a date before a word starting with 조", "a date before a word starting with 장", "a section number before 절,"))
def test_a_documents_deadline_needs_a_year_which_two_digits_can_write(tmp_path, profile, quote, date, kept):
    document = DOCUMENT | {"text": f"{NAMED} {quote}", "occurred_at": "2027-05-10T09:00:00+09:00"}
    models, _ = chat(stating(FUNDED, (FORMAL, "deadline", {"date": date, "what": "중간보고서"}, quote)))
    root, built = build(tmp_path, "generation", [document], models, profile)
    assert about(root, models, profile)["deadlines"] == ([shown(document, date=date, what="중간보고서", quote=quote)]
                                                         if kept else [])
    assert built["claims_dropped"] == (0 if kept else 2)


@pytest.mark.parametrize(("source_type", "attribute", "value", "quote", "kept"), (
    ("slack", "deadline", {"date": "2026-06-30", "what": "중간보고서"}, DUE, {"date": "2027-06-30", "what": "중간보고서"}),
    ("user_update", "deadline", {"date": "2026-06-30", "what": "중간보고서"}, DUE, {"date": "2027-06-30", "what": "중간보고서"}),
    ("jira", "deadline", {"date": "2027-06-30", "what": "중간보고서"}, DUE, None),
    ("slack", "document", {"kind": "change_approval", "date": "2027-06-01"}, "6월 1일 변경승인 완료되었습니다",
     {"kind": "change_approval", "date": "2026-06-01"}),
), ids=("a thread's deadline counts forward", "an update's deadline counts forward", "a Jira issue needs the year",
        "a thread's other date counts back"))
def test_a_month_and_day_without_a_year_count_from_a_message_forward_when_due_and_back_otherwise(
        source_type, attribute, value, quote, kept):
    corpus = SimpleNamespace(people={}, chunks={"chunk": {"text": f"{FORMAL} {quote}"}}, records={
        "source": {"source_type": source_type, "occurred_at": "2026-07-10T09:00:00+09:00", "updated_at": None}})
    row = {"chunk": 1, "project": FORMAL, "attribute": attribute, "value": value, "quote": quote}
    claim = claims.checked(row, "source", {1: "chunk"}, corpus, {claims.key(FORMAL): FORMAL})
    assert (claim and claim.value) == kept


def test_an_edit_to_a_check_function_changes_the_claim_stage(tmp_path):
    source = Path(claims.__file__).read_text(encoding="utf-8")
    condition = "    if type(value) is not int or value <= 0 or value not in stated:\n"
    assert condition in source
    edited = tmp_path / "edited_claims.py"
    edited.write_text(source.replace(condition, condition.replace("value <= 0", "value < 0")), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("edited_claims", edited)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.read_stage(SyntheticModels.config) == claims.read_stage(SyntheticModels.config)
    assert module.stage(SyntheticModels.config) != stage()


def test_a_new_list_file_format_changes_the_claim_stage(monkeypatch):
    before = stage()
    monkeypatch.setattr(claims, "EVIDENCE_FORMAT", claims.EVIDENCE_FORMAT + 1)
    assert stage() != before


@pytest.mark.parametrize(("written", "edited"), (
    ('f"[chunk {number}]\\n', 'f"[part {number}]\\n'),
    ('"\\n\\n".join(f"[chunk', '"\\n".join(f"[chunk'),
    ('PROMPT + " " + json.dumps(', 'PROMPT + "\\n" + json.dumps('),
    ("if window and size + length > WINDOW_CHARACTERS:", "if window and size + length >= WINDOW_CHARACTERS:"),
    ("window[:len(window) // 2]", "window[:(len(window) + 1) // 2]"),
), ids=("the chunk label", "the join of chunks", "the system prompt", "the window packing", "the split of a cut-off window"))
def test_an_edit_to_what_a_claim_call_sends_changes_the_read_digest(tmp_path, written, edited):
    source = Path(claims.__file__).read_text(encoding="utf-8")
    assert source.count(written) == 1
    changed = tmp_path / "edited_request.py"
    changed.write_text(source.replace(written, edited), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("edited_request", changed)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.read_stage(SyntheticModels.config) != claims.read_stage(SyntheticModels.config)


@pytest.mark.parametrize(("written", "edited"), (
    ('    """A claim call\'s user message and system prompt."""\n', '    """The user message and system prompt of a claim call."""\n'),
    ('    return text, PROMPT + " " + json.dumps(names, ensure_ascii=False)\n',
     '    # The names follow the prompt.\n    return text, PROMPT + " " + json.dumps(names, ensure_ascii=False)  # one line\n'),
), ids=("a docstring", "a comment"))
def test_an_edit_to_a_comment_or_docstring_of_what_a_claim_call_sends_keeps_the_read_digest(tmp_path, written, edited):
    source = Path(claims.__file__).read_text(encoding="utf-8")
    assert source.count(written) == 1
    changed = tmp_path / "edited_comment.py"
    changed.write_text(source.replace(written, edited), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("edited_comment", changed)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.read_stage(SyntheticModels.config) == claims.read_stage(SyntheticModels.config)


OUTPUT_LIMIT = graph.context.extraction_options(SyntheticModels.config)["max_tokens"]
ENCODING = tiktoken.get_encoding("o200k_base")


def researcher_table(pages):
    people, chunks = [], []
    for page in range(pages):
        title = f"{NAMED if page == 0 else FORMAL} 참여연구원 현황 ({page + 1}쪽)"
        rows = ["번호\t성명\t소속기관\t직위\t역할\t참여기간\t참여율(%)"] if page == 0 else []
        while True:
            number = len(people) + 1
            year, rate = number % 3, (10, 20, 25, 30, 40, 50)[number % 6]
            start, end = f"{2026 + year}.0{1 if year else 4}.01", f"{2026 + year}.12.31"
            name = "김이박최정강조윤장임"[number % 10] + ("가온", "나래", "다솜", "라온", "마루", "바다", "사랑", "아라")[number // 10 % 8]
            org = ("가온소프트", "나래랩", "한빛대학교 산학협력단")[number % 3]
            row = f"{number}\t{name}\t{org}\t선임연구원\t참여연구원\t{start}~{end}\t{rate}"
            if len("\n".join([title, *rows, row])) >= graph.context.CHUNK_CHARACTERS:
                break
            rows.append(row)
            people.append(({"name": name, "org": org, "role": "참여", "rate": rate, "start": iso(start), "end": iso(end)}, row))
        chunks.append("\n".join([title, *rows]).ljust(graph.context.CHUNK_CHARACTERS))
    return DOCUMENT | {"text": "".join(chunks)}, people


def limited(people, limit, *stated):
    replies, sizes = stating(FUNDED, *stated, *((FORMAL, "researcher", person, row) for person, row in people)), []

    def reply(window, system_prompt):
        full = replies(window, system_prompt)
        sizes.append((window.count("[chunk "), len(ENCODING.encode(full))))
        if sizes[-1][1] <= limit:
            return full
        lines = full.splitlines()
        while len(ENCODING.encode("\n".join(lines))) > limit:
            lines.pop()
        return TruncatedResponse("\n".join(lines))

    return chat(reply)[0], sizes


def test_a_window_whose_reply_passes_the_output_limit_is_read_again_in_halves(tmp_path, profile):
    document, people = researcher_table(3)
    models, sizes = limited(people, OUTPUT_LIMIT)
    root, built = build(tmp_path, "generation", [document], models, profile)
    assert (built["claims_remaining"], built["claims_error"]) == (0, None)
    assert about(root, models, profile)["researchers"] == [shown(document, **person, quote=flat(row)) for person, row in people]
    assert sizes[0][0] == 3 and sizes[0][1] > OUTPUT_LIMIT
    # One chunk of the densest table replies in under half the limit, so a tokenizer twice as costly for Hangul still fits.
    assert max(tokens for chunks, tokens in sizes if chunks == 1) < OUTPUT_LIMIT // 2


def test_a_chunk_whose_own_reply_passes_the_output_limit_leaves_its_source_unread(tmp_path, profile):
    document, people = researcher_table(3)
    ordered = other_document(f"{FORMAL} 안내. {ORDERED}")
    models, sizes = limited(people, 1000, (FORMAL, "client", "미래기술진흥원", ORDERED))
    root, built = build(tmp_path, "generation", [document, ordered], models, profile)
    assert (built["claims_remaining"], built["claims_error"]) == (0, None)
    project = about(root, models, profile)
    assert (project["client"]["url"], project["researchers"], project["participant_orgs"]) == (ordered["url"], [], [])


def claim_in(texts, attribute, value, quote, unit_quote=None, chunk=1):
    corpus = SimpleNamespace(people={}, chunks={f"chunk-{number}": {"text": text} for number, text in enumerate(texts, 1)},
                             records={"source": {"source_type": "docs", "occurred_at": None, "updated_at": None}})
    row = {"chunk": chunk, "project": FORMAL, "attribute": attribute, "value": value, "quote": quote, "unit_quote": unit_quote}
    return claims.checked(row, "source", {number: f"chunk-{number}" for number in range(1, len(texts) + 1)}, corpus,
                          {claims.key(FORMAL): FORMAL})


def kept_in(texts, attribute, value, quote, unit_quote=None, chunk=1):
    claim = claim_in(texts, attribute, value, quote, unit_quote, chunk)
    return claim and claim.value


def kept(attribute, value, quote, unit_quote=None, window=()):
    return kept_in([" ".join(filter(None, (FORMAL, unit_quote, quote))), *window], attribute, value, quote, unit_quote)


@pytest.mark.parametrize(("quote", "value", "unit_quote", "stated"), (
    ("총사업비(천원) 1,500,000", 1_500_000_000, None, 1_500_000_000),
    ("총사업비(천원) 1,500,000", 1_500_000, None, None),
    ("총 연구개발비 1,500,000(천원)", 1_500_000, None, None),
    ("총사업비 1,500,000 (단위: 천원)", 1_500_000_000, None, 1_500_000_000),
    ("총사업비 1,500 (백만원)", 1_500, None, None),
    ("금액(천원) 1,500,000 금액(백만원) 1,500", 1_500_000_000, None, None),
    ("가온소프트 900,000 조민서", 900_000_000, THOUSANDS, 900_000_000),
    ("한빛대학교 300,000 천안캠퍼스", 300_000_000, THOUSANDS, 300_000_000),
    ("가온소프트 900,000 백업센터 구축", 900_000_000, THOUSANDS, 900_000_000),
    ("총 연구개발비 1,500,000 1,350,000 조정", 1_350_000_000, THOUSANDS, 1_350_000_000),
    ("계약금액 USD 1,200,000", 1_200_000, None, None),
    ("계약금액 $1,200,000", 1_200_000, None, None),
    ("계약금액 1,200,000달러", 1_200_000, None, None),
    ("계약금액 120만 엔", 1_200_000, None, None),
    ("총사업비: 1,500,000", 1_500_000, "", 1_500_000),
), ids=("a header in the quote converts", "a header in the quote is not 원", "a parenthesized unit is not 원",
        "a 단위 note in the quote converts", "a unit of 백만원 is not 원", "two units", "a name starting with 조",
        "a word starting with 천", "a word starting with 백", "a word starting with 조 after two numbers", "USD", "$", "달러",
        "엔", "an empty unit quote is none"))
def test_a_number_takes_the_one_unit_its_quote_writes_and_another_currency_is_no_amount(quote, value, unit_quote, stated):
    assert kept("total_budget", value, quote, unit_quote) == stated


THOUSANDS_HEADER, GAON_ROW = "기관명\t연구개발비", "가온소프트\t900,000"


def crossing():
    head = f"{NAMED}\n기관별 연구개발비 {THOUSANDS}\n{THOUSANDS_HEADER}\n"
    lead = ("사업 개요를 적는다. " * 200)[:graph.context.CHUNK_CHARACTERS - len(head)]
    document = DOCUMENT | {"text": f"{lead}{head}{GAON_ROW}\n나래랩\t600,000"}
    assert document["text"].index(GAON_ROW) == graph.context.CHUNK_CHARACTERS
    return document


@pytest.mark.parametrize(("amount", "unit_quote", "amounts"), (
    (900_000_000, THOUSANDS, [900_000_000]),
    (900_000, None, []),
), ids=("converted by a header in the chunk before", "not in 원 below a header in the chunk before"))
def test_a_row_takes_the_unit_a_header_in_another_chunk_of_its_window_states(tmp_path, profile, amount, unit_quote, amounts):
    models, _ = chat(stating(FUNDED, (FORMAL, "org_budget", {"name": "가온소프트", "amount": amount}, GAON_ROW,
                                      *((unit_quote,) if unit_quote else ()))))
    root, _ = build(tmp_path, "generation", [crossing()], models, profile)
    assert [row["amount"] for row in about(root, models, profile)["org_budgets"]] == amounts


def test_a_half_of_a_split_window_takes_the_unit_a_header_in_the_other_half_states(tmp_path, profile):
    replies, sizes = stating(FUNDED, (FORMAL, "org_budget", {"name": "가온소프트", "amount": 900_000_000}, GAON_ROW,
                                        THOUSANDS)), []

    def reply(window, system_prompt):
        sizes.append(window.count("[chunk "))
        full = replies(window, system_prompt)
        return TruncatedResponse(full.partition("\n")[0]) if sizes[-1] == 2 else full

    models = chat(reply)[0]
    root, _ = build(tmp_path, "generation", [crossing()], models, profile)
    assert sizes == [2, 1, 1] * 2
    assert [row["amount"] for row in about(root, models, profile)["org_budgets"]] == [900_000_000]


@pytest.mark.parametrize(("quote", "year", "amount"), (
    ("구분 1차년도 2차년도 3차년도 합계 연구개발비 500,000 600,000 700,000 1,800,000", 1, 700_000_000),
    ("구분 1차년도 2차년도 3차년도 합계 연구개발비 500,000 600,000 700,000 1,800,000", 1, 500_000_000),
    ("2027(2차) 600,000 (2026 대비 증액)", 2, 600_000_000),
), ids=("another year's cell", "its own cell", "two calendar years"))
def test_a_years_budget_whose_quote_holds_several_years_is_dropped(quote, year, amount):
    assert kept("annual_budget", {"year": year, "start": None, "end": None, "amount": amount}, quote, THOUSANDS) is None


PERSON = {"name": "김가온", "org": "가온소프트", "role": "책임", "rate": 30}


@pytest.mark.parametrize(("attribute", "value", "quote"), (
    ("researcher", PERSON | WHOLE, "1 김가온 가온소프트 연구책임자 26.04.01~28.12.31 30"),
    ("researcher", PERSON | WHOLE, "1 김가온 가온소프트 연구책임자 '26.4.1~'28.12.31 30"),
    ("researcher", PERSON | FIRST_YEAR, "1 김가온 가온소프트 연구책임자 2026.04.01~12.31 30"),
    ("annual_budget", {"year": 1, **FIRST_YEAR, "amount": 500_000_000}, "1차년도 2026. 4. 1. ~ 12. 31. 500,000천원"),
    ("total_period", WHOLE, "사업기간: '26.4.1 ~ '28.12.31"),
), ids=("two digits of each year", "two digits after an apostrophe", "an end in the start's year",
        "an end in the start's year with spaces", "a total period of two digits"))
def test_a_period_may_write_two_digits_of_the_year_and_its_end_in_the_starts_year(attribute, value, quote):
    assert kept(attribute, value, quote) == value


@pytest.mark.parametrize(("attribute", "value", "quote", "stated"), (
    ("researcher", {"name": "이나래", "org": "가온소프트", "role": "참여", "rate": 50, "start": None, "end": None},
     "2 이나래 참여연구원 50", {"org": None}),
    ("researcher", {"name": "이나래", "org": "", "role": "참여", "rate": 50, "start": None, "end": None},
     "2 이나래 참여연구원 50", {"org": None}),
    ("researcher", {"name": "이나래", "org": None, "role": "참여", "rate": 50, "start": "", "end": ""},
     "2 이나래 참여연구원 50", {"start": None, "end": None}),
    ("researcher", {"name": "이나래", "org": None, "role": "참여", "rate": 50, "start": "2026-04-01", "end": None},
     "2 이나래 참여연구원 2026.04.01~ 50", {"start": None}),
    ("researcher", {"name": "이나래", "org": None, "role": "참여", "rate": "", "start": None, "end": None},
     "2 이나래 참여연구원 50", {"rate": None}),
    ("annual_budget", {"year": 1, **FIRST_YEAR, "amount": 500_000}, "1차년도 사업비 500,000원", {"start": None, "end": None}),
    ("document", {"kind": "agreement_plan", "date": "2026-09-01"}, "협약 사업계획서 2026. 9. 가온소프트", {"date": None}),
    ("document", {"kind": "agreement_plan", "date": ""}, "협약 사업계획서 가온소프트", {"date": None}),
    ("document", {"kind": "change_approval", "date": "2026-07-15"}, SUBMITTED, {"kind": "other"}),
    ("document", {"kind": "proposal", "date": None}, "가온소프트 내부 단가는 공개하지 않는다.", {"kind": "other"}),
), ids=("an organization the row does not write", "an empty organization", "an empty period", "a period with one end",
        "an empty rate", "a year's period the row does not write", "a date without its day", "an empty date",
        "a kind the quote does not name", "a kind without its word"))
def test_an_optional_field_its_quote_does_not_state_is_dropped_and_the_claim_kept(attribute, value, quote, stated):
    assert kept(attribute, value, quote) == value | stated


@pytest.mark.parametrize("claimed", (30, 0.3))
def test_a_rate_written_as_a_fraction_is_kept_as_its_percentage(claimed):
    value = PERSON | {"rate": claimed, "start": None, "end": None}
    assert kept("researcher", value, "1 김가온 가온소프트 연구책임자 0.30") == value | {"rate": 30}


@pytest.mark.parametrize("quote", (
    "총 연구개발기간: 2026.04.01 ~ 2028.12.31 (1차년도: 2026.04.01 ~ 2026.12.31)",
    "총 과제기간: 2026.04.01 ~ 2028.12.31 (1차년도: 2026.04.01 ~ 2026.12.31)",
    "총 사업 수행기간: 2026.04.01 ~ 2028.12.31 (1차년도: 2026.04.01 ~ 2026.12.31)",
    "전체 연구개발기간은 2026.04.01 ~ 2028.12.31이며 2년차부터 확대한다.",
    "연구개발기간: 2026.04.01 ~ 2028.12.31 (연차별 협약 체결)",
    "연구개발기간: 2026.04.01 ~ 2028.12.31 (연차평가는 매년 11월)",
    "연구개발기간: 2026.04.01 ~ 2028.12.31, 연차 평가 후 계속 지원",
    "연구개발기간: 2026.04.01 ~ 2028.12.31 (연차보고서 매년 제출)",
    "연구개발기간: 2026.04.01 ~ 2028.12.31 (연차점검 결과에 따라 조정)",
    "연구개발기간: 2026.04.01 ~ 2028.12.31, 연차 실적 점검 후 계속 지원",
))
def test_a_total_period_is_kept_beside_a_years_after_any_total_period_phrase_or_beside_연차별_연차평가_or_연차보고(quote):
    assert kept("total_period", WHOLE, quote) == WHOLE


@pytest.mark.parametrize("quote", ("2026년도(1차) 연구개발기간: 2026.04.01 ~ 2026.12.31",
                                   "1차(2026) 연구개발기간: 2026.04.01 ~ 2026.12.31",
                                   "2026(1차) 연구개발기간: 2026.04.01 ~ 2026.12.31"))
def test_a_period_labelled_by_a_calendar_year_and_its_연차_is_one_years(quote):
    assert kept("total_period", FIRST_YEAR, quote) is None


@pytest.mark.parametrize("role", ("참여", "협력"))
def test_a_participating_or_cooperating_organization_keeps_its_role(role):
    value = {"name": "가온소프트", "role": role}
    assert kept("participant_org", value, f"{role}기관: 가온소프트") == value


@pytest.mark.parametrize(("quote", "value", "stated"), (
    ("총사업비(백만원) 1500.5", 1_500_500_000, 1_500_500_000),
    ("총사업비(백만원) 1999.5", 1_999_500_000, None),
), ids=("a number before any year", "a number that reads as a year and month"))
def test_a_decimal_amount_is_no_year_and_month_before_1900(quote, value, stated):
    assert kept("total_budget", value, quote) == stated


@pytest.mark.parametrize(("source_type", "quote", "claimed", "date"), (
    ("slack", "중간보고서는 6.30까지 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 6. 30.(화)까지 제출해 주세요.", "2026-06-30", "2027-06-30"),
    ("slack", "중간보고서는 6월말까지 제출해 주세요.", "2026-06-30", "2027-06-30"),
    ("slack", "중간보고서는 2월 말까지 제출해 주세요.", "2028-02-29", "2027-02-28"),
    ("docs", "중간보고서는 2027년 6월말까지 제출한다.", "2027-06-30", "2027-06-30"),
    ("docs", "중간보고서는 2028. 2월 말까지 제출한다.", "2028-02-29", "2028-02-29"),
    ("docs", "중간보고서는 6월말까지 제출한다.", "2027-06-30", None),
    ("slack", "중간보고서는 6월말까지 제출해 주세요.", "2027-06-29", None),
    ("slack", "중간보고서는 6월 말씀드린 대로 제출해 주세요.", "2027-06-30", None),
    ("slack", "중간보고서 점수는 6.30 이상이어야 합니다.", "2027-06-30", None),
    ("slack", "중간보고서는 12월 말고 1월에 제출해 주세요.", "2026-12-31", None),
    ("slack", "중간보고서는 12월 말고는 받지 않습니다.", "2026-12-31", None),
    ("slack", "중간보고서는 12월 말곤 안 됩니다.", "2026-12-31", None),
    ("slack", "중간보고서는 12월 말고, 1월에 제출해 주세요.", "2026-12-31", None),
    ("slack", "중간보고서는 12월 말고. 1월에 제출해 주세요.", "2026-12-31", None),
    ("slack", "중간보고서는 12월 말고요, 1월에 제출해 주세요.", "2026-12-31", None),
    ("slack", "중간보고서는 12월 말고도 1월에 제출해도 됩니다.", "2026-12-31", None),
    ("slack", "중간보고서는 12월 말구 1월에 제출해 주세요.", "2026-12-31", None),
    ("slack", "중간보고서 일정은 6월 말한 대로 변동 없습니다.", "2027-06-30", None),
    ("slack", "중간보고서 일정은 6월 말했듯이 변동 없습니다.", "2027-06-30", None),
    ("slack", "중간보고서는 6월 말레이시아 출장 뒤에 제출해 주세요.", "2027-06-30", None),
    ("slack", "중간보고서는 12월 말뭉치 구축 결과와 함께 제출해 주세요.", "2026-12-31", None),
    ("slack", "중간보고서는 6월말고지 예정입니다.", "2027-06-30", None),
    ("slack", "중간보고서는 6월 말경에 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 6월말일 기준으로 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서 제출기한은 6월 말, 늦어도 7월 초입니다.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 2026년 6월 1일~6월말까지 제출해 주세요.", "2026-06-30", "2026-06-30"),
    ("slack", "중간보고서 제출 기간은 2026년 1~6월말까지입니다.", "2026-06-30", "2026-06-30"),
    ("slack", "중간보고서 제출 기간은 2026년 1~6월말까지입니다.", "2027-06-30", None),
    ("slack", "중간보고서는 2026년 실적을 6월 30일까지 제출해 주세요.", "2027-06-30", None),
    ("slack", "중간보고서는 v1.2까지 반영해서 제출해 주세요.", "2027-01-02", None),
    ("slack", "중간보고서는 버전 2.10까지 반영해서 제출해 주세요.", "2027-02-10", None),
    ("docs", "중간보고서는 6.30까지 제출한다.", "2027-06-30", None),
), ids=("a month and day after a period", "with spaces and a weekday", "a month's end", "February's end",
        "a month's end with its year", "a leap February's end with its year", "a document's month end needs its year",
        "a day before the month's end", "말씀 is no end", "a decimal without 까지", "말고 is no end", "말고는 is no end",
        "말곤 is no end", "말고 before a comma is no end", "말고 before a period is no end", "말고요 is no end",
        "말고도 is no end", "말구 is no end", "말한 is no end", "말했듯이 is no end", "말레이시아 is no end", "말뭉치 is no end",
        "a month end joined to 고지 is dropped", "a month end before 경", "a month end before 일", "a month end before a comma",
        "a month end in a period whose start writes the year", "a month end in a range after the year",
        "a month end whose year the quote contradicts", "a month and day whose year the quote contradicts",
        "a version after v", "a version after 버전", "a document's month and day needs its year"))
def test_a_deadline_written_as_a_dotted_month_and_day_or_a_months_end_is_read(source_type, quote, claimed, date):
    assert deadline(source_type, quote, claimed, "2026-07-10T09:00:00+09:00") == date


@pytest.mark.parametrize(("source_type", "quote", "claimed", "date"), (
    ("slack", "중간보고서는 27년 6월말까지 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 '27.6월말까지 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 2027년도 6월말까지 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 2027년 상반기(6월말)까지 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 27년 6월 30일까지 제출해 주세요.", "2027-06-30", "2027-06-30"),
    ("slack", "중간보고서는 27년 6월말까지 제출해 주세요.", "2026-06-30", None),
    ("slack", "중간보고서는 2027년 상반기(6월말)까지 제출해 주세요.", "2026-06-30", None),
    ("docs", "중간보고서는 27년 6월말까지 제출한다.", "2027-06-30", "2027-06-30"),
    ("docs", "중간보고서는 '27.6월말까지 제출한다.", "2027-06-30", "2027-06-30"),
    ("docs", "중간보고서는 2027년도 6월말까지 제출한다.", "2027-06-30", "2027-06-30"),
    ("docs", "중간보고서는 2027년 상반기(6월말)까지 제출한다.", "2027-06-30", None),
), ids=("a two-digit year with 년", "an apostrophe year", "a year with 년도", "a year before the half", "a two-digit year's day",
        "a message's reply a year before its two-digit year", "a message's reply a year before the half's year",
        "a document's two-digit year", "a document's apostrophe year", "a document's year with 년도",
        "a document's month end apart from its year"))
def test_a_months_end_keeps_only_the_year_its_quote_writes(source_type, quote, claimed, date):
    assert deadline(source_type, quote, claimed, "2025-11-10T09:00:00+09:00") == date


def test_a_clause_without_its_year_takes_the_year_the_quote_writes():
    quote = "2028년 사업 일정, 중간보고서 제출기한은 6월 30일"
    assert deadline("slack", quote, "2028-06-30", "2026-07-10T09:00:00+09:00") == "2028-06-30"


def deadline(source_type, quote, claimed, written):
    corpus = SimpleNamespace(people={}, chunks={"chunk": {"text": f"{FORMAL} {quote}"}}, records={
        "source": {"source_type": source_type, "occurred_at": written, "updated_at": None}})
    row = {"chunk": 1, "project": FORMAL, "attribute": "deadline", "value": {"date": claimed, "what": "중간보고서"}, "quote": quote}
    claim = claims.checked(row, "source", {1: "chunk"}, corpus, {claims.key(FORMAL): FORMAL})
    return claim and claim.value["date"]


def test_a_line_separator_inside_a_quote_leaves_the_reply_readable(tmp_path, profile):
    quote = f"{FORMAL} (이하 {SHORT})은 가온소프트가 주관한다."
    document = DOCUMENT | {"text": quote}
    models, _ = chat(stating((FORMAL, "formal_name", FORMAL, quote),
                             (FORMAL, "participant_org", {"name": "가온소프트", "role": "주관"}, quote)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    assert listed(root, models, profile)["unreadable_sources"] == 0
    assert about(root, models, profile)["formal_name"] == shown(document, value=FORMAL, quote=flat(quote))


def test_a_researcher_the_later_document_lists_otherwise_or_not_at_all_is_a_conflict(tmp_path, profile):
    proposed, left, agreed = "1\t김가온\t가온소프트\t연구책임자\t40", "2\t이나래\t가온소프트\t참여연구원\t50", "1\t김가온\t연구책임자\t30"
    proposal = DOCUMENT | {"text": f"{FORMAL} 사업 제안서\n{SUBMITTED}\n{proposed}\n{left}"}
    plan = other_document(f"{NAMED}\n{FORMAL} 협약 사업계획서\n{WRITTEN}\n투입인력\n{agreed}")
    lead = {"name": "김가온", "role": "책임", "start": None, "end": None}
    member = {"name": "이나래", "org": "가온소프트", "role": "참여", "rate": 50, "start": None, "end": None}
    models, _ = chat(stating(FUNDED, (FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, SUBMITTED),
                             (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                             (FORMAL, "researcher", lead | {"org": "가온소프트", "rate": 40}, proposed),
                             (FORMAL, "researcher", member, left), (FORMAL, "researcher", lead | {"org": None, "rate": 30}, agreed)))
    root, built = build(tmp_path, "generation", [proposal, plan], models, profile)
    project = about(root, models, profile)
    assert built["claims_dropped"] == 0
    assert project["researchers"] == [shown(plan, **lead, org=None, rate=30, quote=flat(agreed))]
    assert project["conflicts"] == [shown(proposal, attribute="researcher", **lead, org="가온소프트", rate=40, quote=flat(proposed)),
                                    shown(proposal, attribute="researcher", **member, quote=flat(left))]


def test_a_deadline_a_thread_words_otherwise_is_a_conflict_with_the_documents(tmp_path, profile):
    due, said = "최종보고서 제출 기한: 2027.07.15", "최종보고서는 2027년 6월 30일까지 내기로 했습니다."
    document, thread = DOCUMENT | {"text": f"{NAMED} {due}"}, THREAD | {"text": f"{SHORT} {said}"}
    models, _ = chat(stating(*JOINED_CLAIMS, (FORMAL, "deadline", {"date": "2027-07-15", "what": "최종보고서 제출"}, due),
                             (SHORT, "deadline", {"date": "2027-06-30", "what": "최종보고서"}, said)))
    root, _ = build(tmp_path, "generation", [thread, document], models, profile)
    project = about(root, models, profile)
    assert project["deadlines"] == [shown(document, date="2027-07-15", what="최종보고서 제출", quote=due)]
    assert project["conflicts"] == [shown(thread, attribute="deadline", date="2027-06-30", what="최종보고서", quote=said)]


@pytest.mark.parametrize(("proposed", "conflicts"), ((900_000, 1), (750_000, 0)), ids=("another amount", "the same amount"))
def test_an_organization_written_주식회사_and_주_is_one_organization(tmp_path, profile, proposed, conflicts):
    before, after = f"주식회사 가온소프트 연구개발비 {proposed:,}천원", "(주)가온소프트 연구개발비 750,000천원"
    proposal = DOCUMENT | {"text": f"{FORMAL} 사업 제안서\n{SUBMITTED}\n{before}"}
    plan = other_document(f"{FORMAL} 협약 사업계획서\n{WRITTEN}\n{after}")
    models, _ = chat(stating((FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, SUBMITTED),
                             (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                             (FORMAL, "org_budget", {"name": "주식회사 가온소프트", "amount": proposed * 1000}, before),
                             (FORMAL, "org_budget", {"name": "(주)가온소프트", "amount": 750_000_000}, after)))
    root, _ = build(tmp_path, "generation", [proposal, plan], models, profile)
    project = about(root, models, profile)
    assert [row["amount"] for row in project["org_budgets"]] == [750_000_000]
    assert [row["amount"] for row in project["conflicts"]] == [proposed * 1000] * conflicts


def test_an_agreement_plan_whose_cover_writes_only_its_month_still_outranks_the_proposal(tmp_path, profile):
    cover, proposed, agreed = "협약 사업계획서 2026. 9. 가온소프트", "총사업비: 1,500,000천원", "총사업비: 1,300,000천원"
    proposal = DOCUMENT | {"text": f"{FORMAL} 사업 제안서\n{SUBMITTED}\n{proposed}"}
    plan = other_document(f"{FORMAL}\n{cover}\n{agreed}")
    models, _ = chat(stating((FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, SUBMITTED),
                             (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-09-01"}, cover),
                             (FORMAL, "total_budget", 1_500_000_000, proposed), (FORMAL, "total_budget", 1_300_000_000, agreed)))
    root, built = build(tmp_path, "generation", [proposal, plan], models, profile)
    project = about(root, models, profile)
    assert (project["total_budget"]["value"], built["claims_dropped"]) == (1_300_000_000, 0)
    assert source(plan, {"kind": "agreement_plan", "date": None, "quote": cover}) in project["sources"]


def test_a_reread_that_writes_another_spelling_of_a_value_keeps_its_key(tmp_path, monkeypatch, capsys):
    titled, gaon, narae = f"사업명: 「{FORMAL}」", "(주)가온소프트 연구개발비 750,000천원", "나래랩 연구개발비 750,000천원"
    plan = DOCUMENT | {"text": f"{titled}\n{gaon}\n{narae}"}
    spellings = [(f"「{FORMAL}」", "(주)가온소프트"), (FORMAL, "가온소프트")]

    def claim(prompt, system):
        title, company = spellings[0]
        return answered(stating((FORMAL, "formal_name", title, titled), (FORMAL, "org_budget", {"name": company, "amount": 750_000_000}, gaon),
                                (FORMAL, "org_budget", {"name": "나래랩", "amount": 750_000_000}, narae))(prompt, system))

    run = served(tmp_path, monkeypatch, capsys, claim)
    batch, read = {"revision": "a" * 64, "build": "build-1", "records": [plan]}, []
    for number in (1, 2):
        if number == 2:
            batch.update(after(tmp_path, 1))
            sample = json.loads(run("build-batch", "sample", batch))
            batch["accept_canary"] = sample["claims_canary"]["reading"]
        run("build-batch", f"generation-{number}", batch)
        read.append(json.loads(run("projects", f"generation-{number}", {}))["projects"][0])
        monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
        spellings.pop(0)
    assert [(project["formal_name"]["value"], project["org_budgets"][0]["name"]) for project in read] == [
        (f"「{FORMAL}」", "(주)가온소프트"), (FORMAL, "가온소프트")]
    first, second = ([project["formal_name"]["key"], *(row["key"] for row in project["org_budgets"])] for project in read)
    assert first == second
    assert first[1] != first[2]


def test_a_value_and_a_conflict_list_every_source_that_states_them(tmp_path, monkeypatch, capsys):
    agreed_org, proposed_org = "(주)가온소프트 연구개발비 750,000천원", "주식회사 가온소프트 연구개발비 750,000천원"
    agreed, cover, proposed, said = "총사업비: 1,300,000천원", "총사업비 15억원 규모의 제안", "총사업비: 1,500,000천원", "총사업비는 15억원으로 잡았습니다."
    plan = other_document(f"{FORMAL} 협약 사업계획서\n{WRITTEN}\n{agreed_org}\n{agreed}")
    proposal = DOCUMENT | {"text": f"{NAMED}\n{SUBMITTED}\n{proposed_org}\n{cover}\n{proposed}"}
    thread = THREAD | {"text": f"{SHORT} {said}"}
    reply = stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                    (FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, SUBMITTED),
                    (FORMAL, "org_budget", {"name": "(주)가온소프트", "amount": 750_000_000}, agreed_org),
                    (FORMAL, "org_budget", {"name": "주식회사 가온소프트", "amount": 750_000_000}, proposed_org),
                    (FORMAL, "total_budget", 1_300_000_000, agreed), (FORMAL, "total_budget", 1_500_000_000, cover),
                    (FORMAL, "total_budget", 1_500_000_000, proposed), (SHORT, "total_budget", 1_500_000_000, said))
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(reply(prompt, system)))
    run("build-batch", "generation", {"revision": "a" * 64, "build": "build-1", "records": [thread, proposal, plan]})
    [project] = json.loads(run("projects", "generation", {}))["projects"]
    assert [(row["attribute"], row["value"], row["quote"], row["url"], row["urls"]) for row in project["conflicts"]] == [
        ("total_budget", 1_500_000_000, cover, proposal["url"], [proposal["url"], thread["url"]])]
    assert project["conflicts"][0]["key"] != project["total_budget"]["key"]
    assert project["total_budget"]["urls"] == [plan["url"]]
    assert [(row["name"], row["urls"]) for row in project["org_budgets"]] == [("(주)가온소프트", [plan["url"], proposal["url"]])]


def test_records_split_from_one_body_that_state_one_other_value_give_one_conflict(tmp_path, monkeypatch, capsys):
    agreed, said, again = "총사업비: 1,300,000천원", "총사업비는 15억원으로 잡았습니다.", "다시 말하지만 총사업비는 15억원입니다."
    plan = other_document(f"{NAMED}\n{FORMAL} 협약 사업계획서\n{WRITTEN}\n{agreed}")
    first, second = THREAD | {"text": f"{SHORT} {said}"}, THREAD | {"source_id": "meeting-2", "text": f"{SHORT} {again}"}
    reply = stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                    (FORMAL, "total_budget", 1_300_000_000, agreed), (SHORT, "total_budget", 1_500_000_000, said),
                    (SHORT, "total_budget", 1_500_000_000, again))
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(reply(prompt, system)))
    run("build-batch", "generation", {"revision": "a" * 64, "build": "build-1", "records": [first, second, plan]})
    [project] = json.loads(run("projects", "generation", {}))["projects"]
    assert project["total_budget"]["value"] == 1_300_000_000
    assert [(row["attribute"], row["value"], row["urls"]) for row in project["conflicts"]] == [
        ("total_budget", 1_500_000_000, [THREAD["url"]])]


def test_sources_stating_one_superseded_value_give_one_conflict_listing_them_all(tmp_path, monkeypatch, capsys):
    agreed, said = "총사업비: 1,300,000천원", "총사업비는 15억원으로 잡았습니다."
    plan = other_document(f"{NAMED}\n{FORMAL} 협약 사업계획서\n{WRITTEN}\n{agreed}")
    threads = [THREAD | {"source_id": f"slack:thread-{number}", "url": f"https://example.slack.com/archives/C123/p{1000 + number}",
                         "updated_at": f"2026-10-0{number + 1}T09:00:00+09:00", "text": f"{SHORT} 회의 {number}번째 메모. {said}"}
               for number in range(4)]
    reply = stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                    (FORMAL, "total_budget", 1_300_000_000, agreed), (SHORT, "total_budget", 1_500_000_000, said))
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(reply(prompt, system)))
    run("build-batch", "generation", {"revision": "a" * 64, "build": "build-1", "records": [*threads, plan]})
    [project] = json.loads(run("projects", "generation", {}))["projects"]
    newest = threads[::-1]
    assert [(row["attribute"], row["value"], row["url"], row["urls"]) for row in project["conflicts"]] == [
        ("total_budget", 1_500_000_000, newest[0]["url"], [thread["url"] for thread in newest])]


def test_a_researcher_row_filled_from_two_claims_lists_every_source_whose_claims_fill_to_it(tmp_path, monkeypatch, capsys):
    summary, full = "연구책임자 홍가온 참여율 30", "1\t홍가온\t한빛대학교 산학협력단\t교수\t연구책임자"
    unstated_period = {"start": None, "end": None}
    briefly = {"name": "홍가온", "org": None, "role": "책임", "rate": 30} | unstated_period
    listed_person = {"name": "홍가온", "org": "한빛대학교 산학협력단", "role": "책임", "rate": None} | unstated_period
    body = f"요약\n{summary}\n참여연구원\n{full}"
    proposal = DOCUMENT | {"text": f"{NAMED}\n{SUBMITTED}\n{body}"}
    plan = other_document(f"{NAMED}\n{FORMAL} 협약 사업계획서\n{WRITTEN}\n{body}")
    reply = stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "proposal", "date": "2026-07-15"}, SUBMITTED),
                    (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                    (FORMAL, "researcher", briefly, summary), (FORMAL, "researcher", listed_person, full))
    run = served(tmp_path, monkeypatch, capsys, lambda prompt, system: answered(reply(prompt, system)))
    run("build-batch", "generation", {"revision": "a" * 64, "build": "build-1", "records": [proposal, plan]})
    [project] = json.loads(run("projects", "generation", {}))["projects"]
    filled = listed_person | {"rate": 30}
    assert [(row["key"], row["url"], row["urls"]) for row in project["researchers"]] == [
        (claims.value_key(filled), plan["url"], [plan["url"], proposal["url"]])]
    assert project["conflicts"] == []


def test_two_values_share_a_key_exactly_when_the_engine_compares_them_as_one():
    people = [{"name": name, "org": org, "role": role, "rate": rate, "start": start, "end": end}
              for name in ("홍가온", "홍 가온") for org in (None, "한빛대학교 산학협력단", "한빛대학교산학협력단", "(주)한빛")
              for role in ("책임", "참여") for rate in (None, 30, 30.0, 30.5) for start, end in ((None, None), ("2026-04", None))]
    values = [*people, "가온소프트", "(주)가온소프트", "가온 소프트", "나래랩", 1_500_000_000, 1_500_000_000.0, 1_300_000_000,
              30, 30.0, 30.5, 0, 0.0, -0.0, "2026-06-01", "2026-06-02", {"start": "2026-04", "end": "2028-12"},
              {"end": "2028-12", "start": "2026-04"}, {"start": None, "end": "2028-12"},
              {"name": "(주)가온소프트", "amount": 750_000_000}, {"name": "가온소프트", "amount": 750_000_000.0},
              {"name": "나래랩", "amount": 750_000_000}, {"year": 1, "amount": 500_000_000, "start": "2026-04", "end": "2026-12"},
              {"year": 1.0, "amount": 500_000_000, "start": "2026-04", "end": "2026-12"},
              {"date": "2027-06-30", "what": "중간보고"}, {"date": "2027-06-30", "what": "중간 보고"},
              {"kind": "proposal", "date": "2026-07-15"}, {"kind": "proposal", "date": None},
              {"kind": "agreement_plan", "date": "2026-07-15"}]
    for first in values:
        for second in values:
            assert (claims.same(first) == claims.same(second)) == (claims.value_key(first) == claims.value_key(second)), (
                first, second)


def test_one_sources_row_of_a_researcher_without_an_organization_joins_the_one_row_of_that_name_with_one(tmp_path, profile):
    summary = ("연구책임자 홍가온 참여율 30", "참여연구원 정나래 참여율 40", "참여연구원 박다솜 참여율 20")
    full = ("1\t홍가온\t한빛대학교 산학협력단\t교수\t연구책임자", "2\t정나래\t가온소프트\t선임연구원\t참여연구원\t50",
            "3\t박다솜\t가온소프트\t연구원\t참여연구원\t10", "4\t박다솜\t나래랩\t연구원\t참여연구원\t10")
    document = DOCUMENT | {"text": "\n".join([NAMED, "요약", *summary, "참여연구원", *full])}
    unstated_period = {"start": None, "end": None}
    briefly = [{"name": "홍가온", "org": None, "role": "책임", "rate": 30}, {"name": "정나래", "org": None, "role": "참여", "rate": 40},
               {"name": "박다솜", "org": None, "role": "참여", "rate": 20}]
    listed_people = [{"name": "홍가온", "org": "한빛대학교 산학협력단", "role": "책임", "rate": None},
                     {"name": "정나래", "org": "가온소프트", "role": "참여", "rate": 50},
                     {"name": "박다솜", "org": "가온소프트", "role": "참여", "rate": 10},
                     {"name": "박다솜", "org": "나래랩", "role": "참여", "rate": 10}]
    models, _ = chat(stating(FUNDED, *((FORMAL, "researcher", person | unstated_period, row)
                                       for person, row in zip(briefly + listed_people, summary + full))))
    root, built = build(tmp_path, "generation", [document], models, profile)
    project = about(root, models, profile)
    assert built["claims_dropped"] == 0
    assert project["researchers"] == [
        shown(document, **listed_people[0] | {"rate": 30}, **unstated_period, quote=f"{flat(full[0])}\n{summary[0]}"),
        *(shown(document, **person, **unstated_period, quote=flat(row)) for person, row in zip(listed_people[1:], full[1:]))]
    assert project["conflicts"] == [shown(document, attribute="researcher", **person, **unstated_period, quote=row)
                                    for person, row in zip(briefly[1:], summary[1:])]


GROSS, EQUIPMENT, ROW = "총괄 예산표 (단위: 천원)\n기관 정부출연금\n누리랩 300,000", "기관별 장비 예산 (단위: 백만원)\n기관 장비비", "가온소프트 900 900"


@pytest.mark.parametrize(("texts", "chunk", "amount", "unit_quote", "stated"), (
    ([f"{FORMAL} {GROSS}", f"{EQUIPMENT}\n{ROW}"], 2, 900_000_000, "(단위: 백만원)", 900_000_000),
    ([f"{FORMAL} {GROSS}", f"{EQUIPMENT}\n{ROW}"], 2, 900_000, "(단위: 천원)", None),
    ([f"{FORMAL} {GROSS}\n{EQUIPMENT}\n{ROW}"], 1, 900_000, "(단위: 천원)", None),
    ([f"{FORMAL} {EQUIPMENT}\n{ROW}", "기타 경비 금액(원) 내역"], 1, 900, "금액(원)", None),
    ([f"{FORMAL} {ROW}", f"{GROSS}"], 1, 900_000, "(단위: 천원)", None),
), ids=("its own table's header", "another table's header in an earlier chunk", "another table's header earlier in its chunk",
        "a 원 header later in the window", "a header only after it"))
def test_a_number_takes_the_unit_stated_nearest_before_it_and_a_unit_quote_stating_another_is_dropped(
        texts, chunk, amount, unit_quote, stated):
    value = {"name": "가온소프트", "amount": amount}
    assert kept_in(texts, "org_budget", value, ROW, unit_quote, chunk) == (stated and value)


@pytest.mark.parametrize(("quote", "claimed", "stored"), (
    ("1 김가온 가온소프트 연구책임자 0.30", 0.3, 30),
    ("김가온 가온소프트 연구책임자 참여율(%) 1.0", 1, 1),
    ("김가온 가온소프트 연구책임자 참여율(%) 0.5", 0.5, 0.5),
    ("김가온 가온소프트 연구책임자 참여율(%) 0.5", 50, None),
), ids=("a fraction", "1.0 in a % column", "0.5 in a % column", "a % column's 0.5 is not 50"))
def test_a_decimal_is_a_fraction_only_when_its_quote_writes_no_percent_sign(quote, claimed, stored):
    value = PERSON | {"rate": claimed, "start": None, "end": None}
    assert kept("researcher", value, quote) == (stored and value | {"rate": stored})


@pytest.mark.parametrize("reverse", (False, True), ids=("in order", "reversed"))
def test_one_sources_yearly_rows_without_an_organization_give_one_row_each_with_the_organization(tmp_path, profile, reverse):
    listed_row = "김가온 가온소프트 참여연구원 30"
    yearly = ("1차년도 김가온 참여연구원 30 2026.04.01~2026.12.31", "2차년도 김가온 참여연구원 30 2027.01.01~2027.12.31")
    periods = (FIRST_YEAR, {"start": "2027-01-01", "end": "2027-12-31"})
    person = {"name": "김가온", "role": "참여", "rate": 30}
    document = DOCUMENT | {"text": "\n".join([NAMED, listed_row, *yearly])}
    stated = [(FORMAL, "researcher", person | {"org": None} | period, row) for period, row in zip(periods, yearly)]
    models, _ = chat(stating(FUNDED, (FORMAL, "researcher", person | {"org": "가온소프트", "start": None, "end": None}, listed_row),
                             *(stated[::-1] if reverse else stated)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    project = about(root, models, profile)
    assert project["researchers"] == [shown(document, **person, org="가온소프트", **period, quote=f"{listed_row}\n{row}")
                                      for period, row in zip(periods, yearly)]
    assert project["conflicts"] == []


def test_two_change_approvals_dated_on_another_line_than_their_kind_rank_by_date(tmp_path, profile):
    title = f"{FORMAL} 사업계획 변경 승인"
    later_title, later_date, earlier_title, earlier_date = f"{title} (2차)", "승인일: 2026년 11월 1일", f"{title} (1차)", "승인일: 2026년 9월 1일"
    later = DOCUMENT | {"text": f"{later_title}\n{later_date}\n총사업비: 1,300,000천원", "updated_at": "2026-11-02T00:00:00+00:00"}
    earlier = other_document(f"{earlier_title}\n{earlier_date}\n총사업비: 1,400,000천원", updated_at="2026-12-05T00:00:00+00:00")
    models, _ = chat(stating(
        (FORMAL, "document", {"kind": "change_approval", "date": "2026-11-01"}, later_date),
        (FORMAL, "document", {"kind": "change_approval", "date": None}, later_title),
        (FORMAL, "document", {"kind": "change_approval", "date": None}, earlier_title),
        (FORMAL, "document", {"kind": "change_approval", "date": "2026-09-01"}, earlier_date),
        (FORMAL, "total_budget", 1_300_000_000, "총사업비: 1,300,000천원"),
        (FORMAL, "total_budget", 1_400_000_000, "총사업비: 1,400,000천원")))
    root, _ = build(tmp_path, "generation", [later, earlier], models, profile)
    project = about(root, models, profile)
    assert project["total_budget"]["value"] == 1_300_000_000
    assert source(later, {"kind": "change_approval", "date": "2026-11-01", "quote": f"{later_title}\n{later_date}"}) in project["sources"]


@pytest.mark.parametrize(("quote", "name", "stated"), (
    ("본 사업 PM: 홍가온", "홍가온", "홍가온"),
    ("사업 담당: 홍가온 매니저", "홍가온", None),
    ("담당자 홍가온(가온소프트)", "홍가온", None),
    ("이번 달부터 홍가온 님이 PM을 맡습니다.", "홍가온", "홍가온"),
    ("홍가온 프로젝트 매니저가 착수 회의를 엽니다.", "홍가온", "홍가온"),
    ("PM이 홍가온 님에서 이나래 님으로 바뀝니다.", "이나래", "이나래"),
    ("PM 홍가온 → 이나래", "이나래", "이나래"),
    ("홍가온 PM 대신 이나래가 맡습니다.", "이나래", "이나래"),
    ("이번 사업의 PM은 홍가온입니다.", "홍가온", "홍가온"),
    ("PM인 홍가온 매니저가 착수 회의를 엽니다.", "홍가온", "홍가온"),
    ("PM 홍가온에게 보고 바랍니다.", "홍가온", "홍가온"),
    ("홍가온 님이 이번 사업 PM을 맡습니다.", "홍가온", "홍가온"),
    ("본 사업 PL: 홍가온", "홍가온", "홍가온"),
    ("사업책임자 홍가온", "홍가온", "홍가온"),
    ("총괄 책임자 홍가온", "홍가온", "홍가온"),
    ("본 사업 PM: 홍가온, 나래랩 연구책임자 김가온", "김가온", "김가온"),
    ("부PM 이나래", "이나래", None),
    ("PMO 이나래", "이나래", None),
    ("본 사업 PM: 홍가온", "이나래", None),
    ("본 사업 PM: 홍가온", "가온", None),
    ("3 김가온 나래랩 참여연구원 20", "김가온", None),
    ("홍가온 님이 본 사업 담당입니다.", "홍가온", None),
    ("홍가온 님이 본 사업의 담당자입니다.", "홍가온", None),
    ("담당자님은 홍가온 님입니다.", "홍가온", None),
    ("담당자께서 홍가온 님으로 바뀌었습니다.", "홍가온", None),
    ("홍가온 님이 본 사업의 사업책임자입니다.", "홍가온", "홍가온"),
    ("총괄책임자로서 홍가온 이사가 착수 회의를 엽니다.", "홍가온", "홍가온"),
    ("홍가온 님이 본 사업의 프로젝트 매니저입니다.", "홍가온", "홍가온"),
    ("본 사업 pm은 홍가온 님입니다.", "홍가온", "홍가온"),
    ("Project Manager: 홍가온", "홍가온", "홍가온"),
    ("홍가온이 담당하는 업무를 정리했습니다.", "홍가온", None),
    ("홍가온 매니저가 회의록을 공유했습니다.", "홍가온", None),
    ("부 PM 이나래", "이나래", None),
    ("PM 2시 착수 회의에 홍가온 님이 참석합니다.", "홍가온", None),
    ("오후 3PM에 홍가온 님과 착수 회의", "홍가온", None),
    ("PM2.5 측정은 홍가온 연구원이 수행합니다.", "홍가온", None),
    ("본 사업 PM: 홍가온", "PM", None),
    ("담당자: 홍가온", "담당자", None),
    ("본 사업 PM: -", "-", None),
    ("PM은 <@U0CCC> 님입니다.", "<@U0CCC>", None),
    ("PM은 <@U0CCC> 님입니다.", "U0CCC", None),
    ("PM: 미정 (인수인계 중)", "미정", None),
    ("사업책임자: 공석", "공석", None),
    ("본 사업 PM: TBD", "TBD", None),
    ("본 사업 PM: tba", "tba", None),
    ("PL법 검토는 홍가온 님이 합니다.", "홍가온", None),
    ("PL보험 갱신은 홍가온 님이 챙깁니다.", "홍가온", None),
    ("PL 보험 갱신은 홍가온 님이 챙깁니다.", "홍가온", None),
    ("PL은 홍가온 매니저입니다.", "홍가온", "홍가온"),
    ("PL이 홍가온 님으로 바뀌었습니다.", "홍가온", "홍가온"),
    ("PM: 미정 (인수인계 중)", "미정 (인수인계 중)", None),
    ("담당자: 미정(채용 중)", "미정(채용 중)", None),
    ("사업책임자: 현재 공석", "현재 공석", None),
    ("본 사업 PM: 선임 예정", "선임 예정", None),
    ("총괄 책임자: 해당 없음", "해당 없음", None),
    ("본 사업 PM: 미지정", "미지정", None),
    ("본 사업 PM: 미배정", "미배정", None),
    ("본 사업 PM: 추후 공지", "추후 공지", None),
    ("담당자: N/A", "N/A", None),
    ("담당자: TBC", "TBC", None),
    ("(PL)보험 갱신은 홍가온 님이 챙깁니다.", "홍가온", None),
    ("PL(제조물책임)법 검토는 홍가온 님이 합니다.", "홍가온", None),
    ("제조물책임(PL)법 교육은 홍가온 님이 맡습니다.", "홍가온", None),
    ("PL법에 따른 검토는 홍가온 님이 합니다.", "홍가온", None),
    ("PL  법 검토는 홍가온 님이 합니다.", "홍가온", None),
    ("PL 법무팀 홍가온", "홍가온", "홍가온"),
    ("PL 보험개발팀 홍가온 책임", "홍가온", "홍가온"),
    ("본 사업 PL 법정훈", "법정훈", "법정훈"),
    ("PL 관련 소송 대응은 홍가온 님이 합니다.", "홍가온", "홍가온"),
    ("PM: Gaon Na", "Gaon Na", "Gaon Na"),
    ("PM 담당자: 홍가온", "담당자", None),
    ("PM 실무담당자 홍가온", "실무담당자", None),
    ("PM 문의: 홍가온", "문의", None),
    ("2026.12.10 PM: 홍가온", "홍가온", "홍가온"),
    ("12/10 PM: 홍가온", "홍가온", "홍가온"),
    ("사업부 연구책임자: 홍가온", "홍가온", "홍가온"),
    ("연구개발본부 과제책임자: 홍가온", "홍가온", "홍가온"),
    ("사업부 PM: 홍가온", "홍가온", "홍가온"),
    ("프로젝트 2 PM: 홍가온", "홍가온", "홍가온"),
), ids=("PM before the name", "담당 before the name and a title after it", "담당자 before the name", "PM after the name",
        "프로젝트 매니저 after the name", "a handover to the new PM", "a handover written with an arrow",
        "the new PM in place of the old", "PM with 은", "PM with 인", "PM, then the name with 에게", "PM with 을",
        "PL", "사업책임자", "총괄 책임자", "a role and another person, left to the model", "부PM", "PMO",
        "a name the quote does not write", "a name starting inside another word", "a researcher row", "담당 before the copula",
        "담당자 before the copula", "담당자 with an honorific", "담당자 with 께서", "사업책임자 before the copula",
        "총괄책임자 with 로서", "프로젝트 매니저 before the copula", "PM in lower case", "project manager",
        "담당 as a verb", "a title, not a role", "부 PM", "PM before a time", "PM after a digit",
        "PM before a digit", "a role word as the value", "담당자 as the value", "a value with no letter", "a raw Slack mention",
        "a Slack user id", "미정", "공석", "TBD", "tba in lower case", "PL법", "PL보험", "PL 보험", "PL with 은", "PL with 이",
        "미정 with a note", "미정 with a note in brackets", "현재 공석", "선임 예정", "해당 없음", "미지정", "미배정", "추후 공지",
        "N/A", "TBC", "(PL)보험", "PL(제조물책임)법", "제조물책임(PL)법", "PL법 with 에", "PL and 법 two spaces apart",
        "PL before 법무팀", "PL before 보험개발팀", "PL before a name starting with 법", "PL before 관련",
        "a surname that spells N/A without its slash", "담당자 after PM as the value", "실무담당자 as the value", "문의 as the value",
        "PM after a dotted date", "PM after a slashed date",
        "연구책임자 after a 사업부", "과제책임자 after a 본부", "PM after a 사업부", "PM after a project number"))
def test_a_manager_is_kept_when_the_quote_writes_the_name_and_a_role(quote, name, stated):
    assert kept("manager", {"name": name, "org": None}, quote) == ({"name": stated, "org": None} if stated else None)


@pytest.mark.parametrize(("quote", "name"), (
    ("제조물책임(PL) 담당자: 홍가온", "홍가온"),
    ("PL(제조물책임) 문의: 홍가온", "홍가온"),
    ("PL보험료 담당자: 홍가온", "홍가온"),
    ("부연구책임자: 홍가온", "홍가온"),
    ("부과제책임자: 홍가온", "홍가온"),
    ("회의 시간 2:30 PM / 문의: 홍가온", "홍가온"),
    ("PM [문의]", "[문의]"),
    ("PM (PM)", "(PM)"),
    ("PM [계약담당자] 홍가온", "[계약담당자]"),
    ("사업책임자 (PM) 홍가온", "(PM)"),
    ("PM 문의: 홍가온", "문의:"),
    ("PM: 매니저", "매니저"),
    ("PM: 홍가온 매니저", "매니저"),
    ("사업 책임자: 홍가온", "책임자"),
    ("과제 관리자: 홍가온", "관리자"),
    ("부과제책임자: 이나래", "이나래"),
    ("PM:[문의]", "[문의]"),
    ("PM:담당자님", "담당자님"),
    ("PM:(PL)", "(PL)"),
    ("PL법상 김봄", "김봄"),
    ("제조물책임(PL) 보상 심사: 홍가온", "홍가온"),
    ("부 연구책임자: 홍가온", "홍가온"),
    ("부 과제책임자: 홍가온", "홍가온"),
    ("회의 11 PM 홍가온", "홍가온"),
    ("오후 2:30 PM 홍가온", "홍가온"),
    ("PL법부터 검토한 홍가온", "홍가온"),
    ("PL보험금 문의 홍가온", "홍가온"),
    ("제조물 책임 (PL) 홍가온", "홍가온"),
    ("PL (제조물 책임) 홍가온", "홍가온"),
    ("부사업책임자: 홍가온", "홍가온"),
    ("부 사업책임자: 홍가온", "홍가온"),
    ("PL 보험료 문의 홍가온", "홍가온"),
    ("PM: 미정님", "미정님"),
    ("PL 보험료 문의: 홍가온", "홍가온"),
    ("회의 2:30:45 PM 문의 홍가온", "홍가온"),
    ("PM __담당자__", "__담당자__"),
))
def test_a_manager_requires_a_person_and_a_lead_role(quote, name):
    assert kept("manager", {"name": name, "org": None}, quote) is None


ASSIGNED, HANDED = "사업 관리자: 홍가온 매니저", "3월부터 PM은 이나래 매니저가 맡습니다."


@pytest.mark.parametrize(("written", "current", "earlier"), (
    ("2027-03-02T09:00:00+09:00", "이나래", "홍가온"),
    ("2026-05-01T09:00:00+09:00", "홍가온", "이나래"),
), ids=("a later message hands it over", "an earlier message is replaced by the plan"))
def test_the_latest_statement_of_a_manager_gives_the_value_whatever_the_kind_of_its_source(
        tmp_path, profile, written, current, earlier):
    plan = DOCUMENT | {"text": f"{NAMED}\n{WRITTEN}\n{ASSIGNED}"}
    thread = THREAD | {"text": f"{SHORT} {HANDED}", "occurred_at": written}
    models, _ = chat(stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                             (FORMAL, "manager", {"name": "홍가온", "org": None}, ASSIGNED), (SHORT, "manager", {"name": "이나래", "org": None}, HANDED)))
    root, _ = build(tmp_path, "generation", [plan, thread], models, profile)
    project = about(root, models, profile)
    quoted = {"홍가온": (plan, ASSIGNED), "이나래": (thread, HANDED)}
    assert project["manager"] == shown(quoted[current][0], name=current, org=None, quote=quoted[current][1])
    assert project["conflicts"] == [shown(quoted[earlier][0], attribute="manager", name=earlier, org=None, quote=quoted[earlier][1])]


def test_a_later_message_of_one_thread_hands_the_manager_over(tmp_path, profile):
    first, second = f"[2027-05-10T00:00:00+00:00]\n{HOSTED}\n{SHORT} PM: 홍가온\n\n", f"[2027-07-02T00:00:00+00:00]\n{HANDED}\n\n"
    spans = [{"ts": ts, "author": "가온", "person_id": None, "url": f"{THREAD['url']}{number}", "occurred_at": at, "updated_at": None,
              "start": start, "end": start + len(text)}
             for number, (ts, at, start, text) in enumerate((("1.0", "2027-05-10T00:00:00+00:00", 0, first),
                                                              ("2.0", "2027-07-02T00:00:00+00:00", len(first), second)))]
    thread = THREAD | {"text": first + second, "occurred_at": spans[0]["occurred_at"], "message_spans": spans,
                       "chunking": "slack-messages-v1"}
    models, _ = chat(stating(HOSTED_FUNDED, (SHORT, "manager", {"name": "홍가온", "org": None}, f"{SHORT} PM: 홍가온"), (SHORT, "manager", {"name": "이나래", "org": None}, HANDED)))
    root, _ = build(tmp_path, "generation", [thread], models, profile)
    project = about(root, models, profile, SHORT)
    assert project["manager"] == shown(thread, name="이나래", org=None, quote=HANDED)
    assert project["conflicts"] == [shown(thread, attribute="manager", name="홍가온", org=None, quote=f"{SHORT} PM: 홍가온")]


def test_a_quote_no_message_span_holds_ranks_by_the_time_of_its_record(tmp_path, profile):
    plan = DOCUMENT | {"text": f"{NAMED}\n{WRITTEN}\n{ASSIGNED}"}
    stamps = ("2027-03-01T00:00:00+00:00", "2027-03-02T00:00:00+00:00")
    first, second = f"[{stamps[0]}]\n{SHORT} PM 교체 안내\n\n", f"[{stamps[1]}]\n{HANDED}\n\n"
    spans = [{"ts": ts, "author": "가온", "person_id": None, "url": f"{THREAD['url']}{ts}", "occurred_at": at, "updated_at": None,
              "start": start, "end": start + len(text)}
             for ts, at, start, text in (("1.0", stamps[0], 0, first), ("2.0", stamps[1], len(first), second))]
    thread = THREAD | {"text": first + second, "occurred_at": stamps[0], "message_spans": spans, "chunking": "slack-messages-v1"}
    across = f"{SHORT} PM 교체 안내\n\n[{stamps[1]}]\n{HANDED}"
    models, _ = chat(stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                             (FORMAL, "manager", {"name": "홍가온", "org": None}, ASSIGNED), (SHORT, "manager", {"name": "이나래", "org": None}, across)))
    root, _ = build(tmp_path, "generation", [plan, thread], models, profile)
    project = about(root, models, profile)
    assert project["manager"] == shown(thread, name="이나래", org=None, quote=" ".join(across.split()))
    assert project["conflicts"] == [shown(plan, attribute="manager", name="홍가온", org=None, quote=ASSIGNED)]


def thread_of(*messages):
    text, spans = "", []
    for number, (at, body) in enumerate(messages, 1):
        block = f"[{at}]\n{body}\n\n"
        spans.append({"ts": f"{number}.0", "author": "가온", "person_id": None, "url": f"{THREAD['url']}{number}", "occurred_at": at,
                      "updated_at": None, "start": len(text), "end": len(text) + len(block)})
        text += block
    return THREAD | {"text": text, "occurred_at": messages[0][0], "message_spans": spans, "chunking": "slack-messages-v1"}


def test_a_deadline_quote_no_single_message_holds_states_no_date(tmp_path, profile):
    root_at, reply_at, due = "2026-12-28T00:00:00+00:00", "2027-01-04T00:00:00+00:00", "결과보고서는 12월 31일까지 제출해 주세요."
    thread = thread_of((root_at, f"{HOSTED}\n{SHORT} 결과보고 일정 안내"), (reply_at, due))
    models, _ = chat(stating(HOSTED_FUNDED, (SHORT, "deadline", {"date": "2027-12-31", "what": "결과보고서"},
                              f"{SHORT} 결과보고 일정 안내\n\n[{reply_at}]\n{due}")))
    root, built = build(tmp_path, "generation", [thread], models, profile)
    assert built["claims_dropped"] == 2
    assert about(root, models, profile, SHORT)["deadlines"] == []


@pytest.mark.parametrize(("messages", "stated", "current", "earlier"), (
    ((("2027-01-05T00:00:00+00:00", f"{SHORT} PM은 홍가온 님이 맡습니다."), ("2027-03-05T00:00:00+00:00", f"{SHORT} PM은 이나래 님이 맡습니다."),
      ("2027-05-05T00:00:00+00:00", f"{SHORT} PM은 홍가온 님이 맡습니다.")),
     (("홍가온", f"{SHORT} PM은 홍가온 님이 맡습니다."), ("이나래", f"{SHORT} PM은 이나래 님이 맡습니다.")), "홍가온", "이나래"),
    ((("2027-03-02T00:00:00+00:00", f"{SHORT} 착수 안내. PM은 홍가온 님이 맡습니다. 부PM은 이나래 님이 맡습니다."),
      ("2027-09-01T00:00:00+00:00", f"{SHORT} 인사 변경 안내\nPM은 이나래 님이 맡습니다.")),
     (("홍가온", "PM은 홍가온 님이 맡습니다."), ("이나래", "PM은 이나래 님이 맡습니다.")), "이나래", "홍가온"),
), ids=("handed back in the first words", "a deputy promoted in words the deputy's message holds"))
def test_a_manager_quote_several_messages_hold_counts_from_the_latest(tmp_path, profile, messages, stated, current, earlier):
    thread, quoted = thread_of((messages[0][0], f"{HOSTED}\n{messages[0][1]}"), *messages[1:]), dict(stated)
    models, _ = chat(stating(HOSTED_FUNDED, *((SHORT, "manager", {"name": name, "org": None}, quote) for name, quote in stated)))
    root, _ = build(tmp_path, "generation", [thread], models, profile)
    project = about(root, models, profile, SHORT)
    assert project["manager"] == shown(thread, name=current, org=None, quote=quoted[current])
    assert project["conflicts"] == [shown(thread, attribute="manager", name=earlier, org=None, quote=quoted[earlier])]


@pytest.mark.parametrize(("before", "after", "written"), (
    ("변경 전 사업책임자: 홍가온", "변경 후 사업책임자: 이나래", "변경 승인일: 2027.03.01"),
    ("3월 회의: 본 사업 PM은 홍가온 님", "7월 회의: PM을 이나래 님으로 변경", None),
), ids=("a change approval's old and new 사업책임자", "an undated minute's later entry"))
def test_of_two_manager_statements_at_one_time_the_later_in_the_source_gives_the_value(tmp_path, profile, before, after, written):
    document = DOCUMENT | {"text": "\n".join(filter(None, (NAMED, written, before, after)))}
    dated = ((FORMAL, "document", {"kind": "change_approval", "date": "2027-03-01"}, written),) if written else ()
    models, _ = chat(stating(*JOINED_CLAIMS, *dated, (FORMAL, "manager", {"name": "홍가온", "org": None}, before), (FORMAL, "manager", {"name": "이나래", "org": None}, after)))
    root, _ = build(tmp_path, "generation", [document], models, profile)
    project = about(root, models, profile)
    assert project["manager"] == shown(document, name="이나래", org=None, quote=after)
    assert project["conflicts"] == [shown(document, attribute="manager", name="홍가온", org=None, quote=before)]


def test_a_slack_mention_is_read_as_the_person_it_names(tmp_path, profile):
    plan, mentioned = DOCUMENT | {"text": f"{NAMED}\n{WRITTEN}\n{ASSIGNED}"}, "PM은 @이나래 님입니다."
    thread = thread_of(("2026-03-01T00:00:00+00:00", f"{SHORT} 착수 안내"), ("2027-03-02T00:00:00+00:00", "PM은 <@U0BBB> 님입니다."))
    models, _ = chat(stating(*JOINED_CLAIMS, (FORMAL, "document", {"kind": "agreement_plan", "date": "2026-06-01"}, WRITTEN),
                             (FORMAL, "manager", {"name": "홍가온", "org": None}, ASSIGNED), (SHORT, "manager", {"name": "이나래", "org": None}, mentioned)))
    root, _ = build(tmp_path, "generation", [plan, thread], models, profile, people={"U0BBB": {"name": "이나래", "aliases": []}})
    project = about(root, models, profile)
    assert project["manager"] == shown(thread, name="이나래", org=None, quote=mentioned)
    assert project["conflicts"] == [shown(plan, attribute="manager", name="홍가온", org=None, quote=ASSIGNED)]


SCANNED = "가온 하천 수휘 예측"
SCANNED_TEXT = f"{SCANNED} {ORDERED}"


def scanned_document(start=0, end=len(SCANNED_TEXT), provider="notion", text=SCANNED_TEXT, title="스캔한 공문"):
    return workspace_document(provider) | {"title": title, "text": text, "ocr_spans": [{"start": start, "end": end or len(text)}]}


def scanned_listed(tmp_path, profile, records, joined=None, names=(SCANNED,)):
    models, _ = chat(stating(*JOINED_CLAIMS, (SCANNED, "client", "미래기술진흥원", ORDERED)),
                     entities=(*PROJECTS, *((name, name, "Project") for name in names)))
    root, _ = build(tmp_path, "generation", records, models, profile)
    return sorted(project["names"] for project in listed(root, models, profile, joined=joined)["projects"])


@pytest.mark.parametrize("ocr", (True, False), ids=("read by OCR", "typed"))
def test_a_project_named_only_in_text_ocr_read_and_joined_to_no_other_is_not_listed(tmp_path, profile, ocr):
    record = scanned_document() if ocr else {key: value for key, value in scanned_document().items() if key != "ocr_spans"}
    assert scanned_listed(tmp_path, profile, [record]) == ([] if ocr else [[SCANNED]])


def test_a_group_left_out_as_only_ocr_read_is_reported_with_its_sources_and_listed_once_a_person_lists_a_name_of_it(tmp_path, profile):
    record = scanned_document()
    models, _ = chat(stating(*JOINED_CLAIMS, (SCANNED, "client", "미래기술진흥원", ORDERED)),
                     entities=(*PROJECTS, (SCANNED, SCANNED, "Project")))
    root, _ = build(tmp_path, "generation", [record], models, profile)
    with patch.object(graph, "ConfiguredModels", models):
        left = graph.projects(root, {"exclude": []}, profile=profile, workspace_sources=True)
        chosen = graph.projects(root, {"exclude": [], "listed": [SCANNED, "그래프에 없는 이름"]}, profile=profile,
                                workspace_sources=True)
    assert (left["projects"], left["ocr_only"]) == ([], [{"names": [SCANNED], "sources": [{"url": record["url"], "title": record["title"]}]}])
    assert ([project["names"] for project in chosen["projects"]], chosen["ocr_only"]) == ([[SCANNED]], [])


@pytest.mark.parametrize("listed", ("가온", ["가온", 3], ["가"] * 1001, ["가" * 1001]), ids=("not a list", "not a name", "too many", "too long"))
def test_a_listed_value_other_than_a_list_of_names_is_refused(tmp_path, listed):
    with pytest.raises(graph.context.InvalidQuery, match="listed"):
        graph.projects(tmp_path, {"exclude": [], "listed": listed}, workspace_sources=True)


def test_a_project_named_in_text_ocr_read_that_joins_a_project_named_elsewhere_is_listed_under_the_joined_row(tmp_path, profile):
    assert scanned_listed(tmp_path, profile, [DOCUMENT, scanned_document()], joined=[[FORMAL, SCANNED]]) == [
        [FORMAL, SCANNED, SHORT]]


def test_a_project_whose_chunk_holds_text_ocr_did_not_read_is_listed(tmp_path, profile):
    assert scanned_listed(tmp_path, profile, [scanned_document(end=len(SCANNED))]) == [[SCANNED]]


@pytest.mark.parametrize("spans", ([{"start": 3, "end": 2}], [{"start": 0, "end": len(SCANNED_TEXT) + 1}], [{"start": 0}],
                                   [{"start": 0, "end": 4}, {"start": 2, "end": 6}], {"start": 0, "end": 1}))
def test_ocr_spans_out_of_order_or_outside_the_text_are_refused(tmp_path, profile, spans):
    with pytest.raises(ValueError, match="OCR spans"):
        scanned_listed(tmp_path, profile, [scanned_document() | {"ocr_spans": spans}])


def test_a_project_named_in_the_typed_title_of_a_chunk_ocr_read_is_listed(tmp_path, profile):
    assert scanned_listed(tmp_path, profile, [scanned_document(title=f"{SCANNED} 공문.png")]) == [[SCANNED]]


MISREAD = "가온하천 수휘예측"


@pytest.mark.parametrize("ocr", (True, False), ids=("read by OCR", "typed"))
def test_a_group_whose_every_name_only_ocr_read_is_not_listed(tmp_path, profile, ocr):
    record = scanned_document(end=None, text=f"{SCANNED_TEXT} {MISREAD}")
    if not ocr:
        del record["ocr_spans"]
    assert scanned_listed(tmp_path, profile, [record], names=(SCANNED, MISREAD)) == ([] if ocr else [sorted([SCANNED, MISREAD])])


@pytest.mark.parametrize("ocr", (True, False), ids=("read by OCR", "typed"))
def test_a_group_of_alike_names_only_ocr_read_is_not_listed(tmp_path, profile, ocr):
    alike = f"{SCANNED} 용역"
    record = scanned_document(end=None, text=f"{SCANNED_TEXT} {alike}")
    if not ocr:
        del record["ocr_spans"]
    assert scanned_listed(tmp_path, profile, [record], names=(SCANNED, alike)) == ([] if ocr else [sorted([SCANNED, alike])])


def test_an_alike_name_only_ocr_read_joins_the_typed_names_whatever_its_client(tmp_path, profile):
    typed, scanned = ordered("하천 예측 과제", "미래기술진흥원"), ordered("하천 예측 용역", "가온시청")
    names = ("하천 예측", "하천 예측 과제", "하천 예측 용역")
    models, _ = chat(stating(typed, scanned), entities=tuple((name, name, "Project") for name in names))
    records = [DOCUMENT | {"text": f"하천 예측 착수. {typed[3]}"}, scanned_document(text=scanned[3], end=None)]
    root, _ = build(tmp_path, "generation", records, models, profile)
    assert sorted(project["names"] for project in listed(root, models, profile)["projects"]) == [list(names)]


def test_one_name_read_by_ocr_in_two_scans_is_not_listed(tmp_path, profile):
    assert scanned_listed(tmp_path, profile, [scanned_document(), scanned_document(provider="drive")]) == []


@pytest.mark.parametrize("lead", ["주관", "총괄"])
def test_own_names_mark_current_rows_and_determine_participation(tmp_path, profile, lead):
    partners = f"{lead}기관: (주)가온소프트, 공동기관: 나래소프트"
    budget, person, client = "다온소프트 사업비 1,000원", "참여연구원 홍가온 라온소프트", "발주처: 마루소프트"
    researcher = {"name": "홍가온", "org": "라온소프트", "role": "참여", "rate": None, "start": None, "end": None}
    document = DOCUMENT | {"text": f"{FORMAL} {partners} {budget} {person} {client}"}
    models, _ = chat(stating((FORMAL, "participant_org", {"name": "(주)가온소프트", "role": lead}, partners),
                             (FORMAL, "participant_org", {"name": "나래소프트", "role": "공동"}, partners),
                             (FORMAL, "org_budget", {"name": "다온소프트", "amount": 1000}, budget),
                             (FORMAL, "researcher", researcher, person), (FORMAL, "client", "마루소프트", client)))
    root, _ = build(tmp_path, "generation", [document], models, profile)

    def participation(*names):
        with patch.object(graph, "ConfiguredModels", models):
            [project] = graph.projects(root, {"own_names": list(names)}, profile=profile, workspace_sources=True)["projects"]
        rows = [*project["participant_orgs"], *project["org_budgets"], *project["researchers"], project["client"]]
        return project["participation"], [row["own"] for row in rows]

    assert participation("가온소프트") == ("lead", [True, False, False, False, False])
    assert participation("나래소프트") == ("partner", [False, True, False, False, False])
    assert participation("다온소프트") == ("partner", [False, False, True, False, False])
    assert participation("라온소프트") == ("partner", [False, False, False, True, False])
    assert participation("마루소프트") == ("client", [False, False, False, False, True])
    assert participation("가온소프트", "다온소프트", "마루소프트")[0] == "lead"
    assert participation("나래소프트", "마루소프트")[0] == "partner"
    assert participation("바른소프트") == (None, [False] * 5)


def test_empty_own_names_mark_no_participation(tmp_path, profile):
    models, _ = chat(JOINED)
    root, _ = build(tmp_path, "generation", [DOCUMENT], models, profile)
    with patch.object(graph, "ConfiguredModels", models):
        [project] = graph.projects(root, {"own_names": []}, profile=profile, workspace_sources=True)["projects"]
    assert project["participation"] is None
    assert project["participant_orgs"][0]["own"] is False


@pytest.mark.parametrize("own_names", [None, "가온소프트", [1], ["가온소프트"] * 1001, ["가" * 1001]])
def test_projects_refuses_invalid_own_names(tmp_path, own_names):
    with pytest.raises(graph.context.InvalidQuery):
        graph.projects(tmp_path, {"own_names": own_names}, workspace_sources=True)


@pytest.mark.parametrize(("quote", "kept_manager"), (
    ("담당 팀장 | 홍가온", False), ("계약담당자 | 홍가온", False), ("실무담당자: 홍가온", False),
    ("PM: 홍가온", True), ("총괄책임자 홍가온", True), ("사업책임자:홍가온", True),
))
def test_manager_recheck_uses_stored_replies_without_a_model_call(tmp_path, profile, quote, kept_manager):
    document = DOCUMENT | {"text": f"{NAMED} {quote}"}
    models, sent = chat(stating(FUNDED, (FORMAL, "manager", {"name": "홍가온", "org": None}, quote)))
    with patch.object(claims, "CODE", "0" * 64), patch.object(claims, "ROLE", re.compile("담당|PM|책임자")):
        first, _ = build(tmp_path, "generation-1", [document], models, profile)
    assert len(sent["claims"]) == 2
    with patch.object(models, "extract", new_callable=AsyncMock) as extract, patch.object(models, "embed", new_callable=AsyncMock) as embed:
        second, rerun = build(tmp_path, "generation-2", [document], models, profile, previous=first)
        extract.assert_not_called()
        embed.assert_not_called()
    assert rerun["claims_remaining"] == 0
    assert about(second, models, profile)["manager"] == (shown(document, name="홍가온", org=None, quote=quote) if kept_manager else None)


@pytest.mark.parametrize("role", ["과제 책임자", "연구책임자", "사업 관리자", "프로젝트매니저"])
def test_manager_lead_role(role):
    assert kept("manager", {"name": "홍가온", "org": None}, f"{role}: 홍가온") == {"name": "홍가온", "org": None}


def role_projects(tmp_path, profile, name, *rows, own_names=()):
    document = DOCUMENT | {"text": "\n".join([name, *(quote for _, _, quote in rows)])}
    models, sent = chat(stating(*((name, *row) for row in rows)), entities=((name, name, "Project"),))
    root, _ = build(tmp_path, name, [document], models, profile)
    assert sent["claims"]
    with patch.object(graph, "ConfiguredModels", models):
        return graph.projects(root, {"own_names": list(own_names)}, profile=profile, workspace_sources=True)["projects"]


@pytest.mark.parametrize("path", ["check", "stage"])
def test_funding_kinds(tmp_path, profile, path):
    name = "2026 가온 실증 지원사업"
    quote = f"{name} 총 3,200억 내외"
    call = "가온 실증 과제 모집 공고"
    if path == "check":
        assert kept("kind", "programme", quote) == "programme"
        assert kept("kind", "call", call) == "call"
        for kind in ("programme", "call"):
            assert kept("kind", kind, PERIOD) is None
    else:
        [project] = role_projects(tmp_path, profile, name, ("kind", "programme", quote), ("total_budget", 320_000_000_000, quote))
        assert project["kind"]["value"] == "programme"
        [announcement] = role_projects(tmp_path, profile, call, ("kind", "call", call))
        assert announcement["kind"]["value"] == "call"


@pytest.mark.parametrize("path", ["check", "stage"])
def test_manager_affiliation(tmp_path, profile, path):
    quote = "(PM) 가온진흥원 사업기획팀 홍가온 연구원"
    pm = {"name": "홍가온", "org": "가온진흥원"}
    if path == "check":
        assert kept("manager", pm, quote) == pm
        assert kept("manager", pm, "PM: 홍가온") == pm | {"org": None}
        assert kept("manager", pm, "담당자 가온진흥원 홍가온") is None
    else:
        earlier = {"name": "이나래", "org": "나래소프트"}
        [project] = role_projects(tmp_path, profile, FORMAL, FUNDED[1:], ("manager", earlier, "PM 나래소프트 이나래"),
                                  ("manager", pm, quote), own_names=["나래소프트"])
        assert project["manager"] == shown(DOCUMENT, **pm, quote=quote)
        assert project["conflicts"] == [shown(DOCUMENT, attribute="manager", **earlier, quote="PM 나래소프트 이나래") | {"own": True}]


@pytest.mark.parametrize("path", ["check", "stage"])
def test_past_work(tmp_path, profile, path):
    row = ("client", "나래소프트", "수행 실적 | 가온 계량 구축 | 발주처 나래소프트 | 납품 완료")
    if path == "check":
        assert kept(*row) is None
    else:
        assert role_projects(tmp_path, profile, "가온 계량 구축", row) == []


@pytest.mark.parametrize("path", ["check", "stage"])
def test_due_dates(tmp_path, profile, path):
    rows = [("deadline", {"what": what, "date": "2027-03-31"}, f"{what}: 2027-03-31")
            for what in ("설문 회신일", "시상식", "견적일", "완료일", "제출기한")]
    if path == "check":
        assert [kept(*row) for row in rows] == [None, None, None, None, rows[-1][1]]
    else:
        [project] = role_projects(tmp_path, profile, FORMAL, FUNDED[1:], *rows)
        assert [row["what"] for row in project["deadlines"]] == ["제출기한"]


@pytest.mark.parametrize("path", ["check", "stage"])
def test_examples_and_funding_credit(tmp_path, profile, path):
    rows = [("total_period", WHOLE, f"{label} {PERIOD}") for label in ("매뉴얼 작성 예시", "서식 작성 예시", "논문 사사", "특허 지원과제 표기")]
    if path == "check":
        assert all(kept(*row) is None for row in rows)
    else:
        [project] = role_projects(tmp_path, profile, FORMAL, FUNDED[1:], *rows)
        assert project["period"] is None
        for word in ("programme", "call", "수행 실적", "납품 실적", "주요 경력", "worked example", "patent", "acknowledgement",
                     "설문", "시상식", "견적일", "제출기한", "수행기관", "협력사", "저희", '"author"', '"org"'):
            assert word in claims.PROMPT


@pytest.mark.parametrize("path", ["check", "stage"])
def test_performing_organizations(tmp_path, profile, path):
    named = {"name": "가온소프트", "author": False}
    author = {"name": None, "author": True}
    supply, work = "가온소프트가 솔루션을 공급한다.", "당사가 PoC를 수행한다."
    if path == "check":
        assert kept("performer", named, supply) == named
        for word in ("당사", "우리", "저희"):
            assert kept("performer", author, work.replace("당사", word)) == author
        for value, quote in ((named, work), (author, supply), (named, "참여기관: 가온소프트"),
                             (author, "우리소프트가 수행한다."), (named | {"author": True}, supply),
                             ({"name": "당사", "author": False}, work)):
            assert kept("performer", value, quote) is None
    else:
        [project] = role_projects(tmp_path, profile, FORMAL, ("performer", named, supply), ("performer", author, work),
                                  own_names=["(주)가온소프트"])
        supplier, writer = project["performers"]
        assert supplier == shown(DOCUMENT, **named, quote=supply) | {"own": True}
        assert {field: writer[field] for field in ("name", "author", "quote", "own", "url")} == (
            author | {"quote": work, "own": False, "url": DOCUMENT["url"]})
        assert project["participant_orgs"] == [] and project["participation"] is None


def test_own_lead_also_performing_the_work(tmp_path, profile):
    lead = {"name": "가온소프트", "role": "주관"}
    maker = {"name": "가온소프트", "author": False}
    role, work = "주관기관: 가온소프트", "가온소프트가 제품 개발을 수행한다."
    [project] = role_projects(tmp_path, profile, FORMAL, ("participant_org", lead, role), ("performer", maker, work),
                              own_names=["가온소프트"])
    assert project["participant_orgs"] == [shown(DOCUMENT, **lead, quote=role) | {"own": True}]
    assert project["participation"] == "lead"
    assert project["performers"] == [shown(DOCUMENT, **maker, quote=work) | {"own": True}]
    participant = next(line for line in claims.PROMPT.splitlines() if line.startswith("- participant_org:"))
    assert "always" in participant and "even if it performs or supplies" in participant


def test_supply_alone_only_names_a_performer(tmp_path, profile):
    maker = {"name": "가온소프트", "author": False}
    supply = "가온소프트가 솔루션을 공급한다"
    [project] = role_projects(tmp_path, profile, FORMAL, ("performer", maker, supply), own_names=["가온소프트"])
    assert project["performers"] == [shown(DOCUMENT, **maker, quote=supply) | {"own": True}]
    assert project["participant_orgs"] == [] and project["participation"] is None
    performer = next(line for line in claims.PROMPT.splitlines() if line.startswith("- performer:"))
    assert "only" in performer and "never replaces participant_org" in performer


@pytest.mark.parametrize("role", ["주관", "공동", "위탁", "수요처", "협력", "참여"])
def test_a_participant_role_keeps_its_claim_when_the_reply_misnumbers_its_chunk(role):
    quote = f"{role} | 가온소프트"
    value = {"name": "가온소프트", "role": role}
    texts = [FORMAL, quote]
    assert kept_in(texts, "participant_org", value, quote, chunk=2) == value
    assert kept_in(texts, "participant_org", value, quote, chunk=1) == value


def test_a_quote_outside_its_chunk_must_identify_one_other_chunk_of_the_window():
    quote = "가온소프트가 솔루션을 공급한다"
    row = ("performer", {"name": "가온소프트", "author": False}, quote)
    assert claim_in([FORMAL, "나래랩"], *row) is None
    assert claim_in([FORMAL, quote, quote], *row) is None
    kept = claim_in([quote, quote], *row)
    assert kept and kept.chunk_id == "chunk-1"


def test_performer_is_attributed_to_the_chunk_holding_the_quote():
    quote = "가온소프트가 솔루션을 공급한다"
    row = ("performer", {"name": "가온소프트", "author": False}, quote)
    claim = claim_in([FORMAL, quote], *row)
    assert claim and claim.chunk_id == "chunk-2"


def test_past_work_heading_spares_the_following_prose():
    old = "가온 계량 구축 | 나래소프트 | 납품 완료"
    current = "이번 발주처는 가온진흥원이다."
    source = f"나래소프트 수행 실적\n사업명 | 발주처 | 상태\n{old}\n\n{current}"
    assert kept_in([source], "client", "나래소프트", old) is None
    assert kept_in([source], "client", "가온진흥원", current) == "가온진흥원"


def test_a_sentence_naming_past_work_is_no_heading():
    current = "| 가온 실증 과제 | 가온진흥원 |"
    source = f"이전 수행 실적은 없습니다.\n| 사업명 | 발주처 |\n{current}"
    assert kept_in([source], "client", "가온진흥원", current) == "가온진흥원"


def test_month_end_without_a_due_word_is_no_deadline():
    assert deadline("slack", "중간보고서는 2026년 1~6월말 실적을 담아 주세요.", "2026-06-30", "2026-07-10T09:00:00+09:00") is None


def test_author_claims_from_different_sources_do_not_identify_the_same_organization():
    value = {"name": None, "author": True}
    claim = claims.Claim("first", "chunk", FORMAL, "performer", value, "당사가 PoC를 수행한다.")
    assert claims.filing(claim).key != claims.filing(claim._replace(source_id="second")).key


def test_older_read_drops_a_string_manager_while_waiting_for_a_reread(tmp_path, profile, monkeypatch):
    quote = "사업책임자 홍가온"
    document = DOCUMENT | {"text": f"{NAMED} {quote}"}
    models, _ = chat(stating(FUNDED, (FORMAL, "manager", "홍가온", quote)))
    first, _ = build(tmp_path, "generation-1", [document], models, profile)
    store = tmp_path / graph.CLAIM_STORE
    held = claims.load(store)
    entry = held["entries"][document["source_id"]]
    entry["claims"].append(entry["claims"][0] | {"attribute": "manager", "value": "홍가온", "quote": quote})
    claims.rewrite(store, held)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    claims.save(tmp_path / graph.CLAIM_STORE, {}, {}, {document["source_id"]}, accepted=claims.read_stage(models.config))
    models, _ = chat(unreachable)
    second, built = build(tmp_path, "generation-2", [document], models, profile, previous=first)
    reply = listed(second, models, profile)
    assert (built["claims_remaining"], reply["pending_sources"]) == (1, 1)
    assert reply["projects"][0]["manager"] is None
    checked = claims.load(store)["entries"][document["source_id"]]
    assert (checked["read"], checked["stage"]) == (entry["read"], stage())
    assert [claim["attribute"] for claim in checked["claims"]] == ["participant_org"]


@pytest.mark.parametrize("heading", ["| 수행 실적 |", "수행 실적\n"])
def test_history_table_ends_at_the_next_paragraph(heading):
    old = "| 가온 실증 과제 | 나래소프트 |"
    current = "| 가온 구축 사업 | 가온진흥원 |"
    source = f"{heading}\n| 사업명 | 발주처 |\n{old}\n\n이번 사업의 발주처는 다음과 같다.\n{current}"
    assert kept_in([source], "client", "가온진흥원", current) == "가온진흥원"
    assert kept_in([source], "client", "나래소프트", old) is None


@pytest.mark.parametrize(("quote", "what"), [
    ("행사 참가 신청서 제출기한: 2027-03-31", "참가 신청서"),
    ("수행사는 2027-03-31까지 결과보고서를 제출해야 한다.", "결과보고서"),
    ("2027. 3. 31. 결과보고서 제출 마감", "결과보고서"),
], ids=["event-application", "contractor", "dotted-date"])
def test_deadline_uses_the_whole_quote(quote, what):
    value = {"date": "2027-03-31", "what": what}
    assert kept("deadline", value, quote) == value


@pytest.mark.parametrize(("quote", "kind"), [("가온 지원사업", "programme"), ("가온 과제공모", "call"), ("지원사업", "programme")])
def test_short_kind_label(quote, kind):
    assert kept("kind", kind, quote) == kind


@pytest.mark.parametrize("marker", ["-", "•", "·", "*", "1.", "2)"])
def test_history_list(marker):
    quote = "가온 실증 과제 발주처 가온진흥원"
    source = f"나래랩 수행 실적\n\n{marker} {quote}"
    assert kept_in([source], "client", "가온진흥원", quote) is None


def test_history_table_with_a_unit_line():
    quote = "가온 실증 과제 | 가온진흥원 | 납품 완료"
    source = f"나래랩 납품 실적\n(단위: 백만원)\n사업명 | 발주처 | 상태\n{quote}"
    assert kept_in([source], "client", "가온진흥원", quote) is None


@pytest.mark.parametrize(("quote", "expected"), [
    ("가온 실증 사업 직원 모집", None),
    ("가온연구원 실증 과제 공모", "call"),
    ("Call for Proposals 2027", "call"),
    ("가온 실증 2027 rfp", "call"),
    ("가온 실증 사업 참여연구원 모집", None),
    ("가온 실증 사업 인력 모집 공고", None),
    ("가온 실증 과제 인턴 채용 공고", "call"),
    ("가온 실증 대상 모집 안내", None),
    ("2027년 가온 실증 과제 모집 공고", "call"),
    ("2027년 가온 실증 참여기업 추가 모집", "call"),
])
def test_call_recruitment(quote, expected):
    assert kept("kind", "call", quote) == expected


def test_entry_without_replies_is_unpublished_and_read_again(tmp_path, profile):
    models, _ = chat(stating(FUNDED))
    first, _ = build(tmp_path, "generation-1", [DOCUMENT], models, profile)
    store = tmp_path / graph.CLAIM_STORE
    held = claims.load(store)
    entry = held["entries"][DOCUMENT["source_id"]]
    assert entry["claims"]
    del entry["replies"]
    entry["stage"] = "old"
    claims.rewrite(store, held)

    models, sent = chat(unreachable)
    second, built = build(tmp_path, "generation-2", [DOCUMENT], models, profile, previous=first)
    assert sent["claims"] and built["claims_remaining"] == 1
    assert listed(second, models, profile)["projects"] == []


def test_history_heading_and_data_share_a_row():
    quote = "가온 실증 과제 | 나래소프트"
    assert kept_in([f"| 수행 실적 | {quote} |"], "client", "나래소프트", quote) is None


@pytest.mark.parametrize(("quote", "name"), [
    ("당사와 나래랩이 공동으로 수행한다.", None),
    ("나래랩은 가온소프트로부터 장비를 납품받는다.", "가온소프트"),
    ("수행기관: 나래랩, 가온소프트", "가온소프트"),
], ids=["joint-author", "supplier", "second-performer"])
def test_performer_uses_the_whole_quote(quote, name):
    value = {"author": name is None, "name": name}
    assert kept("performer", value, quote) == value


def claim_queue(tmp_path, records, models, accept_canary=None):
    corpus = SimpleNamespace(records=records, people={}, document_ids={key: key for key in records},
                             source_chunks={key: [key] for key in records},
                             chunks={key: {"text": key + "\n" + row["text"]} for key, row in records.items()})
    entities = AsyncMock(return_value=[{"entity_names": [name for name in (SHORT, FORMAL) if name in row["text"]]}
                                      for row in records.values()])
    rag = SimpleNamespace(full_entities=SimpleNamespace(get_by_ids=entities))
    nodes = [{"id": name, "entity_type": claims.PROJECT} for name in (SHORT, FORMAL)]
    return asyncio.run(claims.extract(corpus, rag, models(), nodes, tmp_path / graph.CLAIM_STORE,
                                      set(records), 1, lambda *args: None, "build", accept_canary))[1]


def test_claim_priority_uses_type_binding_title_and_listed_names(tmp_path, monkeypatch):
    records = {"message": THREAD, "page": workspace_document("notion") | {"text": NAMED},
               "plain": DOCUMENT | {"text": FORMAL}, "many": DOCUMENT,
               "upload": DOCUMENT | {"source_type": "upload", "title": "견적", "text": FORMAL},
               "plan": DOCUMENT | {"title": "협약 사업계획서"}}
    models, sent = chat(stating())
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 5)
    claim_queue(tmp_path, records, models)
    order = ["plan", "upload", "many", "plain", "page"]
    assert [prompt.splitlines()[1] for prompt in sent["claims"]] == [name for name in order for _ in range(2)]


def test_canary_lists_an_unreadable_sample(tmp_path, monkeypatch):
    records = {"doc": DOCUMENT, "page": DOCUMENT}
    claim_queue(tmp_path, records, chat(JOINED)[0])
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    models, _ = chat(lambda window, system: "I'll read the chunks." if "doc" in window else "NONE")
    report = claim_queue(tmp_path, records, models)["claims_canary"]
    assert (report["unreadable_sources"], report["failed_sources"]) == (["doc"], [])


def test_old_pending_sample_is_replaced(tmp_path, monkeypatch):
    records = {"first": DOCUMENT, "second": DOCUMENT}
    models, sent = chat(JOINED)
    claim_queue(tmp_path, records, models)
    monkeypatch.setattr(claims, "CANARY_SOURCES", 1)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    report = claim_queue(tmp_path, records, models)["claims_canary"]
    store = tmp_path / graph.CLAIM_STORE
    held = claims.load(store)
    held["canary"] = {key: report[key] for key in ("reading", "previous", "sampled_sources", "failed_sources")}
    claims.rewrite(store, held)
    sent["claims"].clear()
    fresh = claim_queue(tmp_path, records, models)["claims_canary"]
    assert len(sent["claims"]) == 2 and "second" in sent["claims"][0]
    assert fresh["unreadable_sources"] == []


@pytest.mark.parametrize("code_change", [False, True])
def test_canary_discards_a_missing_sample_and_reads_a_new_source(tmp_path, monkeypatch, code_change):
    records = {"doc": DOCUMENT}
    models, sent = chat(JOINED)
    claim_queue(tmp_path, records, models)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    assert claim_queue(tmp_path, records, models)["claims_canary"]["sampled_sources"] == 1

    if code_change:
        monkeypatch.setattr(claims, "CODE", "changed")
    unnamed = {"new": DOCUMENT, "doc": DOCUMENT | {"text": "No project names"}}
    sent["claims"].clear()
    assert claim_queue(tmp_path, unnamed, models)["claims_canary"] is None
    assert claims.load(tmp_path / graph.CLAIM_STORE)["canary"] is None
    assert len(sent["claims"]) == 2 and "new" in sent["claims"][0]
    assert claim_queue(tmp_path, records, models)["claims_canary"] is None


def test_discarding_a_sample_preserves_another_readings_replacement(tmp_path, monkeypatch):
    records = {"doc": DOCUMENT}
    models, _ = chat(JOINED)
    claim_queue(tmp_path, records, models)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    discarded = claim_queue(tmp_path, records, models)["claims_canary"]
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    replacement = claim_queue(tmp_path, records, models)["claims_canary"]
    assert replacement["reading"] != discarded["reading"]

    store = tmp_path / graph.CLAIM_STORE
    claims.save(store, {}, {}, set(records), discarded=discarded)
    assert claims.load(store)["canary"] == replacement


def test_pending_sample_rechecks_counts_without_calls(tmp_path, monkeypatch):
    records = {"doc": DOCUMENT}
    models, sent = chat(JOINED)
    claim_queue(tmp_path, records, models)
    old = claims.read_stage(models.config)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    claim_queue(tmp_path, records, models)
    monkeypatch.setattr(claims, "CODE", "changed")
    monkeypatch.setattr(claims, "parse", lambda reply: None)
    report = claim_queue(tmp_path, records, models)["claims_canary"]
    assert len(sent["claims"]) == 4
    assert report["previous"][old]["participant_org"] == {"before": 1, "after": 0, "lost_sources": ["doc"]}
    assert report["unreadable_sources"] == ["doc"]
    assert claims.load(tmp_path / graph.CLAIM_STORE)["canary"] == report


def test_canary_compares_only_top_200_by_previous_reading_and_rechecks_the_rest(tmp_path, monkeypatch):
    records = {str(i): DOCUMENT for i in range(201)}
    models, _ = chat(JOINED)
    claim_queue(tmp_path, records, models)
    store = tmp_path / graph.CLAIM_STORE
    held = claims.load(store)
    old = claims.read_stage(models.config)
    other = "b" * 64
    held["entries"]["0"]["read"] = other
    claims.rewrite(store, held)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    models, sent = chat(stating((FORMAL, "total_period", WHOLE, PERIOD)))
    reply = claim_queue(tmp_path, records, models)
    assert len(sent["claims"]) == 400
    assert claims.load(store)["entries"]["200"] == held["entries"]["200"] | {"stage": stage()}
    assert (reply["claims_status"], reply["claims_error"], reply["claims_remaining"]) == ("canary", None, 1)
    report = reply["claims_canary"]
    assert (report["reading"], report["sampled_sources"]) == (claims.read_stage(models.config), 200)
    assert set(report["previous"]) == {old, other}
    assert report["sampled_sources_by_reading"] == {old: 199, other: 1}
    for digest, sources in [(other, ["0"]), (old, [str(i) for i in range(1, 200)])]:
        rows = report["previous"][digest]
        assert set(rows) == {*claims.EVIDENCE, "total_period", "manager"}
        assert rows["participant_org"] == {"before": len(sources), "after": 0, "lost_sources": sources}
        assert rows["total_period"] == {"before": len(sources), "after": len(sources), "lost_sources": []}
        assert rows["manager"] == {"before": 0, "after": 0, "lost_sources": []}


def test_a_sample_stopped_before_its_report_is_saved_is_sampled_again_in_full(tmp_path, monkeypatch):
    records = {"first": DOCUMENT, "second": DOCUMENT}
    models, _ = chat(JOINED)
    claim_queue(tmp_path, records, models)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    asked = []

    def stop_at_the_second(prompt, system):
        asked.append(prompt)
        if len(asked) == 3:
            raise Stopped
        return JOINED(prompt, system)

    stopping, _ = chat(stop_at_the_second)
    with pytest.raises(Stopped):
        claim_queue(tmp_path, records, stopping)
    models, sent = chat(JOINED)
    reply = claim_queue(tmp_path, records, models)
    assert (reply["claims_status"], reply["claims_canary"]["sampled_sources"], len(sent["claims"])) == ("canary", 2, 4)


def test_a_journal_a_crash_left_after_the_sample_was_saved_does_not_bring_back_older_reads(tmp_path, monkeypatch):
    records = {"first": DOCUMENT, "second": DOCUMENT}
    models, _ = chat(JOINED)
    claim_queue(tmp_path, records, models)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    store, unlink = tmp_path / graph.CLAIM_STORE, Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda path, missing_ok=False: None if path.name.endswith(".journal")
                        else unlink(path, missing_ok=missing_ok))
    models, _ = chat(JOINED)
    reply = claim_queue(tmp_path, records, models)
    assert claims.journal(store).exists()
    held = claims.load(store)
    assert held["canary"] == reply["claims_canary"]
    assert {entry["read"] for entry in held["entries"].values()} == {reply["claims_canary"]["reading"]}


def test_a_journal_line_without_a_run_id_is_applied(tmp_path):
    store = tmp_path / graph.CLAIM_STORE
    claims.journal(store).write_text(json.dumps({"entries": {"a": {"read": "x"}}, "failures": {}}) + "\n")
    assert claims.load(store)["entries"] == {"a": {"read": "x"}}


def test_canary_resamples_on_return_after_the_accepted_reading_replaced_the_sample(tmp_path, monkeypatch):
    base, records = claims.PROMPT, {"a": DOCUMENT, "b": DOCUMENT}

    def queue(version, accept=None):
        monkeypatch.setattr(claims, "PROMPT", base + "\n" * version)
        models, sent = chat(JOINED)
        return claim_queue(tmp_path, records, models, accept), sent["claims"]

    queue(0)
    first = queue(1)[0]["claims_canary"]["reading"]
    queue(1, first)
    monkeypatch.setattr(claims, "CANARY_SOURCES", 1)
    pending, _ = queue(2)
    queue(1, first)
    store = tmp_path / graph.CLAIM_STORE
    held = claims.load(store)
    assert held["canary"] == pending["claims_canary"]
    assert all(entry["read"] == first for entry in held["entries"].values())
    again, sent = queue(2)
    assert len(sent) == 2
    assert again["claims_canary"] == claims.load(store)["canary"] == pending["claims_canary"]


def test_an_unreadable_store_fails_the_stage_before_any_claim_call(tmp_path, monkeypatch):
    models, _ = chat(JOINED)
    claim_queue(tmp_path, {"a": DOCUMENT}, models)
    store, read_text = tmp_path / graph.CLAIM_STORE, Path.read_text

    def refused(path, *args, **kwargs):
        if path == store:
            raise PermissionError(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refused)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    models, sent = chat(JOINED)
    with pytest.raises(PermissionError):
        claim_queue(tmp_path, {"a": DOCUMENT}, models)
    assert sent["claims"] == []


def test_a_sample_stopped_and_resumed_reports_what_an_uninterrupted_one_does(tmp_path, monkeypatch):
    base, records, reports = claims.PROMPT, {"a": DOCUMENT, "b": DOCUMENT}, []
    for stopped in (False, True):
        root = tmp_path / str(stopped)
        root.mkdir()
        monkeypatch.setattr(claims, "PROMPT", base)
        monkeypatch.setattr(claims, "MIN_QUOTE", 8)
        claim_queue(root, records, chat(JOINED)[0])
        monkeypatch.setattr(claims, "PROMPT", base + "\n")
        monkeypatch.setattr(claims, "MIN_QUOTE", 100)
        if stopped:
            def stop_at_b(prompt, system):
                if prompt.splitlines()[1] == "b":
                    raise Stopped
                return JOINED(prompt, system)

            with pytest.raises(Stopped):
                claim_queue(root, records, chat(stop_at_b)[0])
        reports.append(claim_queue(root, records, chat(JOINED)[0])["claims_canary"]["previous"])
    assert reports[0] == reports[1]


def test_first_build_has_no_claim_canary(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(claims, "CANARY_SOURCES", 1)
    models, sent = chat(JOINED)
    root, reply = build(tmp_path, "first", [THREAD, DOCUMENT], models, profile)
    assert (reply["claims_status"], reply["claims_canary"], reply["claims_remaining"]) == (None, None, 0)
    assert len(sent["claims"]) == 4 and (root / "ready.json").exists()


def test_earlier_name_change_precedes_one_detected_now(tmp_path, monkeypatch):
    records = {"new": DOCUMENT, "earlier": DOCUMENT}
    models, sent = chat(JOINED)
    claim_queue(tmp_path, records, models)
    store = tmp_path / graph.CLAIM_STORE
    held = claims.load(store)
    for entry in held["entries"].values():
        entry["names"] = [FORMAL]
    held["entries"]["earlier"]["names_changed_at"] = "2025-01-01T00:00:00+00:00"
    claims.rewrite(store, held)
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)
    sent["claims"].clear()
    claim_queue(tmp_path, records, models)
    assert [prompt.splitlines()[1] for prompt in sent["claims"]] == ["earlier", "earlier"]


def test_canary_publishes_sample_and_repeats_list_even_when_queue_empty(tmp_path, profile, monkeypatch):
    models, _ = chat(stating())
    previous, _ = build(tmp_path, "first", [DOCUMENT], models, profile)
    assert listed(previous, models, profile)["projects"] == []
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    models, sent = chat(JOINED)
    for name in ("sample", "retry"):
        root, reply = build(tmp_path, name, [DOCUMENT], models, profile, previous=previous)
        assert (root / "ready.json").exists()
        progress = json.loads((root / "index/progress.json").read_text())
        assert reply["claims_status"] == progress["claims_status"] == "canary"
        assert progress["claims_canary"] == reply["claims_canary"]
        assert reply["claims_remaining"] == 0 and len(sent["claims"]) == 2
        projects = listed(root, models, profile)["projects"]
        assert projects[0]["period"] == shown(DOCUMENT, **WHOLE, quote=PERIOD)
        if name == "retry":
            assert projects == listed(previous, models, profile)["projects"]
        previous = root


@pytest.mark.parametrize("action", ["wait", "wrong", "accept"])
def test_canary_resume_requires_its_reading_and_acceptance_survives_batches(tmp_path, profile, monkeypatch, action):
    records = [THREAD, DOCUMENT, other_document(NAMED + " 추가")]
    models, sent = chat(JOINED)
    first, _ = build(tmp_path, "first", records, models, profile)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    monkeypatch.setattr(claims, "BATCH_CHUNKS", 1)
    _, sample = build(tmp_path, "sample", records, models, profile, previous=first)
    sent["claims"].clear()
    if action == "wrong":
        with pytest.raises(ValueError, match="accept_canary"):
            build(tmp_path, "wrong", records, models, profile, previous=first, accept_canary="0" * 64)
        assert not sent["claims"]
    elif action == "wait":
        _, again = build(tmp_path, "wait", records, models, profile, previous=first, build="another")
        assert not sent["claims"]
        assert (tmp_path / "wait/ready.json").exists()
        assert sample["claims_canary"] == again["claims_canary"]
    else:
        second, reply = build(tmp_path, "accepted", records, models, profile, previous=first,
                              accept_canary=claims.read_stage(models.config))
        assert (reply["claims_status"], reply["claims_remaining"]) == (None, 1)
        _, rest = build(tmp_path, "rest", records, models, profile, previous=second)
        assert (rest["claims_canary"], rest["claims_remaining"], len(sent["claims"])) == (None, 0, 4)
        _, again = build(tmp_path, "again", records, models, profile, previous=second,
                         accept_canary=sample["claims_canary"]["reading"])
        assert again["claims_status"] is None
        with pytest.raises(ValueError, match="accept_canary"):
            build(tmp_path, "other", records, models, profile, previous=second, accept_canary="0" * 64)


@pytest.mark.parametrize("mixed", [False, True])
def test_canary_all_individual_reads_failed(tmp_path, profile, monkeypatch, mixed):
    records = [DOCUMENT, THREAD] if mixed else [DOCUMENT]
    models, _ = chat(JOINED)
    first, _ = build(tmp_path, "first", records, models, profile)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")

    def fail(prompt, system):
        if NAMED in prompt:
            raise graph.context.ReplyRefused()
        raise graph.context.ReplyCutOff()

    failing, _ = chat(fail)
    root, reply = build(tmp_path, "failed", records, failing, profile, previous=first)
    assert (reply["claims_status"], reply["claims_canary"], reply["claims_error"]) == (None, None, None)
    held = claims.load(tmp_path / graph.CLAIM_STORE)
    assert held["canary"] is None and len(held["failures"]) == len(records)
    assert reply["claims_remaining"] == 0
    _, retry = build(tmp_path, "retry", records, models, profile, previous=root, build="next")
    assert retry["claims_canary"]["sampled_sources"] == len(records)


def test_canary_partial_read_publishes_new_and_rechecked_claims(tmp_path, profile, monkeypatch):
    records = [DOCUMENT, THREAD | {"text": HOSTED}]
    models, _ = chat(stating(HOSTED_FUNDED))
    first, _ = build(tmp_path, "first", records, models, profile)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")

    def partial(prompt, system):
        if HOSTED in prompt:
            return unreachable(prompt, system)
        return stating(FUNDED)(prompt, system)

    models, _ = chat(partial)
    root, reply = build(tmp_path, "sample", records, models, profile, previous=first)
    assert (reply["claims_status"], reply["claims_error"], reply["claims_remaining"]) == ("canary", "local_extraction_failed", 1)
    assert reply["claims_canary"]["sampled_sources"] == 1
    assert len(listed(root, models, profile)["projects"]) == 2


def test_canary_endpoint_failure_publishes_and_retries_the_sample(tmp_path, profile, monkeypatch):
    models, _ = chat(JOINED)
    first, _ = build(tmp_path, "first", [DOCUMENT, THREAD], models, profile)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    failing, _ = chat(unreachable)
    root, reply = build(tmp_path, "failed", [DOCUMENT, THREAD], failing, profile, previous=first)
    assert reply["claims_error"] == "local_extraction_failed"
    assert reply["claims_status"] is reply["claims_canary"] is None
    assert claims.load(tmp_path / graph.CLAIM_STORE)["canary"] is None
    _, retry = build(tmp_path, "retry", [DOCUMENT, THREAD], models, profile, previous=root)
    assert retry["claims_canary"]["sampled_sources"] == 2


def test_build_serve_resumes_from_published_generation_after_canary(tmp_path, profile, monkeypatch):
    models, sent = chat(JOINED)
    first, _ = build(tmp_path, "first", [DOCUMENT, THREAD], models, profile)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    monkeypatch.setattr(claims, "CANARY_SOURCES", 1)
    monkeypatch.setattr(graph, "ConfiguredModels", models)
    monkeypatch.setattr(graph, "configured_profile", lambda _: profile)
    batch = {"revision": "a" * 64, "build": "build-2", "records": [DOCUMENT, THREAD], "previous": str(first)}
    requests = [batch | {"root": str(tmp_path / "sample")},
                batch | {"root": str(tmp_path / "accepted"), "previous": str(tmp_path / "sample"),
                         "accept_canary": claims.read_stage(models.config)}]
    replies = StringIO()
    asyncio.run(graph.serve_builds(tmp_path, tmp_path, 1, True, StringIO("\n".join(map(json.dumps, requests))), replies))
    ready, sample, accepted = map(json.loads, replies.getvalue().splitlines())
    assert ready == {"ready": True} and sample["claims_status"] == "canary"
    assert (tmp_path / "sample/ready.json").exists()
    assert accepted["claims_remaining"] == 0 and len(sent["claims"]) == 8
    assert (tmp_path / "accepted/ready.json").exists()


PARTICIPANT_ROW = "| 12)공동연구기관 | 12)공동연구기관 | 12)공동연구기관 | 가온소프트 | 가온소프트 | 홍가온 | 팀장 | 팀장 | 팀장 |"
PARTICIPANT_QUOTE = "12)공동연구기관 | 가온소프트 | 홍가온 | 팀장"
JOINT = {"name": "가온소프트", "role": "공동"}


@pytest.mark.parametrize("chunk", [1, 2])
def test_a_participant_row_can_quote_each_merged_cell_once(chunk):
    assert kept_in([PARTICIPANT_ROW, FORMAL], "participant_org", JOINT, PARTICIPANT_QUOTE, chunk=chunk) == JOINT


@pytest.mark.parametrize("dots", ["...", "…"])
def test_an_ellipsis_is_never_evidence_even_when_the_row_contains_it(dots):
    quote = PARTICIPANT_QUOTE.replace("홍가온", dots)
    assert kept_in([quote], "participant_org", JOINT, quote) is None
    assert kept_in([PARTICIPANT_ROW], "participant_org", JOINT, quote) is None


def test_a_table_quote_can_skip_only_empty_or_repeated_cells():
    quote = "12)공동연구기관 | 가온소프트 | 팀장"
    assert kept_in([PARTICIPANT_ROW], "participant_org", JOINT, quote) is None
    assert kept_in([PARTICIPANT_ROW.replace("홍가온", " |  | ")], "participant_org", JOINT, quote) == JOINT


def test_a_merged_budget_row_takes_the_unit_of_its_merged_header():
    text = "| 예산 | 예산 |  | (단위: 천원) |\n| 총사업비 | 총사업비 |  | 1,500 | 1,500 |"
    assert kept_in([text], "total_budget", 1500000, "총사업비 | 1,500", "예산 | (단위: 천원)") == 1500000


def test_an_amount_with_its_own_unit_ignores_a_missing_header():
    source = "| 5. 사 업 비 | o 총과제비 : 250,000 천원<br>- 정부출연금 : 200,000 천원 |"
    claim = claim_in([source], "total_budget", 250_000_000, "o 총과제비 : 250,000 천원", "(단위: 천원)")
    assert claim and claim.value == 250_000_000
    assert claim.unit_quote is None


@pytest.mark.parametrize(("tag", "space"), [("<br>", " "), ("<BR/>", "\n"), ("<Br />", " ")])
def test_a_cell_break_matches_whitespace(tag, space):
    row = f"| 12)공동연구기관{tag}(해당 시) | 가온소프트 | 홍가온 |"
    quote = f"12)공동연구기관{space}(해당 시) | 가온소프트 | 홍가온"
    assert kept_in([row], "participant_org", JOINT, quote) == JOINT


@pytest.mark.parametrize("boundary", [" |\n| ", "\n"])
def test_an_exact_quote_cannot_join_two_source_rows(boundary):
    source = f"가온소프트 | 100만원{boundary}나래소프트 | 200만원"
    quote = f"100만원{boundary}나래소프트"
    assert kept_in([source], "org_budget", {"name": "나래소프트", "amount": 1_000_000}, quote) is None


@pytest.mark.parametrize(("row", "quote"), [
    (PARTICIPANT_ROW, PARTICIPANT_QUOTE),
    ("| 12)공동연구기관<br>(해당 시) | | 가온소프트 | 홍가온 |", "12)공동연구기관\n(해당 시) | 가온소프트 | 홍가온"),
])
def test_rechecking_a_stored_reply_recovers_a_merged_row_without_a_call(tmp_path, row, quote):
    records = {"doc": DOCUMENT | {"text": f"{FORMAL}\n{row}"}}
    reply = json.dumps({"chunk": 1, "project": FORMAL, "attribute": "participant_org", "value": JOINT, "quote": quote})
    models, sent = chat(lambda window, system: reply)
    store = tmp_path / graph.CLAIM_STORE
    claim_queue(tmp_path, records, models)
    held = claims.load(store)
    held["entries"]["doc"].update(stage="old", claims=[])
    claims.rewrite(store, held)
    sent["claims"].clear()
    claim_queue(tmp_path, records, models)
    assert sent["claims"] == []
    assert [row["value"] for row in claims.load(store)["entries"]["doc"]["claims"]] == [JOINT]


def test_canary_keeps_each_sources_previous_values(tmp_path, monkeypatch):
    records = {"doc": DOCUMENT, "page": DOCUMENT | {"text": f"{FORMAL} {PERIOD}"}}
    claim_queue(tmp_path, records, chat(stating(FUNDED, (FORMAL, "total_period", WHOLE, PERIOD)))[0])
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    models, _ = chat(stating())
    before = claim_queue(tmp_path, records, models)["claims_canary"]["before"]
    period = {"attribute": "total_period", "value": WHOLE, "quote": PERIOD}
    assert before["doc"]["claims"] == [{"attribute": "participant_org", "value": FUNDED[2], "quote": NAMED}, period]
    assert before["page"]["claims"] == [period]
    assert claim_queue(tmp_path, {"page": records["page"]}, models)["claims_canary"]["before"] == {"page": before["page"]}


def test_load_drops_a_canary_missing_one_sources_previous_claims(tmp_path):
    store = tmp_path / graph.CLAIM_STORE
    held = claims.load(store)
    sample = {"read": "old", "counts": {}}
    held["canary"] = {"before": {"doc": sample | {"claims": []}, "page": sample}, "unreadable_sources": []}
    claims.rewrite(store, held)
    assert claims.load(store)["canary"] is None


def test_canary_alternates_documents_and_slack_in_priority_order(tmp_path, monkeypatch):
    records = {**{str(i): DOCUMENT for i in range(10)}, "first": THREAD, "second": THREAD,
               "plan": DOCUMENT | {"title": "협약 사업계획서"}}
    claim_queue(tmp_path, records, chat(JOINED)[0])
    monkeypatch.setattr(claims, "CANARY_SOURCES", 5)
    monkeypatch.setattr(claims, "PROMPT", claims.PROMPT + "\n")
    models, sent = chat(stating())
    claim_queue(tmp_path, records, models)
    order = ["plan", "first", "0", "second", "1"]
    assert [prompt.splitlines()[1] for prompt in sent["claims"]] == [name for name in order for _ in range(2)]


def test_a_quote_cannot_join_an_amount_to_the_next_rows_organization():
    text = "| 가온소프트 | 100만원 |\n| 나래소프트 | 200만원 |"
    assert claim_in([text], "org_budget", {"name": "나래소프트", "amount": 1_000_000}, "100만원 나래소프트") is None


def test_an_exact_budget_row_takes_its_own_unit():
    quote = "총사업비 | 1,500 | 1,500"
    text = f"(단위: 천원)\n| 총사업비 | 1,500 |\n(단위: 만원)\n| {quote} |"
    assert kept_in([text], "total_budget", 15_000_000, quote, "(단위: 만원)") == 15_000_000


def test_a_relaxed_budget_quote_must_identify_one_row():
    text = "(단위: 천원)\n| 총사업비 | | 1,500 |\n| 총사업비 | | 1,500 | 1,500 |"
    assert claim_in([text], "total_budget", 1_500_000, "총사업비 | 1,500", "(단위: 천원)") is None


def test_an_exact_formal_name_keeps_the_pipe_in_prose():
    name = "가온 Alpha|Beta 플랫폼"
    quote = f"사업명: {name}"
    claim = claim_in([quote], "formal_name", name, quote)
    assert claim is not None
    assert (claim.value, claim.quote) == (name, quote)


@pytest.mark.parametrize("source,quote", [
    ("| 총사업비 | | 15000 |", "| 총사업비 | 1500 |"),
    ("| 총사업비 | | 1,500만원 |", "| 총사업비 | 1,500 |"),
    ("| 총사업비 | | 1,500,000 |", "| 총사업비 | 1,500 |"),
])
def test_a_relaxed_total_requires_the_whole_number_cell(source, quote):
    assert kept_in([source], "total_budget", 1500, quote) is None


@pytest.mark.parametrize("source,quote,amount", [
    ("| 나래랩 |  | 100만원 |", "| 나래랩 | 100 |", 100),
    ("| 1,100만원 | | 나래랩 |", "|100만원 | 나래랩|", 1_000_000),
    ("| 가온소프트 | 100만원 | |\n나래랩 | 200만원 |", "100만원 | 나래랩", 1_000_000),
    ("| 가온소프트 | 100만원 |\n나래랩 | 200만원 |", "|100만원 | 나래랩|", 1_000_000),
])
def test_a_relaxed_org_budget_requires_whole_cells_in_one_row(source, quote, amount):
    assert kept_in([source], "org_budget", {"name": "나래랩", "amount": amount}, quote) is None


def test_a_relaxed_total_is_unique_despite_a_longer_number():
    source = "| 총사업비 | | 1500 |\n| 총사업비 | | 15000 |"
    assert kept_in([source], "total_budget", 1500, "| 총사업비 | 1500 |") == 1500


def test_a_relaxed_quote_counts_outer_pipes_toward_the_minimum():
    claim = claim_in(["| 갑 | | 나래랩 |"], "client", "나래랩", "| 갑 | 나래랩 |")
    assert claim is not None
    assert claim.quote == "갑 | 나래랩"


@pytest.mark.parametrize(("before", "after", "expected"), (
    ("PM | 홍가온 | 나래랩", "| PM | PM | | 홍가온 | 나래랩 |", "나래랩"),
    ("| PM | | 홍가온 | 나래랩 |", "PM | 홍가온 | 나래랩(예정)", "가온소프트"),
), ids=["later-merged-row", "longer-cell"])
def test_manager_order_uses_the_last_whole_match(before, after, expected):
    text = f"{before}\n| PM | 홍가온 | 가온소프트 |\n{after}"
    corpus = SimpleNamespace(people={}, source_chunks={"source": ["chunk-1"]}, chunks={"chunk-1": {"text": text}},
                             records={"source": {"occurred_at": None, "updated_at": None}})
    managers = [claim_in([text], "manager", {"name": "홍가온", "org": org}, f"PM | 홍가온 | {org}")
                for org in ("가온소프트", "나래랩")]
    assert max(managers, key=lambda claim: claims.place(corpus, claim)).value["org"] == expected


def test_a_relaxed_manager_follows_an_exact_manager_in_the_same_chunk():
    first = "| PM | 홍가온 | 가온소프트 |"
    last = "| PM | | 홍가온 | 나래랩 |"
    text = "| 사업 담당자 |" + " 사업 담당자 |" * 5 + f"\n{first}\n{last}"
    corpus = SimpleNamespace(people={}, source_chunks={"source": ["chunk-1"]}, chunks={"chunk-1": {"text": text}},
                             records={"source": {"occurred_at": None, "updated_at": None}})
    managers = [claim_in([text], "manager", {"name": "홍가온", "org": org}, f"PM | 홍가온 | {org}")
                for org in ("가온소프트", "나래랩")]
    assert max(managers, key=lambda claim: claims.place(corpus, claim)).value["org"] == "나래랩"
    assert claims.place(corpus, managers[1])[2] == claims.normal(text).index(last)


@pytest.mark.parametrize("quote", ["| PM | 홍가온 |", "PM | 홍가온"])
def test_a_relaxed_manager_message_dates_both_forms_of_the_quote(quote):
    first = "PM | 홍가온"
    text = first + "\n| PM | PM | | 홍가온 |"
    messages = [{"start": 0, "end": len(first), "occurred_at": "2026-12-01T00:00:00+00:00"},
                {"start": len(first) + 1, "end": len(text), "occurred_at": "2026-12-10T00:00:00+00:00"}]
    corpus = SimpleNamespace(people={}, source_chunks={"source": ["chunk-1"]},
                             chunks={"chunk-1": {"text": text, "messages": messages}},
                             records={"source": {"source_type": "slack", "text": text}})
    claim = claim_in([text], "manager", {"name": "홍가온", "org": None}, quote)
    assert claims.place(corpus, claim)[0] == messages[-1]["occurred_at"]


@pytest.mark.parametrize("merged", [False, True])
def test_a_midline_ellipsis_invalidates_the_quote(merged):
    quote = PARTICIPANT_QUOTE.replace("홍가온", "⋯")
    source = "| " + (quote.replace(" | ", " | | ") if merged else quote) + " |"
    assert kept_in([source], "participant_org", JOINT, quote) is None


@pytest.mark.parametrize("merged", [False, True])
def test_a_midline_ellipsis_invalidates_the_unit_quote(merged):
    header = "예산 ⋯ (단위: 천원)"
    source = header + ("\n| 총사업비 | | 1500 |" if merged else "\n| 총사업비 | 1500 |")
    assert kept_in([source], "total_budget", 1_500_000, "총사업비 | 1500", header) is None


def test_an_exact_amount_can_quote_a_merged_unit_header():
    source = "| 예산 | | (단위: 천원) |\n| 총사업비 | 1500 |"
    assert kept_in([source], "total_budget", 1_500_000, "총사업비 | 1500", "예산 | (단위: 천원)") == 1_500_000


@pytest.mark.parametrize(("unit", "amount", "expected"), (
    ("(단위: 만원)", 15_000_000, 15_000_000),
    ("(단위: 천원)", 1_500_000, None),
), ids=["row-unit", "superseded-header"])
def test_a_relaxed_amount_uses_the_nearest_unit_before_its_first_cell(unit, amount, expected):
    source = "(단위: 천원)\n| (단위: 만원) | 총사업비 | | 1500 |"
    assert kept_in([source], "total_budget", amount, "총사업비 | 1500", unit) == expected


def test_a_merged_past_row_also_disqualifies_an_exact_quote():
    quote = "발주처 | 가온진흥원"
    source = f"{quote}\n수행 실적\n| 발주처 | | 가온진흥원 |"
    assert kept_in([source], "client", "가온진흥원", quote) is None


def test_a_multiline_quote_cannot_collapse_into_a_row():
    assert kept_in(["| 발주처 | | 가온진흥원 안내 |"], "client", "가온진흥원", "발주처 | 가온진흥원\n| 안내") is None


def test_a_row_without_outer_pipes_can_have_empty_cells():
    assert kept_in(["발주처 | | 가온진흥원"], "client", "가온진흥원", "발주처 | 가온진흥원") == "가온진흥원"


def test_one_cell_cannot_match_a_relaxed_quote():
    assert kept_in(["| 발주처 가온진흥원 안내 |"], "client", "가온진흥원", "| 발주처 가온진흥원 |") is None


def test_two_matches_on_one_line_identify_one_budget_row():
    source = "| 총사업비 | | 1500 | 총사업비 | | 1500 |"
    assert kept_in([source], "total_budget", 1500, "| 총사업비 | 1500 |") == 1500


def test_an_ellipsis_in_an_unused_unit_quote_also_invalidates_the_claim():
    quote = "발주처 | 가온진흥원"
    assert kept_in([quote], "client", "가온진흥원", quote, "⋯") is None


@pytest.mark.parametrize(("text", "quote"), [
    ("가온소프트\t100만원\n나래소프트\t200만원", "100만원 나래소프트"),
    ("｜가온소프트｜100만원｜\n｜나래소프트｜200만원｜", "100만원| |나래소프트"),
], ids=["tabs", "full-width-pipes"])
def test_exact_budget_cannot_cross_extracted_rows(text, quote):
    assert claim_in([text], "org_budget", {"name": "나래소프트", "amount": 1_000_000}, quote) is None


@pytest.mark.parametrize("prefix", [
    "", "| 기관 | 예산 |\n", "| 기관 | 예산 |\n\n", "기관 | 예산 | 기간\n", "기관\t예산 | 기간\n", "| 기관\n",
])
def test_an_internal_pipe_allows_multiline_prose(prefix):
    source = prefix + "사업명: 가온 Alpha|Beta\n플랫폼 개발"
    name = "가온 Alpha|Beta 플랫폼 개발"
    assert kept_in([source], "formal_name", name, f"사업명: {name}") == name


@pytest.mark.parametrize("suffix", ["만원", "천", "원", " 천원", " 만원", " 만원으로", "0", ",000", ".5"])
def test_exact_budget_cannot_end_inside_an_amount(suffix):
    quote = "총사업비 합계 | 1,500"
    source = f"| {quote}{suffix} |"
    assert claim_in([source], "total_budget", 1500, quote) is None
    assert not claims.states(source, quote)


@pytest.mark.parametrize("prefix", ["1", "1,", "1."])
def test_exact_budget_cannot_start_inside_an_amount(prefix):
    quote = "500원 | 총사업비 합계"
    assert claim_in([f"| {prefix}{quote} |"], "total_budget", 500, quote) is None


def test_explicit_amount_still_rejects_a_bid_header():
    header = "투찰금액(원)"
    quote = "가온소프트 | 1,350,000원"
    assert claim_in([f"{header}\n| {quote} |"], "org_budget", {"name": "가온소프트", "amount": 1_350_000}, quote, header) is None


@pytest.mark.parametrize("bare", ["100", "1500 (1차 지급)", "1500 (1차)", "2026 (1차 지급)", "2100 (1차)", "2026 (1차"])
def test_another_explicit_amount_cannot_excuse_an_unstated_header(bare):
    quote = f"나래랩 | {bare} | 가온소프트 | 100만원"
    source = f"(단위: 천원)\n| {quote} |"
    assert claim_in([source], "org_budget", {"name": "나래랩", "amount": 1_000_000}, quote, "(단위: 만원)") is None


def test_a_cross_row_repeat_cannot_outrank_a_manager_handover():
    first = "PM | 홍가온 | 가온소프트"
    last = "| PM | | 홍가온 | 나래랩 |"
    text = f"| 담당자 |\n\n| {first} |\n\n{last}\n| PM | 홍가온 |\n가온소프트 |"
    corpus = SimpleNamespace(people={}, source_chunks={"source": ["chunk-1"]}, chunks={"chunk-1": {"text": text}},
                             records={"source": {"occurred_at": None, "updated_at": None}})
    managers = [claim_in([text], "manager", {"name": "홍가온", "org": org}, f"PM | 홍가온 | {org}")
                for org in ("가온소프트", "나래랩")]
    assert max(managers, key=lambda claim: claims.place(corpus, claim)).value["org"] == "나래랩"
    assert claims.place(corpus, managers[0])[2] == claims.normal(text).index(first)
    assert claims.place(corpus, managers[1])[2] == claims.normal(text).index(last)


def test_a_cut_number_does_not_set_the_prefix_for_a_later_valid_match():
    quote = "총사업비 합계 | 1,500"
    source = f"(단위: 원)\n| {quote}만원 |\n(단위: 천원)\n| {quote} |"
    assert kept_in([source], "total_budget", 1_500_000, quote, "(단위: 천원)") == 1_500_000


def test_a_date_leaves_an_explicit_amount_independent_of_the_header():
    quote = "2026년 4월 1일 | 총사업비 | 100만원"
    claim = claim_in([quote], "total_budget", 1_000_000, quote, "(단위: 천원)")
    assert claim is not None and claim.unit_quote is None


@pytest.mark.parametrize("pipe", ["｜", "|"])
def test_inner_pipes_separate_budget_rows(pipe):
    source = f"가온소프트{pipe}100<br>만원\n나래랩{pipe}200만원"
    value = {"name": "나래랩", "amount": 1_000_000}
    assert kept_in([source], "org_budget", value, "100 만원 나래랩") is None


@pytest.mark.parametrize("gap", ["\n \n", "\r\n<br />\r\n"])
def test_inner_pipe_rows_keep_offsets_across_blank_lines(gap):
    source = f"앞말\n가온소프트｜100{gap}나래랩｜200\n뒷말"
    assert claims.exact_text(source) == "앞말\n가온소프트|100\n나래랩|200\n뒷말"
    assert len(claims.exact_text(source)) == len(claims.normal(source))


@pytest.mark.parametrize("marker", [
    "1차년도", "1 차 연도", "1년차", "1 년 차", "2026년도(1차)", "1900(1차)", "2099년도 (1차년도)",
    "1차(2026)", "1 차 (2026년도)",
])
def test_year_marker_leaves_an_explicit_amount_independent_of_the_header(marker):
    quote = f"{marker} 연구개발비: 5억원"
    value = {"year": 1, "start": None, "end": None, "amount": 500_000_000}
    claim = claim_in([quote], "annual_budget", value, quote, "(단위: 천원)")
    assert claim is not None and claim.value == value and claim.unit_quote is None


@pytest.mark.parametrize("word", ["조정", "천안캠퍼스"])
def test_a_spaced_word_after_a_number_is_not_a_unit(word):
    quote = "총사업비 합계 1,500"
    assert kept_in([f"{quote} {word}"], "total_budget", 1500, quote) == 1500
