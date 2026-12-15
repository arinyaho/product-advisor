import asyncio
import base64
import errno
from contextlib import asynccontextmanager, contextmanager
import json
import logging
import os
import re
from pathlib import Path
from io import StringIO
import signal
import stat
import subprocess
import sys
import zlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from lightrag import operate as lightrag_operate
from lightrag.utils import TiktokenTokenizer
import networkx
import numpy as np
import pytest

from company_context import context, private_slack_graph as graph
from company_context.test_native import SyntheticModels


LOCAL = "http://ollama:11434/v1"
SETTINGS = {"chat_url": LOCAL, "embedding_url": LOCAL, "chat_model": "chat", "embedding_model": "embed", "dimensions": 1024}


@pytest.fixture
def profile(tmp_path_factory):
    root = tmp_path_factory.mktemp("default-settings")
    root.chmod(0o700)
    graph.private_textbooks.write(root / "settings.json", SETTINGS)
    return graph.configured_profile(root)


def record():
    return {"source_id": "slack:1", "source_type": "slack", "url": "https://example.slack.com/archives/C123/p123",
            "title": "Synthetic", "text": "A synthetic message", "person_id": None, "author": None, "record_kind": "source",
            "collected_at": "2026-01-01T00:00:00+00:00", "updated_at": None, "occurred_at": None,
            "slack_conversation": {"id": "C123", "is_im": False, "is_mpim": False, "is_private": False}}


def workspace_document(provider):
    identity = "Test_Folder-12" if provider == "drive" else "aa99bb00cc11dd22ee33ff44aa55bb66"
    url = (f"https://drive.google.com/file/d/{identity}/view" if provider == "drive"
           else f"https://www.notion.so/{identity}")
    row = record()
    del row["slack_conversation"]
    return {**row, "source_id": f"{provider}:{identity}", "source_type": "docs" if provider == "drive" else "notion",
            "url": url, "text": f"Synthetic {provider} pilot decision",
            "provider_scope": {"provider": provider, "connection": "connection-1", "resource_id": identity}}


UPLOAD_ID = "0123456789abcdef0123456789abcdef"


def upload_document():
    row = workspace_document("notion")
    return {**row, "source_id": f"upload:{UPLOAD_ID}", "source_type": "upload",
            "url": f"https://bizmap.example.test/sources/uploads/{UPLOAD_ID}", "text": "Synthetic upload decision",
            "provider_scope": {"provider": "upload", "connection": "uploads", "resource_id": UPLOAD_ID}}


def test_an_upload_is_approved_by_the_same_id_in_its_url_scope_and_source_id():
    row = upload_document()
    part = {**row, "source_id": row["source_id"] + ":2"}
    payload = {"revision": "a" * 64, "records": [row, part]}
    assert graph.snapshot(payload, workspace_sources=True)["principal"] == graph.WORKSPACE_PRINCIPAL
    with pytest.raises(ValueError):
        graph.snapshot(payload)
    corpus = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [row]}, workspace_sources=True))
    results = {"graph": [], "results": [{"url": row["url"], "text": "Grounded", "matched": []}]}
    assert [r["url"] for r in graph.safe_results(results, corpus, workspace_sources=True)["results"]] == [row["url"]]


OTHER = "fedcba9876543210fedcba9876543210"


@pytest.mark.parametrize("changes", (
    {"url": f"https://bizmap.example.test/sources/uploads/{OTHER}"},
    {"url": f"https://bizmap.example.test/sources/uploads/{UPLOAD_ID}?x=1"},
    {"url": f"https://bizmap.example.test/sources/uploads/{UPLOAD_ID}#a"},
    {"url": f"https://user@bizmap.example.test/sources/uploads/{UPLOAD_ID}"},
    {"url": f"http://bizmap.example.test/sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://./sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://-/sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://bizmap-.example.test/sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://bizmap.example.test:0/sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://bizmap.example.test:65536/sources/uploads/{UPLOAD_ID}"},
    {"url": "https://" + ".".join(["a" * 63] * 4) + f"/sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://bizmap.123/sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://999.999.999.999/sources/uploads/{UPLOAD_ID}"},
    {"url": f"https://bizmap.example.test/sources/documents/{UPLOAD_ID}"},
    {"url": "https://bizmap.example.test/sources/uploads/" + UPLOAD_ID.upper()},
    {"source_id": f"upload:{OTHER}"},
    {"source_id": f"upload:{UPLOAD_ID}:0"},
    {"source_type": "docs"},
    {"record_kind": "summary"},
    {"provider_scope": {"provider": "upload", "connection": "other", "resource_id": UPLOAD_ID}},
    {"provider_scope": {"provider": "upload", "connection": "uploads", "resource_id": OTHER}},
    {"provider_scope": {"provider": "drive", "connection": "uploads", "resource_id": UPLOAD_ID}},
    {"provider_scope": None},
))
def test_an_upload_with_a_mismatched_identity_is_rejected(changes):
    with pytest.raises(ValueError):
        graph.snapshot({"revision": "a" * 64, "records": [upload_document() | changes]}, workspace_sources=True)


@pytest.mark.parametrize("origin", ("https://192.168.0.10:8443", "https://[::1]:8443", "https://[2001:db8::1]", "https://bizmap.example.test"))
def test_an_upload_from_an_ip_or_host_name_origin_is_approved(origin):
    row = upload_document() | {"url": f"{origin}/sources/uploads/{UPLOAD_ID}"}
    assert graph.snapshot({"revision": "a" * 64, "records": [row]}, workspace_sources=True)["principal"] == graph.WORKSPACE_PRINCIPAL


def test_an_upload_outside_a_workspace_snapshot_is_refused_by_the_corpus():
    snapshot = {"principal": "company-reader", "records": [upload_document()]}
    with pytest.raises(ValueError):
        context.Corpus(snapshot)


def test_only_authorized_slack_sources_and_canonical_links():
    payload = {"revision": "a" * 64, "records": [record()]}
    graph.snapshot(payload)
    for url in ("https://example.slack.com/archives/D123/p123", "https://evil.example/archives/C123/p123",
                "https://example.slack.com/archives/C123/p123?x=1"):
        payload["records"][0]["url"] = url
        with pytest.raises(ValueError):
            graph.snapshot(payload)
    payload["records"][0] = record()
    payload["records"][0]["slack_conversation"]["is_private"] = True
    with pytest.raises(ValueError):
        graph.snapshot(payload)


def test_bizmap_snapshots_carry_the_people_directory_and_reject_the_author_name_shape():
    people = {"U1": {"name": "김민수", "aliases": ["minsu"]}}
    row = {**record(), "person_id": "U1"}
    del row["author"]
    assert graph.snapshot({"revision": "a" * 64, "records": [row], "people": people})["people"] == people
    with pytest.raises(ValueError):
        graph.snapshot({"revision": "a" * 64, "records": [row]})
    old = {key: value for key, value in record().items() if key != "person_id"}
    with pytest.raises(ValueError, match="person_id"):
        graph.snapshot({"revision": "a" * 64, "records": [old], "people": people})


def test_workspace_sources_are_explicitly_enabled_and_canonical():
    drive, notion = (workspace_document(provider) for provider in ("drive", "notion"))
    notion["url"] = "https://www.notion.so/aa99bb00-cc11-dd22-ee33-ff44aa55bb66"
    drive["source_id"] += ":2"
    payload = {"revision": "a" * 64, "records": [record(), drive, notion]}
    assert graph.snapshot(payload, workspace_sources=True)["principal"] == graph.WORKSPACE_PRINCIPAL
    with pytest.raises(ValueError):
        graph.snapshot(payload)


@pytest.mark.parametrize(("provider", "changes"), (
    ("drive", {"url": "https://drive.google.com/file/d/Test_Folder-12/view?usp=sharing"}),
    ("drive", {"url": "https://drive.google.com.evil.example/file/d/Test_Folder-12/view"}),
    ("drive", {"source_id": "drive:other"}),
    ("drive", {"source_id": "drive:Test_Folder-12:0"}),
    ("drive", {"source_type": "notion"}),
    ("drive", {"provider_scope": None}),
    ("notion", {"url": "https://www.notion.so/page-aa99bb00cc11dd22ee33ff44aa55bb66"}),
    ("notion", {"url": "https://www.notion.so/aa99bb00cc11dd22ee33ff44aa55bb66#heading"}),
    ("notion", {"record_kind": "summary"}),
    ("notion", {"provider_scope": {
        "provider": "notion", "connection": "secret?parameter", "resource_id": "aa99bb00cc11dd22ee33ff44aa55bb66",
    }}),
))
def test_workspace_rejects_invalid_document_identity(provider, changes):
    with pytest.raises(ValueError):
        graph.snapshot({"revision": "a" * 64, "records": [workspace_document(provider) | changes]},
                       workspace_sources=True)


def test_output_sources_come_only_from_snapshot():
    corpus = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [record()]}))
    result = {"graph": [{"kind": "entity", "name": "Example", "description": "Derived", "sources": [
        {"url": record()["url"], "title": "untrusted"}, {"url": "https://evil.example", "title": "evil"}]}],
        "results": [{"url": record()["url"], "title": "untrusted", "text": "Original", "matched": []}]}
    safe = graph.safe_results(result, corpus)
    assert safe["graph"][0]["sources"] == [{"url": record()["url"], "title": "Synthetic"}]
    assert safe["results"][0]["title"] == "Synthetic"


def test_graph_relations_reach_bizmap_with_their_relation_types():
    corpus = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [record()]}))
    result = {"graph": [{"kind": "relationship", "source": "김민수", "target": "과제", "relation_types": ["담당", "참여"], "directed": True,
                         "description": "Derived", "sources": [{"url": record()["url"]}]}], "results": []}
    item = graph.safe_results(result, corpus)["graph"][0]
    assert (item["from"], item["to"], item["relation_types"], item["directed"]) == ("김민수", "과제", ["담당", "참여"], True)


def test_workspace_search_outputs_only_snapshot_canonical_document_links():
    row = workspace_document("drive")
    extra = workspace_document("notion")["url"]
    corpus = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [row]}, workspace_sources=True))
    results = {"graph": [{"kind": "entity", "description": "Synthetic claim", "sources": [
        {"url": row["url"]}, {"url": extra}]}],
        "results": [{"url": row["url"], "text": "Grounded text", "matched": []}, {"url": extra, "text": "Other text", "matched": []}]}
    filtered = graph.safe_results(results, corpus, workspace_sources=True)
    assert filtered["graph"][0]["sources"] == [{"url": row["url"], "title": row["title"]}]
    assert [r["url"] for r in filtered["results"]] == [row["url"]]
    assert graph.safe_results(results, corpus) == {"graph": [], "results": []}


def test_build_without_a_model_profile_is_rejected(tmp_path):
    with pytest.raises(graph.ModelSettingsFailure):
        asyncio.run(graph.build(tmp_path, {"revision": "a" * 64, "records": [record()]}, profile=None))
    assert not (tmp_path / "ready.json").exists()


def test_search_rejects_a_generation_without_a_profile(tmp_path):
    graph.private_textbooks.write(tmp_path / "ready.json", {})
    with pytest.raises(graph.ModelSettingsFailure):
        asyncio.run(graph.search(tmp_path, {"query": "Synthetic decision"}))


def test_a_generation_built_under_another_business_profile_refuses_search_as_an_invalid_generation(tmp_path, monkeypatch):
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    fields = graph.approved_model_fields(SETTINGS)
    with monkeypatch.context() as earlier:
        earlier.setitem(graph.context.EXTRACTION_PROFILES, "business", {"language": "Korean", "entity_types_guidance": "earlier"})
        graph.private_textbooks.write(root / "ready.json", {"profile_id": graph.profile_id(fields)})
    graph.private_textbooks.write(root / "model-config.json", fields)
    with pytest.raises(graph.ModelSettingsFailure) as refused:
        asyncio.run(graph.search(root, {"query": "Synthetic decision"}))
    assert refused.value.code == "graph_generation_model_invalid"


def test_a_generation_without_a_profile_id_or_readable_model_config_is_invalid_not_a_settings_failure(tmp_path, profile):
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)
    with pytest.raises(graph.ModelSettingsFailure) as refused:
        graph.frozen_model(root, {}, profile)
    assert refused.value.code == "graph_generation_model_invalid"
    with pytest.raises(graph.ModelSettingsFailure) as refused:
        graph.frozen_model(root, {"profile_id": profile[0]}, profile)
    assert refused.value.code == "graph_generation_model_invalid"


def test_a_previous_generation_without_a_profile_id_is_invalid_for_build_batch(tmp_path, profile):
    previous = tmp_path / "previous"
    (previous / "index").mkdir(parents=True, mode=0o700)
    graph.private_textbooks.write(previous / "ready.json", {})
    request = {"revision": "a" * 64, "build": "build-a", "records": [record()], "previous": str(previous)}
    with patch.object(graph, "previous_index", return_value=(previous / "index", {})):
        with pytest.raises(graph.ModelSettingsFailure) as refused:
            asyncio.run(graph.build_batch(tmp_path / "next", request, profile=profile))
    assert refused.value.code == "graph_generation_model_invalid"


def fake_building(effect=None, corpus=None, rag=None):
    @asynccontextmanager
    async def building(*args, **kwargs):
        building.calls.append(SimpleNamespace(args=args, kwargs=kwargs))
        if effect:
            await effect(*args, **kwargs)
        with patch.object(graph, "write_project_evidence", AsyncMock()):
            yield None, corpus, rag
    building.calls = []
    return building


def test_failed_build_leaves_no_ready_candidate(tmp_path, profile):
    async def fail(*args, **kwargs):
        (tmp_path / "index").mkdir()
        raise RuntimeError("synthetic sensitive details")
    with patch.object(graph.context, "building", fake_building(fail)):
        with pytest.raises(RuntimeError):
            asyncio.run(graph.build(tmp_path, {"revision": "a" * 64, "records": [record()]}, profile=profile))
    assert not (tmp_path / "index").exists()
    assert not (tmp_path / "ready.json").exists()


def test_build_failure_reports_only_failure_category_and_last_progress(tmp_path, profile):
    async def fail(_source, index, models, **_kwargs):
        index.mkdir()
        (index / "progress.json").write_text('{"completed_sources": 1, "total_sources": 2}')
        models.record_receipt({"call": 1, "status": "failed_cost_unknown", "error_type": "ReadTimeout"})
        raise RuntimeError("private diagnostic")

    with patch.object(graph.context, "building", fake_building(fail)):
        with pytest.raises(graph.BuildFailure) as raised:
            asyncio.run(graph.build(tmp_path, {"revision": "a" * 64, "records": [record()]}, profile=profile))
    assert raised.value.result == {"error": "local_model_timeout", "processed_count": 1, "total_count": 2}
    assert not (tmp_path / "index").exists()


def published_generation(path, rows, profile, principal="private-slack-owner", config=None, people=None):
    path.mkdir(mode=0o700)
    index = path / "index"
    index.mkdir(mode=0o700)
    workspace = index / "index" / "company-context"
    workspace.mkdir(mode=0o700, parents=True)
    (path / "ready.json").write_text(json.dumps({"profile_id": profile[0]}))
    prior = {"principal": principal, "records": rows, "extraction_profile": graph.EXTRACTION_PROFILE, **({"people": people} if people else {})}
    if config is None:
        config = graph.context.index_config(SimpleNamespace(config=profile[1]), graph.context.Corpus(prior))
    (index / "ready.json").write_text(json.dumps({"snapshot": graph.context.digest(prior), "config": config}))
    (index / "snapshot.json").write_text(json.dumps(prior))
    return path


def test_batch_reuses_verified_generation_and_preserves_unchanged_record_identity(tmp_path, profile):
    original = record()
    edited = {**record(), "source_id": "slack:2", "url": "https://example.slack.com/archives/C123/p124"}
    previous = published_generation(tmp_path / "previous", [original, edited], profile)
    edited = {**edited, "text": "Changed body", "collected_at": "2026-02-01T00:00:00+00:00"}
    refreshed = {**original, "collected_at": edited["collected_at"]}
    added = {**record(), "source_id": "slack:3", "url": "https://example.slack.com/archives/C123/p125"}
    candidate = tmp_path / "candidate"
    candidate.mkdir(mode=0o700)
    graph_store = SimpleNamespace(get_all_nodes=AsyncMock(return_value=[]), get_all_edges=AsyncMock(return_value=[]))
    rag = SimpleNamespace(chunk_entity_relation_graph=graph_store)
    corpus = SimpleNamespace(records=[original, edited, added], chunks=[1, 2, 3])
    build = fake_building(corpus=corpus, rag=rag)
    with patch.object(graph.context, "building", build), patch.object(graph.context, "save_responses"):
        result = asyncio.run(graph.build_batch(candidate, {"revision": "a" * 64, "build": "build-a",
                             "records": [refreshed, edited, added], "previous": str(previous)}, profile=profile))
    assert build.calls[-1].args[0]["records"] == [original, edited, added]
    assert build.calls[-1].kwargs["previous"] == previous / "index"
    assert result["source_count"] == 3
    assert (result["indexed"], result["retained"], result["remaining"]) == (["slack:1", "slack:2", "slack:3"], [], 0)
    assert json.loads((candidate / "ready.json").read_text()) == {
        key: value for key, value in result.items() if key not in ("indexed", "retained", "remaining", "remaining_redo", "stages")}


def planned_batch(candidate, request, profile, workspace_sources=False):
    candidate.mkdir(mode=0o700)
    request = {"build": "build-1", **request}
    seen = {}

    async def build(source, index, models, *, previous, parallelism, **_):
        seen.update(records=source["records"], previous=previous,
                    progress=json.loads((candidate / "build-progress.json").read_text()))

    graph_store = SimpleNamespace(get_all_nodes=AsyncMock(return_value=[]), get_all_edges=AsyncMock(return_value=[]))
    corpus = SimpleNamespace(records=request["records"], chunks=[])
    with patch.object(graph.context, "building", fake_building(build, corpus, SimpleNamespace(chunk_entity_relation_graph=graph_store))), \
            patch.object(graph.context, "save_responses"):
        result = asyncio.run(graph.build_batch(candidate, request, profile=profile, workspace_sources=workspace_sources))
    assert not (candidate / "build-progress.json").exists()
    return seen, result


def message(number, sent, text="A synthetic message"):
    return {**record(), "source_id": f"slack:{number}", "url": f"https://example.slack.com/archives/C123/p12{number}",
            "occurred_at": sent, "text": text}


def test_batch_builds_changed_records_before_newer_new_ones_and_withdraws_later_text_changes_until_built(
        tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    kept = message(1, "2024-01-01T00:00:00+00:00")
    old = message(2, "2025-01-02T09:00:00+00:00")
    older = message(5, "2023-01-01T00:00:00+00:00")
    oldest = message(6, "2022-01-01T00:00:00+00:00", text="API key sk-live-secret")
    previous = published_generation(tmp_path / "previous", [kept, old, older, oldest], profile)
    changed = {**old, "text": "Changed body"}
    renamed = {**older, "title": "Renamed channel"}
    redacted = {**oldest, "text": "[removed]"}
    newest = message(3, "2026-11-30T18:00:00+09:00")
    undated = message(4, None)
    seen, result = planned_batch(tmp_path / "candidate", {
        "revision": "a" * 64, "previous": str(previous),
        "records": [undated, kept, redacted, renamed, changed, newest]}, profile)
    assert seen["records"] == [kept, changed, older]
    assert seen["previous"] == previous / "index"
    assert (result["indexed"], result["retained"], result["remaining"]) == (["slack:1", "slack:2"], ["slack:5"], 4)
    assert seen["progress"] == {"processed_count": 1, "batch_total": 2, "retained_count": 1, "total_count": 6}



def test_a_batch_alternates_withdrawn_and_new_records_and_takes_records_whose_published_version_stays_last(
        tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 3)
    renamed, edited, older = (message(1, "2026-12-01T00:00:00+00:00"), message(2, "2021-01-01T00:00:00+00:00"),
                              message(3, "2020-01-01T00:00:00+00:00"))
    previous = published_generation(tmp_path / "previous", [renamed, edited, older], profile)
    published = renamed
    renamed, edited, older = {**renamed, "title": "Renamed channel"}, {**edited, "text": "Changed body"}, {**older, "text": "Changed"}
    added, waiting = message(4, "2025-01-01T00:00:00+00:00"), message(5, "2024-01-01T00:00:00+00:00")
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                                          "records": [renamed, older, edited, waiting, added]}, profile)
    assert seen["records"] == [edited, added, older, published]
    assert (result["indexed"], result["retained"], result["remaining"], result["remaining_redo"]) == (
        ["slack:2", "slack:4", "slack:3"], ["slack:1"], 2, 1)


def publishing(profile):
    async def build(source, index, models, **_):
        prior = {key: source[key] for key in ("principal", "records", "extraction_profile", "people") if key in source}
        index.mkdir(mode=0o700)
        (index / "index" / "company-context").mkdir(mode=0o700, parents=True)
        config = graph.context.index_config(SimpleNamespace(config=profile[1]), graph.context.Corpus(prior))
        (index / "ready.json").write_text(json.dumps({"snapshot": graph.context.digest(prior), "config": config}))
        (index / "snapshot.json").write_text(json.dumps(prior))
    return build


def consecutive_batches(tmp_path, profile, previous, request, names):
    replies, built = [], []
    for name in names:
        candidate = tmp_path / name
        candidate.mkdir(mode=0o700)
        effect = publishing(profile)

        async def build(source, index, models, **kwargs):
            built.append(source["records"])
            await effect(source, index, models, **kwargs)

        graph_store = SimpleNamespace(get_all_nodes=AsyncMock(return_value=[]), get_all_edges=AsyncMock(return_value=[]))
        corpus = SimpleNamespace(records=request["records"], chunks=[])
        with patch.object(graph.context, "building", fake_building(build, corpus, SimpleNamespace(chunk_entity_relation_graph=graph_store))), \
                patch.object(graph.context, "save_responses"):
            replies.append(asyncio.run(graph.build_batch(candidate, {**request, "previous": str(previous)}, profile=profile)))
        previous = candidate
    return replies, built


def test_a_record_an_earlier_batch_withdrew_stays_a_record_to_rebuild_in_the_next_batch(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    old = [message(n, f"2020-01-0{n}T00:00:00+00:00") for n in (1, 2, 3)]
    previous = published_generation(tmp_path / "previous", old, profile)
    edited = [{**row, "text": "Changed body"} for row in old]
    added = [message(8, "2026-11-01T00:00:00+00:00"), message(9, "2026-12-01T00:00:00+00:00")]
    request = {"revision": "a" * 64, "build": "build-1", "records": [*edited, *added]}
    replies, built = consecutive_batches(tmp_path, profile, previous, request, ("first", "second"))
    assert [(reply["indexed"], reply["remaining"], reply["remaining_redo"]) for reply in replies] == [
        (["slack:3"], 4, 2), (["slack:3", "slack:9"], 3, 2)]
    assert built[1] == [edited[2], added[1]]


def test_batches_of_one_record_take_withdrawn_and_new_records_in_turn(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    old = [message(n, f"2020-01-0{n}T00:00:00+00:00") for n in (1, 2)]
    previous = published_generation(tmp_path / "previous", old, profile)
    edited = [{**row, "text": "Changed body"} for row in old]
    added = [message(8, "2026-11-01T00:00:00+00:00"), message(9, "2026-12-01T00:00:00+00:00")]
    request = {"revision": "a" * 64, "build": "build-1", "records": [*edited, *added]}
    replies, _ = consecutive_batches(tmp_path, profile, previous, request, ("first", "second", "third", "fourth"))
    assert [reply["indexed"][-1] for reply in replies] == ["slack:2", "slack:9", "slack:1", "slack:8"]



def test_a_build_that_leaves_nothing_starts_the_next_build_with_withdrawn_records(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 2)
    old = message(1, "2020-01-01T00:00:00+00:00")
    previous = published_generation(tmp_path / "previous", [old], profile)
    planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                           "records": [{**old, "text": "Changed body"}, message(2, "2026-01-01T00:00:00+00:00")]}, profile)
    assert json.loads((tmp_path / "candidate" / graph.BATCH_PLAN).read_text()) == {"withdrawn": [], "next": "withdrawn"}


def broken_plan(path, kind):
    if kind == "symlink":
        (path.parent / "elsewhere.json").write_text(json.dumps({"withdrawn": [], "next": "new"}))
        path.symlink_to(path.parent / "elsewhere.json")
    elif kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        path.write_text({"malformed": "{", "shape": json.dumps({"withdrawn": "slack:1", "next": "new"})}[kind])


@pytest.mark.parametrize("kind", ("symlink", "directory", "fifo", "malformed", "shape"))
def test_a_batch_refuses_a_previous_generation_whose_batch_plan_is_not_a_plan(tmp_path, profile, kind):
    previous = published_generation(tmp_path / "previous", [message(1, "2020-01-01T00:00:00+00:00")], profile)
    broken_plan(previous / graph.BATCH_PLAN, kind)
    with pytest.raises(graph.BuildFailure) as failure:
        planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                               "records": [message(2, "2026-01-01T00:00:00+00:00")]}, profile)
    assert failure.value.frames.splitlines()[0] == "ValueError" and "in batch_plan" in failure.value.frames


def test_a_batch_that_cannot_reuse_the_previous_generation_ignores_its_batch_plan(tmp_path, profile):
    old = message(1, "2020-01-01T00:00:00+00:00")
    previous = published_generation(tmp_path / "previous", [old], profile, config={"engine": "an earlier release"})
    broken_plan(previous / graph.BATCH_PLAN, "malformed")
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous), "records": [old]}, profile)
    assert seen["records"] == [old] and result["remaining"] == 0


SCANNED = [{"start": 0, "end": 11}]


@pytest.mark.parametrize("before, after", ((None, SCANNED), (SCANNED, None), (SCANNED, [{"start": 2, "end": 9}])))
def test_a_record_whose_ocr_ranges_alone_changed_takes_no_batch_slot_and_is_published_with_its_new_ranges(
        tmp_path, profile, monkeypatch, before, after):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    published = message(1, "2024-01-01T00:00:00+00:00") | ({"ocr_spans": before} if before else {})
    previous = published_generation(tmp_path / "previous", [published], profile)
    captured = {key: value for key, value in published.items() if key != "ocr_spans"} | (
        {"ocr_spans": after} if after else {}) | {"collected_at": "2026-02-01T00:00:00+00:00"}
    added = message(2, "2026-01-01T00:00:00+00:00")
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                                          "records": [captured, added]}, profile)
    assert seen["records"] == [captured | {"collected_at": published["collected_at"]}, added]
    assert (result["indexed"], result["retained"], result["remaining"]) == (["slack:1", "slack:2"], [], 0)


@pytest.mark.parametrize("before, after", (("@김민수 확인", "<@U1> 확인"), ("<@U1> 확인", "@김민수 확인")))
def test_a_record_whose_text_only_renders_the_same_keeps_its_published_text_and_ranges(tmp_path, profile, monkeypatch, before,
                                                                                        after):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    people = {"U1": {"name": "김민수", "aliases": []}}
    published = message(1, "2024-01-01T00:00:00+00:00", text=before)
    previous = published_generation(tmp_path / "previous", [published], profile, people=people)
    captured = published | {"text": after, "ocr_spans": [{"start": 0, "end": len(after)}]}
    added = message(2, "2026-01-01T00:00:00+00:00")
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                                          "records": [captured, added], "people": people}, profile)
    assert seen["records"] == [published, added]
    assert (result["indexed"], result["retained"], result["remaining"]) == (["slack:1", "slack:2"], [], 0)


def test_a_changed_real_name_counts_toward_the_batch_and_is_not_retained(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    people = {"U1": {"name": "김민수", "aliases": []}, "U2": {"name": "홍길동", "aliases": []}}
    authored = {**message(1, "2026-01-03T00:00:00+00:00"), "person_id": "U1"}
    mentioning = message(2, "2026-01-02T00:00:00+00:00", text="<@U1> 확인 부탁해요")
    other = {**message(3, "2026-01-01T00:00:00+00:00"), "person_id": "U2"}
    for row in (authored, other):
        del row["author"]
    previous = published_generation(tmp_path / "previous", [authored, mentioning, other], profile, people=people)
    renamed = {**people, "U1": {"name": "김민수(퇴사)", "aliases": []}}
    seen, result = planned_batch(tmp_path / "candidate", {
        "revision": "a" * 64, "previous": str(previous), "people": renamed, "records": [authored, mentioning, other]}, profile)
    assert seen["records"] == [other, authored]
    assert (result["indexed"], result["retained"], result["remaining"]) == (["slack:3", "slack:1"], [], 1)


def test_a_document_that_only_gains_its_modification_time_keeps_its_extraction(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    undated = {**workspace_document("drive"), "source_revision": "r1"}
    previous = published_generation(tmp_path / "previous", [undated], profile, principal=graph.WORKSPACE_PRINCIPAL)
    dated = {**undated, "updated_at": "2026-11-30T09:00:00+00:00", "collected_at": "2026-12-06T00:00:00+00:00"}
    added = workspace_document("notion")
    seen, result = planned_batch(tmp_path / "candidate", {
        "revision": "a" * 64, "previous": str(previous), "records": [dated, added]}, profile, workspace_sources=True)
    assert seen["records"] == [undated, added]
    assert (result["indexed"], result["retained"], result["remaining"]) == ([undated["source_id"], added["source_id"]], [], 0)


def test_a_workspace_snapshot_of_150_million_characters_fits_the_bound():
    document = workspace_document("drive")
    body = "계약 검토 일정과 납품 요구 " * 125_000
    rows = [{**document, "source_id": f"drive:Doc{number}", "url": f"https://drive.google.com/file/d/Doc{number}/view",
             "text": body, "provider_scope": {**document["provider_scope"], "resource_id": f"Doc{number}"}}
            for number in range(75)]
    graph.snapshot({"revision": "a" * 64, "records": rows}, workspace_sources=True)


def test_a_first_batch_takes_the_newest_documents_by_their_last_modification(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 2)
    older, newer = workspace_document("drive"), workspace_document("notion")
    older["updated_at"], newer["updated_at"] = "2025-01-02T09:00:00Z", "2026-11-30T09:00:00.000Z"
    slack = message(1, "2026-06-01T00:00:00+00:00")
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "records": [older, slack, newer]},
                                 profile, workspace_sources=True)
    assert seen["records"] == [newer, slack] and seen["previous"] is None
    assert (result["retained"], result["remaining"]) == ([], 1)


def chunked_message(number, sent):
    row = message(number, sent)
    return {**row, "chunking": "slack-messages-v1",
            "message_spans": [{"ts": "1.0", "url": row["url"], "person_id": None, "author": None, "start": 0, "end": len(row["text"])}]}


def test_batches_over_records_with_and_without_slack_chunking_finish(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    plain, chunked = message(1, "2026-01-01T00:00:00+00:00"), chunked_message(2, "2024-01-01T00:00:00+00:00")
    request = {"revision": "a" * 64, "records": [plain, chunked]}
    seen, first = planned_batch(tmp_path / "first", request, profile)
    assert (seen["records"], first["remaining"]) == ([plain], 1)
    previous = published_generation(tmp_path / "previous", [plain], profile)
    seen, second = planned_batch(tmp_path / "second", {**request, "previous": str(previous)}, profile)
    assert (seen["records"], seen["previous"], second["remaining"]) == ([plain, chunked], previous / "index", 0)


def test_a_previous_generation_built_with_another_index_configuration_is_rebuilt_in_batches(
        tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    kept, other, newer = (message(1, "2024-01-01T00:00:00+00:00"), message(3, "2023-01-01T00:00:00+00:00"),
                          message(2, "2026-11-30T09:00:00+00:00"))
    previous = published_generation(tmp_path / "previous", [kept, other], profile, config={"engine": "an earlier release"})
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                                          "records": [kept, other, newer]}, profile)
    assert seen["records"] == [kept] and seen["previous"] is None
    assert (result["indexed"], result["retained"], result["remaining"], result["remaining_redo"]) == (["slack:1"], [], 2, 1)


def test_a_batch_that_only_withdraws_records_builds_once(tmp_path, profile):
    kept, withdrawn = message(1, "2024-01-01T00:00:00+00:00"), message(2, "2025-01-01T00:00:00+00:00")
    previous = published_generation(tmp_path / "previous", [kept, withdrawn], profile)
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                                          "records": [kept]}, profile)
    assert seen["records"] == [kept]
    assert (result["indexed"], result["retained"], result["remaining"]) == (["slack:1"], [], 0)


@pytest.mark.parametrize("kind", ("relative", "self", "outside", "symlink", "unready", "tampered", "public"))
def test_batch_rejects_unverified_previous_generation(tmp_path, kind, profile):
    candidate = tmp_path / "candidate"
    candidate.mkdir(mode=0o700)
    previous = published_generation(tmp_path / "previous", [record()], profile)
    if kind == "relative":
        previous = previous.name
    elif kind == "self":
        previous = candidate
    elif kind == "outside":
        previous = previous / "index"
    elif kind == "symlink":
        link = tmp_path / "symlink"
        link.symlink_to(previous, target_is_directory=True)
        previous = link
    elif kind == "unready":
        (previous / "ready.json").unlink()
    elif kind == "tampered":
        (previous / "index" / "snapshot.json").write_text(json.dumps({"records": []}))
    elif kind == "public":
        previous.chmod(0o755)
    build = fake_building()
    with patch.object(graph.context, "building", build):
        with pytest.raises(ValueError):
            asyncio.run(graph.build_batch(candidate, {"revision": "a" * 64, "build": "build-a",
                                 "records": [record()], "previous": str(previous)}, profile=profile))
    assert not build.calls
    assert not (candidate / "index").exists()


def test_failed_batch_does_not_touch_previous_generation(tmp_path, profile):
    previous = published_generation(tmp_path / "previous", [record()], profile)
    before = (previous / "index" / "snapshot.json").read_bytes()
    candidate = tmp_path / "candidate"
    candidate.mkdir(mode=0o700)

    async def fail(source, index, models, *, previous, parallelism):
        index.mkdir()
        raise RuntimeError("synthetic failure")

    with patch.object(graph.context, "building", fake_building(fail)):
        with pytest.raises(RuntimeError):
            asyncio.run(graph.build_batch(candidate, {"revision": "a" * 64, "build": "build-a",
                                 "records": [record()], "previous": str(previous)}, parallelism=2, profile=profile))
    assert (previous / "ready.json").is_file()
    assert (previous / "index" / "snapshot.json").read_bytes() == before
    assert not (candidate / "index").exists()
    assert not (candidate / "ready.json").exists()


def test_cli_dispatches_build_batch(tmp_path, monkeypatch):
    payload = {"revision": "a" * 64, "records": [record()]}
    monkeypatch.setattr(sys, "argv", ["private_slack_graph", "--root", str(tmp_path), "--parallelism", "2", "build-batch"])
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(payload)))
    monkeypatch.setattr(graph.os, "umask", lambda _: None)
    with patch.object(graph, "build_batch", new_callable=AsyncMock, return_value={"source_count": 1}) as batch:
        assert graph.main() == {"source_count": 1}
    batch.assert_awaited_once_with(tmp_path, payload, profile=None, parallelism=2, workspace_sources=False)


def run_cli(root, monkeypatch, capsys, failure):
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps({"records": [record()]})))
    monkeypatch.setattr(graph.os, "umask", lambda _: None)
    args = SimpleNamespace(root=str(root), model_settings_root=None, parallelism=1, workspace_sources=False,
                           command="build")
    with patch.object(graph, "build", new_callable=AsyncMock, side_effect=failure), pytest.raises(SystemExit) as end:
        graph.cli(args)
    assert end.value.code == 1
    return capsys.readouterr().out


def chained_failure(*_args, **_kwargs):
    try:
        raise KeyError("synthetic private entity")
    except KeyError as cause:
        raise RuntimeError("synthetic private channel") from cause


def test_an_unexpected_failure_answers_its_exception_type_and_logs_frames_without_source_text(
        tmp_path, monkeypatch, capsys):
    out = run_cli(tmp_path / "graph", monkeypatch, capsys, chained_failure)
    assert out == json.dumps({"error": "slack_graph_failed", "exception": "RuntimeError"}) + "\n"
    log = tmp_path / graph.FAILURE_LOG
    report = log.read_text()
    assert "synthetic private entity" not in report and "synthetic private channel" not in report
    assert report.count("RuntimeError") == 1 and report.count("KeyError") == 1
    assert re.search(r"^ +\S*private_slack_graph\.py:\d+ in cli$", report, re.MULTILINE)
    assert re.search(r"^ +\S*test_private_slack_graph\.py:\d+ in chained_failure$", report, re.MULTILINE)
    assert log.stat().st_mode & 0o777 == 0o600
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+\+00:00 build", report.splitlines()[0])


UNEXPECTED_ANSWER = json.dumps({"error": "slack_graph_failed", "exception": "RuntimeError"}) + "\n"


def test_the_failure_log_goes_beside_the_root_the_command_resolves_and_never_beside_a_relative_one(
        tmp_path, monkeypatch, capsys):
    (tmp_path / "graph").mkdir(mode=0o700)
    (tmp_path / "graph" / "sub").mkdir()
    assert run_cli(tmp_path / "graph" / "sub" / "..", monkeypatch, capsys, chained_failure) == UNEXPECTED_ANSWER
    assert (tmp_path / graph.FAILURE_LOG).exists() and not (tmp_path / "graph" / "sub" / graph.FAILURE_LOG).exists()
    work = tmp_path / "work"
    (work / "graph").mkdir(parents=True)
    monkeypatch.chdir(work / "graph")
    for root in ("graph", "", "."):
        run_cli(root, monkeypatch, capsys, chained_failure)
    assert list(work.rglob(graph.FAILURE_LOG)) == []


class Blocked(Exception):
    pass


@contextmanager
def deadline(seconds=2):
    def expire(*_args):
        raise Blocked

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_a_fifo_in_place_of_the_failure_log_neither_blocks_the_reply_nor_takes_the_report(
        tmp_path, monkeypatch, capsys):
    os.mkfifo(tmp_path / graph.FAILURE_LOG)
    with deadline():
        assert run_cli(tmp_path / "graph", monkeypatch, capsys, chained_failure) == UNEXPECTED_ANSWER
    assert stat.S_ISFIFO((tmp_path / graph.FAILURE_LOG).stat().st_mode)
    reader = os.open(tmp_path / graph.FAILURE_LOG, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with deadline():
            assert run_cli(tmp_path / "graph", monkeypatch, capsys, chained_failure) == UNEXPECTED_ANSWER
        assert os.read(reader, 4096) == b""
    finally:
        os.close(reader)


def test_a_hard_linked_failure_log_is_skipped_and_its_other_name_keeps_its_text(tmp_path, monkeypatch, capsys):
    other = tmp_path / "other.log"
    other.write_text("synthetic operator note\n")
    os.link(other, tmp_path / graph.FAILURE_LOG)
    assert run_cli(tmp_path / "graph", monkeypatch, capsys, chained_failure) == UNEXPECTED_ANSWER
    assert other.read_text() == "synthetic operator note\n"


def test_a_symlinked_failure_log_is_skipped_and_its_target_keeps_its_text(tmp_path, monkeypatch, capsys):
    target = tmp_path / "target.log"
    target.write_text("synthetic operator note\n")
    (tmp_path / graph.FAILURE_LOG).symlink_to(target)
    assert run_cli(tmp_path / "graph", monkeypatch, capsys, chained_failure) == UNEXPECTED_ANSWER
    assert target.read_text() == "synthetic operator note\n"


def test_a_readable_failure_log_becomes_owner_only_and_keeps_its_earlier_entries(tmp_path, monkeypatch, capsys):
    log = tmp_path / graph.FAILURE_LOG
    log.write_text("synthetic earlier entry\n")
    log.chmod(0o644)
    assert run_cli(tmp_path / "graph", monkeypatch, capsys, chained_failure) == UNEXPECTED_ANSWER
    assert log.read_text().startswith("synthetic earlier entry\n") and "RuntimeError" in log.read_text()
    assert log.stat().st_mode & 0o777 == 0o600


def test_a_failure_log_the_command_cannot_write_still_leaves_the_reply_on_one_line(tmp_path, monkeypatch, capsys):
    (tmp_path / "graph").mkdir(mode=0o700)
    tmp_path.chmod(0o500)
    try:
        out = run_cli(tmp_path / "graph", monkeypatch, capsys, chained_failure)
    finally:
        tmp_path.chmod(0o700)
    assert out == UNEXPECTED_ANSWER
    assert not (tmp_path / graph.FAILURE_LOG).exists()


SOURCE_TEXT_CODE = int.from_bytes(b"synthetic private source text", "big")


@pytest.mark.parametrize("provider_error, logged", [
    ({"code": 503, "type": "server_error"}, ['"provider_error_type": "server_error"', '"provider_error_code": 503']),
    ({"code": SOURCE_TEXT_CODE, "type": "Synthetic private source text"}, []),
])
def test_a_model_http_failure_answers_its_status_and_logs_the_provider_error_type_without_text(
        tmp_path, monkeypatch, capsys, provider_error, logged):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    settings = tmp_path / "settings"
    settings.mkdir(mode=0o700)
    graph.private_textbooks.write(settings / "settings.json", SETTINGS)

    async def post(url, json, headers):
        return httpx.Response(503, request=httpx.Request("POST", url), json={"error": {
            **provider_error, "message": "synthetic private source text",
            "metadata": {"error_type": "provider_unavailable", "raw": "synthetic private source text"}}})

    async def extract_once(_source, index, models, **_kwargs):
        index.mkdir()
        await models.extract("Synthetic prompt")

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps({"revision": "a" * 64, "records": [record()]})))
    monkeypatch.setattr(graph.os, "umask", lambda _: None)
    args = SimpleNamespace(root=str(tmp_path / "graph"), model_settings_root=str(settings), parallelism=1,
                           workspace_sources=False, command="build")
    with (patch.object(graph.context, "building", fake_building(extract_once)),
          patch.object(graph.context.httpx, "AsyncClient", return_value=client), pytest.raises(SystemExit)):
        graph.cli(args)
    assert json.loads(capsys.readouterr().out) == {
        "error": "local_model_http_error", "http_status": 503, "model_role": "chat", "key_source": "none"}
    log = (tmp_path / graph.FAILURE_LOG).read_text()
    assert "local_model_http_error" in log and '"http_status": 503' in log and '"endpoint": "/chat/completions"' in log
    assert all(entry in log for entry in logged) and log.count("provider_error_") == len(logged)
    assert '"error_type": "provider_unavailable"' in log
    assert "synthetic private source text" not in log.lower() and "Synthetic prompt" not in log
    assert str(SOURCE_TEXT_CODE) not in log


@pytest.mark.parametrize("primary, backup, role", [(401, None, "embedding"), (503, 401, "embedding_backup")])
def test_a_failed_embedding_call_answers_the_role_of_the_endpoint_that_refused_it(tmp_path, primary, backup, role):
    config = graph.private_textbooks.model_config(dict(
        graph.private_textbooks.OPENROUTER_DEFAULT, dimensions=3, chat_key="synthetic-chat", embedding_key="synthetic-primary",
        embedding_backup_url=LOCAL, embedding_backup_key="synthetic-secondary"))
    models = graph.ConfiguredModels(config, ingestion=True)

    def respond(request):
        return httpx.Response(primary if request.url.host == "openrouter.ai" else backup, json={"error": {}})

    with patch.object(graph.context, "httpx", wraps=httpx) as client:
        client.AsyncClient.side_effect = lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)
        with pytest.raises(RuntimeError):
            asyncio.run(models.embed(["Synthetic passage"]))
    assert graph.BuildFailure(models.failure_code, tmp_path, models.failure_detail).result == {
        "error": "local_model_http_error", "http_status": 401, "model_role": role, "key_source": "saved"}


@pytest.mark.parametrize("key, status, refusal", [
    ("synthetic-chat", 401, {"http_status": 401, "model_role": "chat", "key_source": "saved"}),
    (None, 401, {"http_status": 401, "model_role": "chat", "key_source": "none"}),
    (None, 599, {"http_status": 599, "model_role": "chat", "key_source": "none"}),
    ("synthetic-chat", 600, {})])
def test_a_refused_chat_call_answers_which_key_it_sent_and_a_status_only_from_400_to_599(tmp_path, key, status, refusal):
    config = graph.private_textbooks.model_config(dict(
        chat_url=LOCAL, embedding_url=LOCAL, chat_model="chat", embedding_model="embed", dimensions=3,
        **({"chat_key": key} if key else {})))
    models = graph.ConfiguredModels(config, ingestion=True)
    sent = []

    def respond(request):
        sent.append(request.headers.get("Authorization"))
        return httpx.Response(status, json={"error": {}})

    with patch.object(graph.context, "httpx", wraps=httpx) as client:
        client.AsyncClient.side_effect = lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)
        with pytest.raises(RuntimeError):
            asyncio.run(models.extract("Synthetic prompt"))
    assert sent == [f"Bearer {key}" if key else None]
    assert graph.BuildFailure(models.failure_code, tmp_path, models.failure_detail).result == {
        "error": "local_model_http_error", **refusal}


def test_a_build_that_fails_inside_the_engine_logs_the_frames_of_its_exception_without_text(
        tmp_path, monkeypatch, capsys):
    settings = tmp_path / "settings"
    settings.mkdir(mode=0o700)
    graph.private_textbooks.write(settings / "settings.json", SETTINGS)
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps({"revision": "a" * 64, "records": [record()]})))
    monkeypatch.setattr(graph.os, "umask", lambda _: None)
    args = SimpleNamespace(root=str(tmp_path / "graph"), model_settings_root=str(settings), parallelism=1,
                           workspace_sources=False, command="build")
    with patch.object(graph.context, "building", fake_building(chained_failure)), pytest.raises(SystemExit):
        graph.cli(args)
    assert json.loads(capsys.readouterr().out) == {"error": "graph_index_failed"}
    log = (tmp_path / graph.FAILURE_LOG).read_text()
    assert "RuntimeError" in log and "KeyError" in log
    assert re.search(r"^ +\S*test_private_slack_graph\.py:\d+ in chained_failure$", log, re.MULTILINE)
    assert "synthetic private" not in log


def test_a_build_that_fails_after_an_ok_reply_answers_no_http_status_and_logs_it(tmp_path, monkeypatch, capsys):
    settings = tmp_path / "settings"
    settings.mkdir(mode=0o700)
    graph.private_textbooks.write(settings / "settings.json", SETTINGS)

    async def post(url, json, headers):
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "stop", "message": {"content": ""}}]})

    async def extract_once(_source, index, models, **_kwargs):
        index.mkdir()
        await models.extract("Synthetic prompt")

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps({"revision": "a" * 64, "records": [record()]})))
    monkeypatch.setattr(graph.os, "umask", lambda _: None)
    args = SimpleNamespace(root=str(tmp_path / "graph"), model_settings_root=str(settings), parallelism=1,
                           workspace_sources=False, command="build")
    with (patch.object(graph.context, "building", fake_building(extract_once)),
          patch.object(graph.context.httpx, "AsyncClient", return_value=client),
          patch.object(graph.context.asyncio, "sleep", AsyncMock()), pytest.raises(SystemExit)):
        graph.cli(args)
    assert json.loads(capsys.readouterr().out) == {"error": "local_extraction_failed"}
    log = (tmp_path / graph.FAILURE_LOG).read_text()
    assert "local_extraction_failed" in log and '"http_status": 200' in log


@pytest.mark.parametrize("failure, answer", [
    (graph.ModelSettingsFailure("graph_model_profile_changed"), {"error": "graph_model_profile_changed"}),
    (graph.BuildFailure("graph_index_failed", Path("/nonexistent")), {"error": "graph_index_failed"}),
])
def test_a_classified_failure_answers_only_its_code(tmp_path, monkeypatch, capsys, failure, answer):
    assert run_cli(tmp_path / "graph", monkeypatch, capsys, failure) == json.dumps(answer) + "\n"


def test_cli_help_advertises_the_commands_to_callers():
    process = subprocess.run([sys.executable, "-B", graph.__file__, "--help"],
                             check=True, capture_output=True, text=True)
    assert ("{build,build-batch,search,answer,projects,profile,serve,build-serve}"
            in process.stdout)
    assert "--model-settings-root" in process.stdout
    assert "--workspace-sources" in process.stdout


def test_configured_profile_returns_only_public_identity(tmp_path):
    root, candidate = tmp_path / "settings", tmp_path / "candidate"
    root.mkdir(mode=0o700)
    openrouter = graph.private_textbooks.OPENROUTER
    configured = {**graph.private_textbooks.OPENROUTER_DEFAULT, "embedding_backup_url": LOCAL,
                  "chat_key": "synthetic secret one", "embedding_key": "synthetic secret two"}
    graph.private_textbooks.write(root / "settings.json", configured)
    cli = [sys.executable, "-B", graph.__file__, "--root", str(candidate), "--model-settings-root", str(root)]
    allowed = subprocess.run([*cli, "profile"], check=True, capture_output=True, text=True)
    body = json.loads(allowed.stdout)
    assert list(body) == ["profile_id", "claim_stage"]
    assert body["claim_stage"] == graph.project_claims.stage(graph.runtime_config(configured))
    assert len(body["profile_id"]) == 64
    assert "secret" not in allowed.stdout


def test_graph_uses_external_endpoint_without_a_flag(tmp_path):
    root = tmp_path / "settings"
    root.mkdir(mode=0o700)
    settings = {"chat_url": "https://api.example.com/v1", "embedding_url": "https://api.example.com/v1",
                "chat_model": "chat", "embedding_model": "embed", "dimensions": 3}
    graph.private_textbooks.write(root / "settings.json", settings)
    profile = graph.configured_profile(root)
    assert profile[1]["chat_url"] == "https://api.example.com/v1"
    help_text = subprocess.run([sys.executable, "-B", graph.__file__, "--help"],
                               check=True, capture_output=True, text=True).stdout
    assert "--permit-external-models" not in help_text


def test_profile_changes_with_the_engine_index_configuration(tmp_path, monkeypatch):
    root = tmp_path / "settings"
    root.mkdir(mode=0o700)
    graph.private_textbooks.write(root / "settings.json", SETTINGS)
    before = graph.configured_profile(root)
    monkeypatch.setattr(graph.context, "ENGINE_VERSION", "another-engine")
    assert graph.configured_profile(root)[0] != before[0]


def test_profile_ignores_the_settings_file_identity_and_the_keys(tmp_path):
    root = tmp_path / "settings"
    root.mkdir(mode=0o700)
    settings = {**SETTINGS, "chat_key": "synthetic-chat"}
    graph.private_textbooks.write(root / "settings.json", settings)
    before = graph.configured_profile(root)
    graph.private_textbooks.write(root / "settings.json", settings)
    assert graph.configured_profile(root)[0] == before[0]
    graph.private_textbooks.write(root / "settings.json", {**settings, "chat_key": "rotated", "embedding_key": "added"})
    assert graph.configured_profile(root)[0] == before[0]
    for change in ({"chat_model": "another"}, {"embedding_model": "another"}, {"dimensions": 512},
                   {"chat_url": "http://other:11434/v1"}):
        graph.private_textbooks.write(root / "settings.json", {**settings, **change})
        assert graph.configured_profile(root)[0] != before[0], change


def test_resaved_settings_keep_a_built_generation_searchable(tmp_path):
    root, generation = tmp_path / "settings", tmp_path / "generation"
    root.mkdir(mode=0o700)
    generation.mkdir(mode=0o700)
    settings = {**SETTINGS, "chat_key": "synthetic-chat"}
    graph.private_textbooks.write(root / "settings.json", settings)
    profile = graph.configured_profile(root)
    fields = graph.approved_model_fields(settings)
    graph.private_textbooks.write(generation / "ready.json", {"profile_id": profile[0]})
    graph.private_textbooks.write(generation / "model-config.json", fields)
    request = {"revision": "a" * 64, "build": "build-a", "records": [record()], "profile_id": profile[0]}
    for saved in (settings, {**settings, "chat_key": "rotated"}):
        graph.private_textbooks.write(root / "settings.json", saved)
        graph.require_profile(request, graph.configured_profile(root))
        assert graph.frozen_model(generation, {"profile_id": profile[0]}, graph.configured_profile(root))["chat_model"] == "chat"
    graph.private_textbooks.write(root / "settings.json", {**settings, "chat_model": "another"})
    with pytest.raises(graph.ModelSettingsFailure, match="graph_model_profile_changed"):
        graph.require_profile(request, graph.configured_profile(root))
    with pytest.raises(graph.ModelSettingsFailure, match="graph_model_profile_changed"):
        graph.frozen_model(generation, {"profile_id": profile[0]}, graph.configured_profile(root))


def test_a_rotated_key_reaches_a_built_generation_and_no_key_is_copied_into_it(tmp_path):
    settings_root, candidate = tmp_path / "settings", tmp_path / "candidate"
    settings_root.mkdir(mode=0o700)
    candidate.mkdir(mode=0o700)
    settings = {**SETTINGS, "embedding_key": "old-key"}
    graph.private_textbooks.write(settings_root / "settings.json", settings)
    profile = graph.configured_profile(settings_root)
    request = {"revision": "a" * 64, "build": "build-a", "records": [record()], "profile_id": profile[0]}
    valid = {"old-key"}
    sent = []

    async def post(url, json, headers):
        sent.append(headers)
        response = httpx.Response(200 if headers.get("Authorization", "")[7:] in valid else 401,
                                  request=httpx.Request("POST", url),
                                  json={"data": [{"index": 0, "embedding": [1] * SETTINGS["dimensions"]}]})
        return response

    async def open_index(_index, models):
        await models.embed(["Synthetic question"])
        return corpus, rag

    graph_store = SimpleNamespace(get_all_nodes=AsyncMock(return_value=[]), get_all_edges=AsyncMock(return_value=[]))
    rag = SimpleNamespace(chunk_entity_relation_graph=graph_store)
    corpus = SimpleNamespace(records={"slack:1": record()}, chunks=[1], principal=graph.SLACK_PRINCIPAL)
    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context, "building", fake_building(corpus=corpus, rag=rag)), \
            patch.object(graph.context, "open_index", open_index), \
            patch.object(graph.context, "save_responses"), \
            patch.object(graph.context, "search", AsyncMock(return_value={"retrieval": {"status": "ready"}})), \
            patch.object(graph.context, "close_engine", new_callable=AsyncMock), \
            patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        asyncio.run(graph.build_batch(candidate, request, profile=profile))
        assert not (candidate / "model-credentials").exists()
        assert "_key" not in (candidate / "model-config.json").read_text()
        valid.clear()
        valid.add("new-key")
        graph.private_textbooks.write(settings_root / "settings.json", {**settings, "embedding_key": "new-key"})
        arguments = SimpleNamespace(root=str(candidate), model_settings_root=str(settings_root), command="search",
                                    parallelism=1, workspace_sources=False)
        with patch.object(graph.sys, "stdin", StringIO('{"query": "Synthetic question"}')):
            assert graph.main(arguments) == {"graph": [], "results": []}
    assert sent[-1] == {"Authorization": "Bearer new-key"}


def test_build_pins_profile_and_search_uses_frozen_models(tmp_path):
    settings_root, candidate = tmp_path / "settings", tmp_path / "candidate"
    settings_root.mkdir(mode=0o700)
    candidate.mkdir(mode=0o700)
    settings_file = settings_root / "settings.json"
    settings = {**SETTINGS, "embedding_key": "synthetic-embedding"}
    graph.private_textbooks.write(settings_file, settings)
    profile = graph.configured_profile(settings_root)
    request = {"revision": "a" * 64, "build": "build-a", "records": [record()], "profile_id": profile[0]}
    graph_store = SimpleNamespace(get_all_nodes=AsyncMock(return_value=[]), get_all_edges=AsyncMock(return_value=[]))
    rag = SimpleNamespace(chunk_entity_relation_graph=graph_store)
    corpus = SimpleNamespace(records={"slack:1": record()}, chunks=[1], principal=graph.SLACK_PRINCIPAL)
    build = fake_building(corpus=corpus, rag=rag)
    with patch.object(graph.context, "building", build), \
            patch.object(graph.context, "open_index", AsyncMock(return_value=(corpus, rag))) as open_index, \
            patch.object(graph.context, "save_responses"), \
            patch.object(graph.context, "search", AsyncMock(return_value={"retrieval": {"status": "ready"}})), \
            patch.object(graph.context, "close_engine", new_callable=AsyncMock):
        result = asyncio.run(graph.build_batch(candidate, request, profile=profile))
        assert isinstance(build.calls[-1].args[2], graph.ConfiguredModels)
        assert result["profile_id"] == profile[0]
        graph.private_textbooks.write(settings_file, {**settings, "chat_model": "another-chat"})
        changed = graph.configured_profile(settings_root)
        assert changed[0] != profile[0]
        with pytest.raises(graph.ModelSettingsFailure, match="graph_model_profile_changed"):
            asyncio.run(graph.build_batch(tmp_path / "second", request, profile=changed))
        assert len(build.calls) == 1
        assert asyncio.run(graph.search(candidate, {"query": "Original evidence"}, profile=profile)) == {"graph": [], "results": []}
        model = open_index.await_args.args[1]
        assert model.config["embedding_model"] == settings["embedding_model"]
        assert model.config["dimensions"] == settings["dimensions"]
        assert model.config["embedding_key"] == "synthetic-embedding"
    assert (candidate / "model-config.json").stat().st_mode & 0o777 == 0o600
    assert "synthetic-embedding" not in (candidate / "model-config.json").read_text()


def test_frozen_search_profile_keeps_the_embedding_backup_and_sends_it_no_key(tmp_path, monkeypatch):
    openrouter, local = graph.private_textbooks.OPENROUTER, LOCAL
    config = {**graph.private_textbooks.OPENROUTER_DEFAULT, "dimensions": 2, "embedding_backup_url": local,
              "chat_key": "synthetic-chat-key", "embedding_key": "synthetic-provider-key"}
    graph.private_textbooks.write(tmp_path / "settings.json", config)
    profile = graph.configured_profile(tmp_path)
    graph.private_textbooks.write(tmp_path / "model-config.json", graph.approved_model_fields(config))
    frozen = graph.frozen_model(tmp_path, {"profile_id": profile[0]}, profile)
    assert "embedding_backup_key" not in frozen
    models = graph.ConfiguredModels(frozen)
    requests = []

    async def post(url, json, headers):
        requests.append((url, json, headers))
        request = httpx.Request("POST", url)
        if url.startswith(openrouter):
            return httpx.Response(429, request=request, json={"error": {}})
        return httpx.Response(200, request=request, json={"data": [{"index": 0, "embedding": [1, 2]}]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        embedding = asyncio.run(models.embed(["Synthetic question"]))
    assert embedding.tolist() == [[1, 2]]
    assert [url for url, _, _ in requests] == [openrouter + "/embeddings", local + "/embeddings"]
    assert requests[0][2] == {"Authorization": "Bearer synthetic-provider-key"}
    assert "provider" not in requests[-1][1]
    assert requests[-1][2] == {}


def test_a_chat_retry_after_pauses_other_model_calls(monkeypatch):
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)
    requests = []

    async def run():
        loop = asyncio.get_running_loop()
        first_response = asyncio.Event()

        async def post(url, json, headers):
            requests.append((url, loop.time()))
            request = httpx.Request("POST", url)
            if len(requests) == 1:
                first_response.set()
                return httpx.Response(429, headers={"Retry-After": "1"}, request=request, json={"error": {}})
            if url.endswith("/embeddings"):
                vector = [1] * models.config["dimensions"]
                return httpx.Response(200, request=request, json={"data": [{"index": 0, "embedding": vector}]})
            return httpx.Response(200, request=request, json={
                "choices": [{"finish_reason": "stop", "message": {"content": "synthetic result"}}],
            })

        async def another_model_call():
            await first_response.wait()
            return await models.embed(["synthetic input"])

        client = AsyncMock()
        client.__aenter__.return_value = SimpleNamespace(post=post)
        with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
            result, embedding = await asyncio.gather(models.extract("Synthetic prompt"), another_model_call())
        assert result == "synthetic result"
        assert embedding.shape == (1, models.config["dimensions"])

    asyncio.run(run())
    assert len(requests) == 3
    assert all(timestamp - requests[0][1] >= .95 for _, timestamp in requests[1:])
    assert not models.failed and models.failure_code is None


def test_a_terminal_failure_releases_requests_waiting_on_cooldown(monkeypatch):
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)

    async def run():
        second_started = asyncio.Event()

        async def post(url, json, headers):
            request = httpx.Request("POST", url)
            if json["messages"][-1]["content"] == "Limited request":
                await second_started.wait()
                return httpx.Response(429, headers={"Retry-After": "15"}, request=request, json={"error": {}})
            second_started.set()
            await asyncio.sleep(.02)
            return httpx.Response(400, request=request, json={"error": {}})

        client = AsyncMock()
        client.__aenter__.return_value = SimpleNamespace(post=post)
        with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
            results = await asyncio.wait_for(asyncio.gather(
                models.extract("Limited request"), models.extract("Failed request"), return_exceptions=True,
            ), 2)
        assert all(isinstance(result, RuntimeError) for result in results)

    asyncio.run(run())
    assert models.calls == 2
    assert models.failure_code == "local_model_http_error"


@pytest.mark.parametrize("kind", ("chat", "embedding"))
@pytest.mark.parametrize(("retry_after", "expected_requests"), (("0", 3), ("45", 1)))
def test_a_rate_limit_retry_caps_attempts_and_long_waits(monkeypatch, kind, retry_after, expected_requests):
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)

    async def post(url, json, headers):
        return httpx.Response(429, headers={"Retry-After": retry_after}, request=httpx.Request("POST", url),
                              json={"error": {}})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        with pytest.raises(RuntimeError):
            asyncio.run(models.extract("Synthetic prompt") if kind == "chat" else models.embed(["Synthetic passage"]))
    assert models.calls == expected_requests
    assert models.failure_code == "local_model_rate_limit"


def build_answering(root, profile, endpoint, failures, answer=503, seconds=0):
    sent = []

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith(endpoint):
            sent.append(url)
            if len(sent) <= failures:
                await asyncio.sleep(seconds)
                if isinstance(answer, type):
                    raise answer("synthetic", request=request)
                if isinstance(answer, dict):
                    return httpx.Response(200, request=request, json=answer)
                return httpx.Response(answer, request=request, json={"error": {}})
        if url.endswith("/embeddings"):
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * SETTINGS["dimensions"]} for index in range(len(json["input"]))]})
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(json["messages"][-1]["content"])}}]})

    return build_two_records(root, profile, post), sent


def build_two_records(root, profile, post):
    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    root.mkdir(mode=0o700, parents=True)
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        try:
            return asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": records,
                                                        "read_claims": False}, profile=profile))
        except graph.BuildFailure as failure:
            return failure.result


def test_a_call_waits_once_per_attempt_while_other_calls_keep_extending_the_pause(tmp_path, monkeypatch, profile):
    # On this scale a call takes at most 1.2 seconds and LightRAG stops it at 2.4.
    monkeypatch.setattr(graph.context, "MODEL_TIMEOUT_SECONDS", .1)
    monkeypatch.setattr(graph, "MAX_RETRY_WAIT", .2)
    monkeypatch.setattr(graph, "COOLDOWN_RELEASE_SPREAD", .1)
    models, first, first_sent, answered, others = [], [], [], set(), []
    original_init = graph.ConfiguredModels.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        models.append(self)

    def uniform(low, high):
        # Each time the first chat call is released, another call answers 503 and extends the pause past its spread.
        if low == 0 and first and asyncio.current_task() is first[0]:
            others.append(asyncio.create_task(models[0].extract(f"Other call {len(others)}")))
        return graph.MAX_RETRY_WAIT if low else high

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * SETTINGS["dimensions"]} for index in range(len(json["input"]))]})
        prompt, task = json["messages"][-1]["content"], asyncio.current_task()
        if not first:
            first.append(task)
        if task is first[0]:
            first_sent.append(prompt)
        if prompt not in answered and (task is first[0] or prompt.startswith("Other call")):
            answered.add(prompt)
            return httpx.Response(503, request=request, json={"error": {}})
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(prompt)}}]})

    monkeypatch.setattr(graph.ConfiguredModels, "__init__", init)
    monkeypatch.setattr(graph, "uniform", uniform)
    reply = build_two_records(tmp_path / "generation", profile, post)
    assert "error" not in reply, {key: value for key, value in reply.items() if key != "stages"}
    assert len(first_sent) == 2 and others


@pytest.mark.parametrize("endpoint, role", (("/chat/completions", "chat"), ("/embeddings", "embedding")))
@pytest.mark.parametrize("answer", (500, 502, 503, 504, 429, 529, httpx.ReadTimeout))
def test_a_batch_whose_model_call_fails_transiently_once_replies_as_if_it_had_not(tmp_path, monkeypatch, profile, endpoint,
                                                                                  role, answer):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    monkeypatch.setattr(graph.context, "CHAT_BACKOFF", (0,))
    clean, _ = build_answering(tmp_path / "clean" / "generation", profile, endpoint, 0)
    retried, _ = build_answering(tmp_path / "retried" / "generation", profile, endpoint, 1, answer)
    assert "error" not in retried
    assert {key: value for key, value in retried.items() if key != "stages"} == {
        key: value for key, value in clean.items() if key != "stages"}
    counts = [{name: row["count"] for name, row in reply["stages"].items()} for reply in (clean, retried)]
    assert counts[1] == {**counts[0], role + "_retries": 1}


@pytest.mark.parametrize("endpoint, role", (("/chat/completions", "chat"), ("/embeddings", "embedding")))
def test_a_batch_whose_model_call_answers_503_on_every_attempt_fails_with_its_status(tmp_path, monkeypatch, profile,
                                                                                      endpoint, role):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    reply, sent = build_answering(tmp_path / "generation", profile, endpoint, 100)
    assert {key: value for key, value in reply.items() if key in ("error", "http_status", "model_role", "key_source")} == {
        "error": "local_model_http_error", "http_status": 503, "model_role": role, "key_source": "none"}
    assert len(sent) == 3


@pytest.mark.parametrize("endpoint", ("/chat/completions", "/embeddings"))
@pytest.mark.parametrize("error", (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError))
def test_a_batch_whose_model_server_does_not_answer_fails_as_unreachable_without_a_retry(tmp_path, profile, endpoint, error):
    reply, sent = build_answering(tmp_path / "generation", profile, endpoint, 100, error)
    assert (reply["error"], "http_status" in reply, len(sent)) == ("local_model_unreachable", False, 1)


@pytest.mark.parametrize("endpoint, answer, code", (
    ("/chat/completions", {"choices": [{"finish_reason": "content_filter", "message": {"content": "Withheld"}}]},
     "local_extraction_failed"),
    ("/chat/completions", {"choices": "garbled"}, "local_extraction_failed"),
    ("/embeddings", {"data": []}, "local_embedding_failed"),
))
def test_a_batch_whose_model_refuses_or_garbles_its_answer_fails_as_that_answer(tmp_path, profile, endpoint, answer, code):
    reply, sent = build_answering(tmp_path / "generation", profile, endpoint, 100, answer)
    assert (reply["error"], len(sent)) == (code, 1)


def build_refusing_the_vendor_summary(root, profile, answer, refusals=None):
    summaries = []

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * SETTINGS["dimensions"]} for index in range(len(json["input"]))]})
        prompt = json["messages"][-1]["content"]
        if '{"Description"' in prompt:
            summaries.append(prompt)
            refused = len([sent for sent in summaries if "Entity Name: Shared Vendor" in sent])
            if "Entity Name: Shared Vendor" in prompt and (refusals is None or refused <= refusals):
                if isinstance(answer, type):
                    raise answer("synthetic", request=request)
                if isinstance(answer, int):
                    return httpx.Response(answer, request=request, json={"error": {}})
                return httpx.Response(200, request=request, json=answer)
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(prompt)}}]})

    return build_two_records(root, profile, post), summaries


@pytest.mark.parametrize("answer", (
    {"choices": [{"finish_reason": "stop", "message": {"content": None, "refusal": "Withheld"}}]},
    {"choices": [{"finish_reason": "content_filter", "message": {"content": "Withheld"}}]},
    {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]},
))
def test_a_batch_whose_model_refuses_a_description_summary_publishes_the_descriptions_unsummarized(
        tmp_path, monkeypatch, profile, answer):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    monkeypatch.setattr(graph.context, "CHAT_BACKOFF", (0,))
    root = tmp_path / "generation"
    reply, summaries = build_refusing_the_vendor_summary(root, profile, answer)
    assert "error" not in reply, {key: value for key, value in reply.items() if key != "stages"}
    assert reply["summary_fallbacks"] == 1 and (root / "ready.json").exists()
    stored = networkx.read_graphml(next((root / "index").rglob("*.graphml")))
    notes = {f"Vendor note {marker}" + " detail" * 700 for marker in ("FIRSTMARK", "SECONDMARK")}
    assert stored.nodes["Shared Vendor"]["description"] in notes
    assert {data["description"] for _, _, data in stored.edges(data=True) if "Pilot Program" in data["description"]
            or "Summary of" in data["description"]} == {"Summary of FIRSTMARK SECONDMARK"}
    assert len([prompt for prompt in summaries if "Entity Name: Shared Vendor" in prompt]) == (
        4 if answer["choices"][0]["message"]["content"] == "" else 2)
    assert "Withheld" not in json.dumps(reply) and "Withheld" not in stored_text(root)


def test_a_description_summary_the_model_refuses_once_is_asked_again_and_keeps_its_summary(tmp_path, monkeypatch, profile):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    root = tmp_path / "generation"
    reply, summaries = build_refusing_the_vendor_summary(
        root, profile, {"choices": [{"finish_reason": "content_filter", "message": {"content": "Withheld"}}]}, refusals=1)
    assert "error" not in reply and reply["summary_fallbacks"] == 0
    assert len([prompt for prompt in summaries if "Entity Name: Shared Vendor" in prompt]) == 2
    stored = networkx.read_graphml(next((root / "index").rglob("*.graphml")))
    assert stored.nodes["Shared Vendor"]["description"].startswith("Summary of")


@pytest.mark.parametrize("answer, code", ((503, "local_model_http_error"), (429, "local_model_rate_limit"),
                                          (httpx.ReadTimeout, "local_model_timeout"),
                                          (httpx.ConnectError, "local_model_unreachable")))
def test_a_batch_whose_description_summary_call_fails_without_a_refusal_still_fails(tmp_path, monkeypatch, profile, answer,
                                                                                     code):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    monkeypatch.setattr(graph.context, "CHAT_BACKOFF", (0,))
    reply, _ = build_refusing_the_vendor_summary(tmp_path / "generation", profile, answer)
    assert reply["error"] == code and not (tmp_path / "generation" / "ready.json").exists()


@pytest.mark.parametrize("endpoint, role, status", (("/chat/completions", "chat", 503), ("/embeddings", "embedding", 504)))
def test_a_batch_whose_slow_5xx_persists_fails_with_its_last_answer(tmp_path, monkeypatch, profile, endpoint, role, status):
    original_wait_for = asyncio.wait_for

    async def scaled_wait_for(awaitable, timeout):
        # LightRAG 1.5.7 enforces its per-call deadline through asyncio.wait_for.
        return await original_wait_for(awaitable, timeout / 1000 if timeout is not None and timeout >= 30 else timeout)

    monkeypatch.setattr(asyncio, "wait_for", scaled_wait_for)
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    # On the same scale each answer arrives after 170 seconds, just inside the 180-second HTTPX timeout.
    reply, sent = build_answering(tmp_path / "generation", profile, endpoint, 100, status, seconds=.17)
    assert {key: value for key, value in reply.items() if key in ("error", "http_status", "model_role", "key_source")} == {
        "error": "local_model_http_error", "http_status": status, "model_role": role, "key_source": "none"}
    assert len(sent) == 3


@pytest.mark.parametrize("answers, sends, failure_code", (
    ((503, 503, "timeout", 503, 503, 503), 3, "local_model_timeout"),
    (("timeout", 503, 503, 503, 503), 3, "local_model_http_error"),
    (("timeout", "timeout", 200), 2, "local_model_timeout"),
))
def test_one_chat_call_has_three_attempts_whatever_transient_failures_it_meets(monkeypatch, answers, sends, failure_code):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)
    sent = []

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        sent.append(url)
        answer = answers[len(sent) - 1]
        if answer == "timeout":
            raise httpx.ReadTimeout("synthetic", request=request)
        return httpx.Response(answer, request=request, json={"error": {}} if answer != 200 else {"choices": [
            {"finish_reason": "stop", "message": {"content": "synthetic result"}}]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        with pytest.raises(RuntimeError):
            asyncio.run(models.extract("Synthetic prompt"))
    assert (len(sent), models.failure_code) == (sends, failure_code)


@pytest.mark.parametrize("kind, status", (("chat", 429), ("chat", 529), ("chat", 503), ("embedding", 429), ("embedding", 529), ("embedding", 503)))
def test_a_ledger_holding_a_retried_attempt_refuses_no_later_call(tmp_path, monkeypatch, kind, status):
    monkeypatch.setattr(graph, "uniform", lambda low, high: 0)
    sent = []

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        sent.append(url)
        if len(sent) == 1:
            return httpx.Response(status, request=request, json={"error": {}})
        if url.endswith("/embeddings"):
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * graph.private_textbooks.OPENROUTER_DEFAULT["dimensions"]}
                for index in range(len(json["input"]))]})
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": "synthetic result"}}]})

    def call(models):
        return asyncio.run(models.extract("Synthetic prompt") if kind == "chat" else models.embed(["synthetic input"]))

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    ledger = tmp_path / "receipts.jsonl"
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True, receipts=ledger)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        call(models)
        restarted = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True, receipts=ledger)
        assert not restarted.failed and restarted.spend.cost == pytest.approx(models.spend.cost)
        call(restarted)
    assert len(sent) == 3


def test_native_batch_reopens_previous_and_extracts_only_new_source(tmp_path, profile):
    prompts = []

    class Models(SyntheticModels):
        def __init__(self, *args, **kwargs):
            self.calls = 0

        async def extract(self, prompt, *args, **kwargs):
            prompts.append(prompt)
            return await super().extract(prompt, *args, **kwargs)

    async def run():
        original = {**record(), "text": "Original accepted pilot proposal"}
        refreshed = {**original, "collected_at": "2026-02-01T00:00:00+00:00"}
        added = {**record(), "source_id": "slack:2", "url": "https://example.slack.com/archives/C123/p124",
                 "text": "New pilot approval decision"}
        previous, candidate = tmp_path / "batch-1", tmp_path / "batch-2"
        previous.mkdir(mode=0o700)
        candidate.mkdir(mode=0o700)
        first = await graph.build_batch(previous, {"revision": "a" * 64, "build": "build-a", "records": [original]}, profile=profile)
        assert first["source_count"] == 1
        assert any(original["text"] in prompt for prompt in prompts)
        prompts.clear()
        second = await graph.build_batch(candidate, {"revision": "b" * 64, "build": "build-b",
                                         "records": [refreshed, added], "previous": str(previous)}, profile=profile)
        assert second["source_count"] == 2
        assert any(added["text"] in prompt for prompt in prompts)
        assert all(original["text"] not in prompt for prompt in prompts)
        for root, records in ((previous, [original]), (candidate, [original, added])):
            result = await graph.search(root, {"query": "Pilot evaluation"}, profile=profile)
            assert {row["url"] for row in result["results"]} == {row["url"] for row in records}

    with patch.object(graph, "ConfiguredModels", Models):
        asyncio.run(run())


def test_parallel_batch_appends_to_a_serial_generation_with_searchable_provenance(tmp_path, profile):
    seen = []
    inflight = peak = 0

    class Models(SyntheticModels):
        def __init__(self, *args, **kwargs):
            self.calls = 0

        async def extract(self, prompt, *args, **kwargs):
            nonlocal inflight, peak
            seen.append(prompt)
            inflight += 1
            peak = max(peak, inflight)
            try:
                await asyncio.sleep(.02)
                return await super().extract(prompt, *args, **kwargs)
            finally:
                inflight -= 1

    async def run():
        rows = [
            {**record(), "source_id": f"slack:{i}", "url": f"https://example.slack.com/archives/C123/p12{i}",
             "text": text}
            for i, text in enumerate(("Original launch decision", "New pilot status", "Final pilot approval"), 1)
        ]
        previous, candidate = tmp_path / "previous", tmp_path / "candidate"
        previous.mkdir(mode=0o700)
        candidate.mkdir(mode=0o700)
        await graph.build_batch(previous, {"revision": "a" * 64, "build": "build-a", "records": rows[:1]}, profile=profile)
        seen.clear()
        result = await graph.build_batch(candidate, {
            "revision": "b" * 64, "build": "build-b", "records": rows, "previous": str(previous),
        }, parallelism=2, profile=profile)
        assert result["source_count"] == 3
        assert peak == 2
        assert all(rows[0]["text"] not in prompt for prompt in seen)
        for row in rows[1:]:
            assert any(row["text"] in prompt for prompt in seen)
        for path, subset in ((previous, rows[:1]), (candidate, rows)):
            reply = await graph.search(path, {"query": "Pilot evaluation"}, profile=profile)
            assert {row["url"] for row in reply["results"]} == {row["url"] for row in subset}

    with patch.object(graph, "ConfiguredModels", Models):
        asyncio.run(run())


def test_workspace_generations_append_and_search_without_crossing_the_slack_scope(tmp_path, profile):
    class Models(SyntheticModels):
        def __init__(self, *args, **kwargs):
            self.calls = 0

    async def run():
        slack, drive, notion = record(), workspace_document("drive"), workspace_document("notion")
        slack_only, previous, candidate, rejected = (tmp_path / name for name in (
            "slack", "workspace-1", "workspace-2", "rejected",
        ))
        for path in (slack_only, previous, candidate, rejected):
            path.mkdir(mode=0o700)
        await graph.build(slack_only, {"revision": "a" * 64, "records": [slack]}, profile=profile)
        await graph.build_batch(previous, {"revision": "b" * 64, "build": "build-b", "records": [slack, drive]},
                                workspace_sources=True, profile=profile)
        with pytest.raises(ValueError, match="snapshot differs"):
            await graph.build_batch(rejected, {
                "revision": "c" * 64, "build": "build-c", "records": [slack, drive], "previous": str(slack_only),
            }, workspace_sources=True, profile=profile)
        with pytest.raises(ValueError, match="snapshot differs"):
            await graph.build_batch(rejected, {
                "revision": "c" * 64, "build": "build-c", "records": [slack], "previous": str(previous),
            }, profile=profile)
        assert not (rejected / "index").exists()
        summary = await graph.build_batch(candidate, {
            "revision": "d" * 64, "build": "build-d", "records": [slack, drive, notion], "previous": str(previous),
        }, workspace_sources=True, parallelism=2, profile=profile)
        assert summary["source_count"] == 3
        for path, rows in ((previous, [slack, drive]), (candidate, [slack, drive, notion])):
            reply = await graph.search(path, {"query": "Pilot evaluation"}, profile=profile, workspace_sources=True)
            assert {item["url"] for item in reply["results"]} == {row["url"] for row in rows}
        for path, workspace_sources in ((slack_only, True), (candidate, False)):
            with patch.object(graph.context, "search", new_callable=AsyncMock) as retrieve:
                with pytest.raises(ValueError, match="scope differs"):
                    await graph.search(path, {"query": "Pilot evaluation"}, profile=profile, workspace_sources=workspace_sources)
                retrieve.assert_not_awaited()

    with patch.object(graph, "ConfiguredModels", Models):
        asyncio.run(run())


MARKER = re.compile(r"\b[A-Z]+MARK\b")


class MarkerModels(SyntheticModels):
    """Extract a shared entity whose long descriptions carry each record's marker word.

    Two descriptions exceed LightRAG's summary token bound, so merges and rebuilds call the
    model with every description they read, and the summary repeats each marker it saw.
    """
    prompts = []

    def __init__(self, *args, **kwargs):
        self.calls = 0

    async def extract(self, prompt, *args, **kwargs):
        self.calls += 1
        self.prompts.append(prompt)
        markers = sorted(set(MARKER.findall(prompt)))
        if '{"Description"' in prompt:
            return "Summary of " + " ".join(markers)
        filler = " detail" * 700
        lines = []
        for marker in markers:
            lines += [f"entity<|#|>Shared Vendor<|#|>Organization<|#|>Vendor note {marker}{filler}",
                      f"entity<|#|>Topic {marker}<|#|>Concept<|#|>Topic about {marker}",
                      f"relation<|#|>Shared Vendor<|#|>Topic {marker}<|#|>discussion<|#|>Vendor discussed {marker}",
                      # The pilot is only a relation endpoint, so its rebuild reads relation descriptions.
                      f"relation<|#|>Shared Vendor<|#|>Pilot Program<|#|>pilot<|#|>Vendor pilot {marker}{filler}"]
        return "\n".join(lines + ["<|COMPLETE|>"])

    @classmethod
    def extracted(cls):
        return {m for p in cls.prompts if '{"Description"' not in p for m in MARKER.findall(p)}


def marker_record(number, marker):
    return {**record(), "source_id": f"slack:{number}", "url": f"https://example.slack.com/archives/C123/p12{number}",
            "text": f"Vendor update {marker}"}


def stored_text(root):
    return "".join(path.read_text(errors="ignore") for path in (root / "index").rglob("*") if path.is_file())


def run_marker_batches(tmp_path, first, second, profile, parallelism=1):
    """Publish `first`, then build `second` on top of it; return the prompts the second build sent."""
    async def run():
        previous, candidate = tmp_path / "batch-1", tmp_path / "batch-2"
        previous.mkdir(mode=0o700)
        candidate.mkdir(mode=0o700)
        await graph.build_batch(previous, {"revision": "a" * 64, "build": "build-a", "records": first}, parallelism=parallelism, profile=profile)
        MarkerModels.prompts.clear()
        summary = await graph.build_batch(candidate, {"revision": "b" * 64, "build": "build-b", "records": second,
                                                      "previous": str(previous)}, parallelism=parallelism, profile=profile)
        assert summary["source_count"] == len(second)
        reply = await graph.search(candidate, {"query": "Vendor update"}, profile=profile)
        assert {row["url"] for row in reply["results"]} == {row["url"] for row in second}
        return previous, candidate

    MarkerModels.prompts = []
    with patch.object(graph, "ConfiguredModels", MarkerModels):
        return asyncio.run(run())


@pytest.mark.parametrize("parallelism", (1, 2))
def test_batch_replaces_changed_record_without_rebuilding_or_keeping_old_text(tmp_path, parallelism, profile):
    kept, old = marker_record(1, "KEPTMARK"), marker_record(2, "OLDMARK")
    new = {**old, "text": "Vendor update NEWMARK"}
    previous, candidate = run_marker_batches(tmp_path, [kept, old], [kept, new], profile, parallelism)
    assert MarkerModels.extracted() == {"NEWMARK"}
    assert all("OLDMARK" not in prompt for prompt in MarkerModels.prompts)
    assert "OLDMARK" not in stored_text(candidate)
    assert "KEPTMARK" in stored_text(candidate) and "OLDMARK" in stored_text(previous)


@pytest.mark.parametrize("parallelism", (1, 2))
def test_batch_removes_withdrawn_records_without_reading_one_while_removing_another(tmp_path, parallelism, profile):
    kept, added = marker_record(1, "KEPTMARK"), marker_record(4, "ADDEDMARK")
    withdrawn = [marker_record(2, "FIRSTMARK"), marker_record(3, "SECONDMARK")]
    previous, candidate = run_marker_batches(tmp_path, [kept, *withdrawn], [kept, added], profile, parallelism)
    assert MarkerModels.extracted() == {"ADDEDMARK"}
    assert not [p for p in MarkerModels.prompts if "FIRSTMARK" in p or "SECONDMARK" in p]
    assert "FIRSTMARK" not in stored_text(candidate) and "SECONDMARK" not in stored_text(candidate)
    shared = networkx.read_graphml(next((candidate / "index").rglob("*.graphml"))).nodes["Shared Vendor"]
    assert "KEPTMARK" in shared["description"] and "ADDEDMARK" in shared["description"]


def test_unchanged_batch_copies_previous_generation_and_deletes_nothing(tmp_path, profile):
    kept, added = marker_record(1, "KEPTMARK"), marker_record(2, "ADDEDMARK")
    refreshed = {**kept, "collected_at": "2026-02-01T00:00:00+00:00"}
    with patch.object(graph.context.LightRAG, "adelete_by_doc_id", autospec=True) as delete:
        previous, candidate = run_marker_batches(tmp_path, [kept], [refreshed, added], profile)
    delete.assert_not_called()
    assert MarkerModels.extracted() == {"ADDEDMARK"}
    caches = [json.loads(next((root / "index").rglob("kv_store_llm_response_cache.json")).read_text())
              for root in (previous, candidate)]
    assert caches[0].keys() <= caches[1].keys()


def ranged(row):
    return row | {"ocr_spans": [{"start": 0, "end": len(row["text"])}]}


def snapshot_corpus(root):
    return graph.context.Corpus(json.loads((root / "index" / "snapshot.json").read_text()))


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_published_record_that_only_gains_ocr_ranges_keeps_its_document_and_calls_no_model(tmp_path, parallelism, profile):
    kept, scanned = marker_record(1, "KEPTMARK"), marker_record(2, "SCANMARK")
    delete = graph.context.LightRAG.adelete_by_doc_id
    with patch.object(graph.context.LightRAG, "adelete_by_doc_id", autospec=True, side_effect=delete) as withdrawn:
        previous, candidate = run_marker_batches(tmp_path, [kept, scanned], [kept, ranged(scanned)], profile, parallelism)
    withdrawn.assert_not_called()
    assert MarkerModels.prompts == []
    before, after = snapshot_corpus(previous), snapshot_corpus(candidate)
    assert after.document_ids == before.document_ids
    assert after.ocr_chunks == set(after.source_chunks["slack:2"])


def test_build_batch_reply_times_each_stage_and_counts_the_model_calls_the_endpoint_answered(tmp_path, profile):
    latency, seen = .05, {"extraction": 0, "summary": 0, "embedding": 0, "refused": 0}

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            seen["embedding"] += 1
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * SETTINGS["dimensions"]} for index in range(len(json["input"]))]})
        prompt = json["messages"][-1]["content"]
        if not seen["refused"]:
            seen["refused"] += 1
            return httpx.Response(429, headers={"Retry-After": "0"}, request=request, json={"error": {}})
        seen["summary" if '{"Description"' in prompt else "extraction"] += 1
        await asyncio.sleep(latency)
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(prompt)}}]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    root = tmp_path / "generation-1"
    root.mkdir(mode=0o700)
    records = [marker_record(number, marker) for number, marker in enumerate(("FIRSTMARK", "SECONDMARK", "THIRDMARK"), 1)]
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        stages = asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": records,
                                                      "read_claims": False}, parallelism=2, profile=profile))["stages"]
    extraction, summaries = stages["chat_calls_in_extraction"], stages["chat_calls_in_merge"]
    assert extraction["count"] == seen["extraction"] and summaries["count"] == seen["summary"] > 0
    assert stages["chat_retries"]["count"] == seen["refused"] == 1
    assert sum(row["count"] for name, row in stages.items() if name.startswith("embedding_calls_in_")) == seen["embedding"]
    assert extraction["peak_concurrency"] == 2
    assert extraction["summed_seconds"] >= seen["extraction"] * latency
    assert extraction["summed_seconds"] / 2 <= extraction["wall_seconds"] <= extraction["summed_seconds"]
    assert {"seed_responses", "open_storages", "indexing", "extraction", "merge",
            "storage_flush", "close_engine", "save_responses"} <= stages.keys()
    assert all(row["wall_seconds"] <= stages["total"]["wall_seconds"] for row in stages.values())


@pytest.mark.parametrize("backup, at_once", [(False, 16), (True, 4)])
def test_a_build_embeds_at_its_parallelism_unless_a_backup_takes_its_429s(tmp_path, backup, at_once):
    config = graph.private_textbooks.model_config(dict(
        graph.private_textbooks.OPENROUTER_DEFAULT, dimensions=3, chat_key="synthetic-chat", embedding_key="synthetic-primary",
        **({"embedding_backup_url": LOCAL, "embedding_backup_key": "synthetic-secondary"} if backup else {})))
    with patch.object(graph.context, "LightRAG") as lightrag:
        graph.context.engine(tmp_path, graph.ConfiguredModels(config, ingestion=True), building=True, parallelism=16)
    assert lightrag.call_args.kwargs["embedding_func_max_async"] == at_once


def test_a_batch_embeds_at_its_parallelism(tmp_path, monkeypatch, profile):
    # One text per call, so the flush makes enough embedding calls to show concurrency.
    monkeypatch.setattr(graph.context, "EMBEDDING_TEXTS_PER_CALL", 1)
    latency = .3

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            await asyncio.sleep(latency)
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * SETTINGS["dimensions"]} for index in range(len(json["input"]))]})
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(json["messages"][-1]["content"])}}]})

    def storage_flush(parallelism):
        root = tmp_path / f"parallelism-{parallelism}"
        root.mkdir(mode=0o700)
        records = [marker_record(number, f"{chr(65 + number // 26)}{chr(65 + number % 26)}MARK") for number in range(32)]
        client = AsyncMock()
        client.__aenter__.return_value = SimpleNamespace(post=post)
        with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
            stages = asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": records,
                                                          "read_claims": False}, parallelism=parallelism, profile=profile))["stages"]
        return stages["storage_flush"]["wall_seconds"], stages["embedding_calls_in_storage_flush"]

    # storage_flush makes no other model call, so its wall time measures embedding concurrency alone.
    at_four, _ = storage_flush(4)
    wall, calls = storage_flush(16)
    assert calls["count"] > 16 and calls["peak_concurrency"] > 4
    assert wall <= at_four / 3, (wall, at_four)


def test_a_batch_completes_against_an_embedding_endpoint_that_admits_fewer_calls_at_once(tmp_path, monkeypatch, profile):
    # Each admitted call outlasts the Retry-After, so without the halving limit every retry would find the endpoint full.
    monkeypatch.setattr(graph.context, "EMBEDDING_TEXTS_PER_CALL", 1)
    seen = {"running": 0, "refused": 0}

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            if seen["running"] == 4:
                seen["refused"] += 1
                return httpx.Response(429, headers={"Retry-After": "1"}, request=request, json={"error": {}})
            seen["running"] += 1
            try:
                await asyncio.sleep(1.5)
            finally:
                seen["running"] -= 1
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * SETTINGS["dimensions"]} for index in range(len(json["input"]))]})
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(json["messages"][-1]["content"])}}]})

    records = [marker_record(number, f"{chr(65 + number)}MARK") for number in range(8)]
    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        reply = asyncio.run(graph.build_batch(tmp_path, {"revision": "a" * 64, "build": "build-a", "records": records,
                                                         "read_claims": False}, parallelism=16, profile=profile))
    assert reply["source_count"] == 8 and seen["refused"]


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_batch_writes_its_stores_as_often_however_many_records_it_holds(tmp_path, parallelism, profile):
    def flushes(name, markers):
        root = tmp_path / name
        root.mkdir(mode=0o700)
        records = [marker_record(number, marker) for number, marker in enumerate(markers, 1)]
        with patch.object(graph, "ConfiguredModels", MarkerModels):
            stages = asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": records,
                                                          "read_claims": False}, parallelism=parallelism, profile=profile))["stages"]
        return stages["storage_flush"]["count"]

    assert flushes("one", ["FIRSTMARK"]) == flushes("five", ["FIRSTMARK", "SECONDMARK", "THIRDMARK", "FOURTHMARK", "FIFTHMARK"])


@pytest.mark.parametrize("parallelism", (1, 2))
@pytest.mark.parametrize("added", ([], [marker_record(5, "ADDEDMARK")]), ids=("withdrawn only", "withdrawn and added"))
def test_a_batch_writes_its_stores_once_however_many_records_it_withdraws(tmp_path, parallelism, added, profile):
    kept, withdrawn = marker_record(1, "KEPTMARK"), [marker_record(2, "FIRSTMARK"), marker_record(3, "SECONDMARK")]
    previous = generation(tmp_path, "generation-1", [kept, *withdrawn, marker_record(4, "OTHERMARK")], profile,
                          parallelism=parallelism)
    root = tmp_path / "generation-2"
    root.mkdir(mode=0o700)
    request = {"revision": "b" * 64, "build": "build-a", "records": [kept, marker_record(4, "OTHERMARK"), *added],
               "previous": str(previous), "read_claims": False}
    with patch.object(graph, "ConfiguredModels", MarkerModels):
        stages = asyncio.run(graph.build_batch(root, request, parallelism=parallelism, profile=profile))["stages"]
    assert stages["storage_flush"]["count"] == 1
    assert "FIRSTMARK" not in stored_text(root) and "SECONDMARK" not in stored_text(root)


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_batch_that_fails_while_it_withdraws_writes_nothing_and_leaves_the_previous_generation(tmp_path, parallelism,
                                                                                                 profile):
    class Failing(MarkerModels):
        failing = False

        async def extract(self, prompt, *args, **kwargs):
            if Failing.failing and '{"Description"' in prompt:
                self.failed, self.failure_code = True, "local_model_timeout"
                raise RuntimeError("synthetic failure")
            return await super().extract(prompt, *args, **kwargs)

    records = [marker_record(number, marker) for number, marker in enumerate(("KEPTMARK", "OTHERMARK", "FIRSTMARK", "SECONDMARK"), 1)]
    previous = generation(tmp_path, "generation-1", records, profile, parallelism=parallelism, models=Failing)
    before = {path: path.read_bytes() for path in previous.rglob("*") if path.is_file()}
    root = tmp_path / "generation-2"
    root.mkdir(mode=0o700)
    Failing.failing = True
    with patch.object(graph, "ConfiguredModels", Failing), pytest.raises(graph.BuildFailure) as raised:
        asyncio.run(graph.build_batch(root, {"revision": "b" * 64, "build": "build-a", "records": records[:2],
                                             "previous": str(previous), "read_claims": False},
                                      parallelism=parallelism, profile=profile))
    stages = raised.value.result["stages"]
    assert raised.value.result["error"] == "local_model_timeout"
    assert "previous_generation" in stages and "storage_flush" not in stages
    assert not (root / "index").exists() and not (root / "ready.json").exists()
    assert {path: path.read_bytes() for path in previous.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_batch_whose_model_call_failed_replies_with_that_failure_and_the_stages_it_ran(tmp_path, parallelism, profile):
    class Failing(MarkerModels):
        failed = False

        async def embed(self, texts):
            if self.failed:
                raise context.CallRefused("A previous request failed")
            return await super().embed(texts)

        async def extract(self, prompt, *args, **kwargs):
            if "SECONDMARK" in prompt:
                await asyncio.sleep(.5)
                self.failed, self.failure_code = True, "local_model_timeout"
                raise RuntimeError("synthetic failure")
            return await super().extract(prompt, *args, **kwargs)

    root = tmp_path / "generation-1"
    root.mkdir(mode=0o700)
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    with patch.object(graph, "ConfiguredModels", Failing), pytest.raises(graph.BuildFailure) as raised:
        asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": records,
                                             "read_claims": False}, parallelism=parallelism, profile=profile))
    reply = raised.value.result
    assert {key: value for key, value in reply.items() if key != "stages"} == {
        "error": "local_model_timeout", "processed_count": 1, "total_count": 2}
    assert {"total", "plan", "open_storages", "indexing", "extraction"} <= reply["stages"].keys()
    assert "storage_flush" not in reply["stages"] and not (root / "index").exists()


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_batch_whose_embedding_failed_replies_with_that_failure_and_closes_without_embedding_again(tmp_path, parallelism,
                                                                                                    profile):
    class Failing(MarkerModels):
        failed = False

        async def embed(self, texts):
            if self.failed:
                raise context.CallRefused("A previous request failed")
            self.failed, self.failure_code = True, "local_model_timeout"
            raise RuntimeError("synthetic embedding failure")

    root = tmp_path / "generation-1"
    root.mkdir(mode=0o700)
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    log = StringIO()
    handler = logging.StreamHandler(log)
    logging.getLogger("lightrag").addHandler(handler)
    try:
        with patch.object(graph, "ConfiguredModels", Failing), pytest.raises(graph.BuildFailure) as raised:
            asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": records,
                                                 "read_claims": False}, parallelism=parallelism, profile=profile))
    finally:
        logging.getLogger("lightrag").removeHandler(handler)
    assert raised.value.result["error"] == "local_model_timeout" and not (root / "index").exists()
    assert "Failed to finalize" not in log.getvalue()


def test_an_embedding_the_backup_answers_counts_as_a_backup_call_under_the_stage_that_made_it(tmp_path, tmp_path_factory):
    backup, seen = "http://ollama-backup:11434/v1", {"primary": 0, "backup": 0}
    settings = tmp_path_factory.mktemp("backup-settings")
    settings.chmod(0o700)
    graph.private_textbooks.write(settings / "settings.json", {**SETTINGS, "embedding_backup_url": backup})

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            if not url.startswith(backup):
                seen["primary"] += 1
                return httpx.Response(503, request=request, json={"error": {}})
            seen["backup"] += 1
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.] * SETTINGS["dimensions"]} for index in range(len(json["input"]))]})
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(json["messages"][-1]["content"])}}]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    root = tmp_path / "generation-1"
    root.mkdir(mode=0o700)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        stages = asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": [marker_record(1, "FIRSTMARK")],
                                                      "read_claims": False}, profile=graph.configured_profile(settings)))["stages"]
    assert stages["embedding_calls_in_storage_flush"]["count"] == seen["primary"] > 0
    assert stages["embedding_backup_calls_in_storage_flush"]["count"] == seen["backup"] == seen["primary"]
    calls = [name for name in stages if "_calls" in name]
    assert not [(name, other) for name in calls for other in calls if name != other and other in name]


def test_a_batch_embeds_32_texts_per_call_and_stores_the_vector_each_text_has_alone(tmp_path, profile):
    def alone(text):
        vector = np.random.default_rng(zlib.crc32(text.encode())).standard_normal(SETTINGS["dimensions"])
        return vector / np.linalg.norm(vector)

    sizes = []

    async def post(url, json, headers):
        request = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            sizes.append(len(json["input"]))
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": alone(text).tolist()} for index, text in enumerate(json["input"])]})
        return httpx.Response(200, request=request, json={"choices": [
            {"finish_reason": "stop", "message": {"content": await MarkerModels().extract(json["messages"][-1]["content"])}}]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    root = tmp_path / "generation-1"
    root.mkdir(mode=0o700)
    per_call = 32
    markers = [f"{chr(65 + i // 26)}{chr(65 + i % 26)}MARK" for i in range(per_call + 8)]
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "read_claims": False,
                                             "records": [marker_record(1, " ".join(markers))]}, parallelism=2, profile=profile))
    assert max(sizes) == per_call and sum(sizes) > 2 * per_call
    stored = [row for path in (root / "index").rglob("vdb_*.json") for row in json.loads(path.read_text())["data"]]
    assert len(stored) == sum(sizes)
    for row in stored:
        vector = np.frombuffer(zlib.decompress(base64.b64decode(row["vector"])), dtype=np.float16)
        assert np.array_equal(vector, alone(row["content"]).astype(np.float32).astype(np.float16))


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_batch_counts_the_graph_it_built_without_opening_it_again(tmp_path, parallelism, profile):
    previous = generation(tmp_path, "batch-1", [marker_record(1, "FIRSTMARK")], profile, parallelism=parallelism)
    root = tmp_path / "batch-2"
    root.mkdir(mode=0o700)
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK THIRDMARK")]
    with patch.object(graph, "ConfiguredModels", MarkerModels):
        reply = asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": records,
                                                     "previous": str(previous), "read_claims": False},
                                              parallelism=parallelism, profile=profile))
    built = networkx.read_graphml(next((root / "index").rglob("*.graphml")))
    assert (reply["node_count"], reply["relation_count"]) == (built.number_of_nodes(), built.number_of_edges())
    assert (reply["source_count"], reply["chunk_count"]) == (2, 2)
    assert "open_index" not in reply["stages"]


def generation(tmp_path, name, records, profile, previous=None, parallelism=1, models=MarkerModels, **fields):
    """Build `records` as the sibling generation `name`, over `previous` when given."""
    root = tmp_path / name
    root.mkdir(mode=0o700)
    request = {"revision": "a" * 64, "build": "build-a", "records": records, **({"previous": str(previous)} if previous else {}),
               **fields}
    with patch.object(graph, "ConfiguredModels", models):
        asyncio.run(graph.build_batch(root, request, parallelism=parallelism, profile=profile))
    return root


def extractions():
    return [prompt for prompt in MarkerModels.prompts if '{"Description"' not in prompt]


def stored_responses(tmp_path):
    return json.loads((tmp_path / "extraction-responses.json").read_text())


def stored_keys(tmp_path):
    return {key for rows in stored_responses(tmp_path).values() for key in rows}


def generation_extractions(root):
    cache = json.loads(next((root / "index").rglob("kv_store_llm_response_cache.json")).read_text())
    return {key for key, row in cache.items() if row["chunk_id"]}


def entities_and_relations(root):
    stored = networkx.read_graphml(next((root / "index").rglob("*.graphml")))
    return ({name: row["entity_type"] for name, row in stored.nodes(data=True)},
            {frozenset(pair) for pair in stored.edges()})


def settings_profile(tmp_path_factory, **changes):
    root = tmp_path_factory.mktemp("other-settings")
    root.chmod(0o700)
    graph.private_textbooks.write(root / "settings.json", {**SETTINGS, **changes})
    return graph.configured_profile(root)


def change_prompts(monkeypatch, **changes):
    monkeypatch.setitem(graph.context.EXTRACTION_PROFILES, "business", {**graph.context.ontology.PROFILE, **changes})


def another_entity_type(monkeypatch):
    monkeypatch.setitem(graph.context.ontology.ENTITY_TYPES, "Milestone", "A dated goal a project commits to")
    return graph.context.ontology.guidance()


@pytest.mark.parametrize(("first_parallelism", "parallelism"), ((1, 1), (2, 2), (1, 2), (2, 1)))
def test_a_rebuild_from_scratch_reuses_every_extraction_of_the_graph(tmp_path, first_parallelism, parallelism, profile):
    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    first = generation(tmp_path, "generation-1", records, profile, parallelism=first_parallelism)
    assert any('{"Description"' in prompt for prompt in MarkerModels.prompts)
    assert stored_keys(tmp_path) == generation_extractions(first)
    assert all("original_prompt" not in row for rows in stored_responses(tmp_path).values() for row in rows.values())
    MarkerModels.prompts.clear()
    second = generation(tmp_path, "generation-2", records, profile, parallelism=parallelism)
    assert extractions() == []
    assert entities_and_relations(second) == entities_and_relations(first)
    assert stored_keys(tmp_path) == generation_extractions(first)
    assert (tmp_path / "extraction-responses.json").stat().st_mode & 0o777 == 0o600


def response_cache(root):
    return next((root / "index").rglob("kv_store_llm_response_cache.json"))


def test_a_generation_stores_no_prompt_in_its_response_cache_and_drops_those_an_earlier_one_kept(tmp_path, profile):
    MarkerModels.prompts = []
    first = generation(tmp_path, "generation-1", [marker_record(1, "FIRSTMARK")], profile)
    rows = json.loads(response_cache(first).read_text())
    assert rows and all("original_prompt" not in row for row in rows.values())
    response_cache(first).write_text(json.dumps({key: {**row, "original_prompt": "Vendor update FIRSTMARK"}
                                                 for key, row in rows.items()}))
    second = generation(tmp_path, "generation-2", [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")], profile,
                        previous=first)
    later = json.loads(response_cache(second).read_text())
    assert rows.keys() < later.keys()
    assert all("original_prompt" not in row for row in later.values())


def test_a_batch_seeding_responses_stored_with_prompts_keeps_none_of_them(tmp_path, profile):
    MarkerModels.prompts = []
    generation(tmp_path, "generation-1", [marker_record(1, "FIRSTMARK")], profile)
    (tmp_path / "extraction-responses.json").write_text(json.dumps({
        source: {key: {**row, "original_prompt": "Vendor update FIRSTMARK"} for key, row in rows.items()}
        for source, rows in stored_responses(tmp_path).items()}))
    MarkerModels.prompts.clear()
    second = generation(tmp_path, "generation-2", [marker_record(1, "FIRSTMARK")], profile)
    assert extractions() == []
    assert all("original_prompt" not in row for row in json.loads(response_cache(second).read_text()).values())
    assert all("original_prompt" not in row for rows in stored_responses(tmp_path).values() for row in rows.values())


def test_a_batch_drops_stored_prompts_even_for_deferred_sources(tmp_path, profile, monkeypatch):
    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile)
    before = stored_responses(tmp_path)
    assert len(before) == 2 and all(before.values())
    for rows in before.values():
        for row in rows.values():
            row["original_prompt"] = "old prompt"
    (tmp_path / "extraction-responses.json").write_text(json.dumps(before))

    MarkerModels.prompts.clear()
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    second = generation(tmp_path, "generation-2", records, profile)
    cache = json.loads(response_cache(second).read_text())
    assert cache and not extractions()
    assert all("original_prompt" not in row for row in cache.values())
    after = stored_responses(tmp_path)
    assert {s: rows.keys() for s, rows in after.items()} == {s: rows.keys() for s, rows in before.items()}
    assert [s for s, rows in after.items() if any("original_prompt" in row for row in rows.values())] == []


cache_passes = None


def count_cache_passes(event, args):
    """`sys.addaudithook` hooks cannot be removed, so this one records only while `cache_passes` is a list."""
    if cache_passes is None or event not in ("open", "os.rename") or not isinstance(args[1 if event == "os.rename" else 0], (str, Path)):
        return
    if event == "os.rename":
        cache_passes.append((Path(args[1]), "write"))
    elif isinstance(args[1], str):
        cache_passes.append((Path(args[0]), "read" if args[1].strip("bt") == "r" else "write"))


sys.addaudithook(count_cache_passes)


@pytest.mark.parametrize("parallelism", (1, 2))
def test_a_batch_that_seeds_responses_writes_its_response_cache_once(tmp_path, parallelism, profile):
    global cache_passes
    MarkerModels.prompts = []
    kept, added = marker_record(1, "KEPTMARK"), marker_record(2, "ADDEDMARK")
    first = generation(tmp_path, "generation-1", [kept], profile, parallelism=parallelism)
    generation(tmp_path, "generation-2", [kept, added], profile, parallelism=parallelism)
    MarkerModels.prompts.clear()
    cache_passes = []
    try:
        third = generation(tmp_path, "generation-3", [kept, added], profile, previous=first, parallelism=parallelism)
        passes = [kind for path, kind in cache_passes if path == response_cache(third)]
    finally:
        cache_passes = None
    assert extractions() == [] and "ADDEDMARK" in stored_text(third)
    # One read opens the engine and one stores the extraction responses.
    assert sorted(passes) == ["read", "read", "write"]


def test_a_capture_that_only_restamps_collected_at_reuses_every_extraction(tmp_path, profile):
    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile)
    MarkerModels.prompts.clear()
    generation(tmp_path, "generation-2", [{**row, "collected_at": "2026-03-01T00:00:00+00:00"} for row in records], profile)
    assert extractions() == []


def test_a_rebuild_from_scratch_in_batches_keeps_the_responses_of_records_left_for_later_batches(
        tmp_path, profile, monkeypatch):
    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile)
    MarkerModels.prompts.clear()
    monkeypatch.setattr(graph, "BATCH_SIZE", 1)
    second = generation(tmp_path, "generation-2", records, profile)
    generation(tmp_path, "generation-3", records, profile, previous=second)
    assert extractions() == []


def test_a_rebuild_from_scratch_extracts_only_the_changed_record(tmp_path, profile):
    MarkerModels.prompts = []
    kept, old = marker_record(1, "KEPTMARK"), marker_record(2, "OLDMARK")
    generation(tmp_path, "generation-1", [kept, old], profile)
    per_record = len(extractions()) // 2
    MarkerModels.prompts.clear()
    generation(tmp_path, "generation-2", [kept, {**old, "text": "Vendor update NEWMARK"}], profile)
    assert MarkerModels.extracted() == {"NEWMARK"}
    assert len(extractions()) == per_record


def test_an_edited_record_reuses_the_extractions_of_its_unchanged_chunks(tmp_path, profile):
    MarkerModels.prompts = []
    opening = ("Vendor update OPENINGMARK " + "filler " * 400)[:graph.context.CHUNK_CHARACTERS]
    row = marker_record(1, "ENDINGMARK")
    generation(tmp_path, "generation-1", [{**row, "text": opening + "Vendor update ENDINGMARK"}], profile)
    MarkerModels.prompts.clear()
    generation(tmp_path, "generation-2", [{**row, "text": opening + "Vendor update EDITEDMARK"}], profile)
    assert MarkerModels.extracted() == {"EDITEDMARK"}


def test_a_batch_after_an_edit_withdraws_a_record_that_shares_an_entity_with_a_reused_chunk(tmp_path, profile):
    MarkerModels.prompts = []
    opening = ("Vendor update OPENINGMARK " + "filler " * 400)[:graph.context.CHUNK_CHARACTERS]
    row, other = marker_record(1, "ENDINGMARK"), marker_record(2, "OPENINGMARK")
    first = generation(tmp_path, "generation-1", [{**row, "text": opening + "Vendor update ENDINGMARK"}, other], profile)
    edited = {**row, "text": opening + "Vendor update EDITEDMARK"}
    second = generation(tmp_path, "generation-2", [edited, other], profile, previous=first)
    generation(tmp_path, "generation-3", [edited], profile, previous=second)


@pytest.mark.parametrize(("first_parallelism", "parallelism"), [(1, 2), (2, 1)])
def test_a_batch_after_a_rebuild_under_another_parallelism_withdraws_a_record(tmp_path, profile, first_parallelism, parallelism):
    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile, parallelism=first_parallelism)
    second = generation(tmp_path, "generation-2", records, profile, parallelism=parallelism)
    generation(tmp_path, "generation-3", records[:1], profile, previous=second, parallelism=parallelism)


@pytest.mark.parametrize("guidance", (lambda monkeypatch: "Another synthetic guidance", another_entity_type),
                         ids=("guidance", "entity type"))
def test_a_rebuild_under_another_business_profile_extracts_every_chunk(tmp_path, profile, monkeypatch, guidance):
    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile)
    calls = len(extractions())
    MarkerModels.prompts.clear()
    change_prompts(monkeypatch, entity_types_guidance=guidance(monkeypatch))
    generation(tmp_path, "generation-2", records, profile)
    assert MarkerModels.extracted() == {"FIRSTMARK", "SECONDMARK"}
    assert len(extractions()) == calls


@pytest.mark.parametrize("template", [
    "Extract {entity_types_guidance}.\n---Examples---\n{examples}\nIn {language}.\n",
    "Extract {entity_types_guidance}\n{examples}\n",
    "Extract {entity_types_guidance} with no examples.\n",
])
def test_an_extraction_template_the_store_key_cannot_split_refuses_to_load(template):
    with pytest.raises(RuntimeError, match="examples"):
        context.examples_heading(template)


def test_the_store_key_splits_an_extraction_template_before_its_examples():
    assert context.examples_heading("Extract {entity_types_guidance}.\n---Examples---\n{examples}\n") == ".\n---Examples---\n"


def test_a_rebuild_after_a_change_to_the_examples_alone_reuses_every_extraction(tmp_path, profile, monkeypatch):
    class Reading(MarkerModels):
        system_prompts = []

        async def extract(self, prompt, *args, **kwargs):
            self.system_prompts.append(kwargs.get("system_prompt"))
            return await super().extract(prompt, *args, **kwargs)

    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile)
    MarkerModels.prompts.clear()
    examples = graph.context.ontology.PROFILE["entity_extraction_examples"]
    change_prompts(monkeypatch, entity_extraction_examples=[examples[0] + "\nA synthetic example note.", *examples[1:]])
    generation(tmp_path, "generation-2", records, profile)
    assert extractions() == []
    generation(tmp_path, "generation-3", [*records, marker_record(3, "THIRDMARK")], profile, models=Reading)
    assert MarkerModels.extracted() == {"THIRDMARK"}
    read = [prompt for prompt in Reading.system_prompts if prompt]
    assert read and all("A synthetic example note." in prompt for prompt in read)


def test_the_store_keeps_only_the_latest_extractions_of_each_source(tmp_path, profile, monkeypatch):
    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile)
    for number in range(2, 5):
        change_prompts(monkeypatch, entity_types_guidance=f"Synthetic guidance {number}")
        last = generation(tmp_path, f"generation-{number}", records, profile)
    assert stored_keys(tmp_path) == generation_extractions(last)


def test_a_rebuild_against_another_chat_endpoint_extracts_every_chunk(tmp_path, profile, tmp_path_factory):
    class Hosted(MarkerModels):
        def __init__(self, config, *args, **kwargs):
            super().__init__()
            self.config = {**self.config, "chat_url": config["chat_url"]}

    MarkerModels.prompts = []
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    generation(tmp_path, "generation-1", records, profile, models=Hosted)
    calls = len(extractions())
    MarkerModels.prompts.clear()
    other = settings_profile(tmp_path_factory, chat_url="http://other-host:11434/v1")
    generation(tmp_path, "generation-2", records, other, models=Hosted)
    assert MarkerModels.extracted() == {"FIRSTMARK", "SECONDMARK"}
    assert len(extractions()) == calls


@pytest.mark.parametrize("over_previous", (False, True))
def test_a_record_the_request_no_longer_holds_leaves_the_store(tmp_path, over_previous, profile):
    MarkerModels.prompts = []
    kept, withdrawn = marker_record(1, "KEPTMARK"), marker_record(2, "GONEMARK")
    first = generation(tmp_path, "generation-1", [kept, withdrawn], profile)
    assert "GONEMARK" in (tmp_path / "extraction-responses.json").read_text()
    second = generation(tmp_path, "generation-2", [kept], profile, previous=first if over_previous else None)
    assert "KEPTMARK" in (tmp_path / "extraction-responses.json").read_text()
    assert "GONEMARK" not in (tmp_path / "extraction-responses.json").read_text()
    assert "GONEMARK" not in stored_text(second)


def test_a_batch_over_a_generation_restores_the_rows_of_records_it_kept(tmp_path, profile):
    MarkerModels.prompts = []
    kept = marker_record(1, "KEPTMARK")
    first = generation(tmp_path, "generation-1", [kept], profile)
    (tmp_path / "extraction-responses.json").unlink()
    generation(tmp_path, "generation-2", [kept, marker_record(2, "NEWMARK")], profile, previous=first)
    assert generation_extractions(first) <= stored_keys(tmp_path)


def test_a_batch_that_fails_after_its_extraction_stores_what_a_published_batch_would(tmp_path, profile):
    MarkerModels.prompts = []
    records = [marker_record(1, "KEPTMARK")]
    with patch.object(graph.project_claims, "extract", side_effect=RuntimeError("synthetic failure")), \
            pytest.raises(graph.BuildFailure):
        generation(tmp_path, "generation-1", records, profile)
    stored = stored_responses(tmp_path)
    MarkerModels.prompts.clear()
    published = generation(tmp_path, "generation-2", records, profile)
    assert extractions() == []
    assert stored_responses(tmp_path) == stored and stored_keys(tmp_path) == generation_extractions(published)


def test_a_batch_that_undoes_the_edit_of_a_failed_batch_stores_the_responses_of_the_text_it_publishes(tmp_path, profile):
    MarkerModels.prompts = []
    original = marker_record(1, "KEPTMARK")
    first = generation(tmp_path, "generation-1", [original], profile)
    with patch.object(graph.project_claims, "extract", side_effect=RuntimeError("synthetic failure")), \
            pytest.raises(graph.BuildFailure):
        generation(tmp_path, "generation-2", [original | {"text": "Vendor update EDITMARK"}], profile, previous=first)
    third = generation(tmp_path, "generation-3", [original], profile, previous=first)
    generation(tmp_path, "generation-4", [original], profile, previous=third)
    assert "EDITMARK" not in (tmp_path / "extraction-responses.json").read_text()
    MarkerModels.prompts.clear()
    generation(tmp_path, "generation-5", [original], profile)
    assert extractions() == []


@pytest.mark.parametrize("failure", (OSError("synthetic disk full"), ValueError("synthetic disk full"), KeyError("synthetic disk full")))
def test_a_published_generation_stays_built_when_its_responses_cannot_be_stored(tmp_path, profile, capsys, failure):
    MarkerModels.prompts = []
    with patch.object(graph.context, "save_responses", side_effect=failure):
        first = generation(tmp_path, "generation-1", [marker_record(1, "KEPTMARK")], profile)
    assert generation_extractions(first)
    assert not (tmp_path / "extraction-responses.json").exists()
    assert "synthetic disk full" in capsys.readouterr().err


@pytest.mark.parametrize("content", ("", "{not json", '{"slack:1": "synthetic"}', "[]"))
def test_an_unreadable_store_counts_as_empty_and_is_rewritten(tmp_path, content, profile):
    MarkerModels.prompts = []
    (tmp_path / "extraction-responses.json").write_text(content)
    first = generation(tmp_path, "generation-1", [marker_record(1, "KEPTMARK")], profile)
    assert stored_keys(tmp_path) == generation_extractions(first)


def graph_directories(tmp_path):
    for name in ("unified", "audience"):
        (tmp_path / name).mkdir(mode=0o700)
    return tmp_path / "unified", tmp_path / "audience"


def test_an_audience_build_takes_its_sources_extractions_from_the_seed_store_and_nothing_else(tmp_path, profile):
    MarkerModels.prompts = []
    unified, audience = graph_directories(tmp_path)
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK"), marker_record(3, "HIDDENMARK")]
    generation(unified, "generation-1", records, profile)
    seed = unified / "extraction-responses.json"
    before, modified = seed.read_bytes(), seed.stat().st_mtime_ns
    MarkerModels.prompts.clear()
    built = generation(audience, "generation-1", records[:2], profile, seed_store=str(seed))
    assert extractions() == []
    assert set(stored_responses(audience)) == {"slack:1", "slack:2"}
    assert "HIDDENMARK" not in stored_text(built) + (audience / "extraction-responses.json").read_text()
    assert (seed.read_bytes(), seed.stat().st_mtime_ns) == (before, modified)


def test_the_graphs_own_row_wins_over_the_seed_stores_row_of_the_same_key(tmp_path, profile):
    MarkerModels.prompts = []
    unified, audience = graph_directories(tmp_path)
    records = [marker_record(1, "FIRSTMARK")]
    generation(unified, "generation-1", records, profile)
    own = {source: {key: {**row, "return": row["return"].replace("FIRSTMARK", "OWNMARK")} for key, row in rows.items()}
           for source, rows in stored_responses(unified).items()}
    (audience / "extraction-responses.json").write_text(json.dumps(own))
    (audience / "extraction-responses.json").chmod(0o600)
    MarkerModels.prompts.clear()
    built = generation(audience, "generation-1", records, profile, seed_store=str(unified / "extraction-responses.json"))
    assert [prompt.startswith("---Task---\nBased on the last extraction task") for prompt in extractions()] == [True]
    assert any("OWNMARK" in name for name in entities_and_relations(built)[0])
    assert not any("FIRSTMARK" in name for name in entities_and_relations(built)[0])


def test_a_seed_stores_row_filed_under_a_source_outside_the_request_is_not_used(tmp_path, profile):
    MarkerModels.prompts = []
    unified, audience = graph_directories(tmp_path)
    records = [marker_record(1, "FIRSTMARK")]
    generation(unified, "generation-1", records, profile)
    seed = unified / "extraction-responses.json"
    elsewhere = {"slack:9": {key: {**row, "return": row["return"].replace("FIRSTMARK", "SEEDMARK")}
                             for key, row in stored_responses(unified)["slack:1"].items()}}
    seed.write_text(json.dumps(elsewhere))
    MarkerModels.prompts.clear()
    built = generation(audience, "generation-1", records, profile, seed_store=str(seed))
    assert MarkerModels.extracted() == {"FIRSTMARK"}
    assert "SEEDMARK" not in stored_text(built)


def test_a_store_the_engine_wrote_is_owner_only_under_a_permissive_umask(tmp_path, profile):
    MarkerModels.prompts = []
    previous = os.umask(0o022)
    try:
        generation(tmp_path, "generation-1", [marker_record(1, "FIRSTMARK")], profile)
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / "extraction-responses.json").stat().st_mode) == 0o600


def link_to_a_store(seed):
    target = seed.with_name("target.json")
    target.write_text("{}")
    target.chmod(0o600)
    seed.symlink_to(target)


def readable_by(mode):
    def make(seed):
        seed.write_text("{}")
        seed.chmod(mode)
    return make


@pytest.mark.parametrize("make", (os.mkfifo, link_to_a_store, os.mkdir, readable_by(0o640), readable_by(0o604)),
                         ids=("fifo", "symlink", "directory", "group-readable", "world-readable"))
def test_a_seed_store_that_is_not_a_regular_file_only_we_may_read_is_refused_before_the_build(tmp_path, profile, make):
    MarkerModels.prompts = []
    seed = tmp_path / "unified" / "extraction-responses.json"
    seed.parent.mkdir(mode=0o700)
    make(seed)
    with deadline(1), pytest.raises(ValueError):
        generation(tmp_path, "generation-1", [marker_record(1, "FIRSTMARK")], profile, seed_store=str(seed))
    assert MarkerModels.prompts == []
    assert not (tmp_path / "generation-1" / "index").exists()


def test_a_missing_seed_store_counts_as_empty(tmp_path, profile):
    MarkerModels.prompts = []
    missing = tmp_path / "unified" / "extraction-responses.json"
    generation(tmp_path, "generation-1", [marker_record(1, "FIRSTMARK")], profile, seed_store=str(missing))
    assert MarkerModels.extracted() == {"FIRSTMARK"}
    assert not missing.parent.exists()


@pytest.mark.parametrize("seed_store", ("extraction-responses.json", "", 7))
def test_a_seed_store_that_is_not_an_absolute_path_is_refused(tmp_path, profile, seed_store):
    MarkerModels.prompts = []
    with pytest.raises(ValueError, match="seed_store"):
        generation(tmp_path, "generation-1", [marker_record(1, "FIRSTMARK")], profile, seed_store=seed_store)
    assert MarkerModels.prompts == []


def test_a_response_store_needs_the_requested_snapshot(tmp_path):
    snapshot = graph.snapshot({"revision": "a" * 64, "records": [record()]})
    for arguments in ({"response_stores": [tmp_path / "extraction-responses.json"]}, {"requested_snapshot": snapshot}):
        with pytest.raises(ValueError, match="requested snapshot"):
            asyncio.run(graph.context.build(snapshot, tmp_path / "index", SyntheticModels(), **arguments))


def test_a_build_stopped_mid_insert_leaves_the_store_readable_and_unchanged(tmp_path, profile):
    class Stopping(MarkerModels):
        async def extract(self, prompt, *args, **kwargs):
            if "NEWMARK" in prompt:
                raise RuntimeError("synthetic stop")
            return await super().extract(prompt, *args, **kwargs)

    MarkerModels.prompts = []
    kept = marker_record(1, "KEPTMARK")
    first = generation(tmp_path, "generation-1", [kept], profile)
    before = (tmp_path / "extraction-responses.json").read_bytes()
    with pytest.raises(graph.BuildFailure):
        generation(tmp_path, "generation-2", [kept, marker_record(2, "NEWMARK")], profile, models=Stopping)
    assert (tmp_path / "extraction-responses.json").read_bytes() == before
    request = graph.snapshot({"revision": "a" * 64, "records": [kept]})
    with patch.object(graph.context.os, "replace", side_effect=OSError("synthetic stop")), pytest.raises(OSError):
        graph.context.save_responses(tmp_path / "extraction-responses.json", first / "index", request)
    assert (tmp_path / "extraction-responses.json").read_bytes() == before
    assert json.loads(before)


@pytest.mark.parametrize("parallelism", (1, 2))
def test_batch_reports_model_calls_during_storage_flush(tmp_path, monkeypatch, profile, parallelism):
    monkeypatch.setattr(graph.context, "PROGRESS_SECONDS", .01)
    monkeypatch.setattr(graph.context, "EMBEDDING_TEXTS_PER_CALL", 1)
    progress = tmp_path / "generation" / "index" / "progress.json"
    seen = []
    lock = asyncio.Lock()

    class Models(MarkerModels):
        async def embed(self, texts):
            async with lock:
                before = json.loads(progress.read_text())
                vectors = await super().embed(texts)
                await asyncio.sleep(.05)
                seen.append((before, self.calls, json.loads(progress.read_text())))
                return vectors

    generation(tmp_path, "generation", [marker_record(1, "FIRSTMARK")], profile,
               parallelism=parallelism, models=Models, read_claims=False)
    assert len(seen) >= 2
    for before, calls, during in seen:
        assert during == {**before, "model_calls": calls}


def test_serial_build_reports_model_calls_while_one_source_is_still_running(tmp_path, monkeypatch, profile):
    monkeypatch.setattr(graph.context, "PROGRESS_SECONDS", .01, raising=False)
    seen = []
    root = tmp_path / "generation"
    root.mkdir(mode=0o700)

    class Models(SyntheticModels):
        def __init__(self, *args, **kwargs):
            self.calls = 0

        async def extract(self, prompt, *args, **kwargs):
            await asyncio.sleep(.05)
            progress = root / "index" / "progress.json"
            if progress.exists():
                seen.append(json.loads(progress.read_text()))
            return await super().extract(prompt, *args, **kwargs)

    large = {**record(), "text": " ".join(f"Paragraph {n} describes the pilot evaluation." for n in range(300))}
    with patch.object(graph, "ConfiguredModels", Models):
        asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-a", "records": [large]}, profile=profile))
    running = [row["model_calls"] for row in seen if row["completed_sources"] == 0]
    assert len(set(running)) >= 2 and running == sorted(running)
    assert all(row["total_sources"] == 1 for row in seen)


def test_blank_openrouter_key_is_rejected_by_the_profile(tmp_path):
    root = tmp_path / "settings"
    root.mkdir(mode=0o700)
    settings = {**graph.private_textbooks.OPENROUTER_DEFAULT, "chat_key": "k", "embedding_key": "   "}
    graph.private_textbooks.write(root / "settings.json", settings)
    with pytest.raises(graph.ModelSettingsFailure):
        graph.configured_profile(root)


def test_the_profile_command_names_the_profile_while_an_openrouter_key_is_blank(tmp_path):
    settings_root, generation = tmp_path / "settings", tmp_path / "generation"
    settings_root.mkdir(mode=0o700)
    generation.mkdir(mode=0o700)
    settings = {**graph.private_textbooks.OPENROUTER_DEFAULT, "embedding_key": "k"}
    graph.private_textbooks.write(settings_root / "settings.json", settings)
    arguments = SimpleNamespace(root=str(generation), model_settings_root=str(settings_root), command="profile",
                                parallelism=1, workspace_sources=False)
    assert graph.main(arguments) == {"profile_id": graph.profile_id(graph.approved_model_fields(settings)),
                                     "claim_stage": graph.project_claims.stage(graph.runtime_config(settings))}


@pytest.mark.parametrize("command", ("search", "projects"))
def test_a_read_runs_while_the_openrouter_chat_key_it_never_sends_is_blank(tmp_path, command):
    settings_root, generation = tmp_path / "settings", tmp_path / "generation"
    settings_root.mkdir(mode=0o700)
    generation.mkdir(mode=0o700)
    settings = {**graph.private_textbooks.OPENROUTER_DEFAULT, "embedding_key": "k"}
    graph.private_textbooks.write(settings_root / "settings.json", settings)
    arguments = SimpleNamespace(root=str(generation), model_settings_root=str(settings_root), command=command,
                                parallelism=1, workspace_sources=False)
    read = (AsyncMock if command == "search" else Mock)(return_value={"graph": [], "results": []})
    with patch.object(graph, command, read), patch.object(graph.sys, "stdin", StringIO('{"query": "Synthetic question"}')):
        assert graph.main(arguments) == {"graph": [], "results": []}
    profile_id, config = read.call_args.kwargs["profile"]
    assert profile_id == graph.profile_id(graph.approved_model_fields(settings))
    assert config["embedding_key"] == "k" and "chat_key" not in config


@pytest.mark.parametrize("finishes, calls_made", [(["length", "stop"], 2), (["length", "length"], 2)])
def test_a_graph_build_asks_once_more_after_five_seconds_when_an_extraction_is_cut_off(finishes, calls_made):
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)
    calls, waits = [], []

    async def post(url, json, headers):
        finish = finishes[len(calls)]
        calls.append(url)
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [
            {"finish_reason": finish, "message": {"content": "complete graph" if finish == "stop" else "partial graph"}}]})

    async def sleep(delay):
        waits.append(delay)

    async def run():
        client = AsyncMock()
        client.__aenter__.return_value = SimpleNamespace(post=post)
        with patch.object(graph.context.httpx, "AsyncClient", return_value=client), \
                patch.object(graph.context.asyncio, "sleep", sleep):
            try:
                return await models.extract("synthetic input")
            except RuntimeError:
                return None

    result = asyncio.run(run())
    assert (result, len(calls), waits) == ("complete graph" if finishes[-1] == "stop" else None, calls_made, [5])


@pytest.mark.parametrize("status", [429, 529])
def test_a_graph_build_waits_out_a_chat_rate_limit_or_overload_from_any_provider(status):
    models = graph.ConfiguredModels({**graph.private_textbooks.OPENROUTER_DEFAULT, "chat_url": "https://api.anthropic.com/v1",
                                     "chat_model": "claude-haiku-5-5"}, ingestion=True)
    requests = []

    async def post(url, json, headers):
        requests.append(url)
        request = httpx.Request("POST", url)
        if len(requests) == 1:
            return httpx.Response(status, headers={"Retry-After": "1"}, request=request, json={"error": {}})
        return httpx.Response(200, request=request, json={"choices": [{"finish_reason": "stop", "message": {"content": "synthetic result"}}]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        assert asyncio.run(models.extract("Synthetic prompt")) == "synthetic result"
    assert len(requests) == 2 and not models.failed


def test_requests_waiting_on_a_cooldown_resume_spread_out(monkeypatch):
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)
    spreads = iter([0, .3, .6])
    monkeypatch.setattr(graph, "uniform", lambda low, high: next(spreads))
    sent = []

    async def run():
        loop = asyncio.get_running_loop()

        async def post(url, json, headers):
            sent.append(loop.time())
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "choices": [{"finish_reason": "stop", "message": {"content": "synthetic result"}}]})

        client = AsyncMock()
        client.__aenter__.return_value = SimpleNamespace(post=post)
        models.cooldown_until = loop.time() + .2
        with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
            await asyncio.gather(*(models.extract("Synthetic prompt") for _ in range(3)))

    asyncio.run(run())
    assert max(sent) - min(sent) >= .5


def test_a_request_released_from_a_cooldown_sends_while_a_new_one_holds_later_requests(monkeypatch):
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)
    spreads = iter([0, .3, .6])
    monkeypatch.setattr(graph, "uniform", lambda low, high: next(spreads, 0))
    sent = []

    async def run():
        loop = asyncio.get_running_loop()
        start = loop.time()

        async def post(url, json, headers):
            sent.append((json["messages"][-1]["content"], loop.time() - start))
            request = httpx.Request("POST", url)
            if len(sent) == 1:
                return httpx.Response(429, headers={"Retry-After": "1"}, request=request, json={"error": {}})
            return httpx.Response(200, request=request, json={
                "choices": [{"finish_reason": "stop", "message": {"content": "synthetic result"}}]})

        async def later():
            await asyncio.sleep(.2)
            return await models.extract("Later")

        client = AsyncMock()
        client.__aenter__.return_value = SimpleNamespace(post=post)
        models.cooldown_until = loop.time() + .1
        with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
            await asyncio.gather(*(models.extract(f"Released {number}") for number in range(3)), later())

    asyncio.run(run())
    limited = sent[0][0]
    # The other released requests keep the spread they drew; the new request and the limited one's retry wait.
    released = [time for prompt, time in sent if prompt.startswith("Released") and prompt != limited]
    assert len(released) == 2 and max(released) < .8
    assert len(sent) == 5 and min(time for prompt, time in sent if prompt in (limited, "Later") and time > .2) >= 1.1


def test_bizmap_graphs_extract_in_korean_with_business_entity_types(monkeypatch, tmp_path):
    monkeypatch.setattr(graph.context, "LightRAG", lambda **options: options)
    models = SimpleNamespace(config={"chat_model": "chat", "embedding_model": "embedding", "dimensions": 2})
    bizmap = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [record()]}))
    other = graph.context.Corpus({"principal": "reader", "records": []})
    built = graph.context.engine(tmp_path, models, building=True, extraction_profile=bizmap.extraction_profile)
    assert built["addon_params"]["language"] == "Korean"
    assert "Requirement" in built["addon_params"]["entity_types_guidance"]
    assert "addon_params" not in graph.context.engine(tmp_path, models, building=True, extraction_profile=other.extraction_profile)
    assert graph.context.index_config(models, bizmap)["extraction_profile"] == graph.context.ontology.PROFILE
    assert "extraction_profile" not in graph.context.index_config(models, other)
    assert graph.context.index_config(models, extraction_profile="business")["extraction_profile"] == graph.context.ontology.PROFILE


def test_a_build_counts_the_cut_off_replies_it_used():
    models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)
    for call, flag in enumerate((True, False, True)):
        models.record_receipt({"call": call, "status": "completed"} | ({"cut_off_reply_used": True} if flag else {}))
    assert models.cut_off_replies == 2


def test_an_index_extracted_under_another_profile_is_not_reused():
    models = SimpleNamespace(config={"chat_model": "chat", "embedding_model": "embedding", "dimensions": 2})
    prior = {"principal": "reader", "records": []}
    ready = {"config": graph.context.index_config(models, graph.context.Corpus(prior))}
    assert graph.context.reusable(ready, prior, models, None)
    assert not graph.context.reusable(ready, prior, models, graph.EXTRACTION_PROFILE)
    for invalid in ([], {}):
        with pytest.raises(ValueError):
            graph.context.Corpus({**prior, "extraction_profile": invalid})


def document(provider, number, modified):
    identity = f"doc{number:03d}" if provider == "drive" else f"{number:032x}"
    row = workspace_document(provider)
    url = f"https://drive.google.com/file/d/{identity}/view" if provider == "drive" else f"https://www.notion.so/{identity}"
    return {**row, "source_id": f"{provider}:{identity}", "url": url, "updated_at": modified,
            "provider_scope": {**row["provider_scope"], "resource_id": identity}}


def stamp(day):
    return f"2026-{day // 28 + 1:02d}-{day % 28 + 1:02d}T00:00:00+00:00"


def newest_first(rows):
    return sorted(rows, key=graph.recency, reverse=True)


def test_a_batch_takes_the_sources_in_turn_each_newest_first_and_withdrawn_records_alternate_with_new_ones(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 50)
    slack = [message(n, stamp(n)) for n in range(1, 301)]
    drive = [document("drive", n, stamp(n)) for n in range(1, 21)]
    notion = [document("notion", n, stamp(n)) for n in range(1, 11)]
    previous = published_generation(tmp_path / "previous", [slack[0], drive[0]], profile, principal=graph.WORKSPACE_PRINCIPAL)
    changed = [{**slack[0], "text": "Changed body"}, {**drive[0], "text": "Changed document"}]
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                 "records": [*slack[1:], *drive[1:], *notion, *changed]}, profile, workspace_sources=True)
    batch = seen["records"]
    assert [batch[0], batch[2]] == newest_first(changed)
    rest = [batch[1], *batch[3:]]
    by_source = lambda kind: [r for r in rest if r["source_type"] == kind]
    assert by_source("notion") == newest_first(notion)
    assert by_source("docs") == newest_first(drive[1:])
    assert by_source("slack") == newest_first(slack[1:])[:len(batch) - 2 - len(notion) - len(drive[1:])]
    assert (len(batch), result["remaining"]) == (graph.BATCH_SIZE, 330 - graph.BATCH_SIZE)


def test_a_generation_built_newest_first_is_reused_by_the_interleaved_order(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_SIZE", 80)
    slack = [message(n, stamp(n)) for n in range(1, 151)]
    drive = [document("drive", n, stamp(n)) for n in range(1, 6)]
    built = newest_first(slack)[:graph.BATCH_SIZE]
    stored = json.loads((Path(__file__).parent / "newest_first_generation.json").read_text())
    previous = published_generation(tmp_path / "previous", built, (stored["profile_id"], profile[1]), principal=graph.WORKSPACE_PRINCIPAL,
                                    config=stored["config"])
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous),
                                 "records": [*slack, *drive]}, profile, workspace_sources=True)
    assert seen["previous"] == previous / "index"
    ids = [row["source_id"] for row in seen["records"]]
    assert ids[:len(built)] == [row["source_id"] for row in slack if row in built]
    assert set(ids[len(built):]) == {row["source_id"] for row in drive} | {row["source_id"] for row in newest_first(slack)[graph.BATCH_SIZE:]}
    assert seen["progress"]["processed_count"] == len(built)
    assert result["remaining"] == 0


def large_part(provider, number, characters, modified):
    return {**document(provider, number, modified), "text": "x" * characters}


def test_a_batch_of_large_document_parts_stops_at_the_chunk_budget(tmp_path, profile):
    part_size = 2_000_000
    chunks_per_part = len(list(graph.context.chunk_ranges({"text": "x" * part_size})))
    fits = graph.BATCH_CHUNKS // chunks_per_part
    parts = [large_part("drive", n, part_size, stamp(n)) for n in range(1, fits + 2)]
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "records": parts}, profile, workspace_sources=True)
    expected = newest_first(parts)[:fits]
    assert seen["records"] == expected
    assert (result["indexed"], result["remaining"]) == ([r["source_id"] for r in expected], 1)
    assert seen["progress"] == {"processed_count": 0, "batch_total": fits, "retained_count": 0, "total_count": len(parts)}


def test_a_single_part_larger_than_the_chunk_budget_is_built_alone(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_CHUNKS", 10)
    big, small = large_part("drive", 1, 1600 * 50, stamp(2)), message(1, stamp(1))
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "records": [small, big]}, profile, workspace_sources=True)
    assert seen["records"] == [big] and (result["indexed"], result["remaining"]) == ([big["source_id"]], 1)


def test_records_left_over_by_the_chunk_budget_keep_their_previous_text_as_retained(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_CHUNKS", 10)
    first, second = large_part("drive", 1, 1600 * 8, stamp(2)), large_part("drive", 2, 1600 * 8, stamp(1))
    previous = published_generation(tmp_path / "previous", [first, second], profile, principal=graph.WORKSPACE_PRINCIPAL)
    changed = [{**first, "updated_at": stamp(5), "text": "y" * 1600 * 8}, {**second, "updated_at": stamp(4), "title": "Renamed"}]
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "previous": str(previous), "records": changed},
                                 profile, workspace_sources=True)
    assert seen["records"] == [changed[0], second]
    assert (result["indexed"], result["retained"], result["remaining"]) == ([first["source_id"]], [second["source_id"]], 1)
    assert seen["progress"] == {"processed_count": 0, "batch_total": 1, "retained_count": 1, "total_count": 2}


def test_consecutive_batch_records_alternate_sources_and_ties_follow_request_order(tmp_path, profile):
    slack = [message(n, stamp(1)) for n in range(1, 6)]
    drive = [document("drive", n, stamp(1)) for n in range(1, 6)]
    notion = [document("notion", n, stamp(1)) for n in range(1, 6)]
    seen, _ = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "records": [*slack, *drive, *notion]},
                            profile, workspace_sources=True)
    batch = seen["records"]
    assert [r["source_type"] for r in batch[:3]] == ["slack", "docs", "notion"]
    assert [r["source_type"] for r in batch[3:6]] == ["slack", "docs", "notion"]
    assert batch[::3][:5] == slack and batch[1::3][:5] == drive and batch[2::3][:5] == notion


def test_split_document_parts_keep_their_order(tmp_path, profile):
    parts = [{**document("drive", 1, stamp(3)), "source_id": f"drive:doc001:{n}"} for n in (1, 2, 3)]
    seen, _ = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "records": [*parts, message(1, stamp(1))]},
                            profile, workspace_sources=True)
    assert [r["source_id"] for r in seen["records"] if r["source_type"] == "docs"] == [p["source_id"] for p in parts]


def test_a_batch_whose_chunk_count_equals_the_budget_is_taken_whole(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_CHUNKS", 10)
    parts = [large_part("drive", n, 1600 * 5, stamp(n)) for n in (1, 2, 3)]
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "records": parts}, profile, workspace_sources=True)
    assert seen["records"] == newest_first(parts)[:2] and result["remaining"] == 1


def test_a_record_longer_than_whole_chunks_counts_its_partial_chunk(tmp_path, profile, monkeypatch):
    monkeypatch.setattr(graph, "BATCH_CHUNKS", 4)
    parts = [large_part("drive", n, 1601, stamp(n)) for n in (1, 2, 3)]
    seen, result = planned_batch(tmp_path / "candidate", {"revision": "a" * 64, "records": parts}, profile, workspace_sources=True)
    assert seen["records"] == newest_first(parts)[:2] and result["remaining"] == 1


def test_the_graph_rank_counts_only_the_graph_records_returned():
    corpus = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [record()]}))
    url = record()["url"]

    def entity(source_url, chunk_id):
        return {"kind": "entity", "name": "Example", "description": "Derived", "sources": [{"url": source_url, "read_source": {"chunk_id": chunk_id}}]}

    result = {"graph": [entity("https://evil.example", "c1"), entity(url, "c2"), entity(url, "c1")],
              "results": [{"url": url, "chunk_id": "c1", "text": "Original", "matched": [{"retrieval": "mix", "rank": 1}, {"retrieval": "graph", "rank": 1}]}]}
    assert graph.safe_results(result, corpus)["results"][0]["matched"] == [{"retrieval": "mix", "rank": 1}, {"retrieval": "graph", "rank": 2}]
    beyond = {"graph": [entity(url, "c2")] * 20 + [entity(url, "c1")],
              "results": [{"url": url, "chunk_id": "c1", "text": "Original", "matched": [{"retrieval": "graph", "rank": 21}]}]}
    assert graph.safe_results(beyond, corpus)["results"][0]["matched"] == []


def test_search_results_keep_how_each_matched():
    corpus = graph.context.Corpus(graph.snapshot({"revision": "a" * 64, "records": [record()]}))
    matched = [{"retrieval": "mix", "rank": 2}, {"retrieval": "keyword_text", "rank": 1}]
    result = {"graph": [], "results": [{"url": record()["url"], "text": "Original", "matched": matched}]}
    assert graph.safe_results(result, corpus)["results"][0]["matched"] == matched


def test_a_refused_summary_whose_first_description_passes_the_bound_stores_it_cut_to_the_bound():
    async def refuse(prompt, **kwargs):
        raise graph.context.ReplyRefused("refused")

    tokenizer = TiktokenTokenizer()
    config = {"tokenizer": tokenizer, "summary_context_size": 12000, "summary_max_tokens": 1200, "force_llm_summary_on_merge": 8,
              "summary_length_recommended": 600, "addon_params": {}, "role_llm_funcs": {"extract": refuse}, "llm_model_name": "m"}
    text, _ = asyncio.run(lightrag_operate._handle_entity_relation_summary("Entity", "E", ["word " * 5000, "small"], "<SEP>", config))
    assert 0 < len(tokenizer.encode(text)) <= 1200


def chat_replies(replies):
    async def post(url, json, headers):
        return httpx.Response(200, request=httpx.Request("POST", url), json=replies.pop(0))
    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    return client


async def summarized(models, prompt):
    token = graph.context.SUMMARY_CALL.set(True)
    try:
        return await models.extract(prompt)
    finally:
        graph.context.SUMMARY_CALL.reset(token)


def test_a_client_restored_from_a_ledger_holding_a_refused_summary_keeps_taking_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(graph.context, "CHAT_BACKOFF", (0,))
    ledger, refused = tmp_path / "receipts.jsonl", {"choices": [{"finish_reason": "content_filter", "message": {"content": "Withheld"}}]}
    with patch.object(graph.context.httpx, "AsyncClient", return_value=chat_replies(
            [refused, {"choices": [{"finish_reason": "stop", "message": {"content": "fine"}}]}])):
        models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True, receipts=ledger)
        with pytest.raises(graph.context.ReplyRefused):
            asyncio.run(summarized(models, "summarize"))
        restored = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True, receipts=ledger)
        assert not restored.failed
        assert asyncio.run(restored.extract("next")) == "fine"
    assert "Withheld" not in ledger.read_text()


def test_a_batch_reports_the_endpoint_failure_that_follows_a_refused_summary(monkeypatch):
    monkeypatch.setattr(graph.context, "CHAT_BACKOFF", (0,))
    refused = {"choices": [{"finish_reason": "content_filter", "message": {"content": "Withheld"}}]}

    async def post(url, json, headers):
        if not replies:
            return httpx.Response(503, request=httpx.Request("POST", url), json={})
        return httpx.Response(200, request=httpx.Request("POST", url), json=replies.pop(0))
    replies, client = [refused], AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    with patch.object(graph.context.httpx, "AsyncClient", return_value=client):
        models = graph.ConfiguredModels(graph.private_textbooks.OPENROUTER_DEFAULT, ingestion=True)
        with pytest.raises(graph.context.ReplyRefused):
            asyncio.run(summarized(models, "summarize"))
        with pytest.raises(RuntimeError):
            asyncio.run(models.extract("next"))
    assert models.failure_code == "local_model_http_error"


@pytest.mark.parametrize("fail", [True, False], ids=["flush_progress_write", "progress_snapshot"])
def test_flush_progress_write_preserves_the_batch_and_previous_snapshot(tmp_path, profile, monkeypatch, fail):
    monkeypatch.setattr(context, "PROGRESS_SECONDS", .01)
    progress = tmp_path / "candidate" / "index" / "progress.json"
    original = Path.open
    observed = []

    class Slow(MarkerModels):
        async def embed(self, texts):
            vectors = await super().embed(texts)
            await asyncio.sleep(.05)
            return vectors

    def opening(path, mode="r", *args, **kwargs):
        if mode == "w" and path.parent == progress.parent and "progress.json" in path.name and progress.exists():
            before = progress.read_text()
            if json.loads(before)["completed_sources"] == 1:
                if fail and not observed:
                    observed.append(None)
                    raise OSError(errno.EMFILE, "one failed progress open")
                stream = original(path, mode, *args, **kwargs)
                observed.append((before, progress.read_text()))
                return stream
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opening)
    try:
        root = generation(tmp_path, "candidate", [marker_record(1, "FIRSTMARK")], profile, models=Slow, read_claims=False)
    except graph.BuildFailure as error:
        raise error.__context__
    assert (root / "ready.json").exists()
    assert observed
    if fail:
        assert observed[0] is None
    else:
        for before, during in observed:
            assert during == before


def test_claim_progress_counts_all_sources_after_final_build_progress_writes_fail(tmp_path, profile, monkeypatch):
    write = context.write_private_json

    def fail_final_progress(path, value):
        if path.name == "progress.json" and value["completed_sources"] == 2:
            raise OSError(errno.EMFILE, "failed final build progress write")
        write(path, value)

    class Models(MarkerModels):
        async def extract(self, prompt, system_prompt=None, **kwargs):
            self.calls += 1
            if (system_prompt or "").startswith(graph.project_claims.PROMPT):
                return "NONE"
            if "FIRSTMARK" in prompt:
                return "entity<|#|>FIRSTMARK<|#|>Project<|#|>A vendor project.\n<|COMPLETE|>"
            return "<|COMPLETE|>"

    monkeypatch.setattr(context, "write_private_json", fail_final_progress)
    records = [marker_record(1, "FIRSTMARK"), marker_record(2, "SECONDMARK")]
    root = generation(tmp_path, "candidate", records, profile, models=Models, read_claims=True)
    progress = json.loads((root / "index" / "progress.json").read_text())
    assert "rechecked_sources" in progress
    assert progress["completed_sources"] == progress["total_sources"] == 2


def test_refused_backup_does_not_count_as_a_flush_call(tmp_path, monkeypatch):
    sent = []

    async def post(self, url, **kwargs):
        sent.append(url)
        return httpx.Response(429, request=httpx.Request("POST", url), json={})

    @asynccontextmanager
    async def building(source, index, models, **kwargs):
        models.calls = models.max_calls - 1
        with context.stage("storage_flush"):
            await models.embed(["last"])
        yield

    monkeypatch.setattr(context, "building", building)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    config = dict(SETTINGS, embedding_backup_url="http://ollama-backup:11434/v1")
    request = {"revision": "a" * 64, "build": "probe", "records": [marker_record(1, "FIRSTMARK")]}
    with pytest.raises(graph.BuildFailure) as caught:
        asyncio.run(graph.build_batch(tmp_path, request, profile=("id", config)))
    assert sent == [LOCAL + "/embeddings"]
    stages = caught.value.result["stages"]
    assert stages["embedding_calls_in_storage_flush"]["count"] == 1
    assert stages.get("embedding_backup_calls_in_storage_flush", {}).get("count", 0) == 0
