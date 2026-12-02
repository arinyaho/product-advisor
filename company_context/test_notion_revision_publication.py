import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from company_context import document_sources, document_sync, sync
from company_context.collect_notion import collect, open_store
from company_context.context import Corpus, digest, index_config, validate_checkpoint
from company_context.test_native import SyntheticModels


PRINCIPAL = "slack:T1:U1"
OLD = "2026-01-01T00:00:00Z"
NEW = "2026-01-02T00:00:00Z"


def fixture(root, monkeypatch, ids, *, churn=False):
    class Notion:
        revisions = {identity: OLD for identity in ids}
        recaptured = []
        client = SimpleNamespace(close=lambda: None)
        def __init__(self, *_):
            pass
        def request(self, method, path, **kwargs):
            if path == "users/me":
                return {"id": "bot1", "bot": {"workspace_id": "W"}}
            if path == "search":
                return {"object": "list", "results": [{"id": i, "object": "page"} for i in ids]}
            if path.startswith("pages/"):
                identity = path.split("/")[1]
                return {"id": identity, "object": "page", "properties": {}, "last_edited_time": self.revisions[identity]}
            if path.startswith("blocks/"):
                identity = path.split("/")[1]
                revision = self.revisions[identity]
                if revision != OLD:
                    self.recaptured.append(identity)
                    if churn and identity == "p1":
                        self.revisions[identity] = revision[:8] + f"{int(revision[8:10]) + 1:02}" + revision[10:]
                return {"object": "list", "results": [{"object": "block", "id": identity + "-paragraph", "type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "Synthetic body " + revision}]}}]}
            assert path == "comments", path
            return {"object": "list", "results": []}

    provider = {"workspace_id": "W", "connection_id": "bot1", "token_file": "synthetic", "database": str(root / "capture.sqlite")}
    db = open_store(provider["database"], {"workspace_id": "W", "connection_id": "bot1", "api_version": "2025-09-03"})
    try:
        collect(Notion(), db)
    finally:
        db.close()
    monkeypatch.setattr(document_sources, "Notion", Notion)
    monkeypatch.setattr(document_sync, "Slack", lambda _: SimpleNamespace(client=SimpleNamespace(close=lambda: None)))
    def refresh_slack(_api, path):
        from datetime import datetime, timezone
        access = {"principal": PRINCIPAL, "checked_at": datetime.now(timezone.utc).isoformat(), "channel_ids": []}
        sync.write_json(path, access)
        return access
    monkeypatch.setattr(document_sync, "refresh_access", refresh_slack)
    config = root / "models.json"
    sync.write_json(config, {})
    settings = {"principal": PRINCIPAL, "providers": {"notion": provider}, "index_parallelism": 4, "batch_sources": 1, "budget_usd": 10, "slack_token_file": "synthetic", "model_config": str(config), "mcp_token_file": str(root / "unused")}
    captured = document_sources.export_capture("notion", provider, PRINCIPAL)
    current = root / "old"
    current.mkdir()
    sync.write_json(current / "snapshot.json", captured)
    (root / "current").symlink_to(current)
    Notion.revisions.update({identity: NEW for identity in ids})
    access = document_sources.refresh_document_access(root, settings, [captured])
    assert access["providers"]["notion"]["revision_pending_ids"] == ids
    return settings, Notion


@pytest.mark.parametrize("revision_changed", [False, True])
def test_operator_review_rechecks_the_exact_notion_replacement(tmp_path, monkeypatch, revision_changed):
    settings, api = fixture(tmp_path, monkeypatch, ["p1"])
    models = SyntheticModels()
    monkeypatch.setattr(sync, "Models", lambda *_, **kw: models)
    resumed_from = None

    async def fail_after_checkpoint(snapshot, directory, _models, *_args, **kwargs):
        assert kwargs["parallelism"] == 4
        corpus = Corpus(snapshot)
        assert corpus.records["notion:W:p1"]["updated_at"] == NEW
        if kwargs.get("resume"):
            assert kwargs["resume"] == resumed_from
            raise RuntimeError("synthetic resume reached the native build")
        index = directory / "index"
        workspace = index / ("company-" + digest(str(index))[:20])
        workspace.mkdir(parents=True)
        sync.write_json(directory / "snapshot.json", snapshot)
        sync.write_json(directory / "checkpoint-config.json", index_config(models, corpus))
        sync.write_json(workspace / "kv_store_doc_status.json", {identity: {"status": "failed"} for identity in corpus.document_ids.values()})
        sync.write_json(workspace / "kv_store_full_docs.json", {identity: {"parse_format": "raw", "process_options": "C", "content": identity} for identity in corpus.document_ids.values()})
        raise RuntimeError("synthetic failure after persistent checkpoint")
    monkeypatch.setattr(sync, "build", fail_after_checkpoint)

    rows = json.loads((tmp_path / "old/snapshot.json").read_text())["records"]
    batch = ({"principal": PRINCIPAL, "records": rows, "collection": {"completed_at": OLD}}, {})
    with pytest.raises(RuntimeError, match="synthetic failure"):
        asyncio.run(document_sync.synchronize(tmp_path, settings, slack_batch=batch))
    state_path = tmp_path / "sync.json"
    state = json.loads(state_path.read_text())
    assert state["phase"] == "build_failed"
    checkpoint = Path(state["candidate"])
    snapshot = json.loads((checkpoint / "snapshot.json").read_text())
    revision = digest(snapshot)
    expected = Corpus({**snapshot, "collection": {**snapshot["collection"], "resumed_from": revision}})
    validate_checkpoint(expected, models, checkpoint, 4)
    resumed_from = checkpoint
    state.update(phase="reviewed", reviewed_builds=[{"candidate": str(checkpoint)}],
                 resume_candidate={"path": str(checkpoint), "snapshot": revision, "config": index_config(models, expected)})
    sync.write_json(state_path, state)
    rows = json.loads((tmp_path / "old/snapshot.json").read_text())["records"]
    batch = ({"principal": PRINCIPAL, "records": rows, "collection": {"completed_at": OLD}}, {})
    if revision_changed:
        api.revisions["p1"] = "2026-01-03T00:00:00Z"
        error = pytest.raises(ValueError, match="reviewed recovery snapshot no longer passes")
    else:
        error = pytest.raises(RuntimeError, match="synthetic resume reached the native build")
    with error:
        asyncio.run(document_sync.synchronize(tmp_path, settings, slack_batch=batch))
    assert api.recaptured == ["p1"]


def test_recapture_rotates_after_late_revision_rejection(tmp_path, monkeypatch):
    settings, api = fixture(tmp_path, monkeypatch, ["p1", "p2"], churn=True)
    root = tmp_path
    async def publish(_args, snapshot, state, previous, refresh, updates):
        release = root / ("release-" + digest(snapshot)[:12])
        release.mkdir(exist_ok=True)
        sync.write_json(release / "snapshot.json", snapshot)
        (root / "current").unlink()
        (root / "current").symlink_to(release)
        state.update(updates)
        sync.write_json(root / "sync.json", state)
    monkeypatch.setattr(document_sync, "publish_snapshot", publish)

    for _ in range(2):
        asyncio.run(document_sync.synchronize(root, settings))
    assert api.recaptured == ["p1", "p2"]
    published = json.loads((root / "current/snapshot.json").read_text())["records"]
    assert [(row["source_id"], row["updated_at"]) for row in published] == [("notion:W:p2", NEW)]
