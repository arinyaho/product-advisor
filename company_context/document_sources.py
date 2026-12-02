"""Export completed document captures and revalidate their provider access."""

from contextlib import closing
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import httpx

from company_context.collect_drive import Drive
from company_context.collect_jira import OMITTED_FIELDS as JIRA_OMITTED_FIELDS, jira_cutoff, mien_access
from company_context.collect_notion import Notion, collect as collect_notion, enqueue, open_store
from company_context.collect_slack import SECRET
from company_context.context import Corpus, JIRA_CONNECTION, JIRA_PROJECT, JIRA_TENANT, digest, jira_link, timestamp


class IncompleteCapture(ValueError):
    pass


def object_row(db, kind, identity):
    row = db.execute("SELECT payload FROM objects WHERE kind=? AND id=?", (kind, identity)).fetchone()
    return json.loads(row[0]) if row else None


def members(db, kind, identity, captured=None):
    rows = db.execute("SELECT o.payload,o.captured_at FROM members m JOIN objects o ON o.kind=m.object_kind AND o.id=m.object_id WHERE m.task_kind=? AND m.task_id=? ORDER BY m.position,o.id", (kind, identity)).fetchall()
    if captured is not None: captured.extend(row[1] for row in rows)
    return [json.loads(row[0]) for row in rows]


def plain(value):
    if isinstance(value, list): return "".join(plain(v) for v in value)
    if isinstance(value, dict):
        if "plain_text" in value: return value["plain_text"]
        if "text" in value: return value["text"].get("content", "")
    return ""


def notion_records(db, settings, finished):
    tasks = {(kind, identity): bool(done) and error is None for kind, identity, done, error in db.execute("SELECT kind,id,done,error FROM tasks")}
    properties_by_page = {}
    for kind, identity in tasks:
        if kind == "property": properties_by_page.setdefault(identity.split("/", 1)[0], []).append(identity)
    def require_task(kind, identity):
        if not tasks.get((kind, identity), False): raise IncompleteCapture("page_dependencies_incomplete")
    def children(identity, visiting, dependencies, captured):
        nonlocal has_body_text
        if identity in visiting:
            return ["[Cyclic synced-block reference omitted]"]
        require_task("children", identity)
        result = []
        if db.execute("SELECT 1 FROM omissions WHERE kind='children' AND id=? AND reason='api_unsupported_block'", (identity,)).fetchone():
            result.append("[External page body unsupported by the Notion API]")
        for block in members(db, "children", identity, captured):
            if block.get("object") != "block" or block.get("archived") or block.get("in_trash"): continue
            kind = block.get("type"); value = block.get(kind, {})
            start = len(result)
            if value.get("rich_text"): result.append(plain(value["rich_text"]))
            if value.get("cells"): result.append("\t".join(plain(cell) for cell in value["cells"]))
            for key in ("title", "expression", "url"):
                if isinstance(value.get(key), str): result.append(value[key])
            if value.get("caption"): result.append(plain(value["caption"]))
            if any(part.strip() for part in result[start:]):
                has_body_text = True
            if kind == "synced_block" and value.get("synced_from"):
                original = value["synced_from"]["block_id"]
                dependencies.add("block:" + original)
                result.extend(children(original, visiting | {identity}, dependencies, captured))
            elif block.get("has_children") and kind not in ("child_page", "child_database"):
                result.extend(children(block["id"], visiting | {identity}, dependencies, captured))
        return result

    records, omissions = [], {}
    for (identity,) in db.execute("SELECT id FROM tasks WHERE kind='page' ORDER BY id"):
        page = object_row(db, "page", identity) or {}
        if page.get("archived") or page.get("in_trash"): continue
        captured = [row[0] for row in db.execute("SELECT captured_at FROM objects WHERE kind='page' AND id=?", (identity,))]
        dependencies = set()
        has_body_text = False
        try:
            require_task("page", identity)
            for key in properties_by_page.get(identity, []): require_task("property", key)
            body = children(identity, set(), dependencies, captured)
        except IncompleteCapture:
            omissions.setdefault("page_dependencies_incomplete", []).append(identity)
            continue
        properties = page.get("properties", {})
        title = next((plain(p.get("title", [])) for p in properties.values() if p.get("type") == "title"), "") or "Notion page " + identity
        parts = [title]
        for name, prop in properties.items():
            key = identity + "/" + prop.get("id", "")
            values = members(db, "property", key, captured)
            envelopes = [v["response"].get("property_item") for v in values if v.get("object") == "response_metadata" and not v["response"].get("next_cursor")]
            items = [v for v in values if v.get("object") == "property_item"]
            if db.execute("SELECT 1 FROM omissions WHERE kind='property' AND id=? AND reason='invalid_rollup_relations'", (key,)).fetchone():
                value = "[Rollup unavailable: Notion reported invalid relations]"
            elif items:
                value = [{k: v for k, v in item.items() if k not in ("id", "object")} for item in items]
                if prop.get("type") == "rollup" and envelopes and envelopes[-1]:
                    value = {"items": value, "aggregate": envelopes[-1].get("rollup")}
            elif prop.get("type") == "rollup" and envelopes and envelopes[-1]:
                value = envelopes[-1]
            elif db.execute("SELECT 1 FROM tasks WHERE kind='property' AND id=?", (key,)).fetchone():
                value = "[Property omitted or empty; see capture coverage]"
            else:
                value = prop
            parts.append(name + ": " + json.dumps(value, ensure_ascii=False, sort_keys=True))
        parts.extend(body)
        if not captured or (not page and not has_body_text):
            omissions.setdefault("no_retained_content", []).append(identity)
            continue
        text = "\n\n".join(part for part in parts if part)
        omission = "source_size_limit" if len(text) > 2_000_000 else "credential_pattern" if SECRET.search(text) else None
        if omission:
            omissions.setdefault(omission, []).append(identity)
            continue
        records.append({"source_id": "notion:" + settings["workspace_id"] + ":" + identity, "source_type": "notion", "url": page.get("url") or "https://www.notion.so/" + identity.replace("-", ""), "title": title, "text": text, "author": page.get("created_by", {}).get("id"), "occurred_at": page.get("created_time"), "updated_at": page.get("last_edited_time"), "collected_at": max(captured, default=finished), "record_kind": "source", "coverage": "Captured page properties and ordered block text; formatting normalized. Files, unsupported blocks, credential-pattern payloads and comments are excluded from indexing. Page metadata can be withheld independently of safe descendant text.", "provider_scope": {"provider": "notion", "connection": settings["connection_id"], "resource_id": identity, "dependencies": sorted(dependencies)}})
    return records, omissions


def export_capture(provider, settings, principal):
    if provider == "jira":
        return export_jira_capture(settings, principal)
    path = Path(settings["database"])
    if not path.exists(): raise IncompleteCapture("capture_not_started")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        meta = dict(db.execute("SELECT key,value FROM metadata"))
        partial = provider == "notion" and settings.get("allow_partial") is True
        if "finished_at" not in meta and not partial: raise IncompleteCapture("capture_in_progress")
        finished = meta.get("finished_at") or db.execute("SELECT max(captured_at) FROM objects").fetchone()[0]
        if provider == "notion":
            if meta.get("capture_schema") != "2" or meta.get("workspace_id") != settings["workspace_id"] or meta.get("connection_id") != settings["connection_id"]:
                raise ValueError("Notion capture identity or schema differs")
            unfinished = db.execute("SELECT count(*) FROM tasks WHERE done=0 OR error IS NOT NULL").fetchone()[0]
            if unfinished and not partial: raise IncompleteCapture("capture_has_unfinished_tasks")
            if partial and not meta.get("capture_id"): raise IncompleteCapture("capture_identity_missing")
            rows, omissions = notion_records(db, settings, finished)
            if not rows and unfinished: raise IncompleteCapture("capture_has_no_complete_pages")
            pending_pages = len(omissions.pop("page_dependencies_incomplete", []))
            empty_pages = len(omissions.pop("no_retained_content", []))
            coverage = {"capture_id": meta.get("capture_id"), "capture_complete": not unfinished, "pending_tasks": unfinished, "pending_pages": pending_pages, "empty_withheld_pages": empty_pages, "omissions": dict(db.execute("SELECT reason,count(*) FROM omissions GROUP BY reason")), "export_omissions": omissions}
        elif provider == "drive":
            if meta.get("email") != settings["email"] or meta.get("permission_id") != settings["permission_id"] or meta.get("capture_schema") != "1": raise ValueError("Drive capture identity or schema differs")
            if db.execute("SELECT count(*) FROM scopes WHERE done=0").fetchone()[0] or db.execute("SELECT count(*) FROM files WHERE status IN ('pending','failed')").fetchone()[0]: raise IncompleteCapture("capture_has_unfinished_tasks")
            rows = []
            for identity, metadata, text, coverage_text, collected in db.execute("SELECT id,metadata,text,coverage,collected_at FROM files WHERE status='ready' ORDER BY id"):
                item = json.loads(metadata)
                rows.append({"source_id": "drive:" + settings["permission_id"] + ":" + identity, "source_type": "docs", "url": item.get("webViewLink") or "https://drive.google.com/file/d/" + identity + "/view", "title": item.get("name") or identity, "text": text, "author": next((v.get("emailAddress") for v in item.get("owners", [])), None), "occurred_at": item.get("createdTime"), "updated_at": item.get("modifiedTime"), "collected_at": collected, "record_kind": "source", "coverage": coverage_text, "provider_scope": {"provider": "drive", "connection": settings["permission_id"], "resource_id": identity}})
            coverage = {"omissions": dict(db.execute("SELECT reason,count(*) FROM files WHERE status='omitted' GROUP BY reason"))}
        else: raise ValueError("Unknown document provider")
        return {"principal": principal, "records": rows, "collection": {"provider": provider, "completed_at": finished, **coverage}}


def jira_scope(settings, principal):
    tenant, project, connection = (settings[key] for key in ("tenant", "project", "connection"))
    if (
        settings.get("principal") != principal or not JIRA_TENANT.fullmatch(tenant)
        or not JIRA_PROJECT.fullmatch(project) or not JIRA_CONNECTION.fullmatch(connection)
    ):
        raise ValueError("Jira tenant, project or reader scope differs")
    return tenant, project, connection


def jira_resources(rows, tenant, project, connection):
    resources = {}
    for row in rows:
        scope = row["provider_scope"]
        identity = scope["resource_id"]
        link = jira_link(row["url"])
        if not link or link[0] != tenant or not link[1].startswith(project + "-") or scope["connection"] != connection:
            raise ValueError("Jira record is outside the pinned capture scope")
        if resources.setdefault(identity, link[1]) != link[1]:
            raise ValueError("Jira issue ID maps to conflicting keys")
    return resources


def export_jira_capture(settings, principal):
    tenant, project, connection = jira_scope(settings, principal)
    since = date.fromisoformat(settings["since"])
    cutoff = jira_cutoff(since, settings["jira_timezone"])
    path = Path(settings["capture_file"])
    try:
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if info.st_mode & 0o077 or info.st_uid != os.getuid():
                raise ValueError("Jira capture file must be private")
            raw = stream.read()
    except FileNotFoundError:
        raise IncompleteCapture("capture_not_started") from None
    capture_id = hashlib.sha256(raw).hexdigest()
    if capture_id != settings.get("capture_sha256"):
        raise ValueError("Jira capture does not match its configured digest")
    capture = json.loads(raw)
    meta, rows = capture["collection"], capture["records"]
    if any(meta.get(key) != expected for key, expected in {
        "provider": "jira", "capture_schema": 1, "tenant": tenant, "project": project,
        "connection": connection, "since": since.isoformat(), "jira_timezone": settings["jira_timezone"],
        "omitted_fields": list(JIRA_OMITTED_FIELDS),
    }.items()):
        raise ValueError("Jira capture metadata differs from the pinned scope")
    timestamp(meta["completed_at"])
    omissions = meta["omissions"]
    if (
        set(omissions) != {"credential_pattern", "source_size_limit"}
        or any(type(count) is not int or count < 0 for count in omissions.values())
        or type(meta["discovered_issues"]) is not int
        or not 0 <= meta["discovered_issues"] <= 100
        or len(rows) + sum(omissions.values()) != meta["discovered_issues"]
    ):
        raise ValueError("Jira capture completeness differs")
    snapshot = {"principal": principal, "records": rows, "collection": {**meta, "capture_id": capture_id}}
    Corpus(snapshot)
    if any(row.get("provider_scope", {}).get("provider") != "jira" or SECRET.search(row["text"]) for row in rows):
        raise ValueError("Jira capture includes non-Jira or withheld records")
    if any(row["updated_at"] is None or timestamp(row["updated_at"]) < cutoff for row in rows):
        raise ValueError("Jira issue was updated before the capture cutoff")
    if len(jira_resources(rows, tenant, project, connection)) != len(rows):
        raise ValueError("Jira capture contains repeated issue identities")
    return snapshot


def resource_identity(row, provider):
    if provider == "jira":
        link = jira_link(row["url"])
        return "/".join(link) if link else None
    scope = row.get("provider_scope", {})
    if scope.get("provider") == provider: return scope["resource_id"].replace("-", "") if provider == "notion" else scope["resource_id"]
    from urllib.parse import parse_qs, urlsplit
    url = urlsplit(row["url"])
    if provider == "drive" and url.hostname in ("drive.google.com", "docs.google.com"):
        match = re.search(r"/d/([A-Za-z0-9_-]+)", url.path)
        return match[1] if match else next(iter(parse_qs(url.query).get("id", [])), None)
    if provider == "notion" and (url.hostname == "notion.so" or (url.hostname or "").endswith((".notion.so", ".notion.site"))):
        match = re.search(r"([a-fA-F0-9]{32})$", url.path.replace("-", ""))
        return match[1].lower() if match else None
    return None


def merge_records(previous, incoming, provider):
    resources = {resource_identity(r, provider) for r in incoming} - {None}
    return [r for r in previous if r.get("provider_scope", {}).get("provider") != provider and resource_identity(r, provider) not in resources] + incoming


def notion_revision_matches(row, observed):
    captured = row.get("updated_at")
    return bool(captured and timestamp(captured) == timestamp(observed))


def document_record_status(row, access, visible):
    scope = row["provider_scope"]
    identity = scope["resource_id"]
    if scope["connection"] != access["connection"] or not {identity, *scope.get("dependencies", [])} <= visible:
        return "blocked_document_access_changed"
    revisions = access.get("page_revisions", {})
    if scope["provider"] == "notion" and identity in revisions:
        observed = revisions[identity]
        if not observed or not notion_revision_matches(row, observed):
            return "blocked_document_revision_changed"
    return "ready"


def recapture_notion_pages(root, settings, identities):
    api = Notion(settings["token_file"])
    try:
        reader = api.request("GET", "users/me")
        if reader.get("id") != settings["connection_id"] or reader.get("bot", {}).get("workspace_id") != settings["workspace_id"]:
            raise ValueError("Notion integration identity changed")
        with TemporaryDirectory(prefix="notion-revisions-", dir=root) as directory:
            with closing(open_store(Path(directory) / "pages.sqlite", {
                "workspace_id": settings["workspace_id"], "connection_id": settings["connection_id"],
                "api_version": "2025-09-03",
            })) as db:
                with db:
                    db.execute("DELETE FROM tasks WHERE kind='search' AND id='all'")
                    for identity in identities:
                        enqueue(db, "page", identity)
                collect_notion(api, db, follow_linked_pages=False)
                finished = db.execute("SELECT value FROM metadata WHERE key='finished_at'").fetchone()[0]
                records, _ = notion_records(db, settings, finished)
                return records
    finally:
        api.client.close()


def refresh_notion_records(root, settings, rows, published, access, deferred, limit):
    observed = access.get("page_revisions", {})
    visible = set(access["resource_ids"])
    previous = {row["source_id"]: row for row in published if row.get("provider_scope", {}).get("provider") == "notion"}
    current = {}
    pending = {}
    for row in rows:
        scope = row["provider_scope"]
        identity = scope["resource_id"]
        if not observed.get(identity) or identity not in visible or scope["connection"] != access["connection"]:
            continue
        prior = previous.get(row["source_id"])
        if notion_revision_matches(row, observed[identity]):
            continue
        if prior and document_record_status(prior, access, visible) == "ready":
            current[identity] = prior
        else:
            pending[identity] = row
    targets = sorted(pending, key=lambda identity: (deferred.get(pending[identity]["source_id"], ""), identity))[:limit]
    if targets:
        for row in recapture_notion_pages(root, settings, targets):
            identity = row["provider_scope"]["resource_id"]
            if identity in targets and notion_revision_matches(row, observed[identity]):
                current[identity] = row
    return [current.get(row["provider_scope"]["resource_id"], row) for row in rows], targets


def refresh_document_access(root, settings, snapshots):
    from company_context.sync import write_json
    root = Path(root)
    with (root / "document-access.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        from company_context.document_sync import snapshots_in_use
        snapshots = [*snapshots, *snapshots_in_use(root)]
        path = root / "document-access.json"
        result = json.loads(path.read_text()) if path.exists() else {"principal": settings["principal"], "providers": {}}
        if result["principal"] != settings["principal"]: raise ValueError("Document access inventory belongs to another reader")
        for provider, config in settings["providers"].items():
            def revoke(identity=None):
                previous = result["providers"].get(provider)
                if previous:
                    previous["resource_ids"] = [v for v in previous["resource_ids"] if identity is not None and v != identity]
                    if "page_revisions" in previous:
                        if identity is None:
                            previous["page_revisions"].clear()
                        else:
                            previous["page_revisions"].pop(identity, None)
                    if "revision_pending_ids" in previous:
                        previous["revision_pending_ids"] = [v for v in previous["revision_pending_ids"] if identity is not None and v != identity]
                    write_json(path, result)
            rows = [r for snapshot in snapshots for r in snapshot.get("records", []) if r.get("provider_scope", {}).get("provider") == provider]
            scopes = [r["provider_scope"] for r in rows]
            required = {identity for scope in scopes for identity in [scope["resource_id"], *scope.get("dependencies", [])]}
            waiting = set(result["providers"].get(provider, {}).get("revision_pending_ids", [])) if provider == "notion" else set()
            required.update(waiting)
            if not required: continue
            checked = datetime.now(timezone.utc).isoformat()
            revisions = {}
            if provider == "notion":
                previous = result["providers"].get(provider)
                indexed = {}
                for row in rows:
                    indexed.setdefault(row["provider_scope"]["resource_id"], []).append(row)
                previously_visible = set(previous["resource_ids"]) if previous else set()
                api = Notion(config["token_file"])
                try:
                    identity = api.request("GET", "users/me")
                    if identity.get("id") != config["connection_id"] or identity.get("bot", {}).get("workspace_id") != config["workspace_id"]:
                        revoke(); raise ValueError("Notion integration identity changed")
                    visible, cursor = set(), ""
                    roots = {scope["resource_id"] for scope in scopes} | waiting
                    def observe(item, identity):
                        visible.add(identity)
                        revision = item.get("last_edited_time")
                        if identity in roots:
                            if revision:
                                timestamp(revision)
                            revisions[identity] = revision
                            if identity in previously_visible and any(
                                not revision or not notion_revision_matches(row, revision)
                                for row in indexed.get(identity, [])
                            ):
                                known = previous.setdefault("page_revisions", {})
                                if identity not in known or known[identity] != revision:
                                    known[identity] = revision
                                    previous["revision_pending_ids"] = sorted(set(previous.get("revision_pending_ids", [])) | {identity})
                                    write_json(path, result)
                    # Small batches need only direct reads of their exact dependencies.
                    while len(required) > 100:
                        page = api.request("POST", "search", json={"page_size": 100, "filter": {"value": "page", "property": "object"}, **({"start_cursor": cursor} if cursor else {})})
                        for item in page.get("results", []):
                            if not item.get("archived") and not item.get("in_trash"):
                                observe(item, item["id"])
                        following = page.get("next_cursor") or ""
                        if not following: break
                        if following == cursor: raise ValueError("Notion access pagination did not advance")
                        cursor = following
                    for identity in sorted(required - visible):
                        try:
                            page = api.request("GET", "blocks/" + identity[6:] if identity.startswith("block:") else "pages/" + identity)
                            if not page.get("archived") and not page.get("in_trash"): observe(page, identity)
                            else: revoke(identity)
                        except httpx.HTTPStatusError as error:
                            if error.response.status_code not in (403, 404): raise
                            revoke(identity)
                    connection = config["connection_id"]
                finally: api.client.close()
            elif provider == "drive":
                try:
                    api = Drive(config["credentials_file"], config["email"])
                except ValueError:
                    revoke()
                    raise
                try:
                    connection = api.identity["permissionId"]
                    if connection != config["permission_id"]:
                        revoke(); raise ValueError("Drive reader identity changed")
                    visible = set()
                    for scope in api.scopes():
                        cursor = ""
                        while True:
                            page = api.page(scope, cursor)
                            if page.get("incompleteSearch"): raise ValueError("Drive access inventory incomplete")
                            visible.update(v["id"] for v in page.get("files", []) if not v.get("trashed") and v.get("capabilities", {}).get("canDownload") is True)
                            following = page.get("nextPageToken", "")
                            if not following: break
                            if following == cursor: raise ValueError("Drive access pagination did not advance")
                            cursor = following
                    for identity in required - visible:
                        try:
                            item = api.metadata(identity)
                            if not item.get("trashed") and item.get("capabilities", {}).get("canDownload") is True: visible.add(identity)
                            else: revoke(identity)
                        except RuntimeError as error:
                            if str(error) not in ("drive_http_403", "drive_http_404"): raise
                            revoke(identity)
                finally: api.client.close()
            elif provider == "jira":
                tenant, project, connection = jira_scope(config, settings["principal"])
                visible, denied, failure = mien_access(config, jira_resources(rows, tenant, project, connection))
                for identity in denied:
                    revoke(identity)
                if failure == "identity":
                    revoke()
                    raise ValueError("Jira reader identity changed")
                if failure:
                    raise RuntimeError("Jira ACL refresh failed: " + failure)
            else: raise ValueError("Unknown document provider")
            result["providers"][provider] = {"connection": connection, "checked_at": checked, "resource_ids": sorted(visible)}
            if provider == "notion":
                result["providers"][provider]["page_revisions"] = revisions
                scoped = {scope["resource_id"] for scope in scopes}
                stale = {
                    row["provider_scope"]["resource_id"] for row in rows
                    if (identity := row["provider_scope"]["resource_id"]) in revisions
                    and (not revisions[identity] or not notion_revision_matches(row, revisions[identity]))
                }
                result["providers"][provider]["revision_pending_ids"] = sorted((stale | (waiting - scoped)) & visible)
            write_json(path, result)
        if not path.exists():
            write_json(path, result)
        return result


def document_availability(corpus, path):
    sources = [r for r in corpus.records.values() if "provider_scope" in r]
    if not sources: return "ready"
    state = json.loads(Path(path).read_text())
    if state["principal"] != corpus.principal: return "blocked_document_reader_mismatch"
    for provider in {s["provider_scope"]["provider"] for s in sources}:
        access = state["providers"][provider]
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(access["checked_at"])).total_seconds()
        if not 0 <= age <= 7200: return "blocked_document_access_expired"
        visible = set(access["resource_ids"])
        statuses = {document_record_status(row, access, visible) for row in sources if row["provider_scope"]["provider"] == provider}
        if "blocked_document_access_changed" in statuses: return "blocked_document_access_changed"
        if "blocked_document_revision_changed" in statuses: return "blocked_document_revision_changed"
    return "ready"
