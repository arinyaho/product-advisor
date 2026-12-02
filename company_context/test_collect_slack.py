"""Channel-only collection keeps recent replies to older parents and resumes safely."""

import json

import pytest

from company_context.collect_slack import collect_channel, inventory, open_store, save_messages, status


def channel(identity="C001", **fields):
    return {"id": identity, "is_im": False, "is_mpim": False, "is_private": False, "is_member": False, **fields}


class API:
    def __init__(self):
        self.calls = []
    def get(self, method, **params):
        self.calls.append((method, params))
        if method == "conversations.list":
            assert params["types"] == "public_channel,private_channel"
            return {"channels": [channel(), channel("D001", is_im=True), channel("G001", is_mpim=True), channel("C002", is_private=True, is_member=True), {"id": "C003"}]}
        if method == "conversations.info":
            return {"channel": channel(params["channel"])}
        if method == "conversations.history":
            return {"messages": [{"ts": "5", "text": "old parent", "reply_count": 1, "latest_reply": "15"}, {"ts": "12", "text": "recent root"}], "has_more": False}
        if method == "conversations.replies":
            assert params["ts"] == "5"
            return {"messages": [{"ts": "5", "text": "old parent"}, {"ts": "15", "thread_ts": "5", "text": "recent reply"}]}
        raise AssertionError(method)


def test_inventory_excludes_dm_mpim_and_unclassified_conversations():
    api = API()
    assert set(inventory(api)) == {"C001", "C002"}
    assert [name for name, _ in api.calls] == ["conversations.list"]


def test_recent_reply_to_old_thread_is_collected_without_old_parent_body(tmp_path):
    db = open_store(tmp_path / "messages.sqlite", 10, 20)
    with db:
        db.execute("INSERT INTO channels(id, info) VALUES (?,?)", ("C001", json.dumps(channel())))
    api = API()
    collect_channel(api, db, "C001", 10, 20)
    assert set(db.execute("SELECT channel,ts FROM messages")) == {("C001", "12"), ("C001", "15")}
    assert json.loads(db.execute("SELECT payload FROM messages WHERE ts='15'").fetchone()[0])["thread_ts"] == "5"
    assert status(db)["complete_channels"] == 1
    first_calls = len(api.calls)
    collect_channel(api, db, "C001", 10, 20)
    assert len(api.calls) == first_calls + 1
    assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 2
    db.close()
    with pytest.raises(ValueError, match="same frozen"):
        open_store(tmp_path / "messages.sqlite", 11, 20)


def test_dm_reclassification_blocks_history_read(tmp_path):
    db = open_store(tmp_path / "messages.sqlite", 10, 20)
    api = API()
    api.get = lambda method, **params: {"channel": channel("D001", is_im=True)}
    with pytest.raises(ValueError, match="accessible channel"):
        collect_channel(api, db, "C001", 10, 20)
    assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 0
    db.close()


def test_obvious_credentials_are_omitted_and_storage_is_private(tmp_path):
    path = tmp_path / "messages.sqlite"
    db = open_store(path, 10, 20)
    with db:
        save_messages(db, "C001", [{"ts": "12", "text": "ordinary message"}, {"ts": "13", "text": "xoxb-" + "a" * 32}], 10, 20)
    assert list(db.execute("SELECT ts FROM messages")) == [("12",)]
    assert list(db.execute("SELECT ts FROM omitted_credentials")) == [("13",)]
    assert path.stat().st_mode & 0o777 == 0o600
    db.close()


def test_credential_edit_removes_previously_retained_version(tmp_path):
    db = open_store(tmp_path / "messages.sqlite", 10, 20)
    with db:
        save_messages(db, "C001", [{"ts": "12", "text": "old version"}], 10, 20)
        save_messages(db, "C001", [{"ts": "12", "text": "xoxb-" + "a" * 32}], 10, 20)
    assert list(db.execute("SELECT ts FROM messages")) == []
    assert list(db.execute("SELECT ts FROM omitted_credentials")) == [("12",)]
    db.close()


def test_unchanged_thread_reuse_expires_and_deleted_threads_do_not_survive(tmp_path):
    def store(name, until):
        db = open_store(tmp_path / name, 10, until)
        with db:
            db.execute("INSERT INTO channels(id,info) VALUES (?,?)", ("C001", json.dumps(channel())))
        return db
    first = store("first.sqlite", 20)
    collect_channel(API(), first, "C001", 10, 20)
    second = store("second.sqlite", 30)
    api = API()
    collect_channel(api, second, "C001", 10, 30, first)
    assert not any(method == "conversations.replies" for method, _ in api.calls)
    assert set(second.execute("SELECT ts FROM messages")) == {("12",), ("15",)}
    audited = store("audit.sqlite", 90000)
    api = API()
    original = api.get
    def changed(method, **params):
        page = original(method, **params)
        if method == "conversations.replies":
            page["messages"] = [{"ts": "15", "thread_ts": "5", "text": "Edited reply", "edited": {"ts": "80000"}}]
        return page
    api.get = changed
    collect_channel(api, audited, "C001", 10, 90000, second)
    assert json.loads(audited.execute("SELECT payload FROM messages WHERE ts='15'").fetchone()[0])["text"] == "Edited reply"
    deleted = store("deleted.sqlite", 90010)
    api = API()
    api.get = lambda method, **params: {"channel": channel()} if method == "conversations.info" else {"messages": [{"ts": "12", "text": "retained"}]}
    collect_channel(api, deleted, "C001", 10, 90010, audited)
    assert set(deleted.execute("SELECT ts FROM messages")) == {("12",)}
    for db in (first, second, audited, deleted):
        db.close()


def test_resumes_saved_history_and_reply_pages_after_reopening_database(tmp_path):
    class PagedAPI(API):
        def get(self, method, **params):
            if method == "conversations.info":
                return super().get(method, **params)
            self.calls.append((method, params))
            cursor = params["cursor"]
            assert not params.get("ts") or params["ts"] == "5"
            pages = {
                ("conversations.history", ""): ([{"ts": "12"}], "history-page-2"),
                ("conversations.history", "history-page-2"): ([{"ts": "5", "reply_count": 2, "latest_reply": "16"}], None),
                ("conversations.replies", ""): ([{"ts": "15", "thread_ts": "5"}], "reply-page-2"),
                ("conversations.replies", "reply-page-2"): ([{"ts": "16", "thread_ts": "5"}], None),
            }
            if cursor == self.interrupt_at:
                raise RuntimeError("interrupted")
            messages, following = pages[method, cursor]
            return {"messages": messages, "response_metadata": {"next_cursor": following}}

    path = tmp_path / "capture.sqlite"
    api = PagedAPI()
    db = open_store(path, 10, 20)
    with db:
        db.execute("INSERT INTO channels(id,info) VALUES (?,?)", ("C001", json.dumps(channel())))
    api.interrupt_at = "history-page-2"
    with pytest.raises(RuntimeError, match="interrupted"):
        collect_channel(api, db, "C001", 10, 20)
    assert db.execute("SELECT cursor,history_done FROM channels").fetchone() == ("history-page-2", 0)
    assert set(db.execute("SELECT ts FROM messages")) == {("12",)}
    db.close()

    api.calls.clear()
    api.interrupt_at = "reply-page-2"
    db = open_store(path, 10, 20)
    with pytest.raises(RuntimeError, match="interrupted"):
        collect_channel(api, db, "C001", 10, 20)
    assert [(method, params.get("cursor")) for method, params in api.calls] == [
        ("conversations.info", None),
        ("conversations.history", "history-page-2"),
        ("conversations.replies", ""),
        ("conversations.replies", "reply-page-2"),
    ]
    assert db.execute("SELECT cursor,history_done FROM channels").fetchone() == ("", 1)
    assert db.execute("SELECT ts,cursor,done FROM threads").fetchone() == ("5", "reply-page-2", 0)
    assert set(db.execute("SELECT ts FROM messages")) == {("12",), ("15",)}
    db.close()

    api.calls.clear()
    api.interrupt_at = None
    db = open_store(path, 10, 20)
    collect_channel(api, db, "C001", 10, 20)
    assert [(method, params.get("cursor")) for method, params in api.calls] == [
        ("conversations.info", None),
        ("conversations.replies", "reply-page-2"),
    ]
    assert set(db.execute("SELECT ts FROM messages")) == {("12",), ("15",), ("16",)}
    assert db.execute("SELECT ts,cursor,done,audited_at FROM threads").fetchone() == ("5", "", 1, 20)
    assert db.execute("SELECT done FROM channels").fetchone() == (1,)
    db.close()


def test_cursor_cycle_does_not_commit_the_repeated_page(tmp_path):
    class CyclicAPI(API):
        def get(self, method, **params):
            if method == "conversations.info":
                return super().get(method, **params)
            assert method == "conversations.history"
            cursor = params["cursor"]
            if (method, params) in self.calls:
                pytest.fail("A cursor cycle replayed an already committed page")
            self.calls.append((method, params))
            timestamp, following = {"": ("12", "first"), "first": ("13", "second"), "second": ("14", "first")}[cursor]
            return {"messages": [{"ts": timestamp}], "response_metadata": {"next_cursor": following}}

    db = open_store(tmp_path / "capture.sqlite", 10, 20)
    with db:
        db.execute("INSERT INTO channels(id,info) VALUES (?,?)", ("C001", json.dumps(channel())))
    with pytest.raises(RuntimeError, match="pagination did not advance"):
        collect_channel(CyclicAPI(), db, "C001", 10, 20)
    assert db.execute("SELECT cursor,history_done FROM channels").fetchone() == ("second", 0)
    assert set(db.execute("SELECT ts FROM messages")) == {("12",), ("13",)}
    db.close()
