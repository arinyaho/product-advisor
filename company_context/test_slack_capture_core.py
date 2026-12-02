import pytest

from company_context.slack_capture_core import IncompleteSlackCapture, capture_channel_range


def test_old_parent_pagination_precision_privacy_and_deduplication():
    calls = []
    def fetch(method, **params):
        calls.append((method, params))
        if method.endswith("history"):
            assert "oldest" not in params
            if not params["cursor"]:
                return {"messages": [{"ts": "1.000000", "reply_count": 2, "latest_reply": "10.000001"}, {"ts": "10.000000", "text": "root", "reply_count": 2}], "response_metadata": {"next_cursor": "next"}}
            return {"messages": [{"ts": "1.000000", "reply_count": 2, "latest_reply": "10.000001"}, {"ts": "20.000000", "text": "excluded"}]}
        if params["ts"] == "1.000000":
            return {"messages": [{"ts": "1.000000"}, {"ts": "10.000001", "thread_ts": "1.000000", "text": "reply", "edited": {"ts": "10.000002", "user": "U001"}, "files": [{"private": "data"}]}, {"ts": "11.000000", "text": "safe", "attachments": [{"token": "xoxb-" + "a" * 32}]}]}
        return {"messages": [{"ts": "10.000000", "text": "root", "reply_count": 2}]}
    result = capture_channel_range(fetch, "C001", 10, 20)
    assert {m["ts"] for m in result} == {"10.000000", "10.000001"}
    assert next(m for m in result if m["ts"] == "10.000001") == {"ts": "10.000001", "thread_ts": "1.000000", "text": "reply", "edited": {"ts": "10.000002"}}
    assert sum(method.endswith("replies") and params["ts"] == "1.000000" for method, params in calls) == 1


def test_null_cursor_ends_capture_with_the_last_page():
    message = {"ts": "12.000000", "text": "last page"}
    page = {"messages": [message], "response_metadata": {"next_cursor": None}}
    assert capture_channel_range(lambda *a, **kw: page, "C001", 10, 20) == [message]


@pytest.mark.parametrize("page", [
    {"messages": [], "has_more": True},
    {"messages": [], "has_more": True, "response_metadata": {"next_cursor": None}},
    {"messages": [], "response_metadata": []},
    {"messages": [], "response_metadata": ""},
    {"messages": [], "response_metadata": 0},
    {"ok": False},
    {"messages": "bad"},
])
def test_incomplete_pages_fail(page):
    with pytest.raises(IncompleteSlackCapture):
        capture_channel_range(lambda *a, **kw: page, "C001", 10, 20)


def test_repeated_cursor_and_invalid_timestamp_fail():
    with pytest.raises(IncompleteSlackCapture):
        capture_channel_range(lambda *a, **kw: {"messages": [], "response_metadata": {"next_cursor": "same"}}, "C001", 10, 20)
    with pytest.raises(IncompleteSlackCapture):
        capture_channel_range(lambda *a, **kw: {"messages": [{"ts": "10.0000001"}]}, "C001", 10, 20)


def test_invalid_channel_and_fetch_errors():
    with pytest.raises(ValueError):
        capture_channel_range(None, "D001", 10, 20)
    error = RuntimeError("rate limited")
    def fetch(*args, **kwargs):
        raise error
    with pytest.raises(RuntimeError) as caught:
        capture_channel_range(fetch, "C001", 10, 20)
    assert caught.value is error


def test_broadcast_reply_is_not_a_thread_parent():
    calls = []
    def fetch(method, **params):
        calls.append(method)
        return {"messages": [{"ts": "11.000000", "thread_ts": "1.000000", "reply_count": 3, "latest_reply": "12.000000"}]}
    capture_channel_range(fetch, "C001", 10, 20)
    assert calls == ["conversations.history"]


def test_credential_duplicate_cannot_reappear():
    def fetch(method, **params):
        return {"messages": [{"ts": "11", "text": "xoxb-" + "a" * 32}, {"ts": "11", "text": "ordinary"}]}
    assert capture_channel_range(fetch, "C001", 10, 20) == []
