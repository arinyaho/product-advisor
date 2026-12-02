"""Dependency-free Slack channel capture primitives."""

from decimal import Decimal, InvalidOperation
import json
import re


SECRET = re.compile(r"(?:xox[baprs]-[A-Za-z0-9-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-(?:or-v1-)?[A-Za-z0-9_-]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
_TIMESTAMP = re.compile(r"[0-9]+(?:\.[0-9]{1,6})?\Z")
_ALLOWED_FIELDS = frozenset({"ts", "thread_ts", "text", "user", "bot_id", "subtype", "reply_count", "latest_reply", "edited"})


class IncompleteSlackCapture(ValueError):
    """Slack did not provide enough data for a complete capture."""


def history_params(channel, until, cursor):
    return dict(channel=channel, latest=str(until), inclusive="true", limit=200, cursor=cursor)


def replies_params(channel, ts, since, until, cursor):
    return dict(channel=channel, ts=ts, oldest=str(since), latest=str(until), inclusive="true", limit=200, cursor=cursor)


def thread_candidate(message, since, until):
    if message.get("thread_ts", message.get("ts")) != message.get("ts") or not message.get("reply_count"):
        return False
    return Decimal(str(message.get("latest_reply") or until)) >= Decimal(str(since))


def page_cursor(page):
    if not isinstance(page, dict) or page.get("ok") is False:
        raise IncompleteSlackCapture("Slack returned an incomplete page")
    metadata = page.get("response_metadata") or {}
    if not isinstance(metadata, dict):
        raise IncompleteSlackCapture("Invalid Slack pagination metadata")
    cursor = metadata.get("next_cursor", "")
    if not isinstance(cursor, str) or (page.get("has_more") and not cursor):
        raise IncompleteSlackCapture("Incomplete Slack pagination without a cursor")
    return cursor


def _timestamp(value):
    if not isinstance(value, str) or not _TIMESTAMP.fullmatch(value):
        raise IncompleteSlackCapture("Invalid Slack message timestamp")
    try:
        return Decimal(value)
    except InvalidOperation as error:
        raise IncompleteSlackCapture("Invalid Slack message timestamp") from error


def channel_pages(fetch, channel, since, until, history_cursor, pending_threads):
    """Yield thread ID, messages, candidate parents and next cursor for each page.

    A None history cursor skips history. Pending threads are consumed after
    history, so callers can record candidates as each history page is yielded.
    """
    def pages(method, params, cursor):
        seen = {cursor}
        while True:
            page = fetch(method, **params(cursor))
            following = page_cursor(page)
            messages = page.get("messages")
            if not isinstance(messages, list):
                raise IncompleteSlackCapture("Slack page has no message list")
            if any(not isinstance(message, dict) for message in messages):
                raise IncompleteSlackCapture("Invalid Slack message")
            if following and following in seen:
                raise IncompleteSlackCapture("Slack pagination did not advance")
            yield messages, following
            if not following:
                return
            seen.add(following)
            cursor = following

    # History has no lower bound because older parents can have in-range replies.
    if history_cursor is not None:
        for messages, following in pages(
            "conversations.history", lambda cursor: history_params(channel, until, cursor), history_cursor
        ):
            candidates = []
            try:
                for message in messages:
                    if message.get("latest_reply"):
                        _timestamp(message["latest_reply"])
                    if thread_candidate(message, since, until):
                        _timestamp(message.get("ts"))
                        candidates.append(message)
            except (ValueError, InvalidOperation) as error:
                raise IncompleteSlackCapture("Invalid Slack thread metadata") from error
            yield None, messages, candidates, following

    for parent, saved_cursor in pending_threads:
        for messages, following in pages(
            "conversations.replies", lambda cursor: replies_params(channel, parent, since, until, cursor), saved_cursor
        ):
            yield parent, messages, (), following


def capture_channel_range(fetch, channel, since, until):
    """Capture a preauthorized channel's messages in the half-open interval."""
    if not isinstance(channel, str) or not re.fullmatch(r"[CG][A-Z0-9]+", channel):
        raise ValueError("Expected a channel ID")
    if type(since) is not int or type(until) is not int or since >= until:
        raise ValueError("Expected an increasing integer interval")
    retained = {}
    parents = set()
    omitted = set()

    def retain(message):
        ts = message.get("ts")
        timestamp = _timestamp(ts)
        if not since <= timestamp < until:
            return
        if SECRET.search(json.dumps(message, ensure_ascii=False, sort_keys=True)):
            retained.pop(ts, None)
            omitted.add(ts)
            return
        if ts in omitted:
            return
        safe = {key: value for key, value in message.items()
                if key in _ALLOWED_FIELDS and (key == "edited" or isinstance(value, (str, int, float, bool)) or value is None)}
        # Nested objects can carry arbitrary fields; preserve only the edited timestamp.
        if "edited" in safe:
            edited = safe["edited"]
            safe["edited"] = {"ts": edited["ts"]} if isinstance(edited, dict) and isinstance(edited.get("ts"), str) else {}
        retained[ts] = safe

    def pending_threads():
        for parent in sorted(parents):
            yield parent, ""

    for _, messages, candidates, _ in channel_pages(fetch, channel, since, until, "", pending_threads()):
        for message in messages:
            retain(message)
        parents.update(message["ts"] for message in candidates)
    return list(retained.values())
