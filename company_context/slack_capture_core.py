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
        if not isinstance(message, dict):
            raise IncompleteSlackCapture("Invalid Slack message")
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

    def pages(method, params):
        cursor = ""
        seen = set()
        while True:
            page = fetch(method, **params(cursor))
            following = page_cursor(page)
            messages = page.get("messages")
            if not isinstance(messages, list):
                raise IncompleteSlackCapture("Slack page has no message list")
            yield messages
            if not following:
                return
            if following in seen:
                raise IncompleteSlackCapture("Slack pagination did not advance")
            seen.add(following)
            cursor = following

    for messages in pages("conversations.history", lambda cursor: history_params(channel, until, cursor)):
        for message in messages:
            retain(message)
            try:
                if message.get("latest_reply"):
                    _timestamp(message["latest_reply"])
                if thread_candidate(message, since, until):
                    parents.add(message["ts"])
            except (TypeError, ValueError, KeyError, InvalidOperation) as error:
                raise IncompleteSlackCapture("Invalid Slack thread metadata") from error
    for parent in sorted(parents):
        for messages in pages("conversations.replies", lambda cursor: replies_params(channel, parent, since, until, cursor)):
            for message in messages:
                retain(message)
    return list(retained.values())
