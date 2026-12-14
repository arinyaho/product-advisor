"""Private graph index for an already authorized Slack or Workspace snapshot."""
import argparse
import asyncio
from contextlib import asynccontextmanager, nullcontext, redirect_stderr, redirect_stdout, suppress
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import gc
import ipaddress
import json
import math
from itertools import zip_longest
from types import SimpleNamespace
import os
from pathlib import Path
from random import uniform
import re
import shutil
import stat
import sys
from traceback import extract_tb
from urllib.parse import urlsplit
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from company_context import context, private_textbooks, project_claims

SLACK_PRINCIPAL = "private-slack-owner"
WORKSPACE_PRINCIPAL = "private-workspace-owner"
DRIVE_LINK = re.compile(r"https://drive\.google\.com/file/d/([A-Za-z0-9_-]{1,128})/view")
NOTION_LINK = re.compile(r"https://www\.notion\.so/([a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})")
LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
PORT = r"(?:[1-9][0-9]{0,3}|[1-5][0-9]{4}|6[0-4][0-9]{3}|65[0-4][0-9]{2}|655[0-2][0-9]|6553[0-5])"
UPLOAD_LINK = re.compile(rf"https://(?:(?P<name>{LABEL}(?:\.{LABEL})*)|\[(?P<ip6>[0-9a-f:.]+)\])(?::{PORT})?/sources/uploads/(?P<id>[0-9a-f]{{32}})")
PROVIDER_CONNECTION = re.compile(r"[A-Za-z0-9_-]{1,128}")
RETRIES = 2
# httpx errors raised when the model server gave no HTTP answer.
UNREACHABLE = {"ConnectError", "ReadError", "WriteError", "CloseError", "RemoteProtocolError"}
MAX_RETRY_WAIT = 30
COOLDOWN_RELEASE_SPREAD = 5
BATCH_SIZE = 100
BATCH_CHUNKS = 3000
EXTRACTION_PROFILE = "business"
RESPONSE_STORE = "extraction-responses.json"
FAILURE_LOG = "graph-failures.log"
CLAIMS = "claims.json"
PROJECT_EVIDENCE = "project-evidence.json"
BATCH_PLAN = "batch-plan.json"
TURNS = ("withdrawn", "new")
CLAIM_STORE = "claim-responses.json"
NO_CLAIMS = {"stage": None, "sources": {}, "failures": {}}
# LightRAG caps a name at 256.
MAX_JOINED, MAX_JOINED_NAMES, MAX_NAME_CHARACTERS = 1000, 100, 1000


def failure_detail(receipt):
    role = "chat" if receipt.get("endpoint") == "/chat/completions" else "embedding"
    if "embedding_backup_failure" in receipt:
        receipt, role = receipt["embedding_backup_failure"], "embedding_backup"
    return {"model_role": role, "key_source": "saved" if receipt.get("key_sent") else "none", **{field: receipt[field] for field in (
        "endpoint", "model", "http_status", "error_type", "failure_metadata") if field in receipt}}


class FailureDiagnostics:
    failure_code = None
    failure_detail = None
    cut_off_replies = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_failure_details = {}

    def record_receipt(self, receipt):
        super().record_receipt(receipt)
        self.cut_off_replies += bool(receipt.get("cut_off_reply_used"))
        if receipt.get("source_failure"):
            self.source_failure_details.setdefault(receipt["source_failure"], failure_detail(receipt))
        # A source failure leaves the client taking calls, so the batch reports the endpoint failure that stopped it, if any.
        if (receipt["status"] in ("completed", "chat_retry_cost_reserved", "embedding_retry_cost_reserved")
                or receipt.get("source_failure") or receipt.get("summary_refused")
                or receipt.get("embedding_backup") == "completed" or self.failure_code):
            return
        self.failure_detail = failure_detail(receipt)
        status, error = self.failure_detail.get("http_status"), self.failure_detail.get("error_type")
        if error in context.TIMEOUTS:
            self.failure_code = "local_model_timeout"
        elif error in UNREACHABLE:
            self.failure_code = "local_model_unreachable"
        elif status == 429:
            self.failure_code = "local_model_rate_limit"
        elif type(status) is int and status >= 400:
            self.failure_code = "local_model_http_error"
        elif receipt.get("endpoint") == "/embeddings":
            self.failure_code = "local_embedding_failed"
        else:
            self.failure_code = "local_extraction_failed"


class CallLimit:
    """How many calls of one model role a build sends at once."""
    def __init__(self):
        self.limit, self.running, self.cuts = math.inf, 0, 0
        self.freed = asyncio.Condition()

    @asynccontextmanager
    async def slot(self):
        async with self.freed:
            await self.freed.wait_for(lambda: self.running < self.limit)
            self.running += 1
        sent = self.cuts

        def cut():
            # The calls that ran into the same limit answer 429 together, so only the first of them cuts.
            if sent == self.cuts:
                self.limit, self.cuts = max(1, min(self.limit, self.running) // 2), self.cuts + 1
        try:
            yield cut
        finally:
            async with self.freed:
                self.running -= 1
                self.freed.notify_all()


class ConfiguredModels(FailureDiagnostics, private_textbooks.TextbookModels):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.cooldown_until = 0.0
        self.model_failed = asyncio.Event()
        self.limits = {"chat": CallLimit(), "embedding": CallLimit()}

    def record_receipt(self, receipt):
        super().record_receipt(receipt)
        if self.failed:
            self.model_failed.set()

    async def _request_once(self, kind, endpoint, payload, backoff=None, fallback=None, **options):
        if not self.ingestion:
            return await super()._request_once(kind, endpoint, payload, backoff, fallback, **options)
        loop = asyncio.get_running_loop()
        pause = 0
        # One call has RETRIES + 1 attempts whatever transient failures it meets, so call_seconds bounds it. A timeout or
        # a retryable reply takes the one `backoff` retry Models.request gives a chat call, and Models.request sends no
        # more.
        # An embedding call without a backup borrows chat's one timeout retry.
        if kind == "embedding" and not self.embedding_backup:
            backoff = context.CHAT_BACKOFF[0]
        for attempt in range(RETRIES + 1):
            with context.clock_row(kind + "_retries") if attempt else nullcontext():
                # An attempt waits once, for its own retry wait or the shared pause, whichever ends later, and then
                # sends even if another call extended the pause meanwhile, so call_seconds holds for every call.
                if (shared := self.cooldown_until - loop.time()) > pause:
                    try:
                        await asyncio.wait_for(self.model_failed.wait(), shared)
                    except TimeoutError:
                        await asyncio.sleep(uniform(0, COOLDOWN_RELEASE_SPREAD))
                elif pause:
                    await asyncio.sleep(pause)
            retry = attempt < RETRIES
            limited = False

            # ponytail: the wait for a slot is outside call_seconds and inside the slack of LightRAG's stop at twice it;
            # bound it if an endpoint that answered 429 stays slow enough to use that slack up. The limit never rises
            # within a batch; add a rise if an endpoint's limit grows during one.
            async with self.limits[kind].slot() as cut:
                def wait(response, attempt=attempt):
                    nonlocal limited
                    limited = True
                    if response.status_code in (429, 529):
                        cut()
                    return self.retry_wait(response.headers, attempt)

                # With a backup, an embedding call's 429, 5xx or timeout goes to the backup at once.
                output, delay = await super()._request_once(
                    kind, endpoint, payload, backoff if retry else None, fallback,
                    retry_wait=wait if retry and (kind == "chat" or not self.embedding_backup) else None, **options)
            if delay is None:
                return output, None
            # A retry wait is in the shared pause; a `backoff` wait is the call's own.
            if limited:
                pause = 0
            else:
                pause, backoff = delay, None

    def call_seconds(self, kind):
        if not self.ingestion:
            return super().call_seconds(kind)
        # Before each attempt a call waits once, at most MAX_RETRY_WAIT and its release spread; the backup's one attempt
        # replaces the primary's retries.
        return (RETRIES + 1) * (context.MODEL_TIMEOUT_SECONDS + MAX_RETRY_WAIT + COOLDOWN_RELEASE_SPREAD)

    def retry_wait(self, headers, attempt):
        value = headers.get("Retry-After", "")
        try:
            if re.fullmatch(r"[0-9]{1,16}", value):
                delay = int(value)
            else:
                until = parsedate_to_datetime(value)
                delay = max(0, (until - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            delay = uniform(2 ** attempt, 2 ** (attempt + 1))
        if delay > MAX_RETRY_WAIT:
            return None
        self.cooldown_until = max(self.cooldown_until, asyncio.get_running_loop().time() + delay)
        return delay


class ModelSettingsFailure(ValueError):
    def __init__(self, code="graph_model_settings_invalid"):
        super().__init__(code)
        self.code = code


class ProjectEvidenceMissing(Exception):
    pass


class BuildProcessRestart(Exception):
    """A batch that only a new build process can build."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class BuildFailure(RuntimeError):
    def __init__(self, code, index, detail=None, frames=""):
        super().__init__(code)
        self.result = {"error": code}
        self.detail = dict(detail or {})
        self.frames = frames
        self.result.update(context.refusal(self.detail))
        try:
            progress = json.loads((index / "progress.json").read_text())
            processed, total = progress["completed_sources"], progress["total_sources"]
            if type(processed) is int and type(total) is int and 0 <= processed <= total:
                self.result.update(processed_count=processed, total_count=total)
        except (OSError, ValueError, KeyError, TypeError):
            pass


def private_path(path, expected):
    check_private(path.lstat(), expected)


def check_private(info, expected):
    if not expected(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ModelSettingsFailure()


def approved_model_fields(values):
    fields = {}
    try:
        for role in private_textbooks.MODEL_ROLES:
            key = role + "_url"
            value = values.get(key, "") if role == "embedding_backup" else values[key]
            if role == "embedding_backup" and not value:
                fields[key] = ""
                continue
            fields[key] = private_textbooks.allowed(value)
        for key in ("chat_model", "embedding_model"):
            model = values[key]
            if not isinstance(model, str) or not model.strip() or len(model) > 512:
                raise ModelSettingsFailure()
            fields[key] = model
        dimensions = values["dimensions"]
        if type(dimensions) is not int or not 1 <= dimensions <= 16384:
            raise ModelSettingsFailure()
        fields["dimensions"] = dimensions
        if fields["embedding_backup_url"] == fields["embedding_url"]:
            raise ModelSettingsFailure()
        return fields
    except ModelSettingsFailure:
        raise
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        raise ModelSettingsFailure() from None


def profile_id(fields):
    """Identify the models and the engine's index configuration; an engine that indexes differently needs new generations."""
    index = context.index_config(SimpleNamespace(config=fields), extraction_profile=EXTRACTION_PROFILE)
    return context.digest({"models": fields, "index": index})


SEARCH_ROLES = private_textbooks.SEARCH_ROLES
ANSWER_ROLES = ("chat",) + SEARCH_ROLES


def configured_profile(settings_root, used=private_textbooks.MODEL_ROLES):
    try:
        path = Path(settings_root)
        if not path.is_absolute():
            raise ModelSettingsFailure()
        private_path(path, stat.S_ISDIR)
        settings_file = path / "settings.json"
        try:
            descriptor = os.open(settings_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            settings = private_textbooks.defaults()
        else:
            with os.fdopen(descriptor) as stream:
                info = os.fstat(stream.fileno())
                check_private(info, stat.S_ISREG)
                settings = json.load(stream)
        fields = approved_model_fields(settings)
        keys = {}
        for role in private_textbooks.MODEL_ROLES:
            key = settings.get(role + "_key")
            if isinstance(key, str):
                key = key.strip()
            if role in used and context.is_openrouter(fields[role + "_url"]) and not key:
                raise ModelSettingsFailure()
            if key is not None:
                if not isinstance(key, str) or len(key) > 8192:
                    raise ModelSettingsFailure()
                if key:
                    keys[role + "_key"] = key
        answer = settings.get("answer_model", "")
        if not isinstance(answer, str) or len(answer) > 512:
            raise ModelSettingsFailure()
        return profile_id(fields), {**fields, **keys, "answer_model": answer.strip()}
    except ModelSettingsFailure:
        raise
    except (AttributeError, OSError, TypeError, ValueError):
        raise ModelSettingsFailure() from None


def require_profile(request, profile):
    if "profile_id" in request and (profile is None or request["profile_id"] != profile[0]):
        raise ModelSettingsFailure("graph_model_profile_changed")


def frozen_model(root, ready, profile):
    field = ready.get("profile_id")
    invalid = "graph_generation_model_invalid"
    if field is None:
        raise ModelSettingsFailure(invalid)
    try:
        path = root / "model-config.json"
        private_path(path, stat.S_ISREG)
        fields = approved_model_fields(json.loads(path.read_text()))
        stored = profile_id(fields)
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        raise ModelSettingsFailure(invalid) from None
    if stored != field:
        raise ModelSettingsFailure(invalid)
    if profile is None or profile[0] != field:
        raise ModelSettingsFailure("graph_model_profile_changed")
    return runtime_config(profile[1])


def runtime_config(config):
    config = dict(config)
    if any(context.is_openrouter(config[role + "_url"]) for role in private_textbooks.MODEL_ROLES):
        config["external_provider"] = "openrouter"
    return config


def permalink(url):
    if not isinstance(url, str):
        return False
    parsed = urlsplit(url)
    return bool(parsed.scheme == "https" and parsed.hostname and not parsed.username
                and not parsed.password and not parsed.port and not parsed.query and not parsed.fragment
                and (parsed.hostname == "slack.com" or parsed.hostname.endswith(".slack.com"))
                and re.fullmatch(r"/archives/[CG][A-Z0-9]+/p[0-9]+", parsed.path))


def upload_id(url):
    link = UPLOAD_LINK.fullmatch(url)
    if link is None:
        return None
    name = link["name"]
    if name is not None and len(name) > 253:
        return None
    try:
        if name is None:
            ipaddress.IPv6Address(link["ip6"])
        elif name.rsplit(".", 1)[-1].isdigit():
            ipaddress.IPv4Address(name)
    except ValueError:
        return None
    return link["id"]


def source_is_approved(row, workspace_sources):
    if not isinstance(row, dict):
        return False
    kind, url = row.get("source_type"), row.get("url")
    if kind == "slack":
        return permalink(url)
    if not workspace_sources or not isinstance(url, str) or row.get("record_kind") != "source":
        return False
    if kind == "docs":
        link = DRIVE_LINK.fullmatch(url)
        provider, resource = "drive", link and link[1]
    elif kind == "notion":
        link = NOTION_LINK.fullmatch(url)
        provider, resource = "notion", link and link[1].replace("-", "")
    elif kind == "upload":
        provider, resource = "upload", upload_id(url)
    else:
        return False
    if resource is None:
        return False
    scope = row.get("provider_scope")
    source_id = row.get("source_id")
    return (
        isinstance(scope, dict) and scope.get("provider") == provider
        and scope.get("resource_id") == resource
        and isinstance(source_id, str) and re.fullmatch(re.escape(f"{provider}:{resource}") + r"(?::[1-9][0-9]*)?", source_id)
        and isinstance(scope.get("connection"), str) and PROVIDER_CONNECTION.fullmatch(scope["connection"]) is not None
        and (provider != "upload" or scope["connection"] == "uploads")
    )


def snapshot(request, *, workspace_sources=False):
    revision = request.get("revision")
    records = request.get("records")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("Invalid revision")
    if not isinstance(records, list) or not records:
        raise ValueError("Missing records")
    for row in records:
        if not source_is_approved(row, workspace_sources):
            raise ValueError("Invalid graph source")
    result = {"principal": WORKSPACE_PRINCIPAL if workspace_sources else SLACK_PRINCIPAL, "records": records,
              "people": request.get("people", {}), "extraction_profile": EXTRACTION_PROFILE}
    context.Corpus(result)
    return result


async def build(root, request, *, profile=None, parallelism=1, workspace_sources=False):
    require_profile(request, profile)
    source = snapshot(request, workspace_sources=workspace_sources)
    return await build_generation(root, request["revision"], source, profile=profile, parallelism=parallelism)


def previous_index(root, value, principal=SLACK_PRINCIPAL):
    if not isinstance(value, str):
        raise ValueError("Previous Slack graph must name an absolute generation path")
    previous = Path(value)
    if (not previous.is_absolute() or ".." in previous.parts or previous.parent != root.parent
            or previous == root):
        raise ValueError("Previous Slack graph must be a sibling generation")
    index = previous / "index"
    metadata = (previous / "ready.json", index / "ready.json", index / "snapshot.json")
    try:
        if any(not path.is_dir() or path.is_symlink() or path.stat().st_uid != os.getuid() or
               path.stat().st_mode & 0o077 for path in (previous, index)):
            raise ValueError("Previous Slack graph must be private")
        if any(not path.is_file() or path.is_symlink() for path in metadata):
            raise ValueError("Previous Slack graph is incomplete")
        ready, prior = (json.loads(path.read_text()) for path in metadata[1:])
        if ready.get("snapshot") != context.digest(prior) or prior.get("principal") != principal:
            raise ValueError("Previous Slack graph snapshot differs from the completed build")
        workspace = ready.get("workspace", "company-context")
        if not isinstance(workspace, str) or not re.fullmatch(r"company-(?:context|[a-f0-9]{20})", workspace):
            raise ValueError("Previous Slack graph workspace is invalid")
        stores = index / "index"
        if stores.is_symlink() or (stores / workspace).is_symlink() or not (stores / workspace).is_dir():
            raise ValueError("Previous Slack graph workspace is incomplete")
        return index, prior
    except (OSError, AttributeError) as failure:
        raise ValueError("Previous Slack graph is incomplete") from failure


def recency(row):
    value = row.get("occurred_at") or row.get("updated_at")
    return context.timestamp(value) if value else datetime.min.replace(tzinfo=timezone.utc)


TIMESTAMP_KEYS = ("collected_at", "updated_at")


def without_ocr_spans(row):
    return {key: value for key, value in row.items() if key != "ocr_spans"}


def same_apart_from_timestamps(old, row):
    return old == {**row, **{key: old.get(key) for key in TIMESTAMP_KEYS}}


def same_text_and_link(old, row):
    return (old["text"], old["url"]) == (row["text"], row["url"])


def same_names(row, people, old_people):
    try:
        return context.named_source(row, people, True) == context.named_source(row, old_people, True)
    except ValueError:
        return False


def interleave_sources_newest_first(rows):
    queues = {}
    for row in sorted(rows, key=recency, reverse=True):
        queues.setdefault(row.get("source_type"), []).append(row)
    return [row for turn in zip_longest(*queues.values()) for row in turn if row is not None]


def batch_length(pending):
    chunks = 0
    for count, row in enumerate(pending[:BATCH_SIZE]):
        chunks += len(list(context.chunk_ranges(row)))
        if count > 0 and chunks > BATCH_CHUNKS:
            return count
    return min(len(pending), BATCH_SIZE)


def plan_batch(records, old_records, withdrawn, people, old_people, turn="withdrawn"):
    unchanged, out, new, kept = [], [], [], []
    for row in records:
        old = old_records.get(row["source_id"])
        if old and same_apart_from_timestamps(without_ocr_spans(context.named_source(old, old_people, True)),
                                              without_ocr_spans(context.named_source(row, people, True))):
            ranges = {key: row[key] for key in ("ocr_spans",) if key in row}
            # Chunk ids hash the raw text, so a record whose new text only renders the same keeps its published text and ranges.
            unchanged.append(without_ocr_spans(old) | ranges if old["text"] == row["text"] else old)
        elif old and same_text_and_link(old, row) and same_names(old, people, old_people):
            kept.append(row)
        elif old or row["source_id"] in withdrawn:
            out.append(row)
        else:
            new.append(row)
    # Withdrawn and new records take turns, also across batches, so neither waits for the other; a kept record stays
    # searchable, so it comes last.
    groups = interleave_sources_newest_first(out), interleave_sources_newest_first(new)
    turns = zip_longest(*(groups if turn == "withdrawn" else reversed(groups)))
    pending = [row for turn in turns for row in turn if row is not None] + interleave_sources_newest_first(kept)
    size = batch_length(pending)
    batch, later = pending[:size], pending[size:]
    staying, leaving = {row["source_id"] for row in kept}, {row["source_id"] for row in out}
    retained = [old_records[row["source_id"]] for row in later if row["source_id"] in staying]
    still_out = [row["source_id"] for row in later if row["source_id"] in leaving]
    following = "new" if later and later[0]["source_id"] not in leaving else "withdrawn"
    return unchanged, batch, retained, len(later), len(retained) + len(still_out), {"withdrawn": still_out, "next": following}


def batch_plan(generation):
    path = generation / BATCH_PLAN
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return {"withdrawn": [], "next": "withdrawn"}
    try:
        plan = json.loads(path.read_text()) if stat.S_ISREG(mode) else None
    except (OSError, ValueError):
        plan = None
    if (not isinstance(plan, dict) or plan.get("next") not in TURNS or not isinstance(plan.get("withdrawn"), list)
            or not all(isinstance(value, str) for value in plan["withdrawn"])):
        raise ValueError("Previous Slack graph is incomplete")
    return plan


async def build_batch(root, request, *, profile=None, parallelism=1, workspace_sources=False, kept=None):
    require_profile(request, profile)
    read_claims = request.get("read_claims", True)
    if type(read_claims) is not bool:
        raise ValueError("read_claims must be true or false")
    build_id = request.get("build")
    if not isinstance(build_id, str) or not 0 < len(build_id) <= 128 or not build_id.isprintable():
        raise ValueError("Invalid build")
    seed_store = request.get("seed_store")
    if seed_store is not None:
        if not (isinstance(seed_store, str) and os.path.isabs(seed_store)):
            raise ValueError("seed_store must be an absolute path")
        seed_store = Path(seed_store)
        if stream := context.open_store(seed_store):
            stream.close()
    source = snapshot(request, workspace_sources=workspace_sources)
    previous = prior = None
    if "previous" in request:
        previous, prior = previous_index(root, request["previous"], source["principal"])
        previous_profile = json.loads((previous.parent / "ready.json").read_text()).get("profile_id")
        if previous_profile is None:
            raise ModelSettingsFailure("graph_generation_model_invalid")
        if previous_profile != (profile[0] if profile else None):
            raise ModelSettingsFailure("graph_model_profile_changed")
    plan = {}
    progress = root / "build-progress.json"

    def choose(models):
        """Plan over the previous generation only when context.build will reuse it with these models."""
        reuse = previous is not None and context.reusable(json.loads((previous / "ready.json").read_text()), prior, models,
                                                                   source["extraction_profile"])
        if kept and kept.rag and not reuse:
            raise BuildProcessRestart("previous_not_reusable")
        if reuse:
            old_records, earlier = {row["source_id"]: row for row in prior["records"]}, batch_plan(previous.parent)
        else:
            # A rebuild from scratch still withdraws what the previous generation published until it is built again.
            old_records, earlier = {}, {"withdrawn": [row["source_id"] for row in prior["records"]] if prior else [], "next": "withdrawn"}
        unchanged, batch, retained, remaining, redo, following = plan_batch(
            source["records"], old_records, set(earlier["withdrawn"]), context.directory(source["people"]),
            context.directory(prior.get("people", {}) if reuse else {}), earlier["next"])
        plan.update(indexed=unchanged + batch, retained=retained, remaining=remaining, redo=redo)
        private_textbooks.write(root / BATCH_PLAN, following)
        progress.write_text(json.dumps({
            "processed_count": len(unchanged), "batch_total": len(unchanged) + len(batch),
            "retained_count": len(retained), "total_count": len(source["records"])}))
        return {**source, "records": unchanged + batch + retained}, previous if reuse else None

    store, requested = root.parent / CLAIM_STORE, {row["source_id"] for row in source["records"]}

    async def claim(corpus, rag, models, nodes):
        written = root / "index" / "progress.json"
        # A batch whose records are all unchanged inserts no source, so context.build wrote no progress.
        progress = private_textbooks.read(written, {"completed_sources": len(corpus.records), "total_sources": len(corpus.records)})

        def report(rechecked):
            # models.calls counts a call when it starts; less the calls in flight, it rises as each call is answered.
            private_textbooks.write(written, progress | {"model_calls": models.calls - len(models.active_calls),
                                                         "rechecked_sources": rechecked})

        claimed, counts, failure = await project_claims.extract(corpus, rag, models, nodes, store, requested, parallelism,
                                                                report, build_id)
        private_textbooks.write(root / CLAIMS, claimed)
        if failure:
            record_failure(root, "build-batch", json.dumps(failure))
        return {"claim_stage": claimed["stage"], **counts}

    async def skip(*_):
        if store.exists() or project_claims.journal(store).exists():
            project_claims.save(store, {}, {}, requested)
        return {"claim_stage": None, "claims_dropped": 0, "claims_remaining": None, "claims_error": None}

    try:
        with context.timing() as clock:
            summary = await build_generation(root, request["revision"], source, profile=profile, parallelism=parallelism,
                                             plan=choose, claim=claim if read_claims else skip,
                                             seed_store=seed_store, kept=kept)
    except BuildFailure as failure:
        failure.result["stages"] = clock.report()
        raise
    finally:
        progress.unlink(missing_ok=True)
    return {**summary, "indexed": [row["source_id"] for row in plan["indexed"]],
            "retained": [row["source_id"] for row in plan["retained"]], "remaining": plan["remaining"],
            "remaining_redo": plan["redo"], "stages": clock.report()}


async def build_generation(root, revision, source, *, previous=None, profile=None, parallelism=1, plan=None, claim=None,
                           seed_store=None, kept=None):
    index = root / "index"
    if index.exists() or (root / "ready.json").exists():
        raise ValueError("Candidate already exists")
    temporary = root / (".ready-" + uuid4().hex)
    config_file = root / "model-config.json"
    published = False
    models = None
    try:
        if profile is None:
            raise ModelSettingsFailure()
        config = runtime_config(profile[1])
        models = ConfiguredModels(config, max_calls=100000, budget=100000, ingestion=True)
        request = source
        if plan is not None:
            with context.stage("plan"):
                source, previous = plan(models)
        with context.calling(models):
            async with context.building(source, index, models, previous=previous, parallelism=parallelism,
                                        response_stores=[root.parent / RESPONSE_STORE] + ([seed_store] if seed_store else []),
                                        requested_snapshot=request, write_once=True, kept=kept) as (_, corpus, rag):
                # Stored before the claim stage, so a batch stopped while it reads claims keeps its extraction.
                try:
                    with context.stage("save_responses"):
                        context.save_responses(root.parent / RESPONSE_STORE, index, request)
                except Exception as failure:
                    print(f"Extraction responses were not stored: {failure!r}", file=sys.stderr)
                nodes = await rag.chunk_entity_relation_graph.get_all_nodes()
                edges = await rag.chunk_entity_relation_graph.get_all_edges()
                counts = {"revision": revision, "source_count": len(corpus.records),
                          "chunk_count": len(corpus.chunks), "node_count": len(nodes), "relation_count": len(edges)}
                counts["profile_id"] = profile[0]
                if claim is not None:
                    with context.stage("claims"):
                        counts.update(await claim(corpus, rag, models, nodes))
                # The Projects list fails alone, so search still gets the new generation; its list answers
                # project_evidence_missing and the failure log beside the generation says why.
                try:
                    with context.stage("project_evidence"):
                        await write_project_evidence(root, corpus, rag)
                except Exception as error:
                    (root / PROJECT_EVIDENCE).unlink(missing_ok=True)
                    record_failure(root, "project_evidence", failure_frames(error))
                counts["cut_off_replies"] = models.cut_off_replies
                counts["summary_fallbacks"] = models.summary_fallbacks
        private_textbooks.write(config_file, approved_model_fields(config))
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(counts, stream)
        temporary.replace(root / "ready.json")
        published = True
        return counts
    except (ModelSettingsFailure, BuildProcessRestart):
        raise
    except Exception as error:
        detail = getattr(models, "failure_detail", None)
        raise BuildFailure(getattr(models, "failure_code", None) or "graph_index_failed", index, detail,
                           "" if detail else failure_frames(error)) from None
    finally:
        temporary.unlink(missing_ok=True)
        if not published:
            shutil.rmtree(index, ignore_errors=True)
            (root / CLAIMS).unlink(missing_ok=True)
            (root / PROJECT_EVIDENCE).unlink(missing_ok=True)
            if profile is not None:
                config_file.unlink(missing_ok=True)


def numbered_results(result, corpus, *, workspace_sources=False):
    """The reply's `graph` and `results`, and the number each shown result's chunk has in `results`."""
    allowed = {row["url"]: row["title"] for row in corpus.records.values()
               if source_is_approved(row, workspace_sources)}
    shown = [row for row in result.get("results", []) if row.get("url") in allowed and isinstance(row.get("text"), str)]
    graph, cited = [], {}
    for row in result.get("graph", [])[:20]:
        refs = [ref for ref in row.get("sources", []) if ref.get("url") in allowed][:10]
        sources = [{"url": ref["url"], "title": allowed[ref["url"]]} for ref in refs]
        if not sources or row.get("kind") not in ("entity", "relationship"):
            continue
        for ref in refs:
            if chunk_id := (ref.get("read_source") or {}).get("chunk_id"):
                cited.setdefault(chunk_id, len(graph) + 1)
        item = {"kind": row["kind"], "description": str(row.get("description", ""))[:4000], "sources": sources}
        if row["kind"] == "entity":
            item["name"] = str(row.get("name", ""))[:500]
        else:
            item.update({"from": str(row.get("source", ""))[:500], "to": str(row.get("target", ""))[:500],
                         "relation_types": row["relation_types"], "directed": row["directed"]})
        graph.append(item)
    results = [{"url": row["url"], "title": allowed[row["url"]], "text": row["text"][:4000],
                "matched": [match for match in row["matched"] if match["retrieval"] != "graph"]
                + ([{"retrieval": "graph", "rank": cited[row["chunk_id"]]}] if row.get("chunk_id") in cited else [])}
               for row in shown]
    return {"graph": graph, "results": results}, {row["chunk_id"]: number for number, row in enumerate(shown, 1) if "chunk_id" in row}


def safe_results(result, corpus, *, workspace_sources=False):
    return numbered_results(result, corpus, workspace_sources=workspace_sources)[0]


async def write_project_evidence(root, corpus, rag):
    held = await project_claims.evidence(corpus, rag, private_textbooks.read(root / CLAIMS, NO_CLAIMS))
    private_textbooks.write(root / PROJECT_EVIDENCE, project_claims.stored(held))


def requested(root, request, profile):
    exclude = request.get("exclude", [])
    if not isinstance(exclude, list) or not all(isinstance(source, str) for source in exclude):
        raise context.InvalidQuery("exclude must be a list of source IDs")
    ready_path = root / "ready.json"
    if not ready_path.is_file():
        raise ValueError("Candidate not ready")
    return ConfiguredModels(frozen_model(root, json.loads(ready_path.read_text()), profile)), exclude


@asynccontextmanager
async def opened(root, request, *, profile, generation=None):
    models, exclude = requested(root, request, profile)
    with context.calling(models):
        if generation:
            yield models, exclude, generation
            return
        corpus, rag = await context.open_index(root / "index", models)
        try:
            yield models, exclude, SimpleNamespace(corpus=corpus, rag=rag)
        finally:
            await context.close_engine(rag)


def check_principal(corpus, workspace_sources):
    if corpus.principal != (WORKSPACE_PRINCIPAL if workspace_sources else SLACK_PRINCIPAL):
        raise ValueError("Graph index source scope differs")


async def search(root, request, *, profile=None, workspace_sources=False, generation=None):
    query, k = request.get("query"), request.get("k", 10)
    context.check_search(query, "mix", k)
    async with opened(root, request, profile=profile, generation=generation) as (_, exclude, held):
        corpus = held.corpus
        check_principal(corpus, workspace_sources)
        result = await context.search(corpus, held.rag, query, "mix", k, exclude=exclude)
        if result["retrieval"]["status"] != "ready":
            raise RuntimeError("Retrieval failed")
        return safe_results(result, corpus, workspace_sources=workspace_sources)


async def answer(root, request, *, profile=None, workspace_sources=False, generation=None):
    if profile is None or not profile[1]["answer_model"]:
        raise ModelSettingsFailure("answer_model_unset")
    question = request.get("query")
    context.check_search(question, "mix", 1)
    async with opened(root, request, profile=profile, generation=generation) as (models, exclude, held):
        corpus = held.corpus
        check_principal(corpus, workspace_sources)
        packed = await context.pack_context(corpus, held.rag, question, exclude=exclude)
        if packed["retrieval"]["status"] != "ready":
            raise RuntimeError("Retrieval failed")
        found, number_by_chunk_id = numbered_results(packed, corpus, workspace_sources=workspace_sources)
        return {**await context.write_answer(models, question, packed["context"], number_by_chunk_id), **found}


def projects(root, request, *, profile=None, workspace_sources=False):
    """Reads what the generation's build wrote for its Projects lists, never its graph, which can take minutes to open."""
    joined = request.get("joined", [])
    if not (isinstance(joined, list) and len(joined) <= MAX_JOINED and all(
            isinstance(names, list) and len(names) <= MAX_JOINED_NAMES
            and all(isinstance(name, str) and len(name) <= MAX_NAME_CHARACTERS for name in names) for names in joined)):
        raise context.InvalidQuery(f"joined must be a list of at most {MAX_JOINED} lists of at most {MAX_JOINED_NAMES} "
                                   f"Project names of at most {MAX_NAME_CHARACTERS} characters")
    listed = request.get("listed", [])
    if not (isinstance(listed, list) and len(listed) <= MAX_JOINED
            and all(isinstance(name, str) and len(name) <= MAX_NAME_CHARACTERS for name in listed)):
        raise context.InvalidQuery(f"listed must be a list of at most {MAX_JOINED} Project names of at most "
                                   f"{MAX_NAME_CHARACTERS} characters")
    models, exclude = requested(root, request, profile)
    collecting = gc.isenabled()
    gc.disable()  # Loading makes millions of objects and no cycle, which each collection would scan again.
    try:
        try:
            evidence = project_claims.loaded(json.loads((root / PROJECT_EVIDENCE).read_bytes()))
        except FileNotFoundError:
            evidence = None
        if evidence is None:
            raise ProjectEvidenceMissing()
        check_principal(evidence, workspace_sources)
        approved = {source for source, row in evidence.records.items() if source_is_approved(row, workspace_sources)}
        return project_claims.projects(models.config, evidence, exclude, joined, lambda row: row["source_id"] in approved,
                                       listed)
    finally:
        if collecting:
            gc.enable()


def reads():
    return {"search": (search, SEARCH_ROLES), "answer": (answer, ANSWER_ROLES)}


async def serve(root, settings_root, workspace_sources, requests, replies):
    """Answer each read request line with one reply line, holding the generation at `root` open."""
    def reply(value):
        replies.write(json.dumps(value, ensure_ascii=False) + "\n")
        replies.flush()

    async with opened(root, {}, profile=configured_profile(settings_root, SEARCH_ROLES)) as (_, _, generation):
        check_principal(generation.corpus, workspace_sources)
        reply({"ready": True})
        while line := await asyncio.to_thread(requests.readline):
            name = "serve"
            try:
                request = json.loads(line)
                if not isinstance(request, dict) or request.get("command") not in reads():
                    raise ValueError("Invalid request")
                name = request.pop("command")
                read, roles = reads()[name]
                reply(await read(root, request, profile=configured_profile(settings_root, roles),
                                 workspace_sources=workspace_sources, generation=generation))
            except Exception as error:
                reply(failure(root, name, error))


async def serve_builds(folder, settings_root, parallelism, workspace_sources, requests, replies):
    """Answer each build-batch request line with one reply line, keeping one build's engine open across batches; return 1
    when only a new process can go on."""
    def reply(value):
        replies.write(json.dumps(value, ensure_ascii=False) + "\n")
        replies.flush()

    kept, last = context.KeptEngine(), None
    reply({"ready": True})
    try:
        while line := await asyncio.to_thread(requests.readline):
            # A request that names no valid candidate logs its failure beside the generations as well.
            root = folder / "build-batch"
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("Invalid request")
                value = request.pop("root", None)
                if not isinstance(value, str) or Path(value).parent != folder or Path(value).name == "..":
                    raise ValueError("root must name a folder in the build folder")
                previous = request.get("previous")
                if kept.rag and not (isinstance(previous, str) and Path(previous) == last):
                    raise BuildProcessRestart("previous_not_last_completed")
                root = private_root(Path(value))
                profile = configured_profile(settings_root) if settings_root is not None else None
                reply(await build_batch(root, request, profile=profile, parallelism=parallelism,
                                        workspace_sources=workspace_sources, kept=kept))
                last, kept.changed = root, False
            except Exception as error:
                reply(failure(root, "build-batch", error))
                if kept.changed or isinstance(error, BuildProcessRestart):
                    return 1
    finally:
        if kept.rag:
            await context.stop_model_calls(kept.rag)


def rename_ranged_documents(root):
    """Bizmap's upgrade runs it on each published generation; it can go once every installation has run it."""
    names, held = context.rename_ranged_documents(root / "index")
    if names:
        if (root / CLAIMS).is_file():
            context.rename_stored(root / CLAIMS, names)
        project_claims.rename_documents(root.parent / CLAIM_STORE, names)
    return {"renamed_documents": held}


async def write_missing_project_evidence(root):
    """Bizmap's upgrade runs it on each published generation; it can go once every installation has run it."""
    with suppress(AttributeError, FileNotFoundError, ValueError):
        if json.loads((root / PROJECT_EVIDENCE).read_bytes()).get("format") == project_claims.EVIDENCE_FORMAT:
            return {"written": False}
    try:
        fields = approved_model_fields(json.loads((root / "model-config.json").read_text()))
    except (ModelSettingsFailure, AttributeError, KeyError, OSError, TypeError, ValueError):
        raise ModelSettingsFailure("graph_generation_model_invalid") from None
    models = ConfiguredModels(frozen_model(root, json.loads((root / "ready.json").read_text()), (profile_id(fields), fields)))
    corpus, rag = await context.open_index(root / "index", models)
    try:
        await write_project_evidence(root, corpus, rag)
    finally:
        await context.close_engine(rag)
    return {"written": True}


def private_root(root):
    if not root.is_absolute() or root.is_symlink():
        raise ValueError("Invalid root")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("Root must be private")
    return root


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--model-settings-root")
    parser.add_argument("--parallelism", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--workspace-sources", action="store_true")
    parser.add_argument("command", choices=("build", "build-batch", "search", "answer", "projects", "profile", "serve", "build-serve",
                                            "rename-ranged-documents", "write-project-evidence"))
    return parser.parse_args()


def main(args=None, replies=None):
    args = args or parse_args()
    os.umask(0o077)
    root = private_root(Path(args.root))
    if args.command == "profile":
        profile_id, config = configured_profile(args.model_settings_root, ())
        return {"profile_id": profile_id, "claim_stage": project_claims.stage(runtime_config(config))}
    if args.command == "rename-ranged-documents":
        return rename_ranged_documents(root)
    if args.command == "write-project-evidence":
        return asyncio.run(write_missing_project_evidence(root))
    if args.command == "serve":
        return asyncio.run(serve(root, args.model_settings_root, args.workspace_sources, sys.stdin.buffer, replies))
    if args.command == "build-serve":
        return asyncio.run(serve_builds(root, args.model_settings_root, args.parallelism, args.workspace_sources,
                                        sys.stdin.buffer, replies))
    request = json.load(sys.stdin)
    if not isinstance(request, dict):
        raise ValueError("Invalid request")
    if args.command == "projects":
        return projects(root, request, profile=configured_profile(args.model_settings_root, SEARCH_ROLES),
                        workspace_sources=args.workspace_sources)
    if args.command in reads():
        read, roles = reads()[args.command]
        return asyncio.run(read(root, request, profile=configured_profile(args.model_settings_root, roles),
                                workspace_sources=args.workspace_sources))
    operation = build if args.command == "build" else build_batch
    profile = (configured_profile(args.model_settings_root)
               if args.model_settings_root is not None else None)
    return asyncio.run(operation(root, request, profile=profile, parallelism=args.parallelism,
                                 workspace_sources=args.workspace_sources))


def failure_frames(error):
    """Name every exception in the chain and its frames, and no message or argument, so the log holds no source text."""
    report, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        report.append(type(error).__name__)
        report += [f"  {frame.filename}:{frame.lineno} in {frame.name}" for frame in extract_tb(error.__traceback__)]
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return "\n".join(report)


def record_failure(root, command, report):
    root = os.path.normpath(root)
    if not os.path.isabs(root):
        return
    folder = Path(root).parent
    entry = f"{datetime.now(timezone.utc).isoformat()} {command}\n{report}\n"
    try:
        # ponytail: the log never rotates; add rotation if repeated failures make it grow noticeably.
        descriptor = os.open(folder / FAILURE_LOG,
                             os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with open(descriptor, "a", errors="backslashreplace") as log:
            opened = os.fstat(descriptor)
            # A FIFO would block the reply and a hard link would carry the report to a name the operator did not open.
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                return
            os.fchmod(descriptor, 0o600)
            log.write(entry)
    except OSError:
        pass


def failure(root, command, error):
    """The reply to a command that raised `error`; a build failure or an unclassified one is logged beside the root."""
    if isinstance(error, BuildFailure):
        record_failure(root, command, "\n".join(filter(None, (json.dumps({**error.result, **error.detail}), error.frames))))
        return error.result
    if isinstance(error, ModelSettingsFailure):
        return {"error": error.code}
    if isinstance(error, BuildProcessRestart):
        return {"error": "build_process_restart", "reason": error.reason}
    if isinstance(error, context.InvalidQuery):
        return {"error": "invalid_query"}
    if isinstance(error, ProjectEvidenceMissing):
        return {"error": "project_evidence_missing"}
    record_failure(root, command, failure_frames(error))
    return {"error": "slack_graph_failed", "exception": type(error).__name__}


def cli(args):
    replies = sys.stdout
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            output = main(args, replies)
        if args.command in ("serve", "build-serve"):
            sys.exit(output)
        print(json.dumps(output, ensure_ascii=False))
    except Exception as error:
        print(json.dumps(failure(args.root, args.command, error)))
        sys.exit(1)


if __name__ == "__main__":
    cli(parse_args())
