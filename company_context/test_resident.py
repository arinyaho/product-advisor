"""A long-lived engine: one open generation answers many reads, and one build keeps its engine across batches."""
import asyncio
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import zlib

import httpx
from lightrag import LightRAG
import networkx
import numpy as np
import pytest

from company_context import context, private_slack_graph as graph, project_claims
from company_context.context import Models, build, close_engine, open_index, search
from company_context.test_context import corpus, record
from company_context.test_native import SyntheticModels
from company_context.test_private_slack_graph import record as graph_record

ROOT = Path(__file__).resolve().parent.parent
CONFIG = {"chat_url": "http://models.invalid/v1", "embedding_url": "http://models.invalid/v1", **SyntheticModels.config}


def embedding_client():
    async def post(url, json, headers):
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "data": [{"index": index, "embedding": [1., .1, .1, .1]} for index in range(len(json["input"]))]})

    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(post=post)
    return client


def test_each_request_on_one_open_index_has_its_own_model_call_limit(tmp_path):
    async def run():
        await build(corpus([record(text="The pilot evaluation was completed.")]).snapshot, tmp_path / "index", SyntheticModels())
        opened, rag = await open_index(tmp_path / "index", Models(CONFIG, max_calls=1))
        try:
            replies = []
            for _ in range(3):
                with context.calling(Models(CONFIG, max_calls=1)):
                    replies.append(await search(opened, rag, "Pilot evaluation", "mix", 5))
            return replies
        finally:
            await close_engine(rag)

    with patch.object(context.httpx, "AsyncClient", return_value=embedding_client()):
        replies = asyncio.run(run())
    assert [(reply["retrieval"]["status"], reply["retrieval"].get("error_type")) for reply in replies] == [("ready", None)] * 3


READ_IN_A_NEW_PROCESS = """
import asyncio, json, sys
from company_context import context
from company_context.test_native import SyntheticModels
from company_context.test_private_slack_graph import record as graph_record

async def main():
    corpus, rag = await context.open_index(sys.argv[1], SyntheticModels())
    try:
        held = {store.namespace: len(store._data) for store in (rag.llm_response_cache, rag.full_docs, rag.full_relations)}
        found = await context.search(corpus, rag, "Pilot evaluation", "mix", 5)
        packed = await context.pack_context(corpus, rag, "Pilot evaluation")
    finally:
        await context.close_engine(rag)
    print(json.dumps({"held": held, "found": len(found["results"]), "packed": len(packed["results"])}))

asyncio.run(main())
"""


def files(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def test_a_read_opens_a_generation_without_the_stores_only_builds_use_and_writes_nothing(tmp_path):
    directory = tmp_path / "index"
    asyncio.run(build(corpus([record(text="The pilot evaluation was completed.")]).snapshot, directory, SyntheticModels()))
    before = files(directory)
    stores = {path.name: json.loads(path.read_text()) for path in directory.rglob("kv_store_*.json")}
    assert all(stores[f"kv_store_{name}.json"] for name in ("llm_response_cache", "full_docs", "full_relations"))
    process = subprocess.run([sys.executable, "-c", READ_IN_A_NEW_PROCESS, str(directory)], cwd=ROOT, capture_output=True,
                             text=True, check=True)
    reply = json.loads(process.stdout.splitlines()[-1])
    assert reply == {"held": {"llm_response_cache": 0, "full_docs": 0, "full_relations": 0}, "found": 1, "packed": 1}
    assert files(directory) == before


def test_a_kept_build_engine_writes_every_store_into_the_next_generation_and_leaves_the_last_one_as_it_was(tmp_path):
    """The build mode relies on LightRAG 1.5.7's private attributes that name each store's file: this fails when one is gone
    or no longer decides where its store writes, so an upgrade cannot write into a published generation."""
    async def run():
        first = await build(corpus([record(text="The pilot evaluation was completed.")]).snapshot, tmp_path / "first",
                            SyntheticModels())
        last = tmp_path / "last" / "index"
        shutil.copytree(tmp_path / "first" / "index", last)
        rag = context.engine(last, SyntheticModels(), building=True, workspace=first["workspace"])
        await rag.initialize_storages()
        before = files(last)
        context.retarget(rag, tmp_path / "next")
        await LightRAG._flush_storages(rag, rag._index_storages())
        await context.stop_model_calls(rag)
        return before, files(last)

    before, after = asyncio.run(run())
    assert after == before
    assert files(tmp_path / "next") == {name.rpartition("/")[2]: digest for name, digest in before.items()} and len(before) == 12


ORGANIZATION, PROJECT = re.compile(r"\b[A-Z][a-z]+corp\b"), re.compile(r"\b[A-Z][a-z]+ Project\b")
TOPICS = [("Northcorp", "Aurora Project"), ("Southcorp", "Aurora Project"), ("Eastcorp", "Borealis Project"),
          ("Westcorp", "Borealis Project"), ("Northcorp", "Borealis Project"), ("Southcorp", "Aurora Project")]


class FakeModels(BaseHTTPRequestHandler):
    """Answers chat and embedding calls as a local model server would, from the text it is sent alone. A test sets
    `failures` to have the next calls of a kind answer `failing_status`, and `holding` to an event pair to have each chat
    call set the first and wait for the second."""
    failures = {"embedding": 0, "chat": 0}
    failing_status = 500
    holding = None
    lock = threading.Lock()

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kind = "embedding" if self.path.endswith("/embeddings") else "chat"
        with self.lock:
            failing = self.failures[kind] > 0
            self.failures[kind] -= failing
        if failing:
            return self.reply(self.failing_status, {"error": {}})
        if kind == "chat" and FakeModels.holding:
            arrived, released = FakeModels.holding
            arrived.set()
            released.wait()
        if kind == "embedding":
            return self.reply(200, {"data": [{"index": index, "embedding": vector(text)} for index, text in enumerate(body["input"])]})
        prompt = body["messages"][-1]["content"]
        if body["messages"][0]["content"] == context.ANSWER_PROMPT:
            cited = re.search(context.CHUNK_ID, prompt)
            content = f"The pilot moved ahead [{cited[0]}]." if cited else context.NO_ANSWER_REPLY
        elif "---Input Text---" in prompt and "Based on the last extraction task" not in prompt:
            text = prompt.partition("---Input Text---")[2]
            organizations, projects = (list(dict.fromkeys(pattern.findall(text))) for pattern in (ORGANIZATION, PROJECT))
            content = "\n".join([f"entity<|#|>{name}<|#|>Organization<|#|>{name} is a company in the pilot." for name in organizations]
                                + [f"entity<|#|>{name}<|#|>Project<|#|>{name} is a pilot engagement." for name in projects]
                                + [f"relation<|#|>{org}<|#|>{project}<|#|>수행<|#|>{org} carries out {project}."
                                   for org in organizations for project in projects] + ["<|COMPLETE|>"])
        elif "Description List:" in prompt:
            content = "A summary of " + prompt.rpartition("Name:")[2].split("\n", 1)[0].strip()
        else:
            content = "<|COMPLETE|>"
        self.reply(200, {"choices": [{"finish_reason": "stop", "message": {"content": content}}], "usage": {"cost": 0}})

    def reply(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def vector(text):
    code = zlib.crc32(text.encode())
    return [1., code % 7 / 10, code // 7 % 7 / 10, code // 49 % 7 / 10]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModels)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    settings = tmp_path_factory.mktemp("settings")
    settings.chmod(0o700)
    url = f"http://127.0.0.1:{server.server_port}/v1"
    graph.private_textbooks.write(settings / "settings.json", {
        "chat_url": url, "embedding_url": url, "chat_model": "synthetic-chat", "embedding_model": "synthetic-embedding",
        "dimensions": 4, "answer_model": "synthetic-answer"})
    try:
        yield settings
    finally:
        server.shutdown()


@pytest.fixture(autouse=True)
def answering():
    yield
    FakeModels.failures.update(embedding=0, chat=0)
    FakeModels.failing_status, FakeModels.holding = 500, None


def topic_record(number):
    organization, project = TOPICS[number - 1]
    return {**graph_record(), "source_id": f"slack:{number}", "url": f"https://example.slack.com/archives/C123/p12{number}",
            "text": f"{organization} reviewed the {project} pilot plan in meeting {number}."}


async def write_claims(root, profile):
    """Claims as a build's claim stage stores them, three for each Project a source names."""
    models = graph.ConfiguredModels(graph.frozen_model(root, json.loads((root / "ready.json").read_text()), profile))
    corpus, rag = await context.open_index(root / "index", models)
    try:
        named = await project_claims.project_names(corpus, rag, await rag.chunk_entity_relation_graph.get_all_nodes())
    finally:
        await close_engine(rag)
    stage = project_claims.stage(models.config)
    sources = {}
    for source, names in named.items():
        chunk = corpus.source_chunks[source][0]
        claims = []
        for name in names:
            base = {"source_id": source, "chunk_id": chunk, "project": name, "quote": corpus.chunks[chunk]["text"], "unit_quote": None}
            claims += [{**base, "attribute": "client", "value": "Example Agency " + source[-1]},
                       {**base, "attribute": "participant_org", "value": {"name": "Example Lab " + source[-1], "role": "주관"}},
                       {**base, "attribute": "total_budget", "value": 1_000_000 * int(source[-1])}]
        sources[source] = {"stage": stage, "read": "x" * 64, "documents": [], "names": names, "status": "read", "claims": claims}
    graph.private_textbooks.write(root / graph.CLAIMS, {"stage": stage, "sources": sources, "failures": {}})


@pytest.fixture(scope="module", params=(1, 4))
def published(request, models, tmp_path_factory):
    """A published generation of six records, built at the parallelism the test runs with."""
    root = tmp_path_factory.mktemp("graph") / "generation-1"
    root.mkdir(mode=0o700)
    profile = graph.configured_profile(str(models), graph.ANSWER_ROLES)
    rows = [topic_record(number) for number in range(1, len(TOPICS) + 1)]
    asyncio.run(graph.build_batch(root, {"revision": "a" * 64, "build": "build-1", "records": rows, "read_claims": False},
                                  profile=profile, parallelism=request.param))
    asyncio.run(write_claims(root, profile))
    return SimpleNamespace(root=root, settings=models, parallelism=request.param)


def command(published, name):
    return [sys.executable, "-B", str(ROOT / "company_context" / "private_slack_graph.py"), "--root", str(published.root),
            "--model-settings-root", str(published.settings), "--parallelism", str(published.parallelism), name]


def one_shot(published, request):
    """Today's reply: one engine process for the one request, its stdout line as it printed it."""
    name, request = request["command"], {key: value for key, value in request.items() if key != "command"}
    return subprocess.run(command(published, name), input=json.dumps(request), capture_output=True, text=True, cwd=ROOT).stdout


class Reader:
    """One long-lived read process."""

    def __init__(self, published):
        self.process = subprocess.Popen(command(published, "serve"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, cwd=ROOT)
        self.ready = self.process.stdout.readline()

    def ask(self, request):
        if isinstance(request, bytes):
            self.process.stdin.buffer.write(request + b"\n")
            self.process.stdin.buffer.flush()
        else:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        return self.process.stdout.readline()

    def close(self):
        self.process.stdin.close()
        code = self.process.wait(timeout=60)
        return code


READS = [{"command": "search", "query": "Aurora Project pilot"},
         {"command": "search", "query": "Aurora Project pilot", "exclude": ["slack:1"]},
         {"command": "answer", "query": "Who reviewed the Borealis Project?"},
         {"command": "answer", "query": "Who reviewed the Borealis Project?", "exclude": ["slack:3", "slack:4"]},
         {"command": "projects"},
         {"command": "projects", "exclude": ["slack:3", "slack:4", "slack:5"], "joined": [["Aurora Project", "Borealis Project"]]}]


def test_one_read_process_answers_500_reads_as_today_s_commands_do(published):
    expected = [one_shot(published, request) for request in READS]
    replies = [json.loads(line) for line in expected]
    assert all("error" not in reply for reply in replies), expected
    assert replies[0]["results"] and replies[1]["results"] and replies[0] != replies[1]
    assert replies[2]["status"] == "answered" and replies[2] != replies[3]
    assert {name for project in replies[4]["projects"] for name in project["names"]} == {"Aurora Project", "Borealis Project"}
    assert replies[4] != replies[5]
    reader = Reader(published)
    assert json.loads(reader.ready) == {"ready": True}
    answered = [reader.ask(READS[number % len(READS)]) for number in range(500)]
    assert reader.close() == 0
    assert [line for number, line in enumerate(answered) if line != expected[number % len(READS)]] == []


@pytest.mark.parametrize("kind, request_", [("embedding", READS[0]), ("chat", READS[2])])
def test_a_read_whose_model_call_fails_replies_as_today_and_the_next_read_succeeds(published, kind, request_):
    FakeModels.failures[kind] = 1
    failed = one_shot(published, request_)
    assert FakeModels.failures[kind] == 0 and failed != one_shot(published, request_)
    reader = Reader(published)
    FakeModels.failures[kind] = 1
    assert reader.ask(request_) == failed
    assert reader.ask(request_) == one_shot(published, request_)
    reader.close()


def test_a_read_process_answers_an_invalid_request_as_today_and_goes_on(published):
    reader = Reader(published)
    for request in ({"command": "search", "query": "x"}, {"command": "search", "query": "Aurora Project pilot", "exclude": "slack:1"},
                    {"command": "build-batch"}, ["search"], b'{"command": "search", "query": "Aurora \xff pilot"}'):
        assert json.loads(reader.ask(request))["error"] in ("invalid_query", "slack_graph_failed")
    assert reader.ask(READS[0]) == one_shot(published, READS[0])
    reader.close()


def changed(number, text):
    return {**topic_record(number), "text": text}


# Three batches: four new sources; one source edited and two added; one withdrawn, one edited and one collected again unchanged.
BATCHES = [[topic_record(number) for number in (1, 2, 3, 4)],
           [topic_record(1), changed(2, "Southcorp paused the Aurora Project pilot after meeting 2."), topic_record(3),
            topic_record(4), topic_record(5), topic_record(6)],
           [{**topic_record(1), "collected_at": "2026-03-01T00:00:00+00:00"},
            changed(2, "Southcorp paused the Aurora Project pilot after meeting 2."),
            changed(4, "Westcorp moved the Borealis Project pilot to the spring after meeting 4."), topic_record(5),
            topic_record(6)]]


def batch_request(number, records, previous):
    return {"revision": f"{number:x}" * 64, "build": f"build-{number}", "records": records,
            **({"previous": str(previous)} if previous else {})}


def build_command(settings, parallelism, root, name):
    return [sys.executable, "-B", str(ROOT / "company_context" / "private_slack_graph.py"), "--root", str(root),
            "--model-settings-root", str(settings), "--parallelism", str(parallelism), name]


class Builder:
    """One long-lived build process over the generations in `folder`."""

    def __init__(self, settings, parallelism, folder):
        self.process = subprocess.Popen(build_command(settings, parallelism, folder, "build-serve"), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=ROOT)
        assert json.loads(self.process.stdout.readline()) == {"ready": True}

    def send(self, root, request):
        if isinstance(request, bytes):
            self.process.stdin.buffer.write(request + b"\n")
            self.process.stdin.buffer.flush()
            return
        line = request if isinstance(request, str) else json.dumps({**request, "root": str(root)} if isinstance(request, dict) else request)
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def ask(self, root, request):
        self.send(root, request)
        return json.loads(self.process.stdout.readline())

    def close(self):
        self.process.stdin.close()
        return self.process.wait(timeout=60)


def one_shot_batch(settings, parallelism, root, request):
    root.mkdir(mode=0o700)
    process = subprocess.run(build_command(settings, parallelism, root, "build-batch"), input=json.dumps(request),
                             capture_output=True, text=True, cwd=ROOT)
    return json.loads(process.stdout)


def timed(key):
    return key.endswith(("_time", "_at", "_at__")) or key in ("__write_seq__", "track_id")


def without_times(value):
    if isinstance(value, dict):
        return {key: without_times(item) for key, item in value.items() if not timed(key)}
    if isinstance(value, list):
        return [without_times(item) for item in value]
    return value


def merged(value):
    """`value` without the order a parallel build merges in: that of the parts of a joined field and of a list of names."""
    if isinstance(value, dict):
        return {key: merged(item) for key, item in value.items()}
    if isinstance(value, list):
        items = [merged(item) for item in value]
        return sorted(items) if all(isinstance(item, str) for item in items) else items
    if isinstance(value, str) and "<SEP>" in value:
        return "<SEP>".join(sorted(value.split("<SEP>")))
    return value


def contents(root, parallelism=1):
    """Every file of a generation, its workspace folder named alike, its timestamps left out and its vectors by ID, and
    above parallelism 1 without the order the build merged in."""
    workspace = json.loads((root / "index" / "ready.json").read_text())["workspace"]
    found = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            name = str(path.relative_to(root)).replace(workspace, "workspace")
            if path.name.startswith("vdb_"):
                stored = json.loads(path.read_text())
                vectors = np.frombuffer(base64.b64decode(stored["matrix"]), dtype=np.float32).reshape(-1, stored["embedding_dim"])
                found[name] = {row["__id__"]: {**without_times(row), "matrix": vector.tobytes()}
                               for row, vector in zip(stored["data"], vectors, strict=True)}
            elif path.suffix == ".json":
                found[name] = without_times(json.loads(path.read_text()))
            elif path.suffix == ".graphml":
                stored = networkx.read_graphml(path)
                found[name] = {"nodes": {node: without_times(row) for node, row in stored.nodes(data=True)},
                               "edges": {tuple(sorted(edge)): without_times(row) for *edge, row in stored.edges(data=True)}}
            else:
                found[name] = path.read_bytes()
    found["index/ready.json"].pop("workspace")
    return merged(found) if parallelism > 1 else found


@pytest.fixture(params=(1, 4))
def parallelism(request):
    return request.param


def test_a_build_process_writes_each_batch_s_generation_as_today_s_batches_do(models, parallelism, tmp_path):
    expected, built = tmp_path / "one-shot", tmp_path / "kept"
    for folder in (expected, built):
        folder.mkdir(mode=0o700)
    previous, today = None, []
    for number, records in enumerate(BATCHES, 1):
        today.append(one_shot_batch(models, parallelism, expected / f"generation-{number}", batch_request(number, records, previous)))
        previous = expected / f"generation-{number}"
        today[-1]["responses"] = without_times(json.loads((expected / graph.RESPONSE_STORE).read_text()))
    builder, previous, published = Builder(models, parallelism, built), None, {}
    for number, records in enumerate(BATCHES, 1):
        root = built / f"generation-{number}"
        reply = builder.ask(root, batch_request(number, records, previous))
        assert all(files(path) == digests for path, digests in published.items())
        stages, today_stages = reply.pop("stages"), today[number - 1].pop("stages")
        # A batch writes its stores once, also when it withdraws records.
        assert stages["storage_flush"]["count"] == today_stages["storage_flush"]["count"] == 1
        # From the second batch on the stores are open already, and only pointed at the new generation.
        assert number == 1 or stages["open_storages"]["wall_seconds"] < today_stages["open_storages"]["wall_seconds"]
        reply["responses"] = without_times(json.loads((built / graph.RESPONSE_STORE).read_text()))
        assert reply == today[number - 1]
        assert contents(root, parallelism) == contents(expected / root.name, parallelism)
        published[root], previous = files(root), root
    assert builder.close() == 0
    assert all(files(path) == digests for path, digests in published.items())
    # Above parallelism 1 the order a build merges in can reorder results that score alike, so only the stores compare.
    if parallelism == 1:
        def read(root, request):
            return one_shot(SimpleNamespace(root=root, settings=models, parallelism=1), request)

        for name in published:
            assert all(read(name, request) == read(expected / name.name, request) for request in READS[:2])


def test_a_build_process_refuses_a_request_before_it_changes_the_engine_as_today_and_goes_on(models, tmp_path):
    expected, built = tmp_path / "one-shot", tmp_path / "kept"
    for folder in (expected, built):
        folder.mkdir(mode=0o700)
    one_shot_batch(models, 1, expected / "generation-1", batch_request(1, BATCHES[0], None))
    builder = Builder(models, 1, built)
    assert "error" not in builder.ask(built / "generation-1", batch_request(1, BATCHES[0], None))
    second = batch_request(2, BATCHES[1], built / "generation-1")
    other_profile = {**batch_request(2, BATCHES[1], expected / "generation-1"), "profile_id": "x" * 64}
    assert builder.ask(built / "generation-2", {**second, "profile_id": "x" * 64}) \
        == one_shot_batch(models, 1, expected / "generation-2", other_profile) == {"error": "graph_model_profile_changed"}
    for root, request in ((built / "generation-2", "{"), (built / "generation-2", ["records"]),
                          (built / "generation-2", b'{"root": "\xff"}'),
                          (tmp_path / "generation-2", second), (built / "..", second),
                          (built / "generation-2", {**second, "build": ""})):
        assert builder.ask(root, request)["error"] == "slack_graph_failed"
    assert not (built / "generation-2" / "index").exists()
    assert "error" not in builder.ask(built / "generation-2", second)
    assert builder.close() == 0


def other_generation(built):
    shutil.copytree(built / "generation-1", built / "copy-1")
    return built / "copy-1"


def other_index_configuration(built):
    ready = built / "generation-1" / "index" / "ready.json"
    stored = json.loads(ready.read_text())
    ready.write_text(json.dumps({**stored, "config": {**stored["config"], "chunk_characters": 1}}))
    return built / "generation-1"


@pytest.mark.parametrize("previous, reason", [(lambda built: None, "previous_not_last_completed"),
                                              (other_generation, "previous_not_last_completed"),
                                              (other_index_configuration, "previous_not_reusable")])
def test_a_build_process_refuses_a_batch_only_a_new_process_can_build_and_exits(models, tmp_path, previous, reason):
    """A new process builds the batch from the generation it names, so the caller's one rule is to start one."""
    built = tmp_path / "kept"
    built.mkdir(mode=0o700)
    builder = Builder(models, 1, built)
    assert "error" not in builder.ask(built / "generation-1", batch_request(1, BATCHES[0], None))
    request = batch_request(2, BATCHES[1], previous(built))
    assert builder.ask(built / "generation-2", request) == {"error": "build_process_restart", "reason": reason}
    assert builder.process.wait(timeout=60) == 1
    assert not (built / "generation-2" / "index").exists()
    builder = Builder(models, 1, built)
    assert "error" not in builder.ask(built / "generation-2", request)
    assert builder.close() == 0


def test_a_batch_that_fails_after_it_changed_the_engine_replies_as_today_and_ends_the_process(models, parallelism, tmp_path):
    expected, built = tmp_path / "one-shot", tmp_path / "kept"
    for folder in (expected, built):
        folder.mkdir(mode=0o700)
    one_shot_batch(models, parallelism, expected / "generation-1", batch_request(1, BATCHES[0], None))
    builder = Builder(models, parallelism, built)
    builder.ask(built / "generation-1", batch_request(1, BATCHES[0], None))
    published = files(built / "generation-1")
    FakeModels.failing_status, FakeModels.failures["chat"] = 404, 1000
    today = one_shot_batch(models, parallelism, expected / "generation-2",
                           batch_request(2, BATCHES[1], expected / "generation-1"))
    FakeModels.failures["chat"] = 1000
    reply = builder.ask(built / "generation-2", batch_request(2, BATCHES[1], built / "generation-1"))
    assert builder.process.wait(timeout=60) == 1
    assert reply.pop("stages") and today.pop("stages")
    assert reply == today and reply["error"] == "local_model_http_error"
    assert not (built / "generation-2" / "index").exists() and files(built / "generation-1") == published


def test_a_build_whose_process_was_killed_in_a_batch_resumes_from_its_last_published_generation(models, parallelism, tmp_path):
    """The killed batch is built again by today's one-shot command, and the last by a new build process."""
    uninterrupted, built = tmp_path / "uninterrupted", tmp_path / "kept"
    for folder in (uninterrupted, built):
        folder.mkdir(mode=0o700)
    builder, previous = Builder(models, parallelism, uninterrupted), None
    for number, records in enumerate(BATCHES, 1):
        assert "error" not in builder.ask(uninterrupted / f"generation-{number}", batch_request(number, records, previous))
        previous = uninterrupted / f"generation-{number}"
    builder.close()
    builder = Builder(models, parallelism, built)
    builder.ask(built / "generation-1", batch_request(1, BATCHES[0], None))
    published = files(built / "generation-1")
    FakeModels.holding = arrived, released = threading.Event(), threading.Event()
    builder.send(built / "killed", batch_request(2, BATCHES[1], built / "generation-1"))
    assert arrived.wait(timeout=60)
    builder.process.kill()
    builder.process.wait(timeout=60)
    FakeModels.holding = None
    released.set()
    assert files(built / "generation-1") == published
    assert "error" not in one_shot_batch(models, parallelism, built / "generation-2",
                                         batch_request(2, BATCHES[1], built / "generation-1"))
    builder = Builder(models, parallelism, built)
    assert "error" not in builder.ask(built / "generation-3", batch_request(3, BATCHES[2], built / "generation-2"))
    assert builder.close() == 0
    for number in (2, 3):
        assert contents(built / f"generation-{number}", parallelism) == contents(uninterrupted / f"generation-{number}", parallelism)
    assert without_times(json.loads((built / graph.RESPONSE_STORE).read_text())) \
        == without_times(json.loads((uninterrupted / graph.RESPONSE_STORE).read_text()))
