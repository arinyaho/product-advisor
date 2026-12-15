"""Time each stage of one graph build batch, cold and warm, under one or more engine checkouts.

A local fake model server answers every chat and embedding call after a set latency, so no request leaves the machine and
every engine sees the same replies. Each engine first publishes a generation of earlier records with no latency, then
builds the measured batch on top of it twice: cold, with no stored extraction responses for the batch, and warm, with the
responses the cold build stored. The measured batch leaves out the first `--withdraw` earlier records, so it withdraws them
from the published generation. The engines run their own command line, as Bizmap runs them.

    PYTHONPATH=. python eval/stage_timing.py --engine new=. --engine old=/path/to/checkout [--records 100] [--withdraw 10] [--chat-latency 23]
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib

from company_context.private_slack_graph import BATCH_SIZE

KINDS = (("가상기관", "Organization", 80), ("예시과제", "Project", 60), ("가상인물", "Person", 200), ("예시기술", "Technology", 100),
         ("예시산출물", "Deliverable", 120))
CHUNK_LENGTH = 1600
NAME = re.compile("(" + "|".join(prefix for prefix, *_ in KINDS) + r")(\d{3})")
SENTENCE = ("{0}가 {1} 회의에서 {2}와 {3} 적용 범위를 논의했고 {4} 일정을 다시 잡았습니다. "
            "세부 메모 {5}번에는 검토 의견과 후속 작업이 정리되어 있습니다.\n")


def name(kind, number):
    """A name drawn log-uniformly, so a few recur in most records as a company's own name and main projects do."""
    prefix, _, size = KINDS[kind]
    return f"{prefix}{int(size ** (zlib.crc32(f'{kind}:{number}'.encode()) / 2 ** 32)):03d}"


def fake_record(number, chunks):
    text = ""
    serial = number * 1000
    while len(text) < chunks * CHUNK_LENGTH - 120:
        serial += 1
        text += SENTENCE.format(*(name(kind, serial) for kind in range(5)), serial)
    return {"source_id": f"slack:{number}", "source_type": "slack", "url": f"https://example.slack.com/archives/C123/p{number}",
            "title": "Synthetic", "text": text, "person_id": None, "author": None, "record_kind": "source",
            "collected_at": "2026-01-01T00:00:00+00:00", "updated_at": None, "occurred_at": None,
            "slack_conversation": {"id": "C123", "is_im": False, "is_mpim": False, "is_private": False}}


def chunk_count(number):
    return 1 + number * 7 % 9


def records(first, count):
    return [fake_record(number, chunk_count(number)) for number in range(first, first + count)]


def extraction_reply(text, glean):
    names = list(dict.fromkeys(match[0] for match in NAME.finditer(text)))[:12]
    kinds = {prefix: kind for prefix, kind, _ in KINDS}
    detail = zlib.crc32(text.encode()) % 10000
    if glean:
        rows = [f"relation<|#|>{a}<|#|>{b}<|#|>유형:기타<|#|>{a}와 {b}는 같은 메모 {detail}에서 함께 언급됩니다."
                for a, b in zip(names[::3], names[2::3])][:2]
    else:
        rows = [f"entity<|#|>{entity}<|#|>{kinds[NAME.fullmatch(entity)[1]]}<|#|>{entity}는 메모 {detail}에서 일정, 범위와 "
                f"후속 작업을 다루는 대상으로 언급되며 담당자 검토 의견이 함께 기록되어 있습니다." for entity in names]
        rows += [f"relation<|#|>{a}<|#|>{b}<|#|>유형:기타<|#|>{a}와 {b}는 메모 {detail}에서 같은 논의의 대상입니다."
                 for a, b in zip(names, names[1:])]
    return "\n".join(rows + ["<|COMPLETE|>"])


def serve(port, dimensions):
    from aiohttp import web
    import numpy as np

    latency = {"chat": 0., "summary": 0., "embedding": 0.}
    counts = dict.fromkeys(("extraction", "gleaning", "summary", "other_chat", "embedding", "embedded_texts"), 0)

    async def chat(request):
        body = await request.json()
        prompt = body["messages"][-1]["content"]
        if "Description List:" in prompt:
            kind, reply = "summary", "요약: " + prompt.rpartition("Name:")[2].split("\n", 1)[0].strip() + " 관련 설명을 합쳤습니다. " * 8
        elif "Based on the last extraction task" in prompt:
            text = next((m["content"] for m in body["messages"] if "---Input Text---" in m.get("content", "")), "")
            kind, reply = "gleaning", extraction_reply(text, True)
        elif "---Input Text---" in prompt:
            kind, reply = "extraction", extraction_reply(prompt.partition("---Input Text---")[2], False)
        else:
            kind, reply = "other_chat", "<|COMPLETE|>"
        counts[kind] += 1
        await asyncio.sleep(latency["summary" if kind == "summary" else "chat"])
        return web.json_response({"choices": [{"finish_reason": "stop", "message": {"content": reply}}],
                                  "usage": {"cost": 0}})

    async def embeddings(request):
        body = await request.json()
        counts["embedding"] += 1
        counts["embedded_texts"] += len(body["input"])
        await asyncio.sleep(latency["embedding"])
        vectors = [np.random.default_rng(zlib.crc32(text.encode())).standard_normal(dimensions) for text in body["input"]]
        return web.json_response({"data": [{"index": index, "embedding": (vector / np.linalg.norm(vector)).round(6).tolist()}
                                           for index, vector in enumerate(vectors)], "usage": {"cost": 0}})

    async def read_counts(_):
        return web.json_response(counts)

    async def set_latency(request):
        latency.update(await request.json())
        return web.json_response(latency)

    app = web.Application(client_max_size=1 << 30)
    app.add_routes([web.post("/v1/chat/completions", chat), web.post("/v1/embeddings", embeddings),
                    web.get("/counts", read_counts), web.post("/latency", set_latency)])
    web.run_app(app, host="127.0.0.1", port=port, print=None, access_log=None)


def call(url, value=None):
    data = None if value is None else json.dumps(value).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})) as reply:
        return json.load(reply)


def private_directory(path):
    path.mkdir(mode=0o700, parents=True)
    return path


def build(checkout, settings, root, request, parallelism):
    started = time.perf_counter()
    process = subprocess.run([sys.executable, str(checkout / "company_context" / "private_slack_graph.py"), "--root", str(root),
                              "--model-settings-root", str(settings), "--parallelism", str(parallelism), "build-batch"],
                             input=json.dumps(request), capture_output=True, text=True, cwd=checkout)
    try:
        reply = json.loads(process.stdout)
    except json.JSONDecodeError:
        reply = None
    if process.returncode or reply is None or "error" in reply:
        raise RuntimeError(f"{root.name} failed with exit status {process.returncode}: {reply or process.stdout}\n{process.stderr[-4000:]}")
    return reply, time.perf_counter() - started


def start_server(dimensions, port=None):
    if port is None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    server = subprocess.Popen([sys.executable, __file__, "--serve", str(port), "--dimensions", str(dimensions)])
    for _ in range(100):
        try:
            call(f"http://127.0.0.1:{port}/counts")
            return server, port
        except OSError:
            time.sleep(.1)
    server.terminate()
    raise RuntimeError("The fake model server did not start")


def measure(name, checkout, base, args):
    """Each engine has its own fake server, so one engine's setup build without latency does not reach the other's batch."""
    process, server = start_server(args.dimensions)
    try:
        return measure_with(name, checkout, server, base, args)
    finally:
        process.terminate()


def measure_with(name, checkout, server, base, args):
    settings = private_directory(base / name / "settings")
    url = f"http://127.0.0.1:{server}/v1"
    descriptor = os.open(settings / "settings.json", os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump({"chat_url": url, "embedding_url": url, "chat_model": "synthetic-chat",
                   "embedding_model": "synthetic-embedding", "dimensions": args.dimensions}, stream)
    graph = private_directory(base / name / "graph")
    earlier, batch = records(1, args.previous), records(args.previous + 1, args.records)
    request = {"revision": "a" * 64, "build": "stage-timing", "read_claims": False}
    root = None
    for number in itertools.count(1):
        previous = {"previous": str(root)} if root else {}
        root = private_directory(graph / f"earlier-{number}")
        reply, _ = build(checkout, settings, root, {**request, "records": earlier, **previous}, args.parallelism)
        if not reply["remaining"]:
            break
    # The stores the measured batch reads and writes back whole, such as the response cache and the vector stores.
    results = {"previous_store_bytes": {path.name: path.stat().st_size for path in (root / "index").rglob("*.json")}}
    batch_ids = {row["source_id"] for row in batch}
    for scenario in ("cold", "warm"):
        call(f"http://127.0.0.1:{server}/latency", {"chat": args.chat_latency, "summary": args.summary_latency,
                                                     "embedding": args.embedding_latency})
        before = call(f"http://127.0.0.1:{server}/counts")
        reply, seconds = build(checkout, settings, private_directory(graph / scenario),
                               {**request, "records": earlier[args.withdraw:] + batch, "previous": str(root)}, args.parallelism)
        missing = batch_ids.difference(reply["indexed"])
        if reply["remaining"] or missing:
            raise RuntimeError(f"{name} {scenario} incomplete batch: indexed {len(batch) - len(missing)} of "
                               f"{len(batch)} new records, remaining={reply['remaining']}")
        after = call(f"http://127.0.0.1:{server}/counts")
        call(f"http://127.0.0.1:{server}/latency", {"chat": 0, "summary": 0, "embedding": 0})
        results[scenario] = {"process_seconds": round(seconds, 3), "indexed": len(reply["indexed"]),
                             "batch_chunks": sum(-(-len(row["text"]) // CHUNK_LENGTH) for row in batch),
                             "server_calls": {k: after[k] - before[k] for k in after},
                             "stages": reply["stages"]}
        print(f"{name} {scenario}: {seconds:.1f} s", file=sys.stderr)
    return results


def table(results):
    lines = []
    for scenario in ("cold", "warm"):
        names = list(results)
        stages = list(dict.fromkeys(stage for name in names for stage in results[name][scenario]["stages"]))
        lines += [f"\n{scenario}", "| stage | " + " | ".join(f"{n} count | {n} wall s | {n} summed s | {n} peak" for n in names) + " |",
                  "|---|" + "---|" * 4 * len(names)]
        for stage in stages:
            cells = []
            for name in names:
                row = results[name][scenario]["stages"].get(stage)
                cells += [str(row[key]) if row else "" for key in ("count", "wall_seconds", "summed_seconds", "peak_concurrency")]
            lines.append(f"| {stage} | " + " | ".join(cells) + " |")
        for name in names:
            lines.append(f"{name}: server calls {results[name][scenario]['server_calls']}, "
                         f"process {results[name][scenario]['process_seconds']} s, batch chunks {results[name][scenario]['batch_chunks']}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", action="append", help="name=checkout path")
    parser.add_argument("--records", type=int, default=100)
    parser.add_argument("--previous", type=int, default=100, help="records published before the measured batch")
    parser.add_argument("--withdraw", type=int, default=0, help="earlier records the measured batch withdraws")
    parser.add_argument("--parallelism", type=int, default=16)
    parser.add_argument("--dimensions", type=int, default=2560)
    parser.add_argument("--chat-latency", type=float, default=23.)
    parser.add_argument("--summary-latency", type=float, default=23.)
    parser.add_argument("--embedding-latency", type=float, default=1.)
    parser.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        return serve(args.serve, args.dimensions)
    if not args.engine:
        parser.error("name at least one --engine")
    if not 1 <= args.records <= BATCH_SIZE:
        parser.error(f"--records must be 1 to {BATCH_SIZE}, the most one build batch indexes")
    if args.previous < 1:
        parser.error("--previous must be at least 1, as the measured batch builds on a published generation")
    if not 0 <= args.withdraw < args.previous:
        parser.error("--withdraw must be 0 or more and fewer than --previous, so the measured batch keeps an earlier record")
    engines = {name: Path(path).resolve() for name, _, path in (value.partition("=") for value in args.engine)}
    # The engines mostly wait on model latency, so they run at once.
    with tempfile.TemporaryDirectory() as temporary, ThreadPoolExecutor() as pool:
        results = dict(zip(engines, pool.map(lambda item: measure(*item, Path(temporary), args), engines.items())))
    print(json.dumps({"settings": vars(args), "results": results}, ensure_ascii=False, indent=1))
    print(table(results), file=sys.stderr)


if __name__ == "__main__":
    main()
