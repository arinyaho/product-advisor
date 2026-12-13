"""Measure the engine's long-lived processes. `reads` measures the read process on a published generation: how long it
takes to open, its memory once open and at its peak, and how long warm search and answer requests take, and how long a
`projects` command takes in a new process.
`builds` builds the same records in batches twice, with one build-batch command per batch and with one build process, and
reports each batch's stages and, for the build process, its memory after the batch.

    PYTHONPATH=. python eval/resident.py reads --records 800 --out DIR
    PYTHONPATH=. python eval/resident.py reads --generation DIR/800/generation --settings DIR/settings
    PYTHONPATH=. python eval/resident.py builds --records 600 --out DIR

The first form builds a synthetic generation of `--records` records under DIR with stage_timing's records and fake model
server, at parallelism 16 (about 13 minutes for 800 records, 53 for 3,200), and writes synthetic claims; the second measures a generation built that way. stage_timing's fake model server answers every
model call, on the port the settings name. `builds` sends all `--records` in each request, as Bizmap does, so each batch
indexes the next records the engine plans for it, and deletes a generation once the next one is published.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_timing  # noqa: E402

ENGINE = Path(__file__).resolve().parent.parent / "company_context" / "private_slack_graph.py"


def memory(pid):
    """VmRSS and VmHWM, the resident set now and at its peak, in MiB."""
    fields = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
    return {key: round(int(fields[key].split()[0]) / 1024) for key in ("VmRSS", "VmHWM")}


def write_settings(path, port):
    path.mkdir(mode=0o700, parents=True)
    url = f"http://127.0.0.1:{port}/v1"
    with os.fdopen(os.open(path / "settings.json", os.O_WRONLY | os.O_CREAT, 0o600), "w") as stream:
        json.dump({"chat_url": url, "embedding_url": url, "chat_model": "synthetic-chat",
                   "embedding_model": "synthetic-embedding", "dimensions": 2560, "answer_model": "synthetic-answer"}, stream)


async def write_claims(root, settings):
    """Three claims for each of the first three Projects each source names, in the shape `projects` reads."""
    from company_context import context, private_slack_graph as graph, project_claims
    profile = graph.configured_profile(str(settings), graph.SEARCH_ROLES)
    models = graph.ConfiguredModels(graph.frozen_model(root, json.loads((root / "ready.json").read_text()), profile))
    corpus, rag = await context.open_index(root / "index", models)
    try:
        named = await project_claims.project_names(corpus, rag, await rag.chunk_entity_relation_graph.get_all_nodes())
        stage, sources = project_claims.stage(models.config), {}
        for source, names in named.items():
            claims = []
            for name in names[:3]:
                chunk = next((key for key in corpus.source_chunks[source] if name in corpus.chunks[key]["text"]),
                             corpus.source_chunks[source][0])
                quote = next((line for line in corpus.chunks[chunk]["text"].split("\n") if name in line), "")[:200]
                base = {"source_id": source, "chunk_id": chunk, "project": name, "quote": quote, "unit_quote": None}
                claims += [{**base, "attribute": "client", "value": "가상기관" + name[-3:]},
                           {**base, "attribute": "participant_org", "value": {"name": "예시기관" + name[-3:], "role": "주관"}},
                           {**base, "attribute": "total_budget", "value": 1_000_000 * (int(name[-3:]) + 1)}]
            sources[source] = {"stage": stage, "read": "x" * 64, "documents": [], "names": names, "status": "read", "claims": claims}
        graph.private_textbooks.write(root / graph.CLAIMS, {"stage": stage, "sources": sources, "failures": {}})
        await graph.write_project_evidence(root, corpus, rag)
    finally:
        await context.close_engine(rag)


def build(out, records, parallelism, port):
    settings, root = out / "settings", out / str(records) / "generation"
    write_settings(settings, port)
    root.mkdir(mode=0o700, parents=True)
    process = subprocess.run([sys.executable, str(ENGINE), "--root", str(root), "--model-settings-root", str(settings),
                              "--parallelism", str(parallelism), "build"],
                             input=json.dumps({"revision": "a" * 64, "records": stage_timing.records(1, records)}),
                             capture_output=True, text=True)
    if process.returncode:
        raise SystemExit(f"The build failed: {process.stdout}")
    asyncio.run(write_claims(root, settings))
    return root, settings


def timed(process, request):
    started = time.perf_counter()
    process.stdin.write(json.dumps(request) + "\n")
    process.stdin.flush()
    reply = json.loads(process.stdout.readline())
    if "error" in reply:
        raise SystemExit(f"{request['command']} failed: {reply}")
    return time.perf_counter() - started


def summary(seconds):
    seconds = sorted(seconds)
    return {"median": round(statistics.median(seconds), 3), "max": round(seconds[-1], 3), "n": len(seconds)}


def projects(root, settings):
    """Seconds a `projects` command takes in a new process, as Bizmap runs it."""
    started = time.perf_counter()
    process = subprocess.run([sys.executable, str(ENGINE), "--root", str(root), "--model-settings-root", str(settings), "projects"],
                             input="{}", capture_output=True, text=True)
    if process.returncode or "error" in json.loads(process.stdout):
        raise SystemExit(f"projects failed: {process.stdout[:500]}")
    return time.perf_counter() - started


def reads(root, settings, repeat):
    ready = json.loads((root / "ready.json").read_text())
    started = time.perf_counter()
    process = subprocess.Popen([sys.executable, str(ENGINE), "--root", str(root), "--model-settings-root", str(settings), "serve"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        if json.loads(process.stdout.readline()) != {"ready": True}:
            raise SystemExit("The read process did not open the generation")
        opened, held = time.perf_counter() - started, memory(process.pid)
        query = f"{stage_timing.name(1, 7919)} 일정과 범위 검토"
        result = {"records": ready["source_count"], "chunks": ready["chunk_count"], "nodes": ready["node_count"],
                  "relations": ready["relation_count"], "open_seconds": round(opened, 1), "rss_mib": held["VmRSS"],
                  "peak_mib": held["VmHWM"], "projects_seconds": summary([projects(root, settings) for _ in range(repeat)])}
        for name, request in (("search", {"command": "search", "query": query}), ("answer", {"command": "answer", "query": query})):
            result[name + "_seconds"] = summary([timed(process, request) for _ in range(repeat)])
        result["rss_mib_after_reads"] = memory(process.pid)["VmRSS"]
        return result
    finally:
        process.stdin.close()
        process.wait()


def build_batches(folder, settings, records, parallelism, kept):
    """Build `records` batch by batch through one build process if `kept`, else one build-batch command per batch."""
    folder.mkdir(mode=0o700, parents=True)
    command = [sys.executable, str(ENGINE), "--model-settings-root", str(settings), "--parallelism", str(parallelism)]
    process = previous = None
    if kept:
        process = subprocess.Popen(command + ["--root", str(folder), "build-serve"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        if json.loads(process.stdout.readline()) != {"ready": True}:
            raise SystemExit("The build process did not start")
    rows = []
    try:
        while True:
            root = folder / f"generation-{len(rows) + 1}"
            request = {"revision": "a" * 64, "build": "resident", "read_claims": False, "records": records,
                       **({"previous": str(previous)} if previous else {})}
            started = time.perf_counter()
            if kept:
                process.stdin.write(json.dumps({**request, "root": str(root)}) + "\n")
                process.stdin.flush()
                reply = json.loads(process.stdout.readline())
            else:
                root.mkdir(mode=0o700)
                reply = json.loads(subprocess.run(command + ["--root", str(root), "build-batch"], input=json.dumps(request),
                                                  capture_output=True, text=True).stdout)
            if "error" in reply:
                raise SystemExit(f"Batch {len(rows) + 1} failed: {reply}")
            row = {"batch": len(rows) + 1, "records": reply["source_count"], "chunks": reply["chunk_count"],
                   "seconds": round(time.perf_counter() - started, 1),
                   "generation_mib": round(sum(path.stat().st_size for path in root.rglob("*") if path.is_file()) / 2 ** 20)}
            row.update({stage: reply["stages"].get(stage, {}).get("wall_seconds", 0) for stage in (
                "open_storages", "previous_generation", "indexing", "storage_flush", "close_engine")})
            if kept:
                row.update(memory(process.pid))
            rows.append(row)
            print(json.dumps({"kept": kept, **row}), file=sys.stderr)
            if previous:
                shutil.rmtree(previous)
            previous = root
            if not reply["remaining"]:
                return rows
    finally:
        if process:
            process.stdin.close()
            process.wait()


def builds(out, records, parallelism):
    def measure(kept):
        server, port = stage_timing.start_server(2560)
        try:
            folder = out / ("build-process" if kept else "build-batch")
            write_settings(folder / "settings", port)
            return build_batches(folder / "graph", folder / "settings", stage_timing.records(1, records), parallelism, kept)
        finally:
            server.terminate()

    # Each run has its own fake model server and mostly waits on it, so the two run at once.
    with ThreadPoolExecutor() as pool:
        process, commands = pool.map(measure, (True, False))
    return {"records": records, "parallelism": parallelism, "build_process": process, "build_batch_commands": commands}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("reads", "builds"))
    parser.add_argument("--records", type=int, help="reads: build a generation of this many records first; builds: build this many")
    parser.add_argument("--out", type=Path, help="where --records builds and the settings go")
    parser.add_argument("--generation", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--parallelism", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if args.mode == "builds":
        if not (args.records and args.out):
            parser.error("builds needs --records and --out")
        print(json.dumps(builds(args.out.resolve(), args.records, args.parallelism)))
        return
    if (args.records is None) == (args.generation is None) or (args.records and not args.out) or (args.generation and not args.settings):
        parser.error("give --records with --out, or --generation with --settings")
    port = None
    if args.generation:
        port = urlsplit(json.loads((args.settings / "settings.json").read_text())["chat_url"]).port
    server, port = stage_timing.start_server(2560, port)
    try:
        root, settings = (args.generation, args.settings) if args.generation else build(args.out, args.records, args.parallelism, port)
        print(json.dumps(reads(root.resolve(), settings.resolve(), args.repeat)))
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
