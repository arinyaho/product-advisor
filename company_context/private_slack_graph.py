"""Private, fixed-model Slack graph index for an already authorized snapshot."""
import argparse
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from company_context import context

CONFIG = {
    "chat_url": "http://127.0.0.1:11434/v1",
    "embedding_url": "http://127.0.0.1:11434/v1",
    "chat_model": "qwen3.6-27b:latest",
    "embedding_model": "bge-m3:latest",
    "dimensions": 1024,
}


class LocalModels(context.Models):
    async def request(self, kind, endpoint, payload):
        if kind == "chat":
            payload = {**payload, "reasoning_effort": "none"}
        return await super().request(kind, endpoint, payload)


def permalink(url):
    if not isinstance(url, str):
        return False
    parsed = urlsplit(url)
    return bool(parsed.scheme == "https" and parsed.hostname and not parsed.username
                and not parsed.password and not parsed.port and not parsed.query and not parsed.fragment
                and (parsed.hostname == "slack.com" or parsed.hostname.endswith(".slack.com"))
                and re.fullmatch(r"/archives/[CG][A-Z0-9]+/p[0-9]+", parsed.path))


def snapshot(request):
    revision = request.get("revision")
    records = request.get("records")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("Invalid revision")
    if not isinstance(records, list) or not records:
        raise ValueError("Missing records")
    for row in records:
        if not isinstance(row, dict) or row.get("source_type") != "slack" or not permalink(row.get("url")):
            raise ValueError("Invalid Slack source")
    result = {"principal": "private-slack-owner", "records": records}
    context.Corpus(result)
    return result


async def build(root, request):
    source = snapshot(request)
    index = root / "index"
    if index.exists() or (root / "ready.json").exists():
        raise ValueError("Candidate already exists")
    try:
        await context.build(source, index, LocalModels(CONFIG.copy(), max_calls=100000, budget=100000, ingestion=True))
        corpus, rag = await context.open_index(index, LocalModels(CONFIG.copy()))
        try:
            nodes = await rag.chunk_entity_relation_graph.get_all_nodes()
            edges = await rag.chunk_entity_relation_graph.get_all_edges()
            counts = {"revision": request["revision"], "source_count": len(corpus.records),
                      "chunk_count": len(corpus.chunks), "node_count": len(nodes), "relation_count": len(edges)}
        finally:
            await context.close_engine(rag)
        path = root / "ready.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(counts, stream)
        return counts
    except BaseException:
        shutil.rmtree(index, ignore_errors=True)
        raise


def safe_results(result, corpus):
    allowed = {row["url"]: row["title"] for row in corpus.records.values() if permalink(row["url"])}
    graph = []
    for row in result.get("graph", [])[:20]:
        sources = [{"url": ref["url"], "title": allowed[ref["url"]]}
                   for ref in row.get("sources", []) if ref.get("url") in allowed][:10]
        if not sources or row.get("kind") not in ("entity", "relationship"):
            continue
        item = {"kind": row["kind"], "description": str(row.get("description", ""))[:4000], "sources": sources}
        if row["kind"] == "entity":
            item["name"] = str(row.get("name", ""))[:500]
        else:
            item["from"] = str(row.get("source", ""))[:500]
            item["to"] = str(row.get("target", ""))[:500]
        graph.append(item)
    results = [{"url": row["url"], "title": allowed[row["url"]], "text": row["text"][:4000]}
               for row in result.get("results", [])[:10] if row.get("url") in allowed and isinstance(row.get("text"), str)]
    return {"graph": graph, "results": results}


async def search(root, request):
    if not (root / "ready.json").is_file():
        raise ValueError("Candidate not ready")
    query = request.get("query")
    if not isinstance(query, str):
        raise ValueError("Invalid query")
    corpus, rag = await context.open_index(root / "index", LocalModels(CONFIG.copy()))
    try:
        result = await context.search(corpus, rag, query, "mix", 10)
        if result["retrieval"]["status"] != "ready":
            raise RuntimeError("Retrieval failed")
        return safe_results(result, corpus)
    finally:
        await context.close_engine(rag)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("command", choices=("build", "search"))
    args = parser.parse_args()
    root = Path(args.root)
    if not root.is_absolute() or root.is_symlink():
        raise ValueError("Invalid root")
    os.umask(0o077)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("Root must be private")
    request = json.load(sys.stdin)
    if not isinstance(request, dict):
        raise ValueError("Invalid request")
    return asyncio.run(build(root, request) if args.command == "build" else search(root, request))


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            output = main()
        print(json.dumps(output, ensure_ascii=False))
    except Exception:
        print(json.dumps({"error": "slack_graph_failed"}))
        sys.exit(1)
