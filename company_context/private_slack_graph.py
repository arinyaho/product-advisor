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
from uuid import uuid4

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
    failure_code = None

    async def request(self, kind, endpoint, payload):
        if kind == "chat":
            payload = {**payload, "reasoning_effort": "none"}
        return await super().request(kind, endpoint, payload)

    def record_receipt(self, receipt):
        super().record_receipt(receipt)
        if receipt["status"] == "completed" or self.failure_code:
            return
        status, error = receipt.get("http_status"), receipt.get("error_type")
        if error in ("ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout"):
            self.failure_code = "local_model_timeout"
        elif status == 429:
            self.failure_code = "local_model_rate_limit"
        elif type(status) is int and status >= 400:
            self.failure_code = "local_model_http_error"
        elif receipt.get("endpoint") == "/embeddings":
            self.failure_code = "local_embedding_failed"
        else:
            self.failure_code = "local_extraction_failed"


class BuildFailure(RuntimeError):
    def __init__(self, code, index):
        super().__init__(code)
        self.result = {"error": code}
        try:
            progress = json.loads((index / "progress.json").read_text())
            processed, total = progress["completed_sources"], progress["total_sources"]
            if type(processed) is int and type(total) is int and 0 <= processed <= total:
                self.result.update(processed_count=processed, total_count=total)
        except (OSError, ValueError, KeyError, TypeError):
            pass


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
    return await build_generation(root, request["revision"], source)


def previous_index(root, value):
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
        if ready.get("snapshot") != context.digest(prior) or prior.get("principal") != "private-slack-owner":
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


async def build_batch(root, request):
    source = snapshot(request)
    previous = None
    if "previous" in request:
        previous, prior = previous_index(root, request["previous"])
        old_records = {row["source_id"]: row for row in prior["records"]}
        stable = []
        for row in source["records"]:
            old = old_records.get(row["source_id"])
            # A new capture timestamp alone should not invalidate an existing document.
            stable.append(old if old and old == {**row, "collected_at": old["collected_at"]} else row)
        source["records"] = stable
    return await build_generation(root, request["revision"], source, previous=previous)


async def build_generation(root, revision, source, *, previous=None):
    index = root / "index"
    if index.exists() or (root / "ready.json").exists():
        raise ValueError("Candidate already exists")
    temporary = root / (".ready-" + uuid4().hex)
    models = LocalModels(CONFIG.copy(), max_calls=100000, budget=100000, ingestion=True)
    try:
        await context.build(source, index, models, previous=previous)
        corpus, rag = await context.open_index(index, LocalModels(CONFIG.copy()))
        try:
            nodes = await rag.chunk_entity_relation_graph.get_all_nodes()
            edges = await rag.chunk_entity_relation_graph.get_all_edges()
            counts = {"revision": revision, "source_count": len(corpus.records),
                      "chunk_count": len(corpus.chunks), "node_count": len(nodes), "relation_count": len(edges)}
        finally:
            await context.close_engine(rag)
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(counts, stream)
        temporary.replace(root / "ready.json")
        return counts
    except Exception:
        failure = BuildFailure(models.failure_code or "graph_index_failed", index)
        shutil.rmtree(index, ignore_errors=True)
        raise failure from None
    except BaseException:
        shutil.rmtree(index, ignore_errors=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("command", choices=("build", "build-batch", "search"))
    return parser.parse_args()


def main(args=None):
    args = args or parse_args()
    operations = {"build": build, "build-batch": build_batch, "search": search}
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
    return asyncio.run(operations[args.command](root, request))


if __name__ == "__main__":
    args = parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            output = main(args)
        print(json.dumps(output, ensure_ascii=False))
    except BuildFailure as failure:
        print(json.dumps(failure.result))
        sys.exit(1)
    except Exception:
        print(json.dumps({"error": "slack_graph_failed"}))
        sys.exit(1)
