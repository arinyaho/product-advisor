"""A long-lived engine: one open generation answers many reads, and one build keeps its engine across batches."""
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from company_context import context
from company_context.context import Models, build, close_engine, open_index, search
from company_context.test_context import corpus, record
from company_context.test_native import SyntheticModels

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
