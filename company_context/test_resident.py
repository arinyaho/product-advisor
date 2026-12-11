"""A long-lived engine: one open generation answers many reads, and one build keeps its engine across batches."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from company_context import context
from company_context.context import Models, build, close_engine, open_index, search
from company_context.test_context import corpus, record
from company_context.test_native import SyntheticModels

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
