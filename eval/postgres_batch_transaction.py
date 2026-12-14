"""Does a LightRAG 1.5.7 insert on its PG storages become visible store by store, and does one held connection in one
transaction make it all-or-nothing? A reader in another connection polls row counts while the insert runs.

    POSTGRES_HOST=… POSTGRES_PORT=… POSTGRES_USER=… POSTGRES_PASSWORD=… python eval/postgres_batch_transaction.py

Needs asyncpg and pgvector beside the engine's requirements; drops and creates database `proto`, so run it only against a throwaway server.
"""
from urllib.parse import quote
import asyncio, hashlib, json, os, sys, time
os.environ.update(POSTGRES_DATABASE="proto", POSTGRES_VECTOR_INDEX_TYPE="HNSW_HALFVEC")
import asyncpg, numpy as np
from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc

def dsn(database):
    """The POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER and POSTGRES_PASSWORD that LightRAG reads, for a throwaway server."""
    env = os.environ
    user, password = (quote(env[key], safe="") for key in ("POSTGRES_USER", "POSTGRES_PASSWORD"))
    return f"postgresql://{user}:{password}@{env['POSTGRES_HOST']}:{env['POSTGRES_PORT']}/{database}"


DIM = 2560
DOCS = [f"Note {i}: Example Organization {i} evaluated Pilot {i} with Vendor {i % 2}." for i in range(4)]


async def embed(texts, **_):
    return np.stack([np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).standard_normal(DIM)
                     for t in texts]).astype(np.float32)


async def extract(prompt, *_, **__):
    await asyncio.sleep(0.3)
    n = next((c for c in "0123" if f"Pilot {c}" in prompt), "0")
    return (f"entity<|#|>Example Organization {n}<|#|>Organization<|#|>An organization evaluating a pilot.\n"
            f"entity<|#|>Pilot {n}<|#|>Event<|#|>A trial.\nentity<|#|>Vendor {int(n) % 2}<|#|>Organization<|#|>A vendor.\n"
            f"relation<|#|>Example Organization {n}<|#|>Pilot {n}<|#|>evaluation<|#|>The organization evaluated the pilot.\n"
            f"relation<|#|>Pilot {n}<|#|>Vendor {int(n) % 2}<|#|>supply<|#|>The vendor supplied the pilot.\n<|COMPLETE|>")


COUNTS = """SELECT (SELECT count(*) FROM lightrag_doc_chunks WHERE workspace=$1),
                   (SELECT count(*) FROM lightrag_doc_status WHERE workspace=$1 AND status='processed'),
                   (SELECT count(*) FROM lightrag_graph_nodes WHERE workspace=$1),
                   (SELECT count(*) FROM lightrag_graph_edges WHERE workspace=$1),
                   (SELECT count(*) FROM {entities} WHERE workspace=$1),
                   (SELECT count(*) FROM {relations} WHERE workspace=$1)"""


async def watch(workspace, tables, stop, seen):
    reader = await asyncpg.connect(dsn("proto"))
    sql = COUNTS.format(**tables)
    while not stop.is_set():
        try:
            seen.add(tuple(await reader.fetchrow(sql, workspace)))
        except asyncpg.UndefinedTableError:
            pass
        await asyncio.sleep(0.005)
    seen.add(tuple(await reader.fetchrow(sql, workspace)))
    await reader.close()


async def run(workspace, mode):
    rag = LightRAG(working_dir=os.path.join(os.environ.get("TMPDIR", "/tmp"), f"postgres-transaction-{workspace}"), workspace=workspace,
                   kv_storage="PGKVStorage", vector_storage="PGVectorStorage", graph_storage="PGTableGraphStorage",
                   doc_status_storage="PGDocStatusStorage",
                   embedding_func=EmbeddingFunc(embedding_dim=DIM, max_token_size=8192, model_name="fake", func=embed),
                   llm_model_func=extract, llm_model_max_async=4, max_parallel_insert=4, enable_llm_cache=False)
    await rag.initialize_storages()
    db = rag.chunks_vdb.db
    tables = {"entities": rag.entities_vdb.table_name, "relations": rag.relationships_vdb.table_name}
    held = tx = None
    if mode != "native":
        held = await db.pool.acquire()
        tx = held.transaction()
        await tx.start()
        lock = asyncio.Lock()

        async def pinned(operation, **_):
            async with lock:
                return await operation(held)
        db._run_with_retry = pinned
    stop, seen = asyncio.Event(), set()
    watcher = asyncio.create_task(watch(workspace, tables, stop, seen))
    await asyncio.sleep(0.2)
    started = time.perf_counter()
    await rag.ainsert(DOCS, ids=[f"doc-{workspace}-{i}" for i in range(len(DOCS))])
    elapsed = time.perf_counter() - started
    if mode == "commit":
        await tx.commit()
    elif mode == "rollback":
        await tx.rollback()
    if held:
        del db._run_with_retry
        await db.pool.release(held)
    await asyncio.sleep(0.2)
    stop.set()
    await watcher
    await rag.finalize_storages()
    states = sorted(seen)
    print(json.dumps({"mode": mode, "insert_s": round(elapsed, 2), "distinct_states_seen_by_reader": len(states),
                      "states (chunks, processed docs, nodes, edges, entity vectors, relation vectors)": states}))


async def main():
    admin = await asyncpg.connect(dsn("postgres"))
    await admin.execute("DROP DATABASE IF EXISTS proto")
    await admin.execute("CREATE DATABASE proto")
    await admin.close()
    for workspace, mode in (("native", "native"), ("pinnedcommit", "commit"), ("pinnedrollback", "rollback")):
        await run(workspace, mode)


asyncio.run(main())
