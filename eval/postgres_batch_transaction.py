"""Does a LightRAG 1.5.7 insert on its PG storages become visible store by store, and does a pool of one held connection
in one transaction, each operation in a savepoint, make it all-or-nothing? A reader in another connection polls row
counts while the insert runs. Two runs terminate the held connection part-way: one with POSTGRES_CONNECTION_RETRIES=1, as
the engine's build runs, and one with LightRAG's default retries, whose pool reset opens a fresh pool that commits the
rest of the batch statement by statement.

    POSTGRES_HOST=… POSTGRES_PORT=… POSTGRES_USER=… POSTGRES_PASSWORD=… python eval/postgres_batch_transaction.py

Needs asyncpg and pgvector beside the engine's requirements; drops and creates database `proto`, so run it only against a throwaway server.
"""
from urllib.parse import quote
import asyncio, hashlib, json, os, sys, time
from contextlib import asynccontextmanager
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
# The pool hand-out during which the killed runs lose their connection, after the batch has written chunks and statuses.
KILL_AT = 8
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


class HeldPool:
    """A pool of one: every acquire hands out the batch's connection under a lock, inside a savepoint, and refuses once
    the connection is gone, so nothing LightRAG writes after that reaches the database outside the transaction."""

    def __init__(self, connection, kill_at=None):
        self.connection, self.lock, self.closed = connection, asyncio.Lock(), False
        self.acquired, self.kill_at = 0, kill_at

    @asynccontextmanager
    async def acquire(self):
        async with self.lock:
            if self.closed or gone(self.connection):
                raise RuntimeError("The batch connection is gone")
            self.acquired += 1
            if self.acquired == self.kill_at:
                # The server ends the connection while an operation holds it, so that operation's statement fails with a
                # connection error, the kind LightRAG retries.
                admin = await asyncpg.connect(dsn("proto"))
                await admin.execute("SELECT pg_terminate_backend($1)", self.connection.get_server_pid())
                await admin.close()
                await asyncio.sleep(0.1)
                yield self.connection
                return
            async with self.connection.transaction():
                yield self.connection

    async def close(self):
        self.closed = True


def gone(connection):
    """asyncpg detaches a pooled connection once the server ends it, and then refuses even this question."""
    try:
        return connection.is_closed()
    except asyncpg.InterfaceError:
        return True


async def run(workspace, mode):
    rag = LightRAG(working_dir=os.path.join(os.environ.get("TMPDIR", "/tmp"), f"postgres-transaction-{workspace}"), workspace=workspace,
                   kv_storage="PGKVStorage", vector_storage="PGVectorStorage", graph_storage="PGTableGraphStorage",
                   doc_status_storage="PGDocStatusStorage",
                   embedding_func=EmbeddingFunc(embedding_dim=DIM, max_token_size=8192, model_name="fake", func=embed),
                   llm_model_func=extract, llm_model_max_async=4, max_parallel_insert=4, enable_llm_cache=False)
    await rag.initialize_storages()
    db = rag.chunks_vdb.db
    tables = {"entities": rag.entities_vdb.table_name, "relations": rag.relationships_vdb.table_name}
    pooled, retries, held, tx = db.pool, db.connection_retry_attempts, None, None
    if mode != "native":
        held = await pooled.acquire()
        tx = held.transaction()
        await tx.start()
        db.pool = HeldPool(held, KILL_AT if mode.startswith("killed") else None)
        # What POSTGRES_CONNECTION_RETRIES=1 sets: tenacity stops after one attempt and never resets the pool.
        db.connection_retry_attempts = retries if mode == "killed-default-retries" else 1
    stop, seen = asyncio.Event(), set()
    watcher = asyncio.create_task(watch(workspace, tables, stop, seen))
    await asyncio.sleep(0.2)

    started, insert_error = time.perf_counter(), None
    try:
        await rag.ainsert(DOCS, ids=[f"doc-{workspace}-{i}" for i in range(len(DOCS))])
    except Exception as error:
        insert_error = type(error).__name__
    elapsed = time.perf_counter() - started
    later_write = None
    if mode.startswith("killed"):
        try:
            await rag.full_docs.upsert({f"probe-{workspace}": {"content": "written after the connection died"}})
            later_write = "accepted"
        except Exception as error:
            later_write = "refused: " + type(error).__name__
    # LightRAG's retry closes a pool it takes for broken and opens a fresh, autocommit one in its place.
    replaced = held is not None and not isinstance(db.pool, HeldPool)
    if mode == "commit":
        await tx.commit()
    elif mode == "rollback":
        await tx.rollback()
    if held:
        db.connection_retry_attempts = retries
        if isinstance(db.pool, HeldPool):
            db.pool = pooled
        else:
            await pooled.close()
        if not gone(held):
            await pooled.release(held)
    await asyncio.sleep(0.2)
    stop.set()
    await watcher
    await rag.finalize_storages()
    states = sorted(seen)
    result = {"mode": mode, "insert_s": round(elapsed, 2), "distinct_states_seen_by_reader": len(states),
              "states (chunks, processed docs, nodes, edges, entity vectors, relation vectors)": states}
    if mode.startswith("killed"):
        result.update(insert_error=insert_error, later_write=later_write, pool_replaced=replaced)
        final = await asyncpg.connect(dsn("proto"))
        result["rows_after"] = list(await final.fetchrow(COUNTS.format(**tables), workspace))
        result["probe_rows"] = await final.fetchval("SELECT count(*) FROM lightrag_doc_full WHERE workspace=$1", workspace)
        await final.close()
    print(json.dumps(result))


async def main():
    admin = await asyncpg.connect(dsn("postgres"))
    await admin.execute("DROP DATABASE IF EXISTS proto")
    await admin.execute("CREATE DATABASE proto")
    await admin.close()
    for mode in ("native", "commit", "rollback", "killed", "killed-default-retries"):
        workspace = "batch" + mode.replace("-", "")
        await run(workspace, mode)


asyncio.run(main())
