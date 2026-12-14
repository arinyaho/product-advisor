"""HNSW on halfvec(2560) in pgvector: index build and insert cost, recall against an exact float32 search, and search
filtered to one of two graphs sharing a table.

    POSTGRES_HOST=… POSTGRES_PORT=… POSTGRES_USER=… POSTGRES_PASSWORD=… python eval/postgres_hnsw.py N [SPREAD] [sweep]

Vectors are synthetic, around cluster centers in a 128-dimension latent space spread by SPREAD (default 0.6), or, with
BENCH_PARQUET naming a folder of the public `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M` parquet
files, real text embeddings. BENCH_HNSW sets `m,ef_construction` (default 16,64). `sweep` stops after the recall sweep.
The script drops and creates table `v` in database `postgres`, so run it only against a throwaway server.
"""
from urllib.parse import quote
import asyncio, json, os, sys, time
import asyncpg, numpy as np
from pgvector.asyncpg import register_vector
from pgvector import HalfVector

DIM, LATENT, CENTERS = 2560, 128, 2000
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
SPREAD = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
QUERIES, K = 200, 40
rng = np.random.default_rng(7)
basis = rng.standard_normal((LATENT, DIM)).astype(np.float32) / np.sqrt(LATENT)
centers = rng.standard_normal((CENTERS, LATENT)).astype(np.float32)


REAL = os.environ.get("BENCH_PARQUET")
M, EF_CONSTRUCTION = (int(v) for v in os.environ.get("BENCH_HNSW", "16,64").split(","))
if REAL:
    import glob
    import pyarrow.parquet as pq
    # Public 3,072-dimension text-embedding-3-large vectors, cut to 2,560 dimensions as that model allows, then normalized.
    REAL_ROWS = np.concatenate([np.array(pq.read_table(f, columns=["text-embedding-3-large-3072-embedding"]).column(0).to_pylist(),
                                         dtype=np.float32)[:, :DIM] for f in sorted(glob.glob(REAL + "/*.parquet"))])
    REAL_ROWS /= np.linalg.norm(REAL_ROWS, axis=1, keepdims=True)
    REAL_NEXT = [0]


def points(n):
    if REAL:
        start = REAL_NEXT[0]
        REAL_NEXT[0] += n
        return REAL_ROWS[start:start + n]
    z = centers[rng.integers(0, CENTERS, n)] + SPREAD * rng.standard_normal((n, LATENT)).astype(np.float32)
    x = z @ basis + 0.15 * rng.standard_normal((n, DIM)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def dsn(database):
    """The POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER and POSTGRES_PASSWORD that LightRAG reads, for a throwaway server."""
    env = os.environ
    user, password = (quote(env[key], safe="") for key in ("POSTGRES_USER", "POSTGRES_PASSWORD"))
    return f"postgresql://{user}:{password}@{env['POSTGRES_HOST']}:{env['POSTGRES_PORT']}/{database}"


async def load(db, ws, start, x):
    t = time.perf_counter()
    await db.copy_records_to_table("v", records=[(start + i, ws, HalfVector(row)) for i, row in enumerate(x)],
                                   columns=["id", "ws", "emb"])
    return time.perf_counter() - t


def exact(x, ids, q, k=K):
    s = q @ x.T
    return [set(ids[np.argsort(-row)[:k]]) for row in s]


async def search(db, q, ef, where="ws = 'a'", iterative="off", k=K):
    await db.execute(f"SET hnsw.ef_search = {ef}")
    await db.execute(f"SET hnsw.iterative_scan = {iterative}")
    found, t = [], time.perf_counter()
    for row in q:
        rows = await db.fetch(f"SELECT id FROM v WHERE {where} ORDER BY emb <=> $1 LIMIT {k}", HalfVector(row))
        found.append({r["id"] for r in rows})
    return found, (time.perf_counter() - t) / len(q) * 1000


def recall(found, truth):
    return sum(len(f & t) for f, t in zip(found, truth)) / sum(len(t) for t in truth)


async def main():
    out = {"n": N, "spread": None if REAL else SPREAD, "data": "public text-embedding-3-large" if REAL else "synthetic", "m": M, "ef_construction": EF_CONSTRUCTION}
    db = await asyncpg.connect(dsn("postgres"))
    await register_vector(db)
    await db.execute("DROP TABLE IF EXISTS v; CREATE TABLE v (id bigint PRIMARY KEY, ws text NOT NULL, emb halfvec(2560) NOT NULL)")
    x = points(N)
    ids = np.arange(N)
    out["load_s"] = await load(db, "a", 0, x)
    q = points(QUERIES)
    truth = exact(x, ids, q)
    truth10 = exact(x, ids, q, 10)
    await db.execute("SET max_parallel_maintenance_workers = 8; SET maintenance_work_mem = '8GB'")
    t = time.perf_counter()
    await db.execute(f"CREATE INDEX v_hnsw ON v USING hnsw (emb halfvec_cosine_ops) WITH (m = {M}, ef_construction = {EF_CONSTRUCTION})")
    out["build_s"] = time.perf_counter() - t
    out["table_mb"] = await db.fetchval("SELECT pg_table_size('v') / 1048576")
    out["index_mb"] = await db.fetchval("SELECT pg_relation_size('v_hnsw') / 1048576")
    await db.execute("SET enable_indexscan = off")
    found, ms = await search(db, q, 40)
    out["exact_halfvec"] = {"recall@40": recall(found, truth), "ms": ms}
    await db.execute("SET enable_indexscan = on")
    out["hnsw"] = {}
    for ef in (40, 64, 100, 200, 400):
        found, ms = await search(db, q, ef)
        found10, _ = await search(db, q, ef, k=10)
        out["hnsw"][ef] = {"recall@40": recall(found, truth), "recall@10": recall(found10, truth10), "ms": ms}
    if len(sys.argv) > 3:
        print(json.dumps(out, indent=1))
        return
    # Incremental inserts into the indexed table: one batch's new vectors.
    extra = points(10_000)
    out["insert_10k_s"] = await load(db, "a", N, extra)
    t = time.perf_counter()
    await db.execute(f"DELETE FROM v WHERE id >= {N}")
    out["delete_10k_s"] = time.perf_counter() - t
    t = time.perf_counter()
    await db.execute("VACUUM v")
    out["vacuum_after_delete_s"] = time.perf_counter() - t
    # A second graph or generation of the same size in the same table and index.
    out["load_b_s"] = await load(db, "b", 10 * N, points(N))
    out["filtered"] = {}
    for iterative in ("off", "strict_order", "relaxed_order"):
        for ef in (40, 200):
            found, ms = await search(db, q, ef, iterative=iterative)
            out["filtered"][f"{iterative}/ef{ef}"] = {"recall@40": recall(found, truth), "ms": ms,
                                                       "short_results": sum(len(f) < K for f in found)}
    print(json.dumps(out, indent=1))
    await db.close()


asyncio.run(main())
