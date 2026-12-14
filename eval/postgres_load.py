"""Can a file generation (JSON KV, NanoVectorDB, NetworkX) be loaded into LightRAG 1.5.7's PG storages with its stored
vectors, so no model is called, and does the loaded graph answer queries as the file one does?

    POSTGRES_HOST=… POSTGRES_PORT=… POSTGRES_USER=… POSTGRES_PASSWORD=… python eval/postgres_load.py

Needs asyncpg and pgvector beside the engine's requirements; drops and creates database `loaded`, so run it only against a throwaway server.
"""
from urllib.parse import quote
import asyncio, datetime, hashlib, json, os, shutil, sys, time
os.environ.update(POSTGRES_DATABASE="loaded", POSTGRES_VECTOR_INDEX_TYPE="HNSW_HALFVEC")
import asyncpg, numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.kg.postgres_impl import _PendingPGVectorDoc
from lightrag.utils import EmbeddingFunc

def dsn(database):
    """The POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER and POSTGRES_PASSWORD that LightRAG reads, for a throwaway server."""
    env = os.environ
    user, password = (quote(env[key], safe="") for key in ("POSTGRES_USER", "POSTGRES_PASSWORD"))
    return f"postgresql://{user}:{password}@{env['POSTGRES_HOST']}:{env['POSTGRES_PORT']}/{database}"


DIM, WORK = 2560, os.path.join(os.environ.get("TMPDIR", "/tmp"), "postgres-load-work")
calls = {"embed": 0, "llm": 0}
WORDS = {}


def word(w):
    if w not in WORDS:
        WORDS[w] = np.random.default_rng(int(hashlib.sha256(w.encode()).hexdigest()[:8], 16)).standard_normal(DIM)
    return WORDS[w]


async def embed(texts, **_):
    calls["embed"] += len(texts)
    return np.stack([sum(word(w) for w in t.lower().split()) for t in texts]).astype(np.float32)


async def extract(prompt, *_, **__):
    calls["llm"] += 1
    n = next((str(i) for i in range(19, -1, -1) if f"Pilot {i}." in prompt), None)
    if n is None:
        return "A merged description."
    v = int(n) % 3
    return (f"entity<|#|>Organization {n}<|#|>Organization<|#|>Organization {n} evaluates pilot {n}.\n"
            f"entity<|#|>Pilot {n}<|#|>Event<|#|>Pilot {n} is a trial with vendor {v}.\n"
            f"entity<|#|>Vendor {v}<|#|>Organization<|#|>Vendor {v} supplies pilots.\n"
            f"relation<|#|>Organization {n}<|#|>Pilot {n}<|#|>evaluation<|#|>Organization {n} evaluated pilot {n}.\n"
            f"relation<|#|>Pilot {n}<|#|>Vendor {v}<|#|>supply<|#|>Vendor {v} supplied pilot {n}.\n<|COMPLETE|>")


def engine(**storages):
    return LightRAG(working_dir=WORK, workspace=storages.pop("workspace"), **storages,
                    embedding_func=EmbeddingFunc(embedding_dim=DIM, max_token_size=8192, model_name="fake", func=embed),
                    llm_model_func=extract, llm_model_max_async=4, max_parallel_insert=4, enable_llm_cache=False)


async def answers(rag, queries):
    out = []
    for q in queries:
        data = (await rag.aquery_data(q, param=QueryParam(mode="mix", top_k=10, chunk_top_k=5, enable_rerank=False,
                                                          ll_keywords=[q], hl_keywords=[q])))["data"]
        # In rank order: the same records in another order would rank passages differently.
        out.append({"entities": [r["entity_name"] for r in data.get("entities", [])],
                    "relations": [(r["src_id"], r["tgt_id"]) for r in data.get("relationships", [])],
                    "chunks": [r["content"] for r in data.get("chunks", [])]})
    return out


async def main():
    shutil.rmtree(WORK, ignore_errors=True)
    admin = await asyncpg.connect(dsn("postgres"))
    await admin.execute("DROP DATABASE IF EXISTS loaded")
    await admin.execute("CREATE DATABASE loaded")
    await admin.close()
    files = engine(workspace="filegen")
    await files.initialize_storages()
    await files.ainsert([f"Note {i}: Organization {i} evaluated Pilot {i}. Vendor {i % 3} supplied it." for i in range(20)],
                        ids=[f"doc-{i}" for i in range(20)])
    queries = ["organization 3 pilot 3", "vendor 1 supplied", "pilot 7 trial", "organization evaluated pilot 12"]
    expected = await answers(files, queries)
    built = dict(calls)
    pg = engine(workspace="pggen", kv_storage="PGKVStorage", vector_storage="PGVectorStorage",
                graph_storage="PGTableGraphStorage", doc_status_storage="PGDocStatusStorage")
    await pg.initialize_storages()
    started = time.perf_counter()
    for name in ("full_docs", "text_chunks", "full_entities", "full_relations", "entity_chunks", "relation_chunks"):
        await getattr(pg, name).upsert(dict(getattr(files, name)._data))
    await pg.doc_status.upsert(dict(files.doc_status._data))
    graph = files.chunk_entity_relation_graph
    await pg.chunk_entity_relation_graph.upsert_nodes_batch([(n["id"], {k: v for k, v in n.items() if k != "id"})
                                                             for n in await graph.get_all_nodes()])
    await pg.chunk_entity_relation_graph.upsert_edges_batch([(e["source"], e["target"], {k: v for k, v in e.items() if k not in ("source", "target")})
                                                             for e in await graph.get_all_edges()])
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    for name in ("chunks_vdb", "entities_vdb", "relationships_vdb"):
        stored = getattr(files, name)._client._NanoVectorDB__storage
        target = getattr(pg, name)
        for row, vector in zip(stored["data"], stored["matrix"]):
            item = {k: v for k, v in row.items() if k not in ("__vector__", "vector")}
            if name == "chunks_vdb":
                # NanoVectorDB keeps a chunk's text and document only; PG's chunk table also wants its order and tokens.
                chunk = files.text_chunks._data[row["__id__"]]
                item.update(tokens=chunk["tokens"], chunk_order_index=chunk["chunk_order_index"])
            target._pending_vector_docs[row["__id__"]] = _PendingPGVectorDoc(item=item, created_at=now, vector=vector)
        await target._flush_pending_vector_ops()
    loaded_s = time.perf_counter() - started
    before = dict(calls)
    got = await answers(pg, queries)
    print(json.dumps({"build_calls": built, "model_calls_during_load": {k: before[k] - built[k] - 0 for k in calls},
                      "load_s": round(loaded_s, 2), "same_records": {kind: sum(sorted(map(str, a[kind])) == sorted(map(str, b[kind])) for a, b in zip(expected, got))
                                       for kind in expected[0]},
                      "same_rank_order": {kind: sum(a[kind] == b[kind] for a, b in zip(expected, got)) for kind in expected[0]},
                      "queries": len(queries),
                      "rows": {store: {"files": len(await getattr(files.chunk_entity_relation_graph, f"get_all_{store}")()),
                                       "postgres": len(await getattr(pg.chunk_entity_relation_graph, f"get_all_{store}")())}
                               for store in ("nodes", "edges")},
                      "file_hits": [sum(map(len, a.values())) for a in expected], "pg_hits": [sum(map(len, a.values())) for a in got]}))
    await files.finalize_storages()
    await pg.finalize_storages()


asyncio.run(main())
