# Graph storage on Postgres

## Summary

Bizmap graphs (each workspace's unified graph and each audience's knowledge base graph) keep their vectors, knowledge graph and key-value stores in Postgres with pgvector, through LightRAG 1.5.7's `PGVectorStorage` (`HNSW_HALFVEC`), `PGTableGraphStorage`, `PGKVStorage` and `PGDocStatusStorage`. Private textbooks stay on files. The decisions, each argued in its section:

| Question | Decision |
|---|---|
| Generation model | One Postgres database per graph holding one live LightRAG workspace. A build batch runs in one transaction on one connection, publication commits it, a failed or discarded batch rolls it back. A `generation` row written in the same transaction names the published generation folder. Every read runs in one `REPEATABLE READ` snapshot and opens the folder that snapshot names. |
| Files | The generation folder keeps `snapshot.json`, the keyword index (which gains the corpus lookups reads need), `claims.json`, the projects file, `model-config.json` and `ready.json`; it holds no LightRAG store. `extraction-responses.json` and `claim-responses.json` stay beside the folders. |
| Moving production | Load each published generation's stores into Postgres once, with their stored vectors, so the move calls no model; a rebuild from the response store re-embeds every chunk, entity and relation and re-summarizes merged descriptions. |
| HNSW | `m = 16`, `ef_construction = 64` (LightRAG's defaults), `hnsw.ef_search = 200`, `hnsw.iterative_scan = strict_order`: recall@40 0.98 against exact search on public text embeddings. Keep 2,560-dimension `halfvec`, which loses no recall. |
| Read latency | Engine time of a search, model round trip excluded, under 1 s in a warm process and under 2.5 s in a new one, flat in graph size. |
| Operations | A `postgres` service on Bizmap's internal compose network, the password in an owner-only file, a nightly `pg_dump` per graph database with its generation folder, a database dropped with its graph. |
| Delivery | First the engine on Postgres with the batch transaction and corpus lookups, then Bizmap's service, publication step and move, then the removal of what files needed. |

Measurements below ran on an Intel Xeon Gold 6248 (2 sockets, 80 threads, 1 TB RAM, shared with other work), Linux 6.8, Postgres 17.11 with pgvector 1.0.0 from the PGDG packages on the official `postgres:17` image, asyncpg 0.32, Python 3.12. Scripts and raw outputs are listed under [Evidence](#evidence).

## Scale

Production holds 18,602 published records of 57,910 sources; its generation is 29 GB (vector stores 25.8 GB). The synthetic generation of #50 at production ratios has, per record, 5.2 chunks, 24 entities and 39 relations, and its vector store sizes scale with production's by the record ratio, so the full corpus of about 58,000 records holds about 300,000 chunks, 1.25 million entities and 2.26 million relations: about 3.8 million vectors (inferred). A batch of 100 records writes about 6,800 vectors: its new chunks and every entity and relation it creates or merges, since a merge re-embeds the description (inferred from the same ratios).

## Generation model

A published generation must never change under a running read, and a batch must publish whole or not at all (#50 criterion 4). LightRAG's PG storages do not give that on their own: each store commits on its own, the vector stores in sub-batches of their flush, the graph store per call, so a reader polling another connection during an insert sees partial states. `eval/postgres_batch_transaction.py` measured it on LightRAG 1.5.7: inserting four documents, the reader saw 15 and 16 distinct states in two runs between empty and complete, among them chunks without graph, nodes without edges, and the whole graph with its vectors before any document was marked processed.

Three models were compared:

| | Workspace per generation, copied | One workspace per graph, readers filter on a version | One live workspace, one transaction per batch |
|---|---|---|---|
| Reader during a batch | The published workspace, untouched | Rows of the published version, if every row carried its version range | The last committed state, through MVCC |
| Failed or stopped batch | Drop the candidate workspace's rows | Delete the rows the batch versioned | Roll back; a lost connection rolls back by itself |
| Exclude and withdrawal | Unchanged; withdrawal deletes in the copy | Withdrawal ends version ranges | Unchanged; withdrawal deletes inside the transaction |
| HNSW | One index over every generation in the table; the workspace filter drops candidates, see [HNSW](#hnsw) | One index over every version | One index over the live rows; deletes and updates leave dead entries that `VACUUM` repairs |
| Cost per batch at 58,000 records | Copy and index about 3.8 million vectors: about 5 hours of index inserts at the measured 220–240 rows a second, or about 3 hours to build the index again after a bulk copy (inferred from the 100,000-row measurements below) | Only the batch's rows, but every LightRAG SQL template forked to write and filter version ranges, since its upserts overwrite rows in place | The batch's 6,800 vectors: under a minute of index inserts at 100,000 rows and a few minutes at most at 3.8 million, where the file stores spend 8–10 minutes in `open_storages` and `storage_flush`, embedding calls included, which stay (inferred) |

The copy defeats the purpose, and versioned rows mean maintaining a fork of LightRAG's storage SQL. The live workspace costs only the batch and needs one change in the engine: every PG operation of a build goes through `PostgreSQLDB._run_with_retry`, the single place LightRAG 1.5.7 acquires a pooled connection, so the build replaces it with a function that runs the operation on one held connection inside one open transaction, under a lock, since one connection runs one statement at a time. LightRAG's own `connection.transaction()` blocks then become savepoints. The same script with that change: the reader saw exactly two states, empty and complete, and after a rollback it saw nothing and no row of the workspace remained. Serializing database calls costs little next to model calls: the same insert took 0.78 s held against 0.95 s pooled.

**Publication.** Bizmap validates a batch after the engine builds it and may discard it (`publish_batch`). The engine therefore keeps the batch's transaction open after it replies: `build-serve` takes a `publish` or `discard` line for the candidate it built, and commits or rolls back. Bizmap sends `publish` under its publication lock, then saves the new generation as published. A Bizmap or engine process that dies in between closes the connection and Postgres rolls the batch back, as it does for a discarded candidate. The transaction writes the graph's `generation` row (generation folder name, snapshot digest, profile ID, counts), so the commit and the marker are one act. The writer holds the transaction idle while it waits for models, so the server keeps `idle_in_transaction_session_timeout` at 0 for the engine's role. One batch per graph builds at a time, as Bizmap's build queue ensures; the build takes `SELECT … FOR UPDATE` on the `generation` row first, so a second writer waits instead of interleaving.

**Reads.** A read opens one `REPEATABLE READ READ ONLY` transaction, reads the `generation` row, and opens the folder it names for the keyword index, corpus lookups and claims; every LightRAG query of that read runs in the same snapshot through the same held connection, bound to the request by a context variable as `MODELS` binds its models, so concurrent requests in one `serve` process each hold their own. A read therefore sees one generation whole, whatever commits meanwhile. A folder retired between the snapshot and the open makes the read start again once with a new snapshot. A long transaction keeps `VACUUM` from removing what the batch replaced until it ends; one batch's churn is small next to the table.

**Retirement.** A generation is a committed state, not rows of its own, so retiring it removes its folder and nothing in Postgres; MVCC frees replaced rows on `VACUUM`. Deleting a graph drops its database, which leaves no row of it (#50 criterion 4). The `generation` row's history gives no way back to an earlier state; Bizmap keeps no earlier generation either, and retires one once no read holds it.

**One database per graph.** LightRAG names its tables after the embedding model, so every graph with the same model shares one table and one HNSW index, and a graph's vector search filters by workspace on an index full of other graphs' rows, which costs recall (see [HNSW](#hnsw)). A Postgres schema per graph does not isolate the indexes either: LightRAG checks for an existing vector index in `pg_indexes` by index and table name without the schema, so the second schema would get no vector index. A database per graph gives each graph its own tables and indexes; LightRAG's client pool is one per process and an engine process serves one graph, so the engine sets the database before it constructs LightRAG.

## What stays on disk

| Item | Where | Engine paths that change |
|---|---|---|
| LightRAG stores | Postgres | `engine()` takes the four PG storages for Bizmap graphs; textbooks keep the file storages |
| `snapshot.json` | Generation folder | Unchanged: the next batch plans from the previous generation's records |
| Keyword index | Generation folder | Also holds, per chunk, its native ID, content digest, source and position, per source its document ID, link, title and approval fields, and the people directory, so reads resolve hits without building `Corpus`; `keywords.check` at open goes, the build checks it |
| `claims.json`, projects file | Generation folder | Unchanged; the projects file of the parallel work reads no LightRAG store |
| `ready.json`, `model-config.json` | Generation folder | `ready.json` loses `workspace`; the `generation` row carries what reads need |
| `extraction-responses.json`, `claim-responses.json` | Beside the folders | `save_responses` reads the cache and chunk rows from Postgres instead of JSON files |
| LLM response cache | Postgres, the graph's own database | Reads never query it (#50 criterion 5); a batch prunes it as before |

| Engine path | Becomes |
|---|---|
| `shutil.copytree` of the previous generation, `retarget`, `STORE_FILES`, `written_once` | Gone: the batch writes the live workspace inside its transaction, and a failed batch rolls back instead of dropping buffers |
| `KeptEngine` holding the stores between batches | Holds the connection pool only; nothing to reload after a rollback beyond clearing the vector stores' pending buffers |
| `open_storages`, `storage_flush` stages | Connecting, and embedding plus writing the batch's own rows |
| `seed_responses`, `point_seeded`, `drop_prompts`, the cache pruning in `building` | SQL on `LIGHTRAG_LLM_CACHE`: inserts keep the stored `create_time`, which LightRAG's upsert would restamp, and `original_prompt` is written empty, since PG upserts require the field |
| `verify_chunks` (`get_all_nodes`, `get_all_edges`, per-document `doc_status` reads) | One SQL check at build over the batch's documents and every graph row whose `source_id` names a chunk outside the corpus; none at read |
| `build_generation` counts and `project_claims` node lists | `count(*)`, and a query for Project-typed nodes instead of every node |
| `open_index`, `try_initialize_namespace` | A connection and a snapshot; no store loads |
| `validate_checkpoint`, `resume` | Gone: a batch is one transaction, so there is no half-written checkpoint to resume |
| `rename_stored`, `rename_ranged_documents` | Gone once production has run them before the move, as their docstrings plan |

## Moving production

#50 asks whether a rebuild can reuse the stored responses so it costs no model call. It cannot: `extraction-responses.json` holds only chunk-linked extraction rows, so a rebuild sends no extraction call but still embeds every chunk, entity and relation, about 1.2 million texts at 18,602 records, and calls the chat model for every description summary a merge needs.

Loading the published generation's stores into Postgres calls no model. `eval/postgres_load.py` builds a small file generation, then writes each JSON store through the PG store's `upsert`, the graph through `upsert_nodes_batch` and `upsert_edges_batch`, and each NanoVectorDB row with its stored vector as a pending vector the flush writes without embedding: the load made no embedding and no chat call (the build before it made 132 and 40), and four mixed queries returned the same entities, relations and chunks from Postgres as from the files. The load is a one-time engine command that Bizmap's `upgrade_data.py` runs per published graph while services stop, like `rename-ranged-documents`, and that goes once production has run it. It skips the LLM response cache. At 18,602 records it opens the generation as a reader does (about 9 minutes, 13–15 GB), writes about 1.2 million vectors and builds the HNSW indexes after the rows: about an hour and a half, mostly the open and the index builds (inferred: a bulk copy wrote 100,000 public text embeddings in 6.3 s and their index built in 236 s with 8 parallel workers). Disk grows by the Postgres copy, about 20 GB (inferred from the per-vector sizes below), until the file generation is removed.

The full corpus is then built in batches on Postgres from the start.

## HNSW

`eval/postgres_hnsw.py` loads 100,000 vectors into a `halfvec(2560)` column, builds the index with 8 parallel workers, and compares the index's top results for 200 held-out queries with an exact float32 search in numpy. Production vectors stay on the production host, so the vectors are public 3,072-dimension text-embedding-3-large embeddings of DBpedia entities cut to 2,560 dimensions (a model trained to allow the cut) and renormalized, and two synthetic sets: points around cluster centers in a 128-dimension latent space, tight and nearly unclustered.

| Vectors | `m`, `ef_construction` | Build s | recall@40 (and @10) at `ef_search` 40 / 100 / 200 / 400 | ms per query at 200 |
|---|---|---|---|---|
| Public text-embedding-3-large | 16, 64 | 236 | 0.900 (0.945) / 0.964 (0.981) / 0.984 (0.993) / 0.993 (0.997) | 7.8 |
| Public text-embedding-3-large | 32, 128 | 649 | 0.959 (0.974) / 0.990 (0.993) / 0.997 (0.998) / 0.998 (0.999) | 12.2 |
| Synthetic, clustered | 16, 64 | 189 | 0.999 / 1.000 / 1.000 / 1.000 | 6.2 |
| Synthetic, nearly unclustered | 16, 64 | 400 | 0.274 / 0.437 / 0.586 / 0.757 | 12.8 |

The synthetic sets bound the range and say nothing about production; the public text embeddings are the evidence. With `m = 16`, `ef_construction = 64` and `hnsw.ef_search = 200`, the index returns 98% of the exact top 40 and 99% of the exact top 10 in 8 ms at 100,000 vectors. `m = 32` reaches the same recall at `ef_search` 100 in the same time, but builds 2.7 times slower, and every batch and the move pay that on each insert, while `ef_search` can be raised at any time without a rebuild (0.993 at 400 in 15 ms). The design takes `m = 16`, `ef_construction = 64`, `ef_search = 200`, and states #50 criterion 2 as recall@40 of at least 0.97 against an exact search on a sample of production vectors; a sample that falls short raises `ef_search` first.

`halfvec` costs no measurable recall: an exact search over the `halfvec` column finds all of the float32 top 40 on the public vectors and 99.96% on the hardest synthetic set. It halves storage against `vector`, and pgvector indexes `vector` only up to 2,000 dimensions, so keeping 2,560 dimensions means `halfvec`. Dropping dimensions would change the embedding model, which the ZDR requirement fixes, and re-embed every graph; the storage it would save does not justify that at 1 TB of RAM.

LightRAG sets `ef_construction` from `POSTGRES_HNSW_EF` and never sets `hnsw.ef_search`, which stays at 40. Its vector query asks for `top_k` 40 rows, and `exclude` asks for more (`vector_context`, `UncitedStore`), so `ef_search` is raised to 200 through the connection's server settings. pgvector 1.0.0 defaults `hnsw.iterative_scan` to `strict_order`, which keeps scanning while the workspace or the cosine threshold in LightRAG's `WHERE` drops candidates, up to `hnsw.max_scan_tuples`.

Filtered search, with a second graph of the same size in the same table and index:

| `hnsw.iterative_scan` | `ef_search` 40: recall@40, queries short of 40 rows | `ef_search` 200: recall@40 |
|---|---|---|
| `off` | 0.498, 200 of 200 | 0.9998 |
| `strict_order` | 0.990, 0 | 0.9998 |
| `relaxed_order` | 0.995, 0 | 0.9998 |

Measured on the clustered synthetic set, where the unfiltered index finds the whole top 40: sharing the index with one more graph halves what a filtered search returns unless the scan keeps going.

A database per graph makes the workspace filter keep every row. Deletes and updates leave dead index entries until `VACUUM` repairs the graph around them: deleting 10,000 of 100,000 rows took 0.05 s and the `VACUUM` after it 136 s, which grows with the index, so at 3.8 million vectors a pass takes on the order of an hour in the background without blocking reads or writes (inferred).

## Read path

With nothing loaded, a search spends its time on:

| Step | Measured or estimated | Target |
|---|---|---|
| Python start and engine import | 1.1 s per new process (measured) | Paid once by a warm `serve` process |
| Connection and snapshot | Milliseconds on the compose network (guess) | 20 ms |
| Query embedding | One OpenRouter round trip (not measured here) | Outside engine time |
| Three vector queries (chunks, entities, relations) | 8 ms each at 100,000 vectors and `ef_search` 200 (measured); HNSW grows with the logarithm of the rows | 100 ms together |
| Graph expansion (`get_nodes_batch`, degrees, edges, entity and relation chunk tracking) | Indexed primary-key reads (estimated tens of ms) | 200 ms |
| `pick_by_vector_similarity` | Fetches the vectors of chunks the matched entities cite, about 1,500 at 3,200 synthetic records (measured), about 7.5 MB of `halfvec` (inferred) | 200 ms |
| Keyword search and corpus lookups | SQLite by key, independent of graph size beyond FTS posting lists | 200 ms |

Engine time, model round trip excluded, targets under 1 s warm and under 2.5 s in a new process, within #50's 5 s and flat as the graph grows, since HNSW search grows with the logarithm of the rows. Building `Corpus` from `snapshot.json` would add 2.6 s per 3,200 records, about 47 s at 58,000 (measured at 3,200 in the resident read study, inferred beyond), which is why reads use the corpus lookups instead.

## Operations

- **Service.** A `postgres` service in Bizmap's compose built from the official `postgres:17` image pinned by digest with the PGDG `postgresql-17-pgvector` package pinned to a version, in Bizmap's own image build. It publishes no port and sits on the network of the services that run the engine.
- **Credentials.** The password lives in an owner-only file the services mount (`POSTGRES_PASSWORD_FILE` for the server). The engine reads the connection settings from a file in its private settings root under the same checks as the model keys, sets them in its own process environment only for LightRAG's client, and never writes them to a generation, reply or log. LightRAG logs SQL and row data on a failed statement; the engine sends LightRAG's output nowhere, and its failure log records frame names only.
- **Backups.** Nightly, under Bizmap's publication lock between batches, `pg_dump -Fc` of each graph database together with the generation folder its `generation` row names, owner-only, two kept. A lost database is otherwise rebuilt from snapshots and the response stores at the embedding and summary cost above.
- **Upgrades.** Minor versions by image digest; a major version by dump and restore per graph database; pgvector by `ALTER EXTENSION vector UPDATE` after the package moves.
- **Sizing at 58,000 records.** A vector takes about 6 KB of table and 8 KB of index (570 MB and 781 MB at 100,000, measured), so 3.8 million vectors take about 23 GB of table and 31 GB of index; with descriptions, chunk text, key-value and graph tables, about 60 GB, and 150 GB of disk leaves room for WAL, `VACUUM` and two dumps (inferred). `shared_buffers` sized to keep the HNSW indexes resident.
- **Isolation.** One database per graph, created by Bizmap with the graph and dropped with it; Bizmap's access checks choose the database as they choose the folder. Each engine process caps its pool (`POSTGRES_MAX_CONNECTIONS`) at a few connections, and the server's `max_connections` covers Bizmap's readers and one writer per graph.

## Delivery

1. **Engine on Postgres** (product-advisor #50). Bizmap graphs on the PG storages with a database per graph from configuration; the batch transaction with `publish` and `discard` in `build-serve`; the `generation` row; reads in one snapshot; corpus lookups in the keyword index; the paths above removed; the one-time load command; a benchmark script for criteria 1 and 2; CI with a Postgres service. It works end to end against a local Postgres before Bizmap changes.
2. **Bizmap** (issue below). The service, the connection file, a database per graph, `publish` under the publication lock, the move through `upgrade_data.py`, backups.
3. **After the move.** Remove the load command and the rename commands; decide whether the `serve` pool still earns its place once a new process answers within the target.

The Bizmap issue, to file once this design settles: "Run graph storage on Postgres". It adds the `postgres` service and its pinned image, the owner-only password and engine connection file, one database per unified and audience graph (created with the graph, dropped with it), sends `publish` or `discard` to `build-serve` under the publication lock and treats a lost build process as a discarded batch, runs the engine's load command per published graph in `upgrade_data.py` and removes each file generation after its load verifies, adds the nightly backup, and drops what reopening a generation after each publication needed in the read pool.

## Open questions

- **Load or rebuild.** #50 says an existing graph is rebuilt on Postgres. Loading calls no model and keeps the published graph exactly; rebuilding costs about 1.2 million embeddings, the summaries and 187 batches, for a graph the same engine and models produced. The design recommends the load; the owner decides, since it reverses #50's constraint.
- **Recall on production vectors.** The parameters rest on public text embeddings; the benchmark script of step 1 runs on a sample of production vectors on the production host and confirms recall@40 of at least 0.97, or raises `ef_search`.

## Evidence

| Script | Output |
|---|---|
| [`eval/postgres_hnsw.py`](../eval/postgres_hnsw.py) | [public, `m` 16](../eval/results/postgres/hnsw-public-m16.json), [public, `m` 32](../eval/results/postgres/hnsw-public-m32.json), [synthetic clustered](../eval/results/postgres/hnsw-synthetic-clustered.json), [synthetic nearly unclustered](../eval/results/postgres/hnsw-synthetic-spread.json) |
| [`eval/postgres_batch_transaction.py`](../eval/postgres_batch_transaction.py) | [states a reader saw](../eval/results/postgres/batch-transaction.jsonl) |
| [`eval/postgres_load.py`](../eval/postgres_load.py) | [load without model calls](../eval/results/postgres/load.json) |
