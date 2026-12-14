# Graph storage on Postgres

## Summary

Bizmap graphs (each workspace's unified graph and each audience's knowledge base graph) keep their vectors, knowledge graph and key-value stores in Postgres with pgvector, through LightRAG 1.5.7's `PGVectorStorage` (`HNSW_HALFVEC`), `PGTableGraphStorage`, `PGKVStorage` and `PGDocStatusStorage`. Private textbooks stay on files. The decisions, each argued in its section:

| Question | Decision |
|---|---|
| Generation model | One Postgres database per graph holding one live LightRAG workspace. A build batch runs in one transaction on one connection; publication commits it inside Bizmap's publication lock with a `generation` row that is the one record of which generation is published; Bizmap moves `state.json` forward to that row when a crash left it behind, and withdraws a publication through the engine before it changes `state.json`. A failed or discarded batch rolls back. |
| Reads | `search` and `answer` name their generation with `--root`, retrieve in one `REPEATABLE READ` snapshot, and are refused when the graph's committed generation is another, so an `exclude` list computed for one generation never reaches another. `projects` reads only the generation folder's files, so it also serves a candidate before publication. |
| Files | The generation folder keeps `snapshot.json`, the keyword index (which gains the corpus lookups reads need), `claims.json`, the projects file, `model-config.json` and `ready.json`; it holds no LightRAG store. |
| Deletion | Every withdrawal of a publication (a take-down, an empty capture, a deleted graph) and every build from scratch drop the graph's database through the engine; a take-down and a deleted graph also delete its dumps. |
| Moving production | Decided: load each published generation's stores into Postgres with their stored vectors, calling no model. About 2 hours of downtime and a disk peak of about 60 GB for the unified graph. |
| HNSW | `m = 16`, `ef_construction = 64`, `hnsw.ef_search = 200`, `hnsw.iterative_scan = strict_order`: recall@40 0.98 against exact search on public text embeddings, confirmed at production scale by passage comparison before the move. Keep 2,560-dimension `halfvec`. |
| Read latency | Engine time of a search, model round trip excluded, under 1 s in a warm process and under 2.5 s in a new one, flat in graph size. |
| Alternative | A database per generation, #50's own model, compared under [A database per generation](#a-database-per-generation) and recommended there; the owner decides before step 1. |
| Operations | A `postgres` service on Bizmap's internal network that only the engine connects to, separate administrator, writer and reader roles, transaction timeouts, a nightly dump per graph database whose snapshot is taken under a brief publication lock. |

Measurements ran on a shared multi-core Linux server, Postgres 17.11 with pgvector 1.0.0 from the PGDG packages on the official `postgres:17` image, asyncpg 0.32 and Python 3.12. Scripts and raw outputs are listed under [Evidence](#evidence).

## Scale

Production holds 18,602 published records of 57,910 sources; its generation is 29 GB (vector stores 25.8 GB). The synthetic generation of #50 at production ratios has, per record, 5.2 chunks, 24 entities and 39 relations, and its vector store sizes scale with production's by the record ratio, so 18,602 records hold about 1.2 million vectors and the full corpus of about 58,000 records about 3.8 million (inferred). A batch of 100 records writes about 6,800 vectors: its new chunks and every entity and relation it creates or merges, since a merge re-embeds the description (inferred).

## Generation model

A published generation must never change under a running read, and a batch must publish whole or not at all (#50 criterion 4). LightRAG's PG storages commit store by store: inserting four documents, a reader polling another connection saw 16 distinct states, among them the whole graph with its vectors before any document was marked processed (measured, `eval/postgres_batch_transaction.py`).

| | Workspace per generation, copied | One workspace per graph, readers filter on a version | One live workspace, one transaction per batch |
|---|---|---|---|
| Reader during a batch | The published workspace, untouched | Rows of the published version, if every row carried a version range | The last committed state, through MVCC |
| Failed or stopped batch | Drop the candidate workspace's rows | Delete the rows the batch versioned | Roll back; a lost connection rolls back by itself |
| HNSW | One index over every generation in the table, which costs filtered recall (see [HNSW](#hnsw)) | One index over every version | One index over the live rows; deletes and updates leave dead entries that `VACUUM` repairs |
| Cost per batch at 58,000 records | Copy and index about 3.8 million vectors: about 5 hours of index inserts, or about 3 hours to build the index again after a bulk copy (inferred) | Only the batch's rows, but every LightRAG SQL template forked to write and filter version ranges, since its upserts overwrite rows in place | The batch's 6,800 vectors: under a minute of index inserts at 100,000 rows, a few minutes at most at 3.8 million (inferred) |

The live workspace is the only model that costs just the batch without forking LightRAG.

**The batch transaction.** Every PG operation of LightRAG 1.5.7 acquires its connection with `PostgreSQLDB.pool.acquire()` inside `_run_with_retry`. The build gives that `PostgreSQLDB` a pool of one: its `acquire` hands out one held connection, inside one open transaction, under a lock, since a connection runs one statement at a time, and wraps each operation in a savepoint. A failed statement then rolls back to its savepoint and LightRAG's statement retry runs as written. With one held transaction the reader saw exactly two states, empty and complete, and after a rollback no row of the workspace remained; the held insert took 0.86 s against 0.89 s pooled (measured).

A lost connection must fail the batch, and LightRAG's connection retry would not let it: on a connection error `_run_with_retry` calls `_reset_pool` before its next attempt, and that attempt's `_ensure_pool` runs `initdb`, which builds a fresh autocommit pool, so the rest of the batch commits outside the transaction. Killing the held connection at the batch's eighth operation under LightRAG's default of 10 attempts: the pool was replaced, the insert returned no error, and a write after it committed outside the transaction (measured). Every engine process that pins a connection, the build and every read, therefore sets `POSTGRES_CONNECTION_RETRIES=1`, under which tenacity stops after the first attempt and never calls `_reset_pool`, its only caller; the pool of one refuses every `acquire` once its connection is gone. The same kill then failed the insert with `InterfaceError`, left 0 rows, and the later write was refused (measured). A read pins its connection the same way, so a read connection lost to the reader's idle timeout or a server restart fails the read instead of running its remaining queries outside the snapshot, and in `serve` the process pool, never reset, hands the next request a new connection. CI tests run these checks against the Postgres service, including a killed batch connection (0 rows written, later writes refused) and a killed read connection (the read fails, no query runs after the kill, the next request in the same `serve` answers), so a LightRAG upgrade that takes or replaces connections another way fails the build. The build's `commit` and `discard` lines run as the writer role.

**Publication.** Bizmap validates a batch after the engine builds it and may discard it (`publish_batch`). After the engine replies, it keeps the transaction open and `build-serve` takes one more line for the candidate:

| Line | Engine | Bizmap |
|---|---|---|
| `commit`, with the publication record Bizmap will save | Writes the graph's `generation` row (folder name, snapshot digest, profile ID, the publication record) and commits | Sends it under its publication lock right after `check_publication`, then saves `state.json` and retires the old folder |
| `discard` | Rolls back | Retires the candidate |

The committed `generation` row is the one record of which generation is published. A crash before the commit rolls back with its connection; one between the commit and saving `state.json` leaves `state.json` naming the previous generation. Bizmap therefore runs the engine's `generation` command, which prints the committed row, under its publication lock wherever `state.json` could lag, and moves `state.json` forward only when the row names a folder other than the one `state.json` names and that folder exists: it saves the row's publication record, as `publish_batch` would have, and retires the folder `state.json` named. It does so in three places:

- In `read_published` on `graph_generation_superseded`, which carries the committed generation's name.
- In `run_graph_job` before each `self.load()` that feeds `build_batches`, so `previous`, `prior` and the unchanged-build shortcut are decided on the corrected `state.json`, and therefore before `unpublished_generations` retires folders.
- In `publish_batch`'s failure path, where a sent `commit` may still be in flight: Bizmap retires the candidate only after the build backend has exited (Bizmap closes its pipe and waits for it) and `generation` has succeeded and named another folder; otherwise it keeps the candidate, which the next build's correction publishes or `unpublished_generations` retires.

`generation` prints `null` when the graph root has no `graph-id` or the database no `generation` row, and Bizmap then leaves `state.json` as it is. Every Bizmap path that withdraws a publication runs `graph-database drop` before it changes `state.json`, so the row never outlives a withdrawal: a take-down, a graph deletion, and `build_batches` when the capture holds no records and it saves `{"state": "empty"}`. A batch whose `previous` is not the committed generation is refused with `graph_generation_superseded`. Publication uses no two-phase commit: a prepared transaction outlives both processes and needs its own resolver and server setting, while the commit inside the publication lock leaves one gap, which the `generation` row already records. One batch per graph builds at a time, as Bizmap's build queue ensures, and the build takes `SELECT … FOR UPDATE` on the `generation` row first, so a second writer waits.

**Reads.** `search` and `answer` take `--root`, the generation Bizmap chose under its publication lock and computed `exclude` against. Each opens one `REPEATABLE READ READ ONLY` transaction, reads the `generation` row, and answers `graph_generation_superseded` with the committed generation's name when the row names another; Bizmap's `read_published` then brings `state.json` up to the row as above and starts over with a new `exclude`. Every LightRAG query of the retrieval runs in that snapshot on one held connection, bound to the request by a context variable as `MODELS` binds its models, so concurrent requests in one `serve` process each hold their own. The engine embeds the query before it opens the snapshot, and the embedding function answers that text from the request's own cache, since the engine passes the query as LightRAG's keywords; the snapshot closes after retrieval, so `answer`'s chat model call, which runs inside `opened(...)`, holds no transaction. `projects` reads only the generation folder's projects file, which the build writes inside its transaction, so Bizmap's `waiting_sources` reads a candidate's `pending_sources` from that file and never from Postgres, where the candidate is not visible.

**Timeouts.** The writer role sets `idle_in_transaction_session_timeout` to 30 minutes, above the 1,290 s LightRAG allows one model call, and `transaction_timeout` to 6 hours. Bizmap starts `build-serve` in its own session, so the process outlives a Bizmap that dies; it reads its requests from Bizmap's pipe, reaches end of file, exits and closes its connection, and Postgres rolls the batch back. A process stuck elsewhere loses its transaction to the idle timeout. The reader role sets `statement_timeout` to 30 s and `idle_in_transaction_session_timeout` to 60 s, which bound only the retrieval, since no model call runs inside a read's snapshot. The administrator role sets `idle_in_transaction_session_timeout` to 5 minutes, above `backup`'s 60 s wait, and `transaction_timeout` to 6 hours, above the longest dump.

**Retirement and deletion.** A generation is a committed state, not rows of its own, so retiring it removes its folder; MVCC frees replaced rows on `VACUUM`. Rows that must leave do so by dropping the graph's database (`DROP DATABASE … WITH (FORCE)`, which ends every connection, rolls back a running batch, and so always succeeds): an audience take-down drops it with the publication it withdraws and deletes the graph's dumps, since they hold the source that left; a build from scratch starts on a database the engine has just dropped and created again at Bizmap's request, wherever Bizmap decides on one: `build_batches` with no published generation, and `run_graph_batches` when it sets `previous` to `None` for another profile or a manifest without content; and the engine refuses one whose `generation` row exists; a deleted graph drops its database and its dumps. No WAL is archived, so nothing else keeps the rows.

## One database per graph

LightRAG names its vector tables after the embedding model, so graphs sharing a model would share one table and one HNSW index, and a graph's vector search would filter by workspace on an index full of other graphs' rows. A schema per graph does not isolate the indexes: LightRAG looks for an existing vector index in `pg_indexes` by index and table name without the schema, so a second schema gets no vector index. A database per graph gives each graph its own tables and indexes; LightRAG's client pool is one per process and an engine process serves one graph, so the engine sets the database before it constructs LightRAG.

Bizmap never connects to Postgres: the engine owns storage, Bizmap passes graph roots and never connection settings, and every Postgres operation Bizmap needs is an engine command it runs where the design says, under its publication lock where it says so.

| Command | Role | Does | Bizmap runs it |
|---|---|---|---|
| `graph-database create` | Administrator | Reuses the identifier in the graph root's `graph-id`, or writes a random 32-hex-character one, and creates database `graph_` and that identifier if it is missing | When it creates a graph, and after the drop of a build from scratch |
| `graph-database drop` | Administrator | `DROP DATABASE … WITH (FORCE)` on the graph root's database, then removes `graph-id`; nothing when the root has no `graph-id` | At every withdrawal of a publication, a build from scratch, and before every removal of a graph root (the `rmtree` calls in `audiences.py` and `upgrade_data.py`) |
| `graph-database sweep` | Administrator | Given every graph root Bizmap holds, drops each `graph_` database whose identifier no root's `graph-id` carries | At startup, before any job runs |
| `generation` | Reader | Prints the committed `generation` row, folder name and publication record, or `null` | Under the publication lock in the three places above |
| `backup` | Administrator | Exports a snapshot and prints the generation it holds, waits up to 60 s for Bizmap's line, runs `pg_dump -Fc --snapshot` into a temporary name in the graph's backup folder, then ends its transaction; at end of input or the deadline it ends its transaction and exits without a dump | Nightly, as under [Operations](#operations) |

Every other command finds its database from the `graph-id` of the graph root that holds its generation. A copy of a graph root carries its `graph-id` and so shares its database; Bizmap never copies a graph root, and a restore creates a new one. The engine checks the name against `^graph_[0-9a-f]{32}$` before any statement and writes it as a quoted identifier in `CREATE DATABASE` and `DROP DATABASE`; no other text reaches a statement as an identifier.

| Role | Rights | Used by |
|---|---|---|
| Administrator | `CREATEDB`, owner of every graph database, member of the writer role | `graph-database`, `backup` |
| Writer | Creates and writes LightRAG's tables in each graph database; its default privileges grant the reader `SELECT` on every table it creates | `build`, `build-batch`, `build-serve` |
| Reader | `SELECT` only, `default_transaction_read_only` | `search`, `answer`, `serve`, `generation` |

Roles and passwords live only in the engine's configuration, one owner-only file per role; each command reads only its role's.

LightRAG sets up its schema whenever a process opens its stores, which a read-only role cannot do: `ClientManager.get_client` runs `initdb`, whose separate bootstrap `asyncpg.connect` runs `CREATE EXTENSION IF NOT EXISTS vector`, and `check_tables`, which creates tables, indexes and the doc status pagination indexes (`CREATE INDEX CONCURRENTLY`); `PGVectorStorage.initialize` runs `setup_table` and `_create_vector_index`; `PGTableGraphStorage.initialize` runs its DDL and `_normalize_legacy_edges`. The writer has run all of it, so the read path overrides `initialize` on the four storage classes to take the engine's own client, whose pool registers the vector codec as LightRAG's does and runs no setup. It overrides `finalize` on the same classes too: each storage's `finalize` calls `ClientManager.release_client`, which closes the pool of a client that `ClientManager` did not create, so `close_engine` closing one generation would close the pool every request in the `serve` process shares. The override keeps `PGVectorStorage`'s flush of pending vector operations, drops the storage's reference and leaves the pool to the engine, which closes it when the process ends. These overrides are a LightRAG patch point, pinned by the CI test that runs a read as the reader role, so a LightRAG upgrade that adds setup to the read path fails the build. The `vector` extension is not trusted, so only a superuser can create it: the bootstrap superuser creates it once in `template1`, every graph database inherits it from `CREATE DATABASE`, and the writer's bootstrap statement finds it and does nothing.

## What stays on disk

| Item | Where | Engine paths that change |
|---|---|---|
| LightRAG stores | Postgres | `engine()` takes the four PG storages for Bizmap graphs; textbooks keep the file storages |
| `snapshot.json` | Generation folder | Unchanged: the next batch plans from the previous generation's records |
| Keyword index | Generation folder | Also holds, per chunk, its native ID, content digest, source and position, per source its document ID, link, title and approval fields, and the people directory, so reads resolve hits without building `Corpus`; the build checks it, the read does not |
| `claims.json`, projects file | Generation folder | Written by the build inside its transaction |
| `ready.json`, `model-config.json` | Generation folder | `ready.json` loses `workspace` |
| `extraction-responses.json`, `claim-responses.json` | Beside the folders | `save_responses` reads cache and chunk rows from Postgres |
| LLM response cache | The graph's database | Reads never query it; a batch prunes it as before |

| Engine path | Becomes |
|---|---|
| `shutil.copytree` of the previous generation, `retarget`, `STORE_FILES`, `written_once` | Gone: the batch writes the live workspace inside its transaction |
| `KeptEngine` holding the stores between batches | Holds the connection pool; after a rollback it clears the vector stores' pending buffers |
| `seed_responses`, `point_seeded`, `drop_prompts`, the cache pruning in `building` | SQL on `LIGHTRAG_LLM_CACHE`: inserts keep the stored `create_time`, which LightRAG's upsert would restamp, and write `original_prompt` empty, since PG upserts require the field |
| `verify_chunks` | See below |
| `build_generation` counts and `project_claims` node lists | `count(*)`, and a query for Project-typed nodes |
| `open_index`, `try_initialize_namespace` | A connection and a snapshot |
| `validate_checkpoint`, `resume` | Gone: a batch is one transaction, so no half-written checkpoint exists |
| `rename_stored`, `rename_ranged_documents` | Gone once production has run them before the move |

**`verify_chunks`** runs at build only and reads what the batch touched. Inside one transaction `now()` returns the transaction's start, which LightRAG writes as `updated_at` on every node and edge it upserts, so the batch's graph rows are those with `updated_at = now()`. The check passes the corpus's native chunk IDs as one array parameter and refuses the batch when: a text chunk or `doc_status` row of a document the batch indexed differs from the corpus, as the file engine compares them; a graph row the batch wrote cites a chunk outside the array or no chunk at all, as the placeholder endpoint node `upsert_edge` creates with only `entity_id` does when the batch never fills it in; or a node, an edge, `LIGHTRAG_ENTITY_CHUNKS` or `LIGHTRAG_RELATION_CHUNKS` still cites a chunk the batch withdrew. The last check scans every graph row, touched or not, for a `source_id` overlapping the withdrawn chunks, since a deletion can leave an untouched row citing one; it runs only when the batch withdrew chunks. Other rows the batch did not touch were checked when their own batch published.

## Moving production

The owner decided to load each published generation into Postgres instead of rebuilding it, replacing #50's rebuild constraint: the load calls no model and keeps the published graph exactly, while a rebuild from `extraction-responses.json` would still embed about 1.2 million texts, call the chat model for every merged description summary, and run 187 batches. `eval/postgres_load.py` checked the mapping: a small file generation written through the PG stores with its stored vectors made no model call, both graphs held 43 nodes and 40 edges, and four mixed queries returned the same entities, relations and chunks from Postgres as from the files, in the same order apart from one query whose relations LightRAG ranks equal (same degree and weight): those came in each store's own order, insertion order in NetworkX and key order in Postgres (measured). The passage comparison under [HNSW](#hnsw) therefore compares the file generation with the loaded one in rank order and reports such ties.

The load is a one-time engine command that Bizmap's `upgrade_data.py` runs per published graph while services are stopped, and that goes once production has run it. It opens one store at a time from the file generation, writes it with `COPY` in LightRAG's table layout (vectors as stored, chunk rows with the order and token counts from the text chunk store), skips the LLM response cache, builds each HNSW index after its rows under the name LightRAG looks for, writes the `generation` row naming the published folder, and checks row counts and a sample of rows against the files before the generation's LightRAG store files are removed; its `snapshot.json`, keyword index and claims stay.

| Unified graph at 18,602 records | Estimate (inferred) |
|---|---|
| Open the vector stores one at a time | About 9 minutes; peak memory about 43 GB for `vdb_relationships`, 2.85 times its 15 GB file |
| `COPY` about 1.2 million vectors and the key-value and graph rows | About 5 minutes (100,000 vectors took 6.3 s) |
| Build the three HNSW indexes (about 0.1, 0.4 and 0.7 million rows) | About 1 hour with 8 parallel workers (100,000 public text embeddings took 236 s) |
| Verify | About 10 minutes |
| Downtime | About 2 hours: no build or read of any graph while `upgrade_data.py` runs; audience graphs add time in proportion to their size |
| Disk peak | About 60 GB: the 29 GB file generation, about 20 GB of Postgres tables and indexes, and up to `max_wal_size` (8 GB) of WAL, until the LightRAG store files are removed; graphs load one after another, so the largest graph sets the peak |

## HNSW

`eval/postgres_hnsw.py` loads 100,000 vectors into a `halfvec(2560)` column, builds the index with 8 parallel workers, and compares its top results for 200 held-out queries with an exact float32 search. The vectors are public 3,072-dimension text-embedding-3-large embeddings of DBpedia entities cut to 2,560 dimensions (a model trained to allow the cut) and renormalized, and two synthetic sets around cluster centers in a 128-dimension latent space, tight and nearly unclustered.

| Vectors | `m`, `ef_construction` | Build s | recall@40 (and @10) at `ef_search` 40 / 100 / 200 / 400 | ms per query at 200 |
|---|---|---|---|---|
| Public text-embedding-3-large | 16, 64 | 236 | 0.900 (0.945) / 0.964 (0.981) / 0.984 (0.993) / 0.993 (0.997) | 7.8 |
| Public text-embedding-3-large | 32, 128 | 649 | 0.959 (0.974) / 0.990 (0.993) / 0.997 (0.998) / 0.998 (0.999) | 12.2 |
| Synthetic, clustered | 16, 64 | 189 | 0.999 / 1.000 / 1.000 / 1.000 | 6.2 |
| Synthetic, nearly unclustered | 16, 64 | 400 | 0.274 / 0.437 / 0.586 / 0.757 | 12.8 |

The synthetic sets bound the range; the public embeddings are the evidence. `m = 16`, `ef_construction = 64` and `ef_search = 200` return 98% of the exact top 40 in 8 ms. `m = 32` reaches that at `ef_search` 100 but builds 2.7 times slower, a cost every batch and the move pay on each insert, while `ef_search` can rise at any time without a rebuild. `halfvec` loses no recall (an exact search over it finds all of the float32 top 40 on the public vectors), halves storage, and is the only pgvector type indexable above 2,000 dimensions; dropping dimensions would change the embedding model the ZDR requirement fixes.

LightRAG never sets `hnsw.ef_search`, which stays at 40 while its vector query asks for 40 rows and `exclude` asks for more, so the engine sets `POSTGRES_SERVER_SETTINGS` to `hnsw.ef_search=200&hnsw.iterative_scan=strict_order`, which LightRAG passes to every connection it opens (a connection given these settings reports both, measured). `strict_order` keeps scanning while LightRAG's workspace and cosine threshold filters drop candidates; it is set explicitly rather than taken from pgvector's default, which differs between versions. With a second graph of the same size in the same table, on the clustered set:

| `hnsw.iterative_scan` | `ef_search` 40: recall@40, queries short of 40 rows | `ef_search` 200: recall@40 |
|---|---|---|
| `off` | 0.498, 200 of 200 | 0.9998 |
| `strict_order` | 0.990, 0 | 0.9998 |
| `relaxed_order` | 0.995, 0 | 0.9998 |

Deleting 10,000 of 110,000 rows took 0.05 s and the `VACUUM` after it 136 s; a pass grows with the index, so at 3.8 million vectors it runs for about an hour in the background without blocking reads or writes (inferred).

**Recall at production scale.** The benchmark script of step 1 runs on the production host after the load, before the move is accepted, and states #50 criterion 2 in two measurements. Vectors: 1,000 stored chunk, entity and relation vectors used as queries against each full table, HNSW top 40 against an exact search (`SET enable_indexscan = off`), recall@40 at least 0.97. Passages: a fixed set of 50 queries, embedded once and kept, run through `search` three ways: on the file generation, on the loaded database with exact vector search, and with HNSW. File and exact must return the same passages in the same order apart from records LightRAG ranks equal, which the script lists, and that proves the load; HNSW must return at least 95% of the exact top 10 passages. A shortfall raises `ef_search` and runs again.

## Read path

| Step | Measured or estimated | Target |
|---|---|---|
| Python start and engine import | 1.1 s per new process (measured) | Paid once by a warm `serve` process |
| Connection and snapshot | Milliseconds on the internal network (estimated) | 20 ms |
| Query embedding | One OpenRouter round trip | Outside engine time |
| Three vector queries | 8 ms each at 100,000 vectors (measured), growing with the logarithm of the rows; one after another, see below | 100 ms together |
| Graph expansion (nodes, degrees, edges, chunk tracking) | Indexed primary-key reads (estimated tens of ms), one after another | 200 ms |
| `pick_by_vector_similarity` | The vectors of chunks the matched entities cite, about 1,500 at 3,200 synthetic records (measured), about 7.5 MB (inferred) | 200 ms |
| Keyword search and corpus lookups | SQLite by key | 200 ms |

A read runs every query on its one held connection, so the queries LightRAG issues together with `asyncio.gather` (the entity, relation and chunk searches, and the batched graph reads) run one after another; the targets above add them up. Engine time, model round trip excluded, targets under 1 s warm and under 2.5 s in a new process, within #50's 5 s and flat as the graph grows. Building `Corpus` from `snapshot.json` would add 2.6 s per 3,200 records, about 47 s at 58,000 (inferred), which is why reads use the corpus lookups.

## Operations

- **Service.** A `postgres` service built from the official `postgres:17` image pinned by digest with the PGDG `postgresql-17-pgvector` package pinned to a version, in Bizmap's image build, on the internal network of the services that run the engine, with no published port.
- **Credentials.** Each role's password is an owner-only file in the engine's private settings root, mounted only where the engine runs; Bizmap's own code reads none of them. The engine reads its role's connection settings from that root under the same checks as the model keys, sets them in its own process environment for LightRAG's client, and never writes them to a generation, reply or log. LightRAG logs SQL and row data on a failed statement; the engine sends LightRAG's output nowhere, and its failure log records frame names only.
- **Backups.** Nightly per graph database through the engine's `backup` command. Under the publication lock, briefly: Bizmap starts it, the engine opens a `REPEATABLE READ` transaction, exports its snapshot and prints the generation the `generation` row names, and Bizmap holds that folder against retirement with its shared folder lock, so no publication can commit and retire the folder between the read and the hold. Outside the lock: Bizmap sends the command a line, the engine runs `pg_dump -Fc --snapshot` while Bizmap copies the folder, both under temporary names, then the engine ends its transaction and Bizmap releases the hold. Publication goes on during the dump; the dump and the folder match because both follow the exported snapshot. The whole backup holds the graph's backup lock shared. A take-down or a graph deletion runs `graph-database drop`, which ends a running `pg_dump`, then takes the backup lock exclusively before it deletes the graph's backups, so it waits for the backup to see the failed dump and delete its temporary files; a backup renames its files into place only when both finished. Two kept, owner-only. A restore creates a new graph root, runs `graph-database create` on it, restores the dump into that database as the writer, copies the generation folder, and sets `state.json` from the restored `generation` row.
- **Upgrades.** Minor versions by image digest; a major version by dump and restore per graph database; pgvector by `ALTER EXTENSION vector UPDATE` as the superuser in `template1` and each graph database after the package moves.
- **Sizing at 58,000 records.** A vector takes about 6 KB of table and 8 KB of index (measured at 100,000), so 3.8 million take about 23 GB of table and 31 GB of index; with text, key-value and graph tables about 60 GB, and 150 GB of disk leaves room for WAL, `VACUUM` and two dumps (inferred). `shared_buffers` keeps the HNSW indexes resident.
- **Connections.** Each engine process caps its pool (`POSTGRES_MAX_CONNECTIONS`) at a few connections; `max_connections` covers Bizmap's readers and one writer per graph.

## Delivery

1. **Engine on Postgres** (product-advisor #50). PG storages for Bizmap graphs with a database per graph found from the graph root's `graph-id`; the `graph-database`, `generation` and `backup` commands; `POSTGRES_CONNECTION_RETRIES=1` in every engine process; the batch transaction with `commit` and `discard`; reads bound to `--root`; the read path's `initialize` and `finalize` overrides; corpus lookups; the `verify_chunks` replacement; the paths above removed; the load command; the benchmark script; CI with a Postgres service, the batch transaction test with a killed connection, a killed read connection, and a read as the reader role; README and `docs/company-ontology.md` describing the storage.
2. **Bizmap.** The issue to file once this design settles, "Run graph storage on Postgres": the `postgres` service and pinned image reachable only from the engine, the three roles and their password files in the engine's settings root, the `vector` extension in `template1`, `graph-database create` with the graph, `drop` before every withdrawal of a publication, every build from scratch (including `run_graph_batches`' own decision) and every removal of a graph root, `sweep` at startup, the `commit` line under the publication lock after `check_publication`, `state.json` moved forward to the row `generation` prints in `read_published`, in `run_graph_job` before `self.load()`, and in `publish_batch`'s failure path after the backend has exited, `waiting_sources` reading the candidate's projects file, the load in `upgrade_data.py` with the recall check before the move is accepted, and the nightly `backup` with its backup lock.
3. **After the move.** Remove the load command and the rename commands; decide whether the `serve` pool still earns its place once a new process answers within the target.

## A database per generation

#50's own model gives each generation an immutable database: a batch writes a copy of the published one, publication switches `state.json` to it, and readers open only committed generations. The database is named `gen_` and the generation folder's name, so the folder is its only record, and Bizmap's `serve` already runs one process per generation, which matches LightRAG's one client per process. The copy is `CREATE DATABASE … TEMPLATE … STRATEGY FILE_COPY`: a 2.8 GB database copied in 3.4 s, 6.3 s with the default `WAL_LOG`, which also writes its size in WAL; a copy into another schema took 13.4 s for the rows alone, rebuilds every HNSW index (about 1 hour for the unified graph) and meets LightRAG's schema-blind index lookup, so it is out (measured, scaled by size, warm cache).

| | One live workspace, one transaction per batch (above) | A database per generation |
|---|---|---|
| Copy per batch at the unified graph (about 20 GB) | None | About 25 s and 20 GB of writes (`FILE_COPY`); about 37 minutes over a full build's 187 batches as the graph grows; about 75 s per batch at 58,000 records (inferred) |
| Reads during the copy | Unaffected | A template must have no other session, so the copy runs from the accepted candidate before it is published and becomes the next batch's base; only after a discarded batch does the next copy come from the published database and pause its reads for the copy |
| Disk peak | One graph, about 20 GB | Three copies during the copy at a batch's end (published, candidate, next base): about 60 GB today, about 180 GB at 58,000 records (inferred) |
| Long transaction | One per batch, with idle and transaction timeouts | None: LightRAG commits as written into a database nobody reads |
| LightRAG patch points | Three: the pool of one with one connection attempt, the `initialize` override and the `finalize` override | One: the read path's `initialize` override for the read-only role; retries, pool resets and `finalize` run as written, and the build reopens its stores per batch through LightRAG's own `finalize` and `initialize` |
| Publication record | The `generation` row, with `state.json` corrected in three Bizmap paths and every withdrawal routed through `graph-database drop` | `state.json` alone; a crash leaves a candidate database that the folder sweep drops with its folder |
| Reads | `REPEATABLE READ` snapshot, superseded check, one pinned connection per request | Plain reads of an immutable database |
| Backups | Exported snapshot taken under the publication lock | `pg_dump` of the published database, held against retirement like its folder |
| #50 criteria 4 and 5 | Departed from (see [Open questions](#open-questions)) | Met: retiring a generation drops its database; the published database can drop its LLM response cache after the copy is taken |
| Moving production | About 2 hours | Unchanged: the load writes the published generation's database |

Postgres 18's `file_copy_method = clone` turns `FILE_COPY` into a reflink copy on a filesystem that supports it (XFS or Btrfs; the measurement host's is ext4), which makes the copy take seconds at any size and the copies share unchanged blocks, removing both the copy time and most of the disk peak.

**Recommendation: a database per generation.** Every review of the live workspace found a new blocker at the same seam, a transaction held across LightRAG internals that were not written for it, and each fix added a patch point or a reconciliation path; the per-generation model removes that seam, and what it costs instead, copy time and disk, is measured, grows only with the graph, and falls to near zero with Postgres 18 on a reflink filesystem. The owner decides before step 1; the sections above describe the live workspace and change with that decision.

## Open questions

This design departs from #50 in three places, which the owner confirms or rejects before step 1:

- **One live workspace.** #50 gives each generation its own LightRAG workspace. Here a generation is a committed state of one workspace, because copying the workspace per batch costs hours.
- **Criterion 4.** #50 asks that retiring a generation leave no rows of it. Here retiring removes the folder and `VACUUM` frees the replaced rows; rows that must leave go with the dropped database.
- **Criterion 5.** #50 asks that the published generation hold no LLM response cache. Here the cache lives in the graph's database beside the live stores; reads never query it and dumps carry it.

Two further points need the owner:

- **Two LightRAG patch points.** The pool of one with `POSTGRES_CONNECTION_RETRIES=1`, and the read path's `initialize` and `finalize` overrides, rest on LightRAG 1.5.7 internals; the CI tests pin them by running the batch transaction checks, the killed batch and read connections and a read as the reader role against the Postgres service, so a LightRAG upgrade that moves either fails CI before it reaches production.
- **Engine commands under the publication lock.** `generation`, and the start of `backup`, run as new engine processes while Bizmap holds the lock, and a new process pays about 1.1 s of start and import, during which reads and publications of that graph wait. They run on rare paths: a superseded read, a failed publication, each build attempt and the nightly backup. If that wait shows, `generation` moves into the warm `serve` process as one more request.

## Evidence

| Script | Output |
|---|---|
| [`eval/postgres_hnsw.py`](../eval/postgres_hnsw.py) | [public, `m` 16](../eval/results/postgres/hnsw-public-m16.json), [public, `m` 32](../eval/results/postgres/hnsw-public-m32.json), [synthetic clustered](../eval/results/postgres/hnsw-synthetic-clustered.json), [synthetic nearly unclustered](../eval/results/postgres/hnsw-synthetic-spread.json); the two synthetic outputs come from an earlier revision of the script that fixed `m` 16 and `ef_construction` 64 and wrote no `data`, `m` or `ef_construction` keys (the clustered one no `spread`, which was 0.6) |
| [`eval/postgres_batch_transaction.py`](../eval/postgres_batch_transaction.py) | [states a reader saw, and the killed connection with one and with ten attempts](../eval/results/postgres/batch-transaction.jsonl) |
| [`eval/postgres_load.py`](../eval/postgres_load.py) | [load without model calls](../eval/results/postgres/load.json) |
| `CREATE DATABASE … TEMPLATE` and a schema copy of a 2.8 GB database, run by hand on a throwaway Postgres 17 | [database copy](../eval/results/postgres/database-copy.json) |
