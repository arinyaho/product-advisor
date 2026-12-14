# Graph storage on Postgres

## Summary

Bizmap graphs (each workspace's unified graph and each audience's knowledge base graph) keep their vectors, knowledge graph and key-value stores in Postgres with pgvector, through LightRAG 1.5.7's `PGVectorStorage` (`HNSW_HALFVEC`), `PGTableGraphStorage`, `PGKVStorage` and `PGDocStatusStorage`. Private textbooks stay on files. The decisions, each argued in its section:

| Question | Decision |
|---|---|
| Generation model | Each generation is its own Postgres database, written only while it is a candidate and never after it is published. `state.json` stays the one record of which generation is published; publication changes nothing in Postgres. |
| Copy | Open, for the owner: this design makes two copies per batch and holds up to four copies (five while a read holds a retired generation), against the owner's decision of one copy per batch and up to three copies; see [Open questions](#open-questions). Each generation keeps an unread base; a batch creates its candidate from the previous generation's base and copies the candidate to its own base before publication, both with `CREATE DATABASE … TEMPLATE … STRATEGY FILE_COPY`, so no copy touches a database a read uses. |
| Reads | `search`, `answer` and `projects` open their generation's database read-only; nothing writes it, so a read needs no snapshot, no generation check and no transaction. |
| Files | The generation folder keeps `snapshot.json`, the keyword index (which gains the corpus lookups reads need), `claims.json`, `model-config.json` and `ready.json`; it holds no LightRAG store. |
| Deletion | The index worker drops a retired generation's databases at the graph's next sweep: at the start of every build job, before every batch, after each publication and in the nightly backup pass. The next build of a taken-down graph drops all its databases and dumps first; a deleted graph's databases go through a tombstone. |
| Disk | Open, for the owner: the owner decided a data disk of about 250 GB; with this design the unified graph alone fills it at about 46,000 records (about 38,000 while a read holds a retired generation), and about 57,900 sources are already collected; see [Open questions](#open-questions). |
| Moving production | Decided: load each published generation into its database with its stored vectors, calling no model. The load also copies the base; about 2 hours of downtime. |
| HNSW | `m = 16`, `ef_construction = 64`, `hnsw.ef_search = 200`, `hnsw.iterative_scan = strict_order`: recall@40 0.98 against exact search on public text embeddings, confirmed at production scale by passage comparison before the move. Keep 2,560-dimension `halfvec`. |
| Read latency | Engine time of a search, model round trip excluded, under 1 s in a warm process and under 2.5 s in a new one, flat in graph size. |
| Operations | A `postgres` service on Bizmap's internal network that only the engine connects to, only the reader's password in the web service, the administrator's and writer's only in the index worker, one LightRAG patch point (the read-only `initialize`), a nightly dump of each published database. |

Measurements ran on a shared multi-core Linux server, Postgres 17.11 with pgvector 1.0.0 from the PGDG packages on the official `postgres:17` image, asyncpg 0.32 and Python 3.12. Scripts and raw outputs are listed under [Evidence](#evidence).

## Scale

Production holds 18,602 published records of 57,910 sources; its generation is 29 GB (vector stores 25.8 GB), about 20 GB as Postgres tables and indexes. The synthetic generation of #50 at production ratios has, per record, 5.2 chunks, 24 entities and 39 relations, and its vector store sizes scale with production's by the record ratio, so 18,602 records hold about 1.2 million vectors and the full corpus of about 58,000 records about 3.8 million, about 60 GB in Postgres (inferred). A batch of 100 records writes about 6,800 vectors: its new chunks and every entity and relation it creates or merges, since a merge re-embeds the description (inferred).

## Generation model

A published generation must never change under a running read, and a batch must publish whole or not at all (#50 criterion 4). LightRAG's PG storages commit store by store: inserting four documents, a reader polling another connection saw 17 distinct states, among them the whole graph with its vectors before any document was marked processed (measured, `eval/postgres_store_visibility.py`). Readers therefore open only databases nothing writes any more. A single live database written in one transaction per batch would avoid the copy, but it holds a transaction across LightRAG internals not written for one: on a connection error `_run_with_retry` resets the pool and its next attempt opens a fresh autocommit one mid-batch, and each storage's `finalize` closes a shared pool, so it needs three patches to LightRAG and a publication record in Postgres that Bizmap must reconcile with `state.json`.

**Names.** A graph root holds `graph-id`, 16 lowercase hex characters that `build-serve` writes before it creates the graph's first database. A generation's database is `g`, that identifier, `_gen_` and the folder's 32-hex name (54 characters, under Postgres's 63); its base is the same with `_base_`. Every database of a graph shares the prefix `g` and the identifier, so the graph's databases can be found and dropped without its folders. The engine finds the names from `--root` and its graph root, checks them against `^g[0-9a-f]{16}_(gen|base)_[0-9a-f]{32}$` before any statement, and writes them as quoted identifiers; no other text reaches a statement as an identifier. A copy of a graph root would share its databases, so Bizmap never copies one, and a restore brings back `graph-id` with the root.

**A batch.** `build-serve` takes a batch with its `previous` generation P and its candidate C:

| Step | Engine |
|---|---|
| Start | Creates C's database with `CREATE DATABASE … TEMPLATE` P's base `STRATEGY FILE_COPY`; nobody connects to a base, so the template rule always holds. With no `previous` it creates an empty database |
| Build | Writes C's database through LightRAG as written, retries and pool resets included, then closes its stores; on a failure it drops C's databases before it answers, and the next attempt copies P's base again |
| End | Closes every connection it holds to C's database (LightRAG's stores and its own client for the checks and cache SQL), copies C's database to C's base the same way, then truncates `LIGHTRAG_LLM_CACHE` in C's database, before it replies |

A template must have no other session, which holds for C's database before publication: Bizmap's `waiting_sources` runs `projects` on the candidate only after the reply. P's base stays until P is retired, since a discarded C leaves P published and its base the next batch's start. The copy keeps the response cache for the next batch, and the published database holds none (#50 criterion 5). Each batch writes another database, so the build constructs a new LightRAG instance per batch, since `finalize_storages` leaves an instance `FINALIZED` and `initialize_storages` then opens nothing; `KeptEngine` keeps the models and settings between batches. A storage whose `finalize` fails leaves the pool open, the copy then fails, and the batch fails and drops C's databases. Every database is created `OWNER` the writer, so the writer owns its `public` schema under Postgres 15's rules; the engine then revokes `CONNECT` from `PUBLIC` and grants it to the writer and the reader. A batch from scratch, wherever Bizmap decides on one (`build_batches` with no published generation, and `run_graph_batches` when it sets `previous` to `None` for another profile or a manifest without content), starts on an empty database.

**Copy cost.** A batch copies its graph twice. The estimate comes from 2.8 GB copied in 3.4 s, a checkpointed table without indexes on the container's overlay filesystem with a warm cache (measured); `FILE_COPY` runs a checkpoint before it copies, which flushes the dirty buffers a batch leaves into the copy time, and a cold cache makes it disk-bound (all inferred below):

| Unified graph | One copy | Two copies per batch | Full build |
|---|---|---|---|
| 18,602 records, about 20 GB | 25 s to 2 minutes | 50 s to 4 minutes | About 1.3 to 6.2 hours over 187 batches: the graph grows from nothing, so two copies per batch average one copy at full size |
| 58,000 records, about 60 GB | 75 s to 6 minutes | 2.5 to 12 minutes | About 12 to 58 hours over about 580 batches |

**Publication.** Unchanged in Bizmap: `publish_batch` saves `state.json` naming the candidate under its publication lock and retires the old generation. A crash before the save leaves an unpublished candidate, which `unpublished_generations` retires at the next build like any other folder. Readers that opened the old generation keep reading it until they release its folder lock.

**Retirement and sweeps.** Bizmap removes folders as it does today, in `retire`, `release_generation` and the failure path of `run_graph_batches`, and no drop runs under the publication lock. The index worker drops the databases. Before it removes a failed candidate's folder it runs `generation-database drop` for that candidate. At the start of every build job, before every batch, after each publication and in the nightly backup pass, outside the publication lock, it runs `generation-database sweep` for the graph with the published generation's name, which drops, with `DROP DATABASE … WITH (FORCE)`, each of the graph's databases whose folder is gone and every base but the published generation's; a missing folder means no read holds its folder lock, so forcing ends only stray sessions, and a drop that fails is left to the next sweep. A database whose folder a read still holds stays until the read releases it, `release_generation` removes the folder in the web service, and the next sweep runs. A retired generation thus leaves no database once the next sweep has run (#50 criterion 4).

**Take-down.** A take-down saves `state.json` as `rebuilding`, writes its `takedown` record with a new token, retires the published folder and queues a build from scratch. `run_graph_job`, under the publication lock and before it reads the token for the build, compares the `takedown` record with `takedown-dropped`, a separate file holding the token of the last take-down whose databases were dropped; when they differ it runs `generation-database drop-graph`, which drops every database with the graph's prefix, deletes the graph's dumps, since they hold the source that left, and then writes the token to `takedown-dropped`. The `takedown` record itself is never rewritten, so Bizmap's token comparison is untouched, and a stopped or failed build leaves the mismatch for the next build. Until a build runs, the databases and dumps remain, and `rebuilding` makes every read refuse the graph.

**Graph deletion.** Bizmap writes `graph-id` when it creates a graph root. Every removal of a root first writes a tombstone holding the graph's job kind, job key and `graph-id`, then removes the root: in the index worker (`run_graph_job`'s cleanup of a deleted audience) and in the web service (`Audiences.delete`, which stops the graph's build first as today, and the orphan cleanup in the `Audiences` constructor), without touching Postgres. The index worker's sweep with the tombstones, at its startup and at the start of every build job, drops a tombstoned graph's databases with `drop-graph` only when the jobs table shows no running or stopping job for that key, `access.audience(key)` is `None`, and no live root carries that `graph-id`; it deletes the tombstone once no database with the prefix remains, and a failed drop keeps it. A tombstone the web service writes for a live graph is therefore ignored. `upgrade_data.py` runs with services stopped, so it runs `drop-graph` itself before its `rmtree`.

## Engine commands and roles

Bizmap never connects to Postgres: the engine owns storage, Bizmap passes generation folders and graph roots and never connection settings, and every Postgres operation Bizmap needs is an engine command. The internet-facing web service runs only reads, writes tombstones, and holds only the reader's password; the index worker, which runs builds, holds the writer's and the administrator's, and the reader's for the `projects` read `waiting_sources` runs on a candidate.

| Command | Role | Does | Run by the index worker |
|---|---|---|---|
| `build-batch`, `build-serve` | Writer, administrator for creating, copying and dropping | The batch steps above | As today |
| `generation-database drop` | Administrator | Drops a generation's database and base; nothing when neither exists | Before it removes a failed candidate's folder |
| `generation-database sweep` | Administrator | Per graph, drops each database whose folder is gone and every base but the published generation's; with the tombstones, drops the recorded graphs' databases | Per graph at the start of every build job, before every batch, after each publication and in the nightly backup pass; with the tombstones at startup and at the start of every build job |
| `generation-database drop-graph` | Administrator | Drops every database with the graph's prefix | In `run_graph_job` when the take-down token is not yet dropped, for a tombstone that passes its checks, and in `upgrade_data.py` |
| `backup` | Administrator | `pg_dump -Fc` of a published database into a temporary name in the graph's backup folder | Nightly, as under [Operations](#operations) |

| Role | Rights | Used by |
|---|---|---|
| Administrator | `CREATEDB`, member of the writer role (so it acts as owner of every database), member of `pg_signal_backend` for `DROP DATABASE … WITH (FORCE)` | The index worker's copies and drops, `sweep`, `drop-graph`, `backup` |
| Writer | Owner of every generation database and its `public` schema; its default privileges grant the reader `SELECT` on every table it creates | `build`, `build-batch`, `build-serve` in the index worker |
| Reader | `CONNECT` and `SELECT` only, `default_transaction_read_only`, `statement_timeout` 30 s | `search`, `answer`, `projects`, `serve` in the web service; `projects` on a candidate in the index worker |

Roles and passwords live only in the engine's configuration, one owner-only file per role; each command reads only the roles it uses.

LightRAG sets up its schema whenever a process opens its stores, which a read-only role cannot do: `ClientManager.get_client` runs `initdb`, whose separate bootstrap `asyncpg.connect` runs `CREATE EXTENSION IF NOT EXISTS vector`, and `check_tables`, which creates tables, indexes and the doc status pagination indexes (`CREATE INDEX CONCURRENTLY`); `PGVectorStorage.initialize` runs `setup_table` and `_create_vector_index`; `PGTableGraphStorage.initialize` runs its DDL and `_normalize_legacy_edges`. The writer has run all of it in the generation's database, so the read path overrides `initialize` on the four storage classes to take the engine's own client, whose pool registers the vector codec as LightRAG's does and runs no setup. An engine process reads one generation and closes its stores only when it ends, so LightRAG's `finalize` closing that pool is what it needs. The override is the one LightRAG patch point, pinned by a CI test that runs a read as the reader role, so a LightRAG upgrade that adds setup to the read path fails the build. The `vector` extension is not trusted, so only a superuser can create it: the bootstrap superuser creates it once in `template1`, every database created empty inherits it, a copy carries it, and the writer's bootstrap statement finds it and does nothing.

## What stays on disk

| Item | Where | Engine paths that change |
|---|---|---|
| LightRAG stores | The generation's database | `engine()` takes the four PG storages for Bizmap graphs; textbooks keep the file storages |
| `snapshot.json` | Generation folder | Unchanged: the next batch plans from the previous generation's records |
| Keyword index | Generation folder | Also holds, per chunk, its native ID, content digest, source and position, per source its document ID, link, title and approval fields, and the people directory, so reads resolve hits without building `Corpus`; the build checks it, the read does not |
| `claims.json`, `project-evidence.json`, `ready.json`, `model-config.json` | Generation folder | `project-evidence.json` holds the evidence of the project list, written by the build; `ready.json` loses `workspace` |
| `graph-id` | Graph root | New: the prefix of the graph's databases |
| `extraction-responses.json`, `claim-responses.json` | Beside the folders | `save_responses` reads cache and chunk rows from the candidate's database before its cache is truncated |
| LLM response cache | The base database | Copied from batch to batch, truncated in every published database |

| Engine path | Becomes |
|---|---|
| `shutil.copytree` of the previous generation, `retarget`, `STORE_FILES`, `written_once` | The base rename and copy |
| `KeptEngine` holding the stores between batches | Holds the models and settings; the stores reopen per batch |
| `seed_responses`, `point_seeded`, `drop_prompts`, the cache pruning in `building` | SQL on `LIGHTRAG_LLM_CACHE`: inserts keep the stored `create_time`, which LightRAG's upsert would restamp, and write `original_prompt` empty, since PG upserts require the field |
| `verify_chunks` | See below |
| `build_generation` counts and `project_claims` node lists | `count(*)`, and a query for Project-typed nodes |
| `open_index`, `try_initialize_namespace` | A connection to the generation's database |
| `validate_checkpoint`, `resume` | Gone: an interrupted batch's candidate is dropped and the batch runs again on a new base |
| `rename_stored`, `rename_ranged_documents` | Gone once production has run them before the move |

**`verify_chunks`** runs at build only. The batch's graph rows are those whose `updated_at`, which LightRAG sets to `now()` on every node and edge it upserts, is at or after the batch's start on the server's clock. The check passes the corpus's native chunk IDs as one array parameter and refuses the batch when: a text chunk or `doc_status` row of a document the batch indexed differs from the corpus, as the file engine compares them; a graph row the batch wrote cites a chunk outside the array or no chunk at all, as the placeholder endpoint node `upsert_edge` creates with only `entity_id` does when the batch never fills it in; or a node, an edge, `LIGHTRAG_ENTITY_CHUNKS` or `LIGHTRAG_RELATION_CHUNKS` still cites a chunk the batch withdrew, which it scans for over every row, touched or not, only when the batch withdrew chunks. Other untouched rows were checked when their own batch published.

## Moving production

The owner decided to load each published generation into Postgres instead of rebuilding it, replacing #50's rebuild constraint: the load calls no model and keeps the published graph exactly, while a rebuild from `extraction-responses.json` would still embed about 1.2 million texts, call the chat model for every merged description summary, and run 187 batches. `eval/postgres_load.py` checked the mapping: a small file generation written through the PG stores with its stored vectors made no model call, both graphs held 43 nodes and 40 edges, and four mixed queries returned the same entities, relations and chunks from Postgres as from the files, in the same order apart from one query whose relations LightRAG ranks equal (same degree and weight): those came in each store's own order, insertion order in NetworkX and key order in Postgres (measured). The passage comparison under [HNSW](#hnsw) therefore compares the file generation with the loaded one in rank order and reports such ties.

The load is a one-time engine command that Bizmap's `upgrade_data.py` runs per published graph while services are stopped, and that goes once production has run it. It writes the graph root's `graph-id`, creates the published generation's database, opens one store at a time from the file generation, writes it with `COPY` in LightRAG's table layout (vectors as stored, chunk rows with the order and token counts from the text chunk store), skips the LLM response cache, builds each HNSW index after its rows under the name LightRAG looks for, and checks row counts and a sample of rows against the files before the generation's LightRAG store files are removed; its `snapshot.json`, keyword index and claims stay. It then copies the loaded database to its base, so the first build after the move starts as any other. `eval/postgres_load.py` wrote through LightRAG's upserts, so the `COPY` path is unverified until step 1's load test compares it with the files the same way.

| Unified graph at 18,602 records | Estimate (inferred) |
|---|---|
| Open the vector stores one at a time | About 9 minutes; peak memory about 43 GB for `vdb_relationships`, 2.85 times its 15 GB file |
| `COPY` about 1.2 million vectors and the key-value and graph rows | About 5 minutes (100,000 vectors took 6.3 s) |
| Build the three HNSW indexes (about 0.1, 0.4 and 0.7 million rows) | About 1 hour with 8 parallel workers and `maintenance_work_mem` at 8 GB, as the benchmark ran (100,000 public text embeddings took 236 s); a smaller setting spills the graph build and runs longer |
| Verify, then copy the base | About 10 minutes, then 25 s to 2 minutes |
| Downtime | About 2 hours: no build or read of any graph while `upgrade_data.py` runs; audience graphs add time in proportion to their size |
| Disk peak | The 29 GB file generation on the root disk until its LightRAG store files are removed, and on the data disk about 20 GB of tables and indexes, 20 GB of base and up to `max_wal_size` (8 GB) of WAL; graphs load one after another, so the largest graph sets the peak |

## HNSW

`eval/postgres_hnsw.py` loads 100,000 vectors into a `halfvec(2560)` column, builds the index with 8 parallel workers, and compares its top results for 200 held-out queries with an exact float32 search. The vectors are public 3,072-dimension text-embedding-3-large embeddings of DBpedia entities cut to 2,560 dimensions (a model trained to allow the cut) and renormalized, and two synthetic sets around cluster centers in a 128-dimension latent space, tight and nearly unclustered.

| Vectors | `m`, `ef_construction` | Build s | recall@40 (and @10) at `ef_search` 40 / 100 / 200 / 400 | ms per query at 200 |
|---|---|---|---|---|
| Public text-embedding-3-large | 16, 64 | 236 | 0.900 (0.945) / 0.964 (0.981) / 0.984 (0.993) / 0.993 (0.997) | 7.8 |
| Public text-embedding-3-large | 32, 128 | 649 | 0.959 (0.974) / 0.990 (0.993) / 0.997 (0.998) / 0.998 (0.999) | 12.2 |
| Synthetic, clustered | 16, 64 | 189 | 0.999 / 1.000 / 1.000 / 1.000 | 6.2 |
| Synthetic, nearly unclustered | 16, 64 | 400 | 0.274 / 0.437 / 0.586 / 0.757 | 12.8 |

The synthetic sets bound the range; the public embeddings are the evidence. `m = 16`, `ef_construction = 64` and `ef_search = 200` return 98% of the exact top 40 in 8 ms. `m = 32` reaches that at `ef_search` 100 but builds 2.7 times slower, a cost every batch and the move pay on each insert, while `ef_search` can rise at any time without a rebuild. `halfvec` loses no recall (an exact search over it finds all of the float32 top 40 on the public vectors), halves storage, and is the only pgvector type indexable above 2,000 dimensions; dropping dimensions would change the embedding model the ZDR requirement fixes.

LightRAG never sets `hnsw.ef_search`, which stays at 40 while its vector query asks for 40 rows and `exclude` asks for more, so the engine sets `POSTGRES_SERVER_SETTINGS` to `hnsw.ef_search=200&hnsw.iterative_scan=strict_order`, which LightRAG passes to every connection it opens (a connection given these settings reports both, measured). With one workspace per database no workspace filter drops candidates; `strict_order` keeps the scan going when LightRAG's cosine threshold does, so a query still returns its rows (with a filter dropping half of a table at `ef_search` 40, `off` returned fewer than 40 rows every time, recall@40 0.498, and `strict_order` 0.990, measured). It is set explicitly rather than taken from pgvector's default, which differs between versions. Deleting 10,000 of 110,000 rows took 0.05 s and the `VACUUM` after it 136 s; autovacuum runs in each candidate, and a copy carries what it has not yet reclaimed.

**Recall at production scale.** The benchmark script of step 1 runs on the production host after the load, before the move is accepted, and states #50 criterion 2 in two measurements. Vectors: 1,000 stored chunk, entity and relation vectors used as queries against each full table, HNSW top 40 against an exact search (`SET enable_indexscan = off`), recall@40 at least 0.97. Passages: a fixed set of 50 queries, embedded once and kept, run through `search` three ways: on the file generation, on the loaded database with exact vector search, and with HNSW. File and exact must return the same passages in the same order apart from records LightRAG ranks equal, which the script lists, and that proves the load; HNSW must return at least 95% of the exact top 10 passages. A shortfall raises `ef_search` and runs again.

## Read path

| Step | Measured or estimated | Target |
|---|---|---|
| Python start and engine import | 1.1 s per new process (measured) | Paid once by a warm `serve` process |
| Connection | Milliseconds on the internal network (estimated) | 20 ms |
| Query embedding | One OpenRouter round trip | Outside engine time |
| Three vector queries | 8 ms each at 100,000 vectors (measured), growing with the logarithm of the rows | 100 ms together |
| Graph expansion (nodes, degrees, edges, chunk tracking) | Indexed primary-key reads (estimated tens of ms) | 200 ms |
| `pick_by_vector_similarity` | The vectors of chunks the matched entities cite, about 1,500 at 3,200 synthetic records (measured), about 7.5 MB (inferred) | 200 ms |
| Keyword search and corpus lookups | SQLite by key | 200 ms |

Engine time, model round trip excluded, targets under 1 s warm and under 2.5 s in a new process, within #50's 5 s and flat as the graph grows. Building `Corpus` from `snapshot.json` would add 2.6 s per 3,200 records, about 47 s at 58,000 (inferred), which is why reads use the corpus lookups.

## Operations

- **Service.** A `postgres` service built from the official `postgres:17` image pinned by digest with the PGDG `postgresql-17-pgvector` package pinned to a version, in Bizmap's image build, on the internal network of the services that run the engine, with no published port.
- **Credentials.** Each role's password is an owner-only file in the engine's private settings root, mounted only where the engine runs; Bizmap's own code reads none of them. The engine reads its role's connection settings from that root under the same checks as the model keys, sets them in its own process environment for LightRAG's client, and never writes them to a generation, reply or log. LightRAG logs SQL and row data on a failed statement; the engine sends LightRAG's output nowhere, and its failure log records frame names only.
- **Backups.** Nightly per graph, in the index worker. Under the publication lock, briefly, Bizmap holds the published generation's folder like a read; outside it, `backup` dumps that generation's database while Bizmap copies the folder, both under temporary names renamed into place only when both finished, then Bizmap releases the hold. Nothing writes a published database, so the dump needs no snapshot. The whole backup holds the graph's backup lock shared; `drop-graph` at a take-down or a graph deletion ends a running dump, then takes the backup lock exclusively before it deletes the graph's backups, so a backup's temporary files never outlive it. Two kept, owner-only, in a backup folder per graph on the data disk, which only the index worker mounts; the web service does not. A restore brings back the graph root's `graph-id` and the folder under the same name into a graph root that does not hold them; the administrator creates the generation's database `OWNER` the writer, the writer restores the dump into it, the engine creates the base with `CREATE DATABASE` base `TEMPLATE` the generation's database while nothing reads it, and only then Bizmap saves `state.json` naming the generation.
- **Upgrades.** Minor versions by image digest; a major version by dump and restore per published database, each restored as above with its base created before any read; pgvector by `ALTER EXTENSION vector UPDATE` as the superuser in `template1` and each database after the package moves.
- **Sizing.** A vector takes about 6 KB of table and 8 KB of index (measured at 100,000), and a dump holds the tables without indexes, about 45% of a database. A graph keeps two copies between builds (published and base) and four at the end of each batch (with the candidate and its base), plus one while a read holds a retired generation. With the dumps on the data disk (inferred):

  | Data disk | Today, unified graph about 20 GB | 58,000 records, about 60 GB |
  |---|---|---|
  | Unified graph at the end of a batch, four copies and one retired copy a read holds | 100 GB | 300 GB |
  | Two dumps of it | 18 GB | 54 GB |
  | WAL up to `max_wal_size` | 8 GB | 8 GB |
  | Total for the unified graph | About 126 GB | About 362 GB |
  | Each GB of audience graphs | 2 GB idle and 0.9 GB of dumps, 2 GB more while it builds | The same |

  Audience graph sizes are not measured here, and every graph building at once adds its own two copies. The owner's 250 GB disk holds the unified graph alone up to about 46,000 records, or about 38,000 with a retired copy held; see [Open questions](#open-questions). `shared_buffers` keeps the published HNSW indexes resident.
- **Connections.** Each engine process caps its pool (`POSTGRES_MAX_CONNECTIONS`) at a few connections; `max_connections` covers Bizmap's readers and one writer per graph.

## Delivery

1. **Engine on Postgres** (product-advisor #50). PG storages for Bizmap graphs with a database per generation named from `graph-id` and `--root`; the two copies per batch in `build-serve`; the candidate's drop on a failure; the `generation-database drop`, `sweep` and `drop-graph` commands and `backup`; the read path's `initialize` override; corpus lookups; the `verify_chunks` replacement; the paths above removed; the load command; the benchmark script; CI with a Postgres service, a batch that creates its candidate from a base and copies the candidate's base, a failed batch that leaves only the base, a read as the reader role, and a read with `exclude` that returns none of the excluded sources (#50 criterion 3); README and `docs/company-ontology.md` describing the storage.
2. **Bizmap.** The issue to file once this design settles, "Run graph storage on Postgres": the `postgres` service and pinned image on the data disk the owner decides below, reachable only from the engine; the reader's password in the web service and all three in the index worker; the `vector` extension in `template1`; `generation-database drop` before a failed candidate's folder is removed; `sweep` per graph at the start of every build job, before every batch, after each publication and in the nightly backup pass, and with the tombstones at the index worker's startup and the start of every build job; `graph-id` written when a graph root is created; `drop-graph` in `run_graph_job` under the publication lock when the take-down token differs from `takedown-dropped`; tombstones with job kind, key and `graph-id` written before every removal of a graph root, in the web service's `Audiences.delete` and orphan cleanup too; the backup folder mounted only in the index worker; `drop-graph` in `upgrade_data.py` before its `rmtree`; the load in `upgrade_data.py` with the recall check before the move is accepted; the nightly `backup` with its backup lock.
3. **After the move.** Remove the load command and the rename commands; decide whether the `serve` pool still earns its place once a new process answers within the target.

## Open questions

- **Copies and disk, for the owner before the move.** The owner decided one database copy per batch, up to three copies on disk and a 250 GB data disk. This design makes two copies per batch and holds up to four copies, five while a read holds a retired generation, so 250 GB holds the unified graph alone up to about 46,000 records (about 38,000 with a retired copy held), while about 57,900 sources are already collected (inferred from the table under [Operations](#operations)). The options:
  - (a) A larger data disk: about 370 GB for the unified graph at 58,000 records, plus about 3 GB per GB of audience graphs.
  - (b) Postgres 18 with `file_copy_method = clone` on an XFS data disk, which makes `FILE_COPY` a reflink copy whose copies share unchanged blocks. [Measurement result pending.]
  - (c) Renaming the base into the candidate: one copy per batch and three copies, but a failed or discarded batch consumes the base, so the next copy comes from the published database with its connections refused and its reads paused for one copy, and the worker must re-allow connections at startup after an interrupted copy.

## Evidence

| Script | Output |
|---|---|
| [`eval/postgres_hnsw.py`](../eval/postgres_hnsw.py) | [public, `m` 16](../eval/results/postgres/hnsw-public-m16.json), [public, `m` 32](../eval/results/postgres/hnsw-public-m32.json), [synthetic clustered](../eval/results/postgres/hnsw-synthetic-clustered.json), [synthetic nearly unclustered](../eval/results/postgres/hnsw-synthetic-spread.json); the two synthetic outputs ran at `m` 16 and `ef_construction` 64 and carry no `data`, `m` or `ef_construction` keys (the clustered one no `spread`, which was 0.6) |
| [`eval/postgres_store_visibility.py`](../eval/postgres_store_visibility.py) | [states a reader saw while LightRAG inserted](../eval/results/postgres/store-visibility.jsonl) |
| [`eval/postgres_load.py`](../eval/postgres_load.py) | [load without model calls](../eval/results/postgres/load.json) |
| `CREATE DATABASE … TEMPLATE` and a schema copy of a 2.8 GB database, run by hand on a throwaway Postgres 17 | [database copy](../eval/results/postgres/database-copy.json) |
