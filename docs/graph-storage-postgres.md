# Graph storage on Postgres

## Summary

Bizmap graphs (each workspace's unified graph and each audience's knowledge base graph) keep their vectors, knowledge graph and key-value stores in Postgres with pgvector, through LightRAG 1.5.7's `PGVectorStorage` (`HNSW_HALFVEC`), `PGTableGraphStorage`, `PGKVStorage` and `PGDocStatusStorage`. Private textbooks stay on files. The decisions, each argued in its section:

| Question | Decision |
|---|---|
| Generation model | Each generation is its own Postgres database, written only while it is a candidate and never after it is published. `state.json` stays the one record of which generation is published; publication changes nothing in Postgres. |
| Copy | A batch writes a base database copied with `CREATE DATABASE … TEMPLATE … STRATEGY FILE_COPY` from the previous candidate before that candidate was published, so the copy pauses reads only after a failed or discarded batch and on the first build after the move. About 25 s per batch for the unified graph today. |
| Reads | `search`, `answer` and `projects` open their generation's database read-only; nothing writes it, so a read needs no snapshot, no generation check and no transaction. |
| Files | The generation folder keeps `snapshot.json`, the keyword index (which gains the corpus lookups reads need), `claims.json`, `model-config.json` and `ready.json`; it holds no LightRAG store. |
| Deletion | Retiring a generation drops its database. A take-down and a deleted graph drop every database of the graph and delete its dumps. |
| Disk | Owner's decision: three copies of the graph at the end of each batch, about 60 GB today and about 180 GB at 58,000 records, against a 98 GB root disk with about 31 GB free (see [Open questions](#open-questions)). |
| Moving production | Decided: load each published generation into its database with its stored vectors, calling no model. About 2 hours of downtime and a disk peak of about 60 GB for the unified graph. |
| HNSW | `m = 16`, `ef_construction = 64`, `hnsw.ef_search = 200`, `hnsw.iterative_scan = strict_order`: recall@40 0.98 against exact search on public text embeddings, confirmed at production scale by passage comparison before the move. Keep 2,560-dimension `halfvec`. |
| Read latency | Engine time of a search, model round trip excluded, under 1 s in a warm process and under 2.5 s in a new one, flat in graph size. |
| Operations | A `postgres` service on Bizmap's internal network that only the engine connects to, separate administrator, writer and reader roles, one LightRAG patch point (the read-only `initialize`), a nightly dump of each published database. |

Measurements ran on a shared multi-core Linux server, Postgres 17.11 with pgvector 1.0.0 from the PGDG packages on the official `postgres:17` image, asyncpg 0.32 and Python 3.12. Scripts and raw outputs are listed under [Evidence](#evidence).

## Scale

Production holds 18,602 published records of 57,910 sources; its generation is 29 GB (vector stores 25.8 GB), about 20 GB as Postgres tables and indexes. The synthetic generation of #50 at production ratios has, per record, 5.2 chunks, 24 entities and 39 relations, and its vector store sizes scale with production's by the record ratio, so 18,602 records hold about 1.2 million vectors and the full corpus of about 58,000 records about 3.8 million, about 60 GB in Postgres (inferred). A batch of 100 records writes about 6,800 vectors: its new chunks and every entity and relation it creates or merges, since a merge re-embeds the description (inferred).

## Generation model

A published generation must never change under a running read, and a batch must publish whole or not at all (#50 criterion 4). LightRAG's PG storages commit store by store: inserting four documents, a reader polling another connection saw 16 distinct states, among them the whole graph with its vectors before any document was marked processed (measured, `eval/postgres_batch_transaction.py`). Readers therefore open only databases nothing writes any more. A single live database written in one transaction per batch would avoid the copy, but it holds a transaction across LightRAG internals not written for one: a connection error makes LightRAG open a fresh autocommit pool mid-batch (measured), and each storage's `finalize` closes a shared pool, so it needs three patches to LightRAG and a publication record in Postgres that Bizmap must reconcile with `state.json`.

**Names.** A generation's database is `gen_` and its folder's name, which is 32 lowercase hex characters, so the folder is the only record of it; its base is `base_` and the same name. The engine finds the database from `--root`, checks the name against `^(gen|base)_[0-9a-f]{32}$` before any statement, and writes it as a quoted identifier; no other text reaches a statement as an identifier. A copy of a graph root would share its databases, so Bizmap never copies one.

**A batch.** `build-serve` takes a batch with its `previous` generation P and its candidate C:

| Step | Engine | Cost for the unified graph today |
|---|---|---|
| Start | Renames `base_P` to `gen_C` (`ALTER DATABASE … RENAME`, instant, nobody connects to a base); with no `previous`, creates an empty `gen_C`; with no `base_P`, replies `graph_base_missing` | Nothing |
| Build | Writes `gen_C` through LightRAG as written, retries and pool resets included, then closes its stores | The batch's own writes |
| Base | Copies `gen_C` to `base_C` with `CREATE DATABASE … TEMPLATE … STRATEGY FILE_COPY`, then truncates `LIGHTRAG_LLM_CACHE` in `gen_C`, before it replies | About 25 s and 20 GB of writes (inferred from 2.8 GB in 3.4 s, measured) |

A template must have no other session, which holds for `gen_C` before publication: Bizmap's `waiting_sources` runs `projects` on the candidate only after the reply. The copy keeps the response cache for the next batch, and the published database holds none (#50 criterion 5). The build reopens its stores per batch through LightRAG's own `finalize` and `initialize`, since each batch writes another database; `KeptEngine` keeps the models and settings between batches.

On `graph_base_missing`, after a failed or discarded batch consumed the base or on the first build after the move, Bizmap makes it from the published generation: under its publication lock, so no read starts, it takes its folder lock on the published generation exclusively, which waits for running reads to end, stops that generation's `serve` process, and sends `build-serve` a `copy-base` line, which copies `gen_P` to `base_P`; then it releases both and resends the batch. Reads of the graph wait for that copy, about 25 s today. A batch from scratch, wherever Bizmap decides on one (`build_batches` with no published generation, and `run_graph_batches` when it sets `previous` to `None` for another profile or a manifest without content), starts on an empty database and needs no base.

**Publication.** Unchanged in Bizmap: `publish_batch` saves `state.json` naming the candidate under its publication lock and retires the old generation. A crash before the save leaves an unpublished candidate, which `unpublished_generations` retires at the next build like any other folder. Readers that opened the old generation keep reading it until they release its folder lock.

**Retirement and deletion.** Bizmap's `retire` runs the engine's `generation-database drop` for the folder after it stops the generation's `serve` process and before it removes the folder, dropping `gen_` and `base_` of that name with `DROP DATABASE … WITH (FORCE)`; a retired generation leaves no rows (#50 criterion 4). A take-down and a graph deletion drop every database of the graph at once, even one a read or a backup holds, and delete the graph's dumps, since they hold the source that left; every other removal of a graph root (the `rmtree` calls in `audiences.py` and `upgrade_data.py`) drops each of its generations' databases first. No WAL is archived, so nothing else keeps the rows.

## Engine commands and roles

Bizmap never connects to Postgres: the engine owns storage, Bizmap passes generation folders and graph roots and never connection settings, and every Postgres operation Bizmap needs is an engine command.

| Command | Role | Does | Bizmap runs it |
|---|---|---|---|
| `build-batch`, `build-serve` with `copy-base` | Writer, administrator for the copy and the rename | The batch steps above | As today, plus `copy-base` on `graph_base_missing` |
| `generation-database drop` | Administrator | Drops `gen_` and `base_` of a folder's name; nothing when neither exists | In `retire`, at a take-down and a graph deletion, before every removal of a graph root |
| `generation-database sweep` | Administrator | Given every graph root Bizmap holds, drops each `gen_` or `base_` database whose name no folder in them carries | At startup, before any job runs |
| `backup` | Administrator | `pg_dump -Fc` of a published database into a temporary name in the graph's backup folder | Nightly, as under [Operations](#operations) |

Each command started as a process pays about 1.1 s of Python start and import (measured), which `retire` adds to the publication lock it runs under.

| Role | Rights | Used by |
|---|---|---|
| Administrator | `CREATEDB`, owner of every generation database, member of the writer role | Copies, renames, drops, sweeps and dumps |
| Writer | Creates and writes LightRAG's tables; its default privileges grant the reader `SELECT` on every table it creates | `build`, `build-batch`, `build-serve` |
| Reader | `SELECT` only, `default_transaction_read_only`, `statement_timeout` 30 s | `search`, `answer`, `projects`, `serve` |

Roles and passwords live only in the engine's configuration, one owner-only file per role; each command reads only the roles it uses.

LightRAG sets up its schema whenever a process opens its stores, which a read-only role cannot do: `ClientManager.get_client` runs `initdb`, whose separate bootstrap `asyncpg.connect` runs `CREATE EXTENSION IF NOT EXISTS vector`, and `check_tables`, which creates tables, indexes and the doc status pagination indexes (`CREATE INDEX CONCURRENTLY`); `PGVectorStorage.initialize` runs `setup_table` and `_create_vector_index`; `PGTableGraphStorage.initialize` runs its DDL and `_normalize_legacy_edges`. The writer has run all of it in the generation's database, so the read path overrides `initialize` on the four storage classes to take the engine's own client, whose pool registers the vector codec as LightRAG's does and runs no setup. An engine process reads one generation and closes its stores only when it ends, so LightRAG's `finalize` closing that pool is what it needs. The override is the one LightRAG patch point, pinned by a CI test that runs a read as the reader role, so a LightRAG upgrade that adds setup to the read path fails the build. The `vector` extension is not trusted, so only a superuser can create it: the bootstrap superuser creates it once in `template1`, every database created empty inherits it, a copy carries it, and the writer's bootstrap statement finds it and does nothing.

## What stays on disk

| Item | Where | Engine paths that change |
|---|---|---|
| LightRAG stores | The generation's database | `engine()` takes the four PG storages for Bizmap graphs; textbooks keep the file storages |
| `snapshot.json` | Generation folder | Unchanged: the next batch plans from the previous generation's records |
| Keyword index | Generation folder | Also holds, per chunk, its native ID, content digest, source and position, per source its document ID, link, title and approval fields, and the people directory, so reads resolve hits without building `Corpus`; the build checks it, the read does not |
| `claims.json`, `ready.json`, `model-config.json` | Generation folder | `ready.json` loses `workspace` |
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

The load is a one-time engine command that Bizmap's `upgrade_data.py` runs per published graph while services are stopped, and that goes once production has run it. It creates the published generation's `gen_` database, opens one store at a time from the file generation, writes it with `COPY` in LightRAG's table layout (vectors as stored, chunk rows with the order and token counts from the text chunk store), skips the LLM response cache, builds each HNSW index after its rows under the name LightRAG looks for, and checks row counts and a sample of rows against the files before the generation's LightRAG store files are removed; its `snapshot.json`, keyword index and claims stay. It makes no base, so the first build after the move copies one with its reads paused, as above.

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

LightRAG never sets `hnsw.ef_search`, which stays at 40 while its vector query asks for 40 rows and `exclude` asks for more, so the engine sets `POSTGRES_SERVER_SETTINGS` to `hnsw.ef_search=200&hnsw.iterative_scan=strict_order`, which LightRAG passes to every connection it opens (a connection given these settings reports both, measured). `strict_order` keeps scanning while LightRAG's workspace and cosine threshold filters drop candidates; with `off`, queries filtered to half of a table at `ef_search` 40 returned fewer than 40 rows every time and recall@40 0.498, against 0.990 with `strict_order` (measured). It is set explicitly rather than taken from pgvector's default, which differs between versions. Deleting 10,000 of 110,000 rows took 0.05 s and the `VACUUM` after it 136 s; autovacuum runs in each candidate, and a copy carries what it has not yet reclaimed.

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
- **Backups.** Nightly per graph. Under the publication lock, briefly, Bizmap holds the published generation's folder like a read; outside it, `backup` dumps that generation's database while Bizmap copies the folder, both under temporary names renamed into place only when both finished, then Bizmap releases the hold. Nothing writes a published database, so the dump needs no snapshot. The whole backup holds the graph's backup lock shared; a take-down or a graph deletion drops the databases, which ends a running dump, then takes the backup lock exclusively before it deletes the graph's backups, so a backup's temporary files never outlive it. Two kept, owner-only. A restore recreates the generation's `gen_` database from the dump as the writer, restores its folder under the same name into a graph root that does not hold it, and saves `state.json` naming it.
- **Upgrades.** Minor versions by image digest; a major version by dump and restore per published database; pgvector by `ALTER EXTENSION vector UPDATE` as the superuser in `template1` and each database after the package moves.
- **Sizing.** A vector takes about 6 KB of table and 8 KB of index (measured at 100,000). A graph keeps two copies between builds (published and base) and three at the end of each batch; see [Open questions](#open-questions). `shared_buffers` keeps the published HNSW indexes resident.
- **Connections.** Each engine process caps its pool (`POSTGRES_MAX_CONNECTIONS`) at a few connections; `max_connections` covers Bizmap's readers and one writer per graph.

## Delivery

1. **Engine on Postgres** (product-advisor #50). PG storages for Bizmap graphs with a database per generation named from `--root`; the base rename and copy in `build-serve`, `copy-base` and `graph_base_missing`; the `generation-database drop` and `sweep` commands and `backup`; the read path's `initialize` override; corpus lookups; the `verify_chunks` replacement; the paths above removed; the load command; the benchmark script; CI with a Postgres service, a batch that copies its base and a read as the reader role; README and `docs/company-ontology.md` describing the storage.
2. **Bizmap.** The issue to file once this design settles, "Run graph storage on Postgres": the `postgres` service and pinned image reachable only from the engine, the three roles and their password files in the engine's settings root, the `vector` extension in `template1`, `retire` running `generation-database drop`, take-down and graph deletion dropping every database of the graph, drop before every removal of a graph root, `sweep` at startup, the paused `copy-base` on `graph_base_missing`, the load in `upgrade_data.py` with the recall check before the move is accepted, the nightly `backup` with its backup lock, and disk for the chosen option below.
3. **After the move.** Remove the load command and the rename commands; decide whether the `serve` pool still earns its place once a new process answers within the target.

## Open questions

- **Disk, for the owner to decide before step 1.** A graph holds three copies at the end of each batch (published, candidate, next base): about 60 GB for the unified graph today and about 180 GB at 58,000 records, plus WAL and two dumps (inferred). The production host's root disk is 98 GB with about 31 GB free today, so neither fits. The options: a larger data disk for the `postgres` volume, sized from the 58,000-record estimate (about 250 GB); or Postgres 18 on XFS or Btrfs with `file_copy_method = clone`, which makes `FILE_COPY` a reflink copy whose copies share unchanged blocks, so the copy takes seconds and the peak falls toward one copy and the batch's changes. The official `postgres:18` image offers the setting; neither the clone speed nor its disk use has been measured, and the host's filesystem is ext4.
- **Copy cost as the graph grows.** About 25 s per batch today and about 75 s at 58,000 records, about 37 minutes over a full build's 187 batches (inferred from the measured copy rate with a warm cache); a cold cache makes it disk-bound. The clone option above removes it.

## Evidence

| Script | Output |
|---|---|
| [`eval/postgres_hnsw.py`](../eval/postgres_hnsw.py) | [public, `m` 16](../eval/results/postgres/hnsw-public-m16.json), [public, `m` 32](../eval/results/postgres/hnsw-public-m32.json), [synthetic clustered](../eval/results/postgres/hnsw-synthetic-clustered.json), [synthetic nearly unclustered](../eval/results/postgres/hnsw-synthetic-spread.json); the two synthetic outputs come from an earlier revision of the script that fixed `m` 16 and `ef_construction` 64 and wrote no `data`, `m` or `ef_construction` keys (the clustered one no `spread`, which was 0.6) |
| [`eval/postgres_batch_transaction.py`](../eval/postgres_batch_transaction.py) | [states a reader saw while LightRAG inserted, and a killed connection under one and ten attempts](../eval/results/postgres/batch-transaction.jsonl) |
| [`eval/postgres_load.py`](../eval/postgres_load.py) | [load without model calls](../eval/results/postgres/load.json) |
| `CREATE DATABASE … TEMPLATE` and a schema copy of a 2.8 GB database, run by hand on a throwaway Postgres 17 | [database copy](../eval/results/postgres/database-copy.json) |
