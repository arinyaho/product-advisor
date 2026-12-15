# Graph storage on Postgres

## Summary

Bizmap graphs (each workspace's unified graph and each audience's knowledge base graph) keep their vectors, knowledge graph and key-value stores in Postgres with pgvector, through LightRAG 1.5.7's `PGVectorStorage` (`HNSW_HALFVEC`), `PGTableGraphStorage`, `PGKVStorage` and `PGDocStatusStorage`. Private textbooks stay on files. The decisions, each argued in its section:

| Question | Decision |
|---|---|
| Generation model | Each generation is its own Postgres database, written only while it is a candidate and never after it is published. `state.json` stays the one record of which generation is published. |
| Copy | Use PostgreSQL 18 with `file_copy_method = clone` on XFS created with `reflink=1` or on Btrfs. Each incremental batch uses `CREATE DATABASE … TEMPLATE … STRATEGY FILE_COPY` twice. It clones the previous generation's base into the candidate, then clones the candidate into its own base before publication. Neither template has readers. A single 19 GB clone took 0.40 s and 0.32 s in two warm-cache trials. |
| Reads | `search` and `answer` read immutable published databases. `projects` reads the generation's evidence file. Incremental batches read graph rows by changed key and affected reference. |
| Files | The generation folder keeps `snapshot.json`, the keyword index (which gains the corpus lookups reads need), `claims.json`, `project-evidence.json`, `model-config.json` and `ready.json`; it holds no LightRAG store. |
| Deletion | Sweeps drop retired databases once folder holds end. Take-down purges databases and backups before rebuilding. Tombstones defer graph deletion until workers exit. |
| Disk | Reserve full database sizes for each published pair, concurrent builds and all retained generations. Allow separately for migration, backups in progress and WAL on their respective volumes. |
| Moving production | Decided: load each published generation into its database with its stored vectors, calling no model. The load also copies the base; about 2 hours of downtime. |
| HNSW | Keep 2,560-dimension `halfvec`, `m = 16`, `ef_construction = 64`, `hnsw.ef_search = 200` and `hnsw.iterative_scan = strict_order`. Measured recall@40 was 0.984 on public embeddings and 0.586 to 1.000 on synthetic sets. Verify production recall at migration. |
| Read latency | Engine time of a search, model round trip excluded, under 1 s in a warm process and under 2.5 s in a new one, flat in graph size. |
| Operations | Only the engine connects to the internal Postgres service. The web service holds the reader credential. The index worker holds administrator and writer credentials and backs up published databases nightly. Readers and writers on clones both override LightRAG storage initialization. |

Except for the clone trials, measurements ran on a shared multi-core Linux server, Postgres 17.11 with pgvector 1.0.0 from the PGDG packages on the official `postgres:17` image, asyncpg 0.32 and Python 3.12. Scripts and raw outputs are listed under [Evidence](#evidence).

## Scale

Production holds 18,602 published records of 57,910 sources; its generation is 29 GB (vector stores 25.8 GB), about 20 GB as Postgres tables and indexes. The synthetic generation of #50 at production ratios has, per record, 5.2 chunks, 24 entities and 39 relations, and its vector store sizes scale with production's by the record ratio, so 18,602 records hold about 1.2 million vectors and the full corpus of about 58,000 records about 3.8 million, about 60 GB in Postgres (inferred). At those ratios a full batch of 500 records writes about 34,000 vectors: its new chunks and every entity and relation it creates or merges, since a merge re-embeds the description (inferred).

## Generation model

A published generation must never change under a running read, and a batch must publish whole or not at all (#50 criterion 4). LightRAG's PG storages commit store by store: inserting four documents, a reader polling another connection saw 17 distinct states, among them the whole graph with its vectors before any document was marked processed (measured, `eval/postgres_store_visibility.py`). User queries open only published databases. While the generation remains published, `_run_with_retry` resets the pool and retries on a fresh autocommit connection. Stock LightRAG PG stores call `ClientManager.release_client` in `finalize`. The engine closes its own pools after the last store finalizes.

**Names.** A graph root holds `graph-id`, 16 lowercase hex characters written when Bizmap creates the root. A generation's database is `g`, that identifier, `_gen_` and the folder's 32-hex name (54 characters, under Postgres's 63); its base is the same with `_base_`. Every database of a graph shares the prefix `g` and the identifier, so the graph's databases can be found and dropped without its folders. The engine finds the names from `--root` and its graph root, checks them against `^g[0-9a-f]{16}_(gen|base)_[0-9a-f]{32}$` before any statement, and writes them as quoted identifiers; no other text reaches a statement as an identifier. A copy of a graph root would share its databases, so Bizmap never copies one, and a restore brings back `graph-id` with the root.

**A batch.** `build-serve` takes a batch with its `previous` generation P and its candidate C:

| Step | Engine |
|---|---|
| Start | Creates C's database with `CREATE DATABASE … TEMPLATE` P's base `STRATEGY FILE_COPY`; nobody connects to a base, so the template rule always holds. With no `previous` it creates an empty database |
| Build | Writes C's database through LightRAG with the [initialization path](#engine-commands-and-roles) for its database, then closes its stores; on a failure it drops C's databases before it answers, and the next attempt copies P's base again |
| End | Closes every connection it holds to C's database (LightRAG's stores and its own client for the checks and cache SQL), copies C's database to C's base the same way, then truncates `LIGHTRAG_LLM_CACHE` in C's database, before it replies |

A template must have no other session. Bases reject connections. A leaked session on C makes the clone fail and the engine discards C. Bizmap runs `waiting_sources` after the reply using only C's files. P's base remains usable if C is discarded. C's base keeps the response cache for the next batch (#50 criterion 5).

`KeptEngine` retains models and settings. Each batch gets a fresh LightRAG instance because `initialize_storages` skips a finalized instance. A missing generation, a profile change or a manifest without content starts an empty database.

**Clone cost.** Each `FILE_COPY` requires PostgreSQL 18 with `file_copy_method = clone` and a data directory where `copy_file_range` shares file blocks. Use XFS created with `reflink=1` or Btrfs. On ext4 the operation falls back to a full copy, so ext4 is unsupported for the data directory.

On 2026-12-16, PostgreSQL 18.6 (`postgres:18`, `max_wal_size = 20GB`) ran on Linux 6.8 with a loop-mounted XFS image (`reflink=1`) stored on the host's ext4 `/home` LVM volume. The source database held one unindexed table with a 960-character text field per row. At each size the script ran `CHECKPOINT`, timed two warm-cache `CREATE DATABASE … TEMPLATE … STRATEGY FILE_COPY` calls per method and dropped each copy after timing it.

| Source database | Rows | `clone` runs (s) | `copy` runs (s) |
|---|---:|---:|---:|
| 4.9 GB | 5 million | 0.11, 0.17 | 4.57, 4.59 |
| 19 GB | 20 million | 0.40, 0.32 | 19.95, 16.57 |

Measure both clones on the deployment volume with the batch's writes in place. The checkpoint before copying can flush dirty buffers. The [trials](#evidence) did not cover a cold cache, HNSW indexes, fragmentation after writes across many cloned generations or a non-loop XFS volume.

**Publication.** The index worker takes a per-graph lock before creating C's folder or database and holds it through publication or discard. Every sweep takes the same lock before reading state and keeps it through the drops. Acquire this lock before the publication lock whenever both are needed. Under the publication lock, `publish_batch` revokes new reader connections to P, saves `state.json` naming C, enables reader access to C and retires P. After an error, reread state before discarding anything. If the save succeeded, retain C and its base and retry the access grant. Readers holding P's folder lock can finish.

**Retirement and sweeps.** At job start, under both locks, retire `unpublished_generations` before capture or any early return, including empty and unchanged builds. Release the publication lock before sweeping. Sweep again before each batch, after publication and during nightly backup. Drop failed candidates outside the publication lock before removing their folders. The take-down below is the only drop under the publication lock.

With candidate creation excluded, `generation-database sweep` preserves the published pair, drops all other bases and drops retired databases only when their folders are gone. A reader or backup can delay retirement until `release_generation` removes the folder. Use `DROP DATABASE … WITH (FORCE)` for stray sessions and retry failures at the next sweep (#50 criterion 4).

**Take-down.** Under the publication lock, Bizmap queues a rebuild from scratch, writes a fresh token to `takedown`, saves `state.json` as `rebuilding`, retires the published folder and clears response stores and build requests. The web service returns without waiting for the worker and wakes it; the worker stops the graph's running build and revokes reader `CONNECT` before any other job of that graph. Until it has, the web credential can still connect to retired P, so refuse reads and backups while rebuilding or whenever the token differs from `takedown-dropped`, even if a crash left the old publication in state.

Under the per-graph and publication locks, `run_graph_job` resolves any token mismatch before taking the build token. Complete interrupted unpublication, run `generation-database publish` to revoke reader `CONNECT` across the graph and verify the reader lacks effective `CONNECT` on every matching database. Only then run `drop-graph` to purge databases and backups and record the token in `takedown-dropped`. On failure leave the mismatch and retry before building.

**Graph deletion.** Bizmap writes `graph-id` when it creates a graph root. Every removal of a root first writes a tombstone holding the graph's job kind, job key and `graph-id`, then removes the root: in the index worker (`run_graph_job`'s cleanup of a deleted audience) and in the web service (`Audiences.delete`, which requests a stop and removes the root without waiting for shutdown, and the orphan cleanup in the `Audiences` constructor), without touching Postgres. The index worker's sweep with the tombstones, at its startup and at the start of every build job, drops a tombstoned graph's databases with `drop-graph` under the per-graph lock only when the jobs table shows no running or stopping job for that key, `access.audience(key)` is `None`, and no live root carries that `graph-id`; it deletes the tombstone once no database with the prefix remains, and a failed drop keeps it. A tombstone the web service writes for a live graph is therefore ignored. `upgrade_data.py` runs with services stopped, so it runs `drop-graph` itself before its `rmtree`.

## Engine commands and roles

Bizmap never connects to Postgres: the engine owns storage, Bizmap passes generation folders and graph roots and never connection settings, and every Postgres operation Bizmap needs is an engine command. The internet-facing web service runs only read commands, records take-downs and tombstones, and holds only the reader's password; the index worker, which runs builds, holds the writer's and the administrator's.

| Command | Role | Does | Run by the index worker |
|---|---|---|---|
| `build-batch`, `build-serve` | Writer, administrator for creating, copying and dropping | The batch steps above | For each build job |
| `generation-database drop` | Administrator | Drops a generation's database and base; nothing when neither exists | Before it removes a failed candidate's folder |
| `generation-database sweep` | Administrator | Applies the locked [retirement rules](#generation-model) or processes tombstones | Per graph at job start, before batches, after publication and nightly. Process tombstones at startup and job start |
| `generation-database drop-graph` | Administrator | Drops every database with the graph's prefix | In `run_graph_job` when the take-down token is not yet dropped, for a tombstone that passes its checks, and in `upgrade_data.py` |
| `generation-database publish` | Administrator | Reconcile grants with publication state and verify revocation on take-down | Publication, take-down, load, restore and startup recovery |
| `backup` | Administrator | `pg_dump -Fc` of a published database into a temporary name in the graph's backup folder | Nightly, as under [Operations](#operations) |

| Role | Rights | Used by |
|---|---|---|
| Administrator | `CREATEDB`, member of the writer role (so it acts as owner of every database), member of `pg_signal_backend` for `DROP DATABASE … WITH (FORCE)` | The index worker's copies and drops, `sweep`, `drop-graph`, `backup` |
| Writer | Owner of each database and its `public` schema | Builds and restores in the index worker |
| Reader | `CONNECT` on published generations, `SELECT` on required tables only, `default_transaction_read_only`, `statement_timeout` 30 s | `search`, `answer` and `serve` in the web service |

Roles and passwords live only in the engine's configuration, one owner-only file per role; each command reads only the roles it uses.

Create each database with the writer as owner and `ALLOW_CONNECTIONS false`. Revoke `CONNECT` from `PUBLIC` and the reader before enabling connections for the writer on generation databases. Leave bases closed. Grant table reads explicitly, excluding `LIGHTRAG_LLM_CACHE`. Only grant reader `CONNECT` after cache truncation, successful checks and publication in `state.json`. For a batch, revoke P's reader grant before switching state. Establish read sessions under the publication lock so existing sessions can finish. Restore P's grant on a failed save only if P remains published and no take-down is pending. Apply the same checks under both locks on restart. A missing grant fails closed.

| Open path | LightRAG 1.5.7 initialization |
|---|---|
| Empty database | The bootstrap superuser installs `vector` in `template1`. Run normal writer setup once and record the schema version, workspace and embedding configuration in a singleton row. Validate and stamp loads and restores before cloning. |
| Clone writer and published reader | Check the singleton against the engine configuration and reject a mismatch for offline migration. Override `initialize` on all four PG stores to bind the engine's pool and workspace directly. Skip `ClientManager.get_client`, `initdb`, `check_tables` and its legacy cache probe, vector `setup_table` and its workspace `COUNT(*)`, index DDL and graph edge normalization. |
| Runtime and close | Register the vector codec and session settings on every connection, preserve namespace flush locks, retries and vector flushing, and bypass client-manager release for engine-owned pools. |

## What stays on disk

| Item | Where | Engine paths that change |
|---|---|---|
| LightRAG stores | The generation's database | `engine()` takes the four PG storages for Bizmap graphs; textbooks keep the file storages |
| `snapshot.json` | Generation folder | Unchanged: the next batch plans from the previous generation's records |
| Keyword index | Generation folder | Also holds, per chunk, its native ID, content digest, source and position, per source its document ID, link, title and approval fields, and the people directory, so reads resolve hits without building `Corpus`; the build checks it, the read does not |
| `claims.json`, `project-evidence.json`, `ready.json`, `model-config.json` | Generation folder | `project-evidence.json` holds the evidence of the project list, written by the build; `ready.json` loses `workspace` |
| `graph-id` | Graph root | New: the prefix of the graph's databases |
| LLM response cache | The base database | Copied from batch to batch, truncated in every published database |
| `extraction-responses.json`, `claim-responses.json` | Beside the folders | Store reusable replies by input version as described below |

| Engine path | Becomes |
|---|---|
| `shutil.copytree` of the previous generation, `retarget`, `STORE_FILES`, `written_once` | The clone from the previous base |
| `KeptEngine` holding the stores between batches | Holds the models and settings; the stores reopen per batch |
| `seed_responses`, `point_seeded`, `drop_prompts`, the cache pruning in `building` | SQL on `LIGHTRAG_LLM_CACHE`: inserts keep the stored `create_time`, which LightRAG's upsert would restamp, and write `original_prompt` empty, since PG upserts require the field |
| `verify_chunks` | See below |
| `build_generation` counts | Carry counts in the base and apply insert and delete deltas |
| `open_index`, `try_initialize_namespace` | A connection to the generation's database |
| `validate_checkpoint`, `resume` | Gone: an interrupted batch's candidate is dropped and the batch runs again on a new base |

**Batch reads.** During load or a full build, initialize counts, evidence and indexed lookups in the database. Each clone inherits them. Capture old and new keys on every mutation, including deletes, tracking updates and implicit endpoints. Use the union of old and new references for invalidation. The bound covers graph queries including setup, claims, responses and verification. Snapshot planning and serialization of complete output files still scale with file size.

| Path | Incremental work |
|---|---|
| [Project names](../company_context/project_claims.py) | Maintain Project membership by node ID and a reverse index from every entity to its documents. Fetch nodes by changed ID. For changed documents and documents affected by membership changes, intersect `full_entities` rows with membership, sort and apply `MAX_NAMES`. Recheck claims for changed inputs and pending retries. |
| [Project evidence](../company_context/private_slack_graph.py) | Refresh entities touched by node, tracking, chunk, title or OCR changes even when their type stays Project. For those Projects only, union node `source_id` with all `entity_chunks` IDs and resolve those chunks to rebuild `sources` and `typed`. Remove departed Projects. Update records, names, waiting status, failures, filed claims and quote positions for affected sources. Carry untouched entries forward and export `project-evidence.json`. |
| Evidence failure | Persist dirty IDs in the base until their evidence is complete. On failure omit the evidence file and retry those IDs in the next clone. Discard C if invalidations cannot be saved. |
| [Extraction responses](../company_context/context.py) | Keep a byte-offset index for the response files and append versioned entries. Index reusable replies by source, document digest and extraction settings. Seed incoming documents by input version. For changed chunks follow `llm_cache_list` by key and update the reverse cache-key lookup. Repoint shared keys to surviving chunks and prune keys without users. Save only changed source entries before truncation. |
| Withdrawal | Before `withdraw`, collect chunk IDs from tracking rows and `source_id` for affected entities and relations. Subtract all withdrawn chunks and batch-fetch `llm_cache_list` for the remaining IDs. Restore missing extraction rows in C by key from P's indexed `extraction-responses.json` versions, preserving `create_time` and setting `chunk_id` to a retained chunk that uses the key. Discard C if any required extraction is unavailable. |
| Unpublished work | Stage reply versions under C's ID without overwriting P's entries. Clone P's source-to-version map into C and update changed keys only. Use the map selected by `state.json` on restart. On discard remove C's staged versions. Skip unaffected chunks. Apply the same rule to claim replies with Project names and read stage in the key. Prune withdrawn versions on publication and purge on take-down. |

**Verification.** Replace `verify_chunks` on both the previous and candidate stores with checks of changes against the verified base. Verify all rows on initial build and load. Reject any discrepancy.

| Scope | Required check |
|---|---|
| Added or changed documents | Read only their chunks and `doc_status` by ID. Check exact content, processed status and exact chunk membership. For removed or replaced IDs check that obsolete status and unshared chunks are absent. |
| Changed nodes and edges | Check that each surviving row cites at least one chunk and that every cited ID exists in the candidate corpus. Include placeholder endpoints that `upsert_edge` creates with only `entity_id`. |
| Withdrawn chunks | Maintain indexed reverse lookups from chunk ID to nodes, edges, `LIGHTRAG_ENTITY_CHUNKS` and `LIGHTRAG_RELATION_CHUNKS` as rows change. Check every withdrawn ID for surviving references, including those in rows the batch did not write. |

**CI acceptance.** Apply the same edit and withdrawal to small and large clones differing only in unrelated records. Trace SQL from writer initialization through base creation, including retries on an identical failure schedule. Require equal query counts and equal rows examined, including rows filtered out in execution plans. Fail on migration probes or full graph scans. Change a Project's tracked chunks without changing its type, discard a candidate after saving replies, then retain the original text on retry. Compare evidence, counts and replies with a clean build.

## Moving production

Load each published generation directly with its stored vectors and no model calls. `eval/postgres_load.py` checked the mapping: a small file generation written through the PG stores with its stored vectors made no model call, both graphs held 43 nodes and 40 edges, and four mixed queries returned the same entities, relations and chunks from Postgres as from the files, in the same order apart from one query whose relations LightRAG ranks equal (same degree and weight): those came in each store's own order, insertion order in NetworkX and key order in Postgres (measured). The passage comparison under [HNSW](#hnsw) therefore compares the file generation with the loaded one in rank order and reports such ties.

With services stopped, run the load command per published graph. Write `graph-id`, create the database and stream one file store at a time through `COPY` in LightRAG's layout. Preserve chunk order, token counts and `llm_cache_list`. Leave the database cache empty. Index and verify the published extraction replies against the chunks, filling gaps from the file cache. Build each HNSW index under LightRAG's expected name. Keep the snapshot, keyword index, claims and Project evidence. Verify counts, sampled values and [production recall](#hnsw) against the files before removing LightRAG stores. Clone the base and enable reader access only after verification. `eval/postgres_load.py` used upserts, so step 1 must test the `COPY` path separately.

| Unified graph at 18,602 records | Estimate (inferred) |
|---|---|
| Open the vector stores one at a time | About 9 minutes; peak memory about 43 GB for `vdb_relationships`, 2.85 times its 15 GB file |
| `COPY` about 1.2 million vectors and the key-value and graph rows | About 5 minutes (100,000 vectors took 6.3 s) |
| Build the three HNSW indexes (about 0.1, 0.4 and 0.7 million rows) | About 1 hour with 8 parallel workers and `maintenance_work_mem` at 8 GB, as the benchmark ran (100,000 public text embeddings took 236 s); a smaller setting spills the graph build and runs longer |
| Verify, then clone the base | About 10 minutes for verification. Time the indexed database clone during the load test. |
| Downtime | About 2 hours: no build or read of any graph while `upgrade_data.py` runs; audience graphs add time in proportion to their size |
| Disk during load | Add the 20 GB unified database and 20 GB base to previously loaded pairs. Keep the 29 GB source on its original volume through verification. See [Operations](#operations) for overlapping allocations. |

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

- **Service.** Build the PostgreSQL 18 service from the official `postgres:18` image pinned by digest with the PGDG `postgresql-18-pgvector` package pinned by version. Attach it to Bizmap's internal engine network without publishing a port.
- **Data directory.** Bind-mount a directory on XFS created with `reflink=1` or Btrfs. Set `file_copy_method = clone` on the server. Before loading graphs, check `SHOW file_copy_method` as the administrator and verify that `copy_file_range` shares blocks on the mounted filesystem. Reject ext4 for Postgres data because it performs a full copy. Dumps can stay on `/home`.
- **Credentials.** Each role's password is an owner-only file in the engine's private settings root, mounted only where the engine runs; Bizmap's own code reads none of them. The engine reads its role's connection settings from that root under the same checks as the model keys, sets them in its own process environment for LightRAG's client, and never writes them to a generation, reply or log. LightRAG logs SQL and row data on a failed statement; the engine sends LightRAG's output nowhere, and its failure log records frame names only.
- **Backups.** Nightly, under the publication lock, the index worker takes the shared backup lock, holds the published folder and opens the selected extraction reply files so pruning cannot invalidate the copy. Release the publication lock, dump the database and copy the folder, `graph-id` and selected replies into a temporary directory. Rename the complete directory into place or remove incomplete files. Close the reply files and release the shared backup lock **before** calling `release_generation`, which reacquires the publication lock. For take-down or deletion, `drop-graph` stops any dump and takes the backup lock exclusively to delete all backups, including temporary files. Keep two owner-only backups per graph on `/home`, mounted only by the worker.
- **Restore.** In an empty graph root, restore `graph-id`, the generation folder under its original name and the extraction replies. Restore the database under the [access rules](#engine-commands-and-roles). Rebuild the reply index and version map, verify the data, clone the base, save `state.json` and grant reader access.
- **Upgrades.** Minor versions by image digest; a major version by dump and restore per published database, each restored as above with its base created before any read; pgvector by `ALTER EXTENSION vector UPDATE` as the superuser in `template1` and each database after the package moves.
- **Sizing.** Count each database at full size even when blocks are shared. Sum the following across graphs and group by physical filesystem. The examples assume a 20 GB database and dumps at 45% of database size.

| Allocation | Postgres volume | Graph, backup and collection volumes |
|---|---|---|
| Published | Database and base (40 GB) | Generation folder and response stores |
| Each active batch | Candidate and base at projected size (40 GB before growth), plus temporary work | Candidate folder and staged replies |
| Retired or failed | Every database and base awaiting removal (20 GB each) | All remaining folders, including each reader or backup hold |
| Migration or restore | Each completed pair stays allocated. Add the incoming pair and index build scratch space. | Keep all remaining source files and restore inputs through verification, plus converted folders |
| Nightly backup | Include the held generation if retired | Two retained backups plus one temporary backup per active dump, including folders and extraction replies (27 GB for three dumps alone) |
| WAL and collection | Reserve WAL separately from database space. Use at least the 8 GB `max_wal_size` target plus headroom for checkpoint overruns and retained WAL. | Keep 100 GB free on `/home` for collection |

**Admission.** For a first build estimate from input records at [production ratios](#scale) (about 65 vectors per record at 14 KB each), adding measured empty schema, non-vector data, folder sizes and a growth margin from a representative sample. For later batches add projected additions and rewrites to the engine's measured size. Use source counts for loads and recorded database size for restores. Refuse work without a size estimate.

Under one host-wide lock, check free bytes against outstanding reservations and reserve all additional space atomically before each batch, load, restore or backup. Combine requirements on shared filesystems. Cover unallocated portions of full-size clones, concurrent WAL growth and temporary files. Recheck before cloning a base and reserve any increase or abort. Convert reservations to measured usage on completion, release unused space after cleanup and reconcile abandoned reservations on restart. Record refusals in `graph-failures.log` and graph status. Always allow sweeps.

- **Connections.** Each engine process caps its pool (`POSTGRES_MAX_CONNECTIONS`) at a few connections; `max_connections` covers Bizmap's readers and one writer per graph.

## Delivery

1. **Engine on Postgres** (product-advisor #50). Implement the [commands and roles](#engine-commands-and-roles), both initialization paths, corpus lookups, incremental checks and migration benchmarks. Update the README and `docs/company-ontology.md`. Run the bounded-read test and authorization tests against Postgres in CI.
2. **Bizmap.** Deploy the pinned service and credentials, enforce [space reservations and backups](#operations), and implement [publication and cleanup](#generation-model) in the index worker and web service. Run the load and production recall checks in `upgrade_data.py` before accepting the move.
3. **After the move.** Remove the load command and evaluate the `serve` pool against the latency target.

| Acceptance test | Required result |
|---|---|
| Reader authorization | With the web credential, deny connections to every base and to C before and after truncation until publication. Deny new connections to retired P once retirement or the take-down's revocation has run, cache reads on published C and writes to all tables. After a take-down with the worker stopped, verify search and answer refuse the graph by token while the web credential can still connect, and that starting the worker revokes `CONNECT` before the graph's next build. Allow search and verify `exclude` hides excluded sources (#50 criterion 3). Restart between state save and grant and verify access recovers only for C. |
| Withdrawal after migration and restore | Run once after load and once after restore with empty base caches. Withdraw one of two sources sharing an entity and relation in the first batch. Verify that only affected reply keys are read and compare both rebuilt descriptions and citations with a clean build of the retained source. |
| Web take-down | With only reader credentials, interrupt take-down after writing the token. Verify reads fail even with stale state. Force revocation failure and verify the worker leaves the token pending. Retry and confirm reader access is revoked before purge and the token acknowledged only after purge. |
| Take-down during backup completion | Pause after the dump with the shared backup lock held. Start take-down and let the worker wait for exclusive access under the publication lock. Resume backup completion. Both operations must finish without deadlock or leftover files. Repeat with a failed copy. |
| Sweep during publication | Pause after C's base is created and start a nightly sweep. It must wait. Publish, release the lock and sweep again. Both sweeps preserve C's pair and the next batch clones C's base. Hold P open and verify its database survives until release. |
| Sweep after discard | Repeat with discard. P's pair survives and the next batch clones P's base. No C database remains after cleanup. |
| Crash and stop | Leave an unpublished folder, then run unchanged and empty jobs. Both retire it before returning. A tombstone waits through `stopping` until shutdown and the deletion checks pass. |
| Concurrent admission | Give two jobs space for only one pair. Only one starts. Repeat with multiple retained generations and a temporary backup on a shared volume. |

## Evidence

| Script | Output |
|---|---|
| [`eval/postgres_hnsw.py`](../eval/postgres_hnsw.py) | [public, `m` 16](../eval/results/postgres/hnsw-public-m16.json), [public, `m` 32](../eval/results/postgres/hnsw-public-m32.json), [synthetic clustered](../eval/results/postgres/hnsw-synthetic-clustered.json), [synthetic nearly unclustered](../eval/results/postgres/hnsw-synthetic-spread.json); the two synthetic outputs ran at `m` 16 and `ef_construction` 64 and carry no `data`, `m` or `ef_construction` keys (the clustered one no `spread`, which was 0.6) |
| [`eval/postgres_store_visibility.py`](../eval/postgres_store_visibility.py) | [states a reader saw while LightRAG inserted](../eval/results/postgres/store-visibility.jsonl) |
| [`eval/postgres_load.py`](../eval/postgres_load.py) | [load without model calls](../eval/results/postgres/load.json) |
| [`eval/postgres_clone.sh`](../eval/postgres_clone.sh), run with `bash` inside a PostgreSQL 18.6 container whose data directory is on XFS with `reflink=1` | [clone and copy seconds](../eval/results/postgres/clone-xfs.txt) |
| `CREATE DATABASE … TEMPLATE` and a schema copy of a 2.8 GB database, run by hand on a throwaway Postgres 17 | [database copy](../eval/results/postgres/database-copy.json) |
