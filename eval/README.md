# Evaluation

TL;DR: Run the frozen 15-question v2 source regression and the separate three-question body-evidence regression in both mix and naive. Every result must preserve its source identity, content, location, book scope, actual mode and 4,000-token response limit. Index/contents and heading-only hits fail a case even if another returned source is correct. These are development regressions, not held-out precision benchmarks.

## Three-book evaluations

| Fixture | Purpose |
|---|---|
| `three_book_cases.json` | Original v1 questions and annotations; unchanged historical failures remain failures. |
| `three_book_cases_v2.json` | Same 15 questions; explicit source-reviewed additions correct the pilot-question annotations. See the [annotation audit](../docs/source-annotation-audit.md). |
| `three_book_evidence_cases.json` | Three generalized review questions with source-checked body passages; tests lifecycle, pilot qualification and an all-book reoffer question. Contains no customer records or book text. |

Use a sealed private library with the matching query profile. Supply `OPENROUTER_API_KEY` through your secret mechanism, not command arguments:

```sh
export DATA_DIR="$PWD/data" PYTHONPATH=mcp
python eval/three_books.py data/libraries/<version> --cases eval/three_book_cases_v2.json --output data/comparison-v2.json
python eval/three_books.py data/libraries/<version> --cases eval/three_book_evidence_cases.json --output data/comparison-body.json
```

- Expected body passages for the three new questions were read before changing the filter. Both modes use k=5, the same original question and a 4,000-token final evidence limit. Positive cases require an expected source; negative cases require no hits. These criteria do not measure the relevance of every substantive result.
- The runner pins the corpus hash and records fixture, retrieval and evaluation versions. Use a new output file for a changed question set, query configuration or evaluation criterion; do not overwrite or resume an older passing result under stricter rules.
- Completed receipts are reused when resuming a matching interrupted run. Runtime failures and their uncertain charges remain separate; ready semantic failures are not retried until they pass. Each invocation has a $0.20 / 90-call limit. No index is built by the evaluator.
- See [body-evidence validation](../docs/evidence-filter.md) for the current local result and [deployed validation](../docs/three-book-validation.md) for production acceptance. Local results are not production acceptance.

The filter's local regression tests need the legacy reference PDF because the current server imports it. They make no provider calls:

```sh
export DATA_DIR="$PWD/data" PYTHONPATH=mcp
python -m pytest mcp/test_evidence_filter.py mcp/test_query_profile_reuse.py eval/test_three_book_annotations.py eval/test_stage_timing.py -q
```

Install the pinned `mcp/requirements.txt` and pytest in your local environment. The existing suite also has provider-backed legacy tests; do not describe an unexecuted paid test as passed.

## Historical single-book evaluations

Scripts that reproduce the measurements in [docs/experiments.md](../docs/experiments.md), and the recorded results of the pooled evaluation. Nothing here contains book text: questions are written by a model, results hold page numbers and section titles, and judgments hold a one-sentence reason.

All scripts except `seed_store_calls.py` and `stage_timing.py` need `BOOK_PDF` (the book's PDF) and `OPENROUTER_API_KEY`, and run with this directory's requirements:

```sh
uv run --python 3.13 --with-requirements eval/requirements.txt python eval/<script>.py
```

Caches go to `eval/.cache/` (git-ignored). A first run of a script that builds a server index takes about three minutes.

## Scripts

| Script | Measures | Cost |
|---|---|---|
| `labeled.py [--server DIR]` | Hit@1/3/5 of one server version on the situation and boundary sets, and how much of the synthesis set a single search reaches | One index build |
| `embeddings.py MODEL [--instruction TEXT]` | One embedding model on the situation set in Korean and English over a fixed pipeline; `MODEL` is `openrouter:<id>`, `st:<hf id>` (sentence-transformers, GPU if present), or `fastembed:<id>` | One book embedding per model |
| `pooled/make_questions.py` | Writes 30 questions from passages sampled across the book (`gpt-5.4-mini`) | Under a cent |
| `pooled/run_system.py NAME [--server DIR]` | Saves one server version's top 5 pages per question as `run_NAME.json` | One index build |
| `pooled/judge.py [--baseline NAME]` | Judges every new (question, page) pair blind (`gemini-3.5-flash`), then reports nDCG@5, the first result's grade, and the paired difference against the baseline with a bootstrap interval | Cents per new run |
| `seed_store_calls.py [--records N] [--audience M]` | The extraction, other model and embedding calls of an audience graph of `M` of `N` synthetic records built from scratch, without and with the unified graph's store as `seed_store`; run from the repository root with `PYTHONPATH=.` | None: a counting fake stands in for every model |
| `stage_timing.py --engine NAME=CHECKOUT [...]` | Each stage of one build batch of `--records` synthetic records (1 to 500, default 100) over a published generation of `--previous` records (at least 1, default 100), cold and warm, under each named engine checkout: count, wall seconds, summed seconds and peak concurrency, and the calls the fake model server answered; run from the repository root with `PYTHONPATH=.` and the engine's Python environment. The run fails if any engine leaves work remaining or omits a requested new record from the measured batch. An engine older than the stage timing needs it applied as a local patch | None: a local fake server answers every model call after a set latency (default 23 s a chat call, 1 s an embedding call); about 85 minutes |
| `resident.py reads (--records N --out DIR \| --generation DIR --settings DIR)` | A long-lived read process on a synthetic generation: open seconds, RSS after open and at its peak, the median and slowest of warm `search` and `answer` requests, and of `projects` commands each in a new process; `--records` first builds a generation of `N` records with synthetic claims (about 53 minutes for 3,200); run from the repository root with `PYTHONPATH=.` | None: stage_timing's fake server answers every model call |
| `postgres_hnsw.py N [SPREAD] [sweep]` | pgvector HNSW on `halfvec(2560)` for [graph storage on Postgres](../docs/graph-storage-postgres.md): bulk load and index build seconds, table and index size, recall@10 and @40 against an exact float32 search for `hnsw.ef_search` 40 to 400, insert, delete and `VACUUM` seconds, and recall when a second graph shares the table; synthetic vectors, or public text-embedding-3-large vectors with `BENCH_PARQUET` | None: a throwaway Postgres with pgvector; about 15 minutes at 100,000 vectors, 5 for `sweep` |
| `postgres_store_visibility.py` | The states a second connection sees while LightRAG 1.5.7 inserts four documents on its PG storages | None: fake model functions and a throwaway Postgres; seconds |
| `postgres_load.py` | Loads a small file generation into the PG storages with its stored vectors: model calls during the load, node and edge counts in both stores, and how many of four mixed queries return the same records and the same rank order | None: fake model functions and a throwaway Postgres; seconds |
| `postgres_clone.sh` | Seconds of `CREATE DATABASE … TEMPLATE … STRATEGY FILE_COPY` with `file_copy_method` `clone` and `copy`, twice each, from a checkpointed 4.9 GB and 19 GB one-table database, for [graph storage on Postgres](../docs/graph-storage-postgres.md); run with `bash` inside a PostgreSQL 18 container whose data directory is on XFS with `reflink=1` | None: a throwaway Postgres and generated rows; minutes, and space on the data volume for the 19 GB source plus a simultaneous 19 GB ordinary copy plus WAL |

The three Postgres scripts need `asyncpg` and `pgvector` beside the engine's requirements, and `pyarrow` for `BENCH_PARQUET`; their outputs are in `results/postgres/`.

`sets.py` holds the hand-labeled question sets; `common.py` holds page extraction, OpenRouter calls, and loading any version of `mcp/server.py`.

## Compare a change

1. Save the current server's results: `python eval/pooled/run_system.py before`.
2. Make the change in `mcp/server.py`, or point `--server` at a directory with the other version.
3. Save the changed server's results: `python eval/pooled/run_system.py after`.
4. Judge and compare: `python eval/pooled/judge.py --baseline before`.

The judge reuses earlier judgments, so only pages the new run brings in are judged. Keep `questions.json` fixed across a comparison; writing new questions resets what the scores mean.

## Recorded results

`results/pooled/` holds the 30 questions, the runs of the nine chunking variants in docs/experiments.md, 315 judgments, and `spot_check.md`: 20 judgments sampled for a person to check against the book, since LLM judges grade more leniently than people.

Privacy note: Public bibliographic labels and aliases were anonymized without changing evaluation questions, expected source chunk identities or private historical receipts. Original fixture bytes remain only in the private recovery snapshot; public fixture hashes therefore differ from pre-anonymization receipts. New evaluations must use fresh output files.
