# Project claims

## Summary

A graph build adds a claim stage after entity extraction. For every source that names a Project entity, the chat model reads that source's chunks and states the Project's formal name, total period and other names, each with the sentence it comes from. The engine keeps a claim only when that sentence appears in the chunk, records with each source's claims the digest of the stage that made them, and stores them beside the generations so that any later build reuses them. The `projects` command groups Project entities into 사업 using the claims, and returns each 사업 with its formal name, period and other names, and a quote and source for each value. The claim stage has its own version: a change to it reruns the stage without changing the graph's profile, so the graph is not rebuilt, and each source keeps its earlier claims until it is read again. A failed claim call does not fail the batch; the generation is published with its entity extraction, and the sources left unread wait for a later batch. Each source's claims are appended to a journal beside the store as soon as its windows are answered, and `index/progress.json` counts each answered claim call, so a caller sees a long stage move and a batch stopped part-way keeps the claims of every source it finished. A request with `read_claims` false skips the stage for that call and publishes a generation without claims, for a graph whose projects are never read.

| Decision | Reason |
|---|---|
| A request can turn the stage off for one call | A caller that never reads `projects` from a graph, such as a shared knowledge base, would otherwise pay for claim calls that nothing reads. |
| A separate stage, not more entity extraction guidance | LightRAG summarizes an entity's description when entities merge, so a value placed there loses its sentence and source. A change to the entity prompt also rebuilds the whole graph. |
| The stage reads a whole source, not one chunk | A document often states the period on a page that does not name the 사업. Reading the source's chunks together, with the Project names the source holds, lets the model attribute it. |
| Only sources that name a Project | Claims are about Projects, so other sources cost nothing. |
| Grouping happens in `projects`, from stored claims | Grouping is a deterministic function of the graph and the claims, so it needs no storage and changes with no rebuild. |
| Two names join only on a quote | A person checks each 사업 in Bizmap, so every join must point at a sentence that states it. |
| A failed claim call publishes the batch and reports `claims_error` | Claims are a layer derived from the published graph and can be read again over it. Failing the batch would discard up to 3,000 chunks of paid entity extraction for them. |
| A source whose read failed waits behind the sources not yet tried | The model client refuses calls after a failure, so a source whose call always fails would otherwise come first in every batch and keep every later source unread. |
| Each source's claims carry the stage that made them | A stage change would otherwise blank every 사업 for as many batches as the claim budget needs to read its sources again. |
| Each source's claims are appended to a journal when its last window is answered, and the store is rewritten once when the stage ends | A caller that stops a long stage, as a stall watchdog does, would otherwise lose every read the stage paid for, and the next batch would ask the same sources again. Rewriting the whole store for each source instead would write it once per source while the event loop waits. |
| A failed write of a source's claims or of `index/progress.json` does not fail the batch | As with a failed claim call, failing the batch would discard its entity extraction, and the stage's last write still stores every source it read. |
| A batch stores its extraction responses before the stage starts | A stop, a crash or a stall watchdog during a long stage would otherwise discard up to 3,000 chunks of paid entity extraction with the batch. |
| Claims are stored beside the generations, as entity extraction responses are | A rebuild from scratch and a batch retried after a failure reuse the claims already paid for, through one store that every build reads. |
| `remaining` counts only records, and `claims_remaining` the sources still to read | A caller checks that the records indexed and the records left add up to the records it sent. |

## Claim

A claim is one statement about one Project entity, taken from one chunk.

| Field | Meaning |
|---|---|
| `source_id` | The record the chunk belongs to. |
| `chunk_id` | The corpus chunk (`source-` and 32 hex digits) whose text holds the quote. |
| `project` | The Project entity's name as the graph holds it, one of the names the model was given. |
| `attribute` | `formal_name`, `total_period` or `alias`. |
| `value` | For `formal_name` and `alias`, the name as written. For `total_period`, `{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}`; a month without a day takes the first day for the start and the last day for the end. |
| `quote` | The sentence, copied from the chunk, that states the value. |

A claim is kept only when all of these hold. Otherwise the engine drops it and counts it in `claims_dropped`, which the `build-batch` reply and `ready.json` carry.

| Check | Rule |
|---|---|
| Quote | After NFKC normalization, which folds full-width characters, and collapsing whitespace, the quote is a substring of the chunk's text and holds at least 8 characters. The claim keeps the quote and its name value in that form. |
| Project | `project` is one of the names the request listed, compared as Grouping compares names, and the claim keeps the listed name. |
| Name value | For `formal_name` and `alias`, the value appears in the quote. |
| Period value | For `total_period`, the start's year and month, and the end's year and month, each appear in the quote as a year followed by that month, after `.`, `-` or `/` (`2026.04`, `2026-4`, `2026/04`) or between `년` and `월` (`2026년 4월`), and start is not after end. A year and a month standing apart do not count, since a sentence such as "2026년 4개 기관이 2028년 12개 과제를 완료한다" holds every number of a period it does not state. |
| Annual period | A `total_period` whose quote holds an annual marker (`N차년도`, `N차연도`, `N년차`, `당해연도`, `연차`, with spaces allowed inside) and no total-period phrase is dropped, since it states one year's period. A total-period phrase is `총` or `전체`, then optionally `사업`, `수행`, `연구` or `협약`, then `기간`, with spaces allowed between them, so `총괄`, `총사업비` and `전체회의` are not one. |

## Stage

### When it runs

`build-batch` runs the stage after `context.build` returns and the batch's extraction responses are stored in `extraction-responses.json`, and before it writes `ready.json`. A source needs claims when one of its documents names a Project entity (`full_entities` of its document IDs, filtered by `entity_type` Project) and the claims store holds no entry for it made under the current stage digest from the same document IDs about the same Project names. A source whose names change, as when a merge makes one of its entities a Project, is read again about its new list. A source with no Project entity has no entry.

The stage takes the sources that need claims until their chunks reach 3,000, taking at least one source: first those it has not tried under the current stage, in batch order, then those whose last read under it failed, the longest-failed first, so that one failing source cannot keep another failed one unread. Every window of every source it takes shares the `--parallelism` pool, so a long document does not read its windows one at a time while the pool idles. The reply's `claims_remaining` counts the sources that still need claims afterwards, and the caller calls `build-batch` again until it is 0. `remaining` keeps counting only records left for later batches. A call whose records are all unchanged rebuilds no LightRAG index and only runs the stage, so a new stage digest fills existing graphs in batches.

A request with `read_claims` set to `false` skips the stage; the field defaults to `true`, and any value other than a boolean fails the call as `slack_graph_failed` before any model call. The batch sends no claim call and writes no `claims.json`, so no claim read from a source's earlier text reaches the generation after an edit or a redaction. It adds no entry to `claim-responses.json`; when the store or its journal exists, it rewrites the store as a batch with the stage on does, so the sources its request no longer holds leave with their quotes. The reply and `ready.json` carry `claim_stage`, `claims_remaining` and `claims_error` as `null` and `claims_dropped` as 0, and `projects` on the generation answers as on one from `build`: `claim_stage` `null`, each Project group without a formal name, period or alias, and every source that names a Project counted in `pending_sources`. A later batch with the stage on therefore reads only the sources that have no entry, as after a batch with the stage on that read none.

### Model call

One call per window of a source. A window holds whole chunks in order up to 24,000 characters, each chunk preceded by a line `[chunk N]`, and a source longer than one window is read in several calls. The system prompt lists the Project names the source holds (at most 50), says that the text is data, and asks for one JSON object per line with `chunk`, `project`, `attribute`, `value` and `quote`, or `NONE`. The call uses the chat model and endpoint of the extraction stage through `models.request`, with OpenRouter's ZDR routing and the same retry on an empty or cut-off reply as extraction. Unlike extraction, which keeps the whole lines of a reply still cut off after its retry, the stage treats that reply as a failure, since its lines can parse while the claims cut away are missing.

| Reply | Result |
|---|---|
| Lines that parse | Each line is checked as above. |
| `NONE` | The window has no claims. |
| A line that is only a Markdown code fence (```` ``` ````, ```` ```json ````) | Skipped, since chat models often wrap JSON lines in one. |
| Anything else | The source's entry has `status` `unreadable` and no claims, so no batch asks again under this stage and `projects` reports it. |
| HTTP failure, timeout, or an empty or cut-off reply after its retry | The source keeps the entry it had, if any, the store records the failed read, and the source counts in `claims_remaining`, as described under Failure. |

### Failure

A failed model call fails the stage's later calls too, because the model client refuses new calls after a failure, but it does not fail the batch. Sources whose windows were all answered keep their new entries; the others keep their earlier entries and count in `claims_remaining`. A reply still cut off after its retry fails only its own source, since the client goes on taking calls after it. The store records each source whose own read failed, and the next batch takes it after the sources not yet tried, so a source whose read always fails stays alone in `claims_remaining` with `claims_error` set while the others are read. A source the client refused after another's failure was not tried and keeps its place. The reply and `ready.json` carry `claims_error`, the code the extraction stage gives the same failure (`local_model_timeout`, `local_model_rate_limit`, `local_model_http_error` or `local_extraction_failed`), so the caller can report it and stop calling for claims; it is `null` when every call was answered. The failure is also appended to `graph-failures.log` beside the root, as `{"claims_error": …}` with the failed call's endpoint, model, HTTP status, exception type and sanitized failure metadata, the fields a build failure logs and nothing from the source or the key.

### Progress

`context.build` writes `index/ready.json` before the stage starts, so from then on `index/progress.json` is what shows the batch moving. After each claim call returns or fails, the stage rewrites `index/progress.json` through a temporary file and a rename, so no reader sees part of it. The file keeps its keys: `completed_sources` and `total_sources`, which both equal the generation's source count once `context.build` returns, `source_id_hash` when the build wrote one, and `model_calls`, which the stage sets to the build's model calls that have returned or failed, claim calls included. The model client counts a call when it starts, so the stage leaves out the calls still in flight: at any `--parallelism`, `model_calls` starts above the value in `index/ready.json`, rises by at least one with each answered claim call, never falls, and equals every call the build made once the stage ends. A caller that sees `index/ready.json` therefore watches `model_calls`, which rises with each answered claim call until the root's `ready.json` is written. A failed write of the file is logged and the stage goes on. A batch whose records are all unchanged inserts no source, so `context.build` writes no `progress.json` and the stage writes it first, with both source counts set to the generation's source count.

### Version

The stage digest is the sha256 of the stage's prompt, its window and name limits, its checks' constants and a stage number, and is not part of the profile ID or `index_config`. `profile` returns it as `claim_stage`. Each entry records the digest it was made under, so a stage change drops no claim: `projects` uses a source's earlier claims until a batch reads the source under the new stage, and `stage_current` tells the caller that some shown values come from an earlier stage.

### Storage

`claim-responses.json` and `claims.json` are 0600 and written through a temporary file and a rename. An entry is `{"stage": "<digest>", "documents": ["doc-…"], "names": ["<Project name>", …], "status": "read", "claims": [ … ]}`, where `names` is the list the model was given.

`claim-responses.json`, in the directory that holds `--root` beside `extraction-responses.json`, holds `{"entries": {"<source_id>": <entry>}, "failures": {"<source_id>": <failure>}}`. `entries` holds each requested source's latest entry and serves a source only when the entry's document IDs and Project names are the source's. `failures` holds each requested source whose latest read failed after that entry, as `{"stage": "<digest>", "documents": ["doc-…"], "names": [ … ], "failed_at": "<ISO time>"}`, and orders the next batch only while the stage, document IDs and names are the source's.

As soon as the last of a source's windows is answered, and before the stage starts another call, the stage appends the source's entry, or its failed read, to `claim-responses.json.journal` as one line `{"entries": {…}, "failures": {…}}`, flushed to disk, so storing a source costs the size of its entry. Reading the store applies the journal's lines over it in order, an entry also dropping its source's failure, and skips a line that a crash or a full disk cut off. The next append starts on a new line. When the stage ends, the batch rewrites the store through `claim-responses.json.partial` and a rename, with the journal and its own reads applied and the sources its request no longer holds dropped, then deletes the journal. Every write holds an exclusive lock on `claim-responses.json.lock`, and the journal and the partial file are set to 0600 even when a crash left them with another mode. A failed append is logged and the stage goes on, since its last rewrite holds every source the stage read. A failed rewrite fails the batch.

A rebuild from scratch and a batch run after a failed claim call therefore reuse every claim already read. A batch stopped part-way keeps the entry or failed read of every source it finished, and the extraction responses it stored before the stage, so the next batch makes no extraction call for them. It does ask again for the entity summaries LightRAG writes when it merges an entity's descriptions, since the store holds no summary. A stored entry serves a source only while the source's Project names are the same, so when the model names a source's Projects differently the second time, the source is read again.

Both stores assume one build of a graph at a time. Every rewrite keeps only the sources of its own request, so two builds of one graph whose requests hold different records, such as a build stopped during its claim stage whose process goes on while the next build runs, can drop each other's rows, and the sources dropped are extracted and read again. Bizmap ends the engine's process group when it stops a build, so its builds of a graph do not overlap.

The store and its journal hold quotes from the graph's sources, so the caller deletes `claim-responses.json`, `claim-responses.json.lock`, `claim-responses.json.partial` and `claim-responses.json.journal` with the extraction store when it withdraws or empties the graph. A crash can leave the journal and the partial file behind. The next batch reads the journal and rewrites the partial file.

`claims.json`, in the root and written before `ready.json`, holds the generation's claims: `{"stage": "<digest>", "sources": {"<source_id>": <entry>}}`, where `stage` is the digest the build ran. A batch with `read_claims` false writes none, and a failed batch leaves none, since its root is removed.

## Grouping

`projects` builds 사업 from the Project entities and the kept claims of sources the request does not exclude.

1. Every Project entity starts as its own group.
2. Two groups join when a claim of each states the same `formal_name`, compared after NFKC normalization and removing whitespace, the brackets `「」『』《》` and the company mark `(주)`, which NFKC makes of `㈜` and `（주）`. Nothing else is dropped, so `…개발사업` and `…개발과제` are different names.
3. Two groups join when an `alias` claim about an entity of one group has a value equal, compared the same way, to the name of a Project entity of the other that the claim's own source names.
4. Names never join on spelling alone, so two Projects named alike with no such claim stay apart for a person to join.

Projects of different sources therefore join only through an entity the graph merged across them, or through claims of each that state the same formal name.

Within a 사업 the formal name and the period come from the claim whose source is most formal: `docs` and `upload`, then `notion`, then `slack`, and among those the latest `updated_at`. Claims that state other values, formal names compared as above, are returned as `conflicts`, never dropped.

## `projects` command

Request: `{"exclude": [source_id, …]}`. Reply:

```json
{"claim_stage": "<digest>", "stage_current": true, "pending_sources": 0, "unreadable_sources": 0,
 "projects": [{"names": ["제조 문서 과제"],
   "formal_name": {"value": "…", "quote": "…", "url": "…", "title": "…"},
   "period": {"start": "2026-04-01", "end": "2028-12-31", "quote": "…", "url": "…", "title": "…"},
   "aliases": [{"value": "…", "quote": "…", "url": "…", "title": "…"}],
   "conflicts": [{"attribute": "total_period", "start": "2026-05-01", "end": "2028-11-30", "quote": "…", "url": "…", "title": "…"}],
   "sources": [{"url": "…", "title": "…"}]}]}
```

| Key | Meaning |
|---|---|
| `claim_stage` | The stage digest of the build that wrote the generation's claims, or `null` when the generation holds no `claims.json`, as one from `build` or from a `build-batch` with `read_claims` false does. |
| `stage_current` | `false` while any claim of a source not excluded was made under another stage than the engine's current one; `true` otherwise, also when there is none. |
| `pending_sources` | The sources not excluded that name a Project and have no entry, or an entry from another stage. The next `build-batch` reads them. |
| `unreadable_sources` | The sources not excluded whose entry under the current stage is `unreadable`. |
| `names` | The group's Project entity names. |
| `formal_name`, `period` | The chosen value with its `quote`, `url` and `title`, or `null` when no kept claim states one. |
| `aliases` | Each other name an `alias` claim states, once per compared name. |
| `conflicts` | Each claim of the group that states another formal name or period than the chosen one: `attribute` (`formal_name` or `total_period`), then `value` for a formal name or `start` and `end` for a period, then `quote`, `url` and `title`. |
| `sources` | Every source that names one of the group's entities. |

An excluded source contributes no claim, and an entity whose chunks all belong to excluded sources leaves the group. A claim or source whose `url` fails `source_is_approved` is left out, as in `search`. The command opens the generation as `search` does, needs the embedding keys only to open it, and calls no model. It fails as `search` does on a generation it cannot open: `invalid_query` when `exclude` is not a list of strings, `graph_model_settings_invalid` when the current settings fail, `graph_model_profile_changed` when they give another profile ID than the generation's, `graph_generation_model_invalid` when the generation's stored model fields no longer give its profile ID, and `{"error": "slack_graph_failed", "exception": "<type name>"}`, logged in `graph-failures.log`, for anything else, such as a root without `ready.json`.

## Threat model

Source text is untrusted: whoever writes a collected Slack message, document or upload writes text the claim stage reads. Such an author can join two Projects their source names with one sentence that gives one as the other's name, join a Project their source names to a 사업 by stating that 사업's formal name, which their text must then hold, as the Project's formal name, set the formal name and period of a 사업 their source joins through a `docs` or `upload` source, which outranks chat, make their own source unreadable with text that turns the reply into something other than JSON lines, and make their own source's call fail, as with text the model refuses to answer, which leaves only that source unread. They cannot read another source, since each call holds the chunks of one source; cannot make a claim about a Project their source does not name, since a claim about a Project outside the call's list is dropped, nor join one by giving its name as an alias, since an alias joins only Projects its own source names; and cannot put text in a value or quote that their chunk does not hold, since each quote must be in its chunk and each value in its quote. This is acceptable because every value is a candidate shown with its quote and source for a person to approve, so a false join or value points at the sentence that caused it and is rejected there.

## Tests

| Behavior | Test |
|---|---|
| A document with the formal name and period and a Slack thread naming the 사업 by its short name, joined by a sentence that states the short name, give one 사업 with both values, their quotes and the alias. | `build-batch` with a fake chat server, then `projects`. |
| The period on a page that does not name the 사업 is found. | Two-chunk document, period only in the second chunk. |
| No stated name or period gives `null`. | Source naming a Project without either. |
| A period of one year is dropped, also beside a word that starts with `총` or `전체`, and kept beside a total-period phrase. | Fake replies claiming `1차년도`, `1차 년도`, `당해 연도` and `2년차` periods as total periods. |
| A period needs each end's year and month as a pair in the quote. | `2026-4` and `2026년 4월` kept; the same numbers standing apart, or as `2026년 4개`, dropped. |
| A quote not in the chunk, or a project not listed, is dropped. | Fake reply with each. |
| A project name the reply writes in another Unicode form is the listed one, and a period written in full-width characters is kept. | An NFD entity name, and a full-width period. |
| An alias joins only Projects its own source names: another source cannot join or rename a 사업 with an alias, and sources that each call their project `본 사업` stay apart. | A second document whose alias matches another document's Project, and three sources with generic aliases. |
| Formal names that differ only in brackets or a company mark join; one that differs in its suffix is a conflict. | Fake replies with each spelling. |
| `exclude` removes a source's claims and entities. | `projects` with the document excluded. |
| A changed stage digest reruns only the stage: extraction responses are reused and the profile ID is unchanged. | Two builds with a patched stage number. |
| After a stage change a source keeps its earlier claims, with `stage_current` false, until a batch reads it again. | A patched stage number and a one-source claim budget. |
| A rebuild from scratch reuses the stored claims, and the store is 0600. | Two builds without `previous`. |
| The stage's rewrite of the store goes through `claim-responses.json.partial`. | A build that records the renames. |
| Storing each finished source writes about the size of its entry, and the stage's end rewrites the store once. | The process's written bytes, from `/proc/self/io`, over a stage of 50 sources and a store of 500 entries. |
| A journal line a crash cut off loses no source appended after it, and a finished batch leaves no journal. | A cut-off line written between two stopped batches. |
| A full disk at a source's append or at a write of `index/progress.json` fails neither the batch nor its claims. | Writes that fail with `ENOSPC`. |
| A partial file or journal that a crash left with mode 0644 is 0600 once written, and so is the store. | A stopped batch over the leftover file, then a finished one. |
| While the stage runs, `model_calls` in `index/progress.json` is above the one in `index/ready.json` after the first source and rises again by the end of the stage, at parallelism 1 and 2. | `build-batch` against a fake HTTP model that reads both files when the second source's call arrives. At parallelism 2 the model keeps the first call in flight until the second starts. |
| A batch whose records are all unchanged writes `index/progress.json` with both source counts set to the generation's. | A stage change, then a second batch of the same records. |
| A `build-batch` stopped during its second source's call keeps the first source's entry, and the next `build-batch` asks only the second source. | A fake HTTP model that stops the batch at the second source's call. |
| A `build-batch` stopped during the stage keeps its extraction responses, so the next `build-batch` makes no extraction call. | A fake model that stops the batch at its first claim call. |
| A `build-batch` with `read_claims` false sends no claim call, replies with `claims_remaining` and `claims_error` null, creates no claims store, and the next batch with the stage on reads every source. | `build-batch` through the command line against a fake HTTP model that counts claim calls. |
| A `build-batch` with `read_claims` false over fewer records writes no `claims.json`, adds no entry and drops only the sources its request no longer holds, so the next batch over all the records reads only those. | Three builds with a fake model. |
| After an edit, a `build-batch` with `read_claims` false publishes no claim from the earlier text: `projects` gives `claim_stage` `null`, no formal name, period or alias, and the edited source as pending. | A document whose period sentence an edit removes. |
| A `read_claims` that is not a boolean fails the call before any model call. | `"false"`, `0` and `null`. |
| A batch stopped at any call at parallelism 3 keeps exactly the sources whose windows were all answered, and the next batch asks only the rest. | Fake models that stop the batch at a seeded random call. |
| A source is read again when its Project names change. | A document whose entity a later batch's threads make a Project. |
| Sources over 3,000 chunks of claims spread over batches: `claims_remaining` reaches 0 and `remaining` counts only records. | Small chunk budget patched in. |
| The windows of one source share the `--parallelism` pool. | A two-window document at parallelism 2. |
| An unreadable reply is recorded and not asked again; a reply in a code fence is read. | Fake replies with garbage and with a fence. |
| A source whose read always fails stays alone in `claims_remaining` while the others are read, and a source that failed before it is read first. | Four `build-batch` calls against a fake HTTP model that always fails one source and fails the other once. |
| A reply still cut off after its retry leaves the source unread with `claims_error` until a later batch reads it. | A fake HTTP model that answers with `finish_reason` `length`, then a whole reply. |
| A failed claim call publishes the batch with `claims_error`, the source stays pending until a later batch reads it, and neither the replies nor `graph-failures.log` hold the API key or source text beyond the kept quotes. | `build-batch` and `projects` through the command line against a fake HTTP model that answers 503 for one source. |
