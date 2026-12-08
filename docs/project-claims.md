# Project claims

## Summary

A graph build adds a claim stage after entity extraction. For every source that names a Project entity, the chat model reads that source's chunks and states the Project's formal name, total period and other names, each with the sentence it comes from. The engine keeps a claim only when that sentence appears in the chunk, and stores the claims in the generation. The `projects` command groups Project entities into 사업 using the claims, and returns each 사업 with its formal name, period and other names, and a quote and source for each value. The claim stage has its own version. A change to it reruns the stage over existing generations without changing the graph's profile, so the graph is not rebuilt.

| Decision | Reason |
|---|---|
| A separate stage, not more entity extraction guidance | LightRAG summarizes an entity's description when entities merge, so a value placed there loses its sentence and source. A change to the entity prompt also rebuilds the whole graph. |
| The stage reads a whole source, not one chunk | A document often states the period on a page that does not name the 사업. Reading the source's chunks together, with the Project names the source holds, lets the model attribute it. |
| Only sources that name a Project | Claims are about Projects, so other sources cost nothing. |
| Grouping happens in `projects`, from stored claims | Grouping is a deterministic function of the graph and the claims, so it needs no storage and changes with no rebuild. |
| Two names join only on a quote | A person checks each 사업 in Bizmap, so every join must point at a sentence that states it. |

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
| Quote | After NFC normalization and collapsing whitespace, the quote is a substring of the chunk's text and holds at least 8 characters. |
| Project | `project` is one of the names the request listed. |
| Name value | For `formal_name` and `alias`, the value appears in the quote. |
| Period value | For `total_period`, the start's year and month and the end's year and month each appear in the quote as numbers, and start is not after end. |
| Annual period | A `total_period` whose quote holds an annual marker (`N차년도`, `N년차`, `연차`) and neither `총` nor `전체` is dropped, since it states one year's period. |

## Stage

### When it runs

`build-batch` runs the stage after `context.build` returns and before it writes `ready.json`. A source needs claims when one of its documents names a Project entity (`full_entities` of its document IDs, filtered by `entity_type` Project) and the previous generation holds no entry for it under the same stage digest and the same document IDs. Every other source keeps the previous generation's entry, copied as is. A source with no Project entity has no entry.

The stage takes sources in the batch order until their chunks reach 3,000, taking at least one source, and reads them `--parallelism` at a time. Sources left over count in the reply's `remaining`, so the caller calls `build-batch` again, as it does for records. A call whose records are all unchanged rebuilds no LightRAG index and only runs the stage, so a new stage digest fills existing graphs in batches.

### Model call

One call per window of a source. A window holds whole chunks in order up to 24,000 characters, each chunk preceded by a line `[chunk N]`, and a source longer than one window is read in several calls. The system prompt lists the Project names the source holds (at most 50), says that the text is data, and asks for one JSON object per line with `chunk`, `project`, `attribute`, `value` and `quote`, or `NONE`. The call uses the chat model and endpoint of the extraction stage through `models.request`, with OpenRouter's ZDR routing and the same retry on an empty or cut-off reply as extraction.

| Reply | Result |
|---|---|
| Lines that parse | Each line is checked as above. |
| `NONE` | The window has no claims. |
| Anything else | The source's entry has `status` `unreadable` and no claims, so the batch does not ask again and `projects` reports it. |
| HTTP failure or timeout | The batch fails with the extraction stage's error codes and is retried by the caller. |

### Version

The stage digest is the sha256 of the stage's prompt, its window and name limits, its checks' constants and a stage number, and is not part of the profile ID or `index_config`. `profile` returns it as `claim_stage`, and `ready.json` stores the digest its claims were made with, so a caller can tell a generation whose claims are out of date and call `build-batch` to refresh them.

### Storage

`<root>/claims.json`, 0600, written before `ready.json` through a temporary file and a rename:

```json
{"stage": "<digest>", "sources": {"<source_id>": {"documents": ["doc-…"], "status": "read", "claims": [ … ]}}}
```

A failed batch leaves no `claims.json`, since its root is removed. Claims are not cached across failed batches; a retried batch asks again for the sources it had read.

## Grouping

`projects` builds 사업 from the Project entities and the kept claims of sources the request does not exclude.

1. Every Project entity starts as its own group.
2. Two groups join when a claim of each states the same `formal_name`, compared after NFC normalization, removing whitespace and dropping a trailing `사업`, `과제` or `과업`.
3. Two groups join when an `alias` claim about an entity of one group has a value equal, compared the same way, to a Project entity name or a `formal_name` of the other.
4. Names never join on spelling alone, so two Projects named alike with no such claim stay apart for a person to join.

Within a 사업 the formal name and the period come from the claim whose source is most formal: `docs` and `upload`, then `notion`, then `slack`, and among those the latest `updated_at`. Claims that state other values are returned as `conflicts`, each with its `attribute`, never dropped.

## `projects` command

Request: `{"exclude": [source_id, …]}`. Reply:

```json
{"claim_stage": "<digest>", "stage_current": true, "pending_sources": 0, "unreadable_sources": 0,
 "projects": [{"names": ["제조 문서 과제"],
   "formal_name": {"value": "…", "quote": "…", "url": "…", "title": "…"},
   "period": {"start": "2026-04-01", "end": "2028-12-31", "quote": "…", "url": "…", "title": "…"},
   "aliases": [{"value": "…", "quote": "…", "url": "…", "title": "…"}],
   "conflicts": [ … ], "sources": [{"url": "…", "title": "…"}]}]}
```

`names` are the group's Project entity names. A value with no kept claim is `null`. An excluded source contributes no claim, and an entity whose chunks all belong to excluded sources leaves the group. A claim or source whose `url` fails `source_is_approved` is left out, as in `search`. The command opens the generation as `search` does and needs the embedding keys only to open it; it calls no model.

## Tests

| Behavior | Test |
|---|---|
| A document with the formal name and period and a Slack thread naming the 사업 by its short name, joined by a sentence that states the short name, give one 사업 with both values, their quotes and the alias. | `build-batch` with a fake chat server, then `projects`. |
| The period on a page that does not name the 사업 is found. | Two-chunk document, period only in the second chunk. |
| No stated name or period gives `null`. | Source naming a Project without either. |
| `1차년도` period is dropped. | Fake reply claiming it as a total period. |
| A quote not in the chunk, or a project not listed, is dropped. | Fake reply with each. |
| `exclude` removes a source's claims and entities. | `projects` with the document excluded. |
| A changed stage digest reruns only the stage: extraction responses are reused and the profile ID is unchanged. | Two builds with a patched stage number. |
| Sources over 3,000 chunks of claims spread over batches and `remaining` reaches 0. | Small chunk budget patched in. |
| An unreadable reply is recorded and not asked again. | Fake reply with garbage. |
