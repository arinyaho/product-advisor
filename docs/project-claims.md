# Project claims

## Summary

A graph build adds a claim stage after entity extraction. For every source that names a Project entity, the chat model reads that source's chunks and states the Project's formal name, total period, other names, terms (client, sector, kind, budgets, deadlines) and people (participating organizations, researchers), and the source's document kind and date, each with the sentence or table row it comes from. The engine keeps a claim only when that quote appears in the chunk and states the value, and stores each source's claims, with the digest of the stage that made them, beside the generations so that any later build reuses them. The `projects` command groups Project entities into 사업 using the claims and returns each value with its quote and source, and each source's document kind and date, so Bizmap can show the values, let a person approve them, and order a 사업's proposal, 협약 사업계획서 and change approvals. A change to the stage's own version reruns only the stage, not the graph, and each source keeps its earlier claims until it is read again. A failed claim call does not fail the batch, which publishes its entity extraction and leaves the unread sources for a later batch. Each source's claims are appended to a journal as soon as its windows are answered and `index/progress.json` counts each answered claim call, so a caller sees a long stage move and a stopped batch keeps every source it finished. A request with `read_claims` false skips the stage and publishes a generation without claims.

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
| A budget is stated per organization, as `org_budget`, never as the caller's share | The engine does not know which organization is the caller's. Bizmap matches its own organization's name. |
| A source's kind and date are a `document` claim with its quote | A source's metadata holds when the file was edited, not the document's date. Bizmap needs both to let a 협약 사업계획서 replace a proposal and a later change approval replace both. |
| A number written without a unit takes the unit its quote writes apart from a number, or the claim's `unit_quote` from any chunk of its window, and is 원 only when no chunk of the window writes another unit that way | A budget table states its unit in a header that can sit outside the row the quote copies, even in the chunk before. Copying that header lets the check convert by the unit the source states and shows a person the header beside the row. A number below a `(단위: 천원)` header that the reply calls 원 is a thousandth of the amount, so it is dropped rather than kept. |
| A date without a year is kept only in a Slack message or a user update: a deadline is the first such day on or after the message's date, and any other date the last such day on or before it | A message's date is when its text was written, so `6월 30일까지` means the next 6월 30일 and `6월 1일 승인` the last. A document's record holds when the file was edited, and a Jira issue's `occurred_at` when the issue was created, and neither tells the year its text means. |
| The kind of document ranks a value before the type of its source, and only a `docs`, `upload` or `notion` source has a kind | A 협약서 kept in Notion replaces a proposal kept in Drive. Source type orders only documents of one kind and date. A Slack message that reads as a change approval is not one, so it ranks as `other`. |
| The first-ranked source that states an attribute gives all its rows, and every other source's row that states another value is a conflict | Sources word one organization (`주식회사 가온소프트`, `(주)가온소프트`), one report (`최종보고서 제출`, `최종보고서`) and one researcher (with or without 소속기관) differently, so rows matched by key across sources would keep a replaced value as a second current one, which Bizmap would show for approval and add to a 3책5공 total. A 협약 사업계획서 that no longer lists a researcher, or splits one's period, thereby replaces all the proposal's rows. |
| Within one source, a researcher row without 소속기관 joins the one row of the same name with it | A plan lists its 연구책임자 in a summary table without 소속기관 and again in the 참여연구원 table, and two rows of one person would double the person's rate. A name with several rows that give 소속기관 cannot tell which one the row is, so the row is a conflict. |
| An optional field its quote does not state is null, and the claim is kept | A researcher's 소속기관 is often a merged cell outside the row, and a cover page dates a document by month. Dropping the whole claim would lose the name, role, rate or document kind that the quote does state. |
| A document's kind needs a word in its quote that names it, or it is `other` | The kind ranks every value of the source, so a kind the reply infers from a date line alone could let a proposal outrank a 협약서. |
| A year's budget whose quote holds several 연차 or calendar years is dropped | A quote that holds a table's header row with its data row states every year beside every cell, so the check could not tell a year's own cell from another's. |
| A reply cut off at the output limit is asked again at once as two halves of its window, down to one chunk | The reply repeats every table row it reports. Counted with tiktoken's o200k_base over the 참여연구원 table that `researcher_table` in `company_context/test_project_claims.py` builds, one 1,600-character chunk replies in 3,644 to 4,786 tokens, two chunks in up to 8,450 and a full 24,000-character window in 56,514, against a limit of 8,192, so a window of dense tables would otherwise fail its source in every batch. The same window asked again is cut off again, so the stage skips the retry extraction makes. Windows without large tables cost no extra call. |

## Claim

A claim is one statement about one Project entity, taken from one chunk.

| Field | Meaning |
|---|---|
| `source_id` | The record the chunk belongs to. |
| `chunk_id` | The corpus chunk (`source-` and 32 hex digits) whose text holds the quote. |
| `project` | The Project entity's name as the graph holds it, one of the names the model was given. |
| `attribute` | One of the attributes below. |
| `value` | The value the attribute's row gives. Dates are `YYYY-MM-DD` and amounts are whole 원. |
| `quote` | The sentence or table row, copied from the chunk, that states the value. |
| `unit_quote` | For an amount whose unit the quote does not write, the header or cell text, copied from any chunk of the same window, that states it, as `(단위: 천원)`; otherwise null. |

| Attribute | Value | Kept when |
|---|---|---|
| `formal_name` | The 사업's full official name as written. | The name is in the quote. |
| `total_period` | `{"start", "end"}` of the whole 사업. A month without a day takes the first day for the start and the last day for the end. | Period rule and annual rule. |
| `alias` | Another name the text gives the 사업, as written. | The name is in the quote. |
| `client` | The ordering or funding body (발주처, 전문기관) as written. | The name is in the quote. |
| `sector` | `public` or `private`. | The value is one of the two. |
| `kind` | `rnd`, `service` (용역) or `sale`. | The value is one of the three. |
| `total_budget` | The whole 사업's stated budget. | Amount rule. |
| `org_budget` | `{"name", "amount"}`, one per organization row of a budget table. | The name is in the quote, and the amount rule. |
| `annual_budget` | `{"year", "start", "end", "amount"}`, one per 연차. `year` counts from 1, and `start` and `end` are null when the row states no period. | Year rule and the amount rule; a period the period rule does not keep is null. |
| `deadline` | `{"date", "what"}`: a stated due date, and the report, evaluation or delivery due as written. | `what` is in the quote, and the date rule. |
| `participant_org` | `{"name", "role"}`, with `role` one of `주관`, `공동`, `위탁` and `수요처`. | The name is in the quote, and the role is one of the four. |
| `researcher` | `{"name", "org", "role", "rate", "start", "end"}`, one per row of a researcher table, with `org` the organization (소속기관) or null when the table has none, `role` `책임` (연구책임자, 공동연구책임자 or 위탁연구책임자, who count toward 3책5공) or `참여` (any other researcher), `rate` a percentage or null, and `start` and `end` null when the row states no period. | The name is in the quote, the role is one of the two, and the rate rule for a stated rate; an organization not in the quote, and a period the period rule does not keep, are null. |
| `document` | `{"kind", "date"}`: what the source is, one of `proposal`, `agreement_plan` (협약서 or 협약 사업계획서), `change_approval` (변경 승인) and `other`, and the document's date or null. The quote names the kind, with the date when one is stated. | The kind is one of the four, and the kind rule; a date the date rule does not keep is null. |

A claim is kept only when all of these hold. Otherwise the engine drops it and counts it in `claims_dropped`, which the `build-batch` reply and `ready.json` carry.

| Check | Rule |
|---|---|
| Quote | After NFKC normalization, which folds full-width characters, and collapsing whitespace, the quote is a substring of the chunk's text and holds at least 8 characters. The claim keeps the quote and its names in that form. A table row's cells, which a document's text separates with tabs, are then separated by single spaces. An amount claim's `unit_quote`, unless it is empty, is a substring of a chunk of the same window in the same form; other claims drop it. An empty string counts as null in every field. |
| Project | `project` is one of the names the request listed, compared as Grouping compares names, and the claim keeps the listed name. |
| Value | The value has the shape its attribute's row gives, and passes the row's rules. |
| Period rule | The start's year and month, and the end's year and month, each appear in the quote as a year followed by that month, after `.`, `-` or `/` (`2026.04`, `2026-4`, `2026/04`) or between `년` and `월` (`2026년 4월`), or in a date as the date rule reads it, whose year two digits can write (`26.04.01~28.12.31`, `'26.4.1~'28.12.31`), and start is not after end. An end written as a month and day after a dated start, and `~`, takes the start's year (`2026.04.01~12.31`, `2026. 4. 1. ~ 12. 31.`). A year and a month standing apart do not count, since a sentence such as "2026년 4개 기관이 2028년 12개 과제를 완료한다" holds every number of a period it does not state. |
| Annual rule | A `total_period` whose quote holds an annual marker (`N차년도`, `N차연도`, `N년차`, `당해연도`, `연차`, with spaces allowed inside) and no total-period phrase is dropped, since it states one year's period. `연차별`, as in `(연차별 협약 체결)`, is no marker. A total-period phrase is `총` or `전체`, then optionally `사업`, `사업 수행`, `연구`, `연구개발`, `과제`, `수행` or `협약`, then `기간`, with spaces allowed between them, so `총괄`, `총사업비` and `전체회의` are not one. |
| Date rule | The date's year, month and day appear together in the quote, after `.`, `-` or `/` (`2027.06.30`, `2026. 3. 15.`) or with `년`, `월` and `일` (`2027년 7월 15일`). A year of two digits is in 2000 onwards, so `27.6.30` is 2027-06-30. A date that continues a dotted number (`1.10.1.1`, `10.1.1.2`), and a date of a two-digit year followed by `절`, `항`, `조` or `장` as a word of its own, with at most one particle (`10.1.1 절`, `10.1.1절을`), is a section number and does not count, while `27.6.30 조사` is a date. In a Slack message or a user update (`slack`, `user_update`), a month and day without a year (`6월 30일`, `6/30`) state, for a deadline, the first such date on or after the date of the message that holds the quote, and for any other date the last such date on or before it, and the claim takes that date whatever year the reply wrote. The message's date is the time of the message span that holds the quote when the chunk carries Slack message spans, and otherwise the record's `occurred_at`, or its `updated_at` when that is null; with neither, or in any other source, the date is dropped. |
| Amount rule | The amount is a positive integer equal to an amount the quote writes with its unit, or to a number it writes without one times the unit for such numbers. That unit is the one the quote and its `unit_quote` write apart from a number (`(단위: 천원)`, `총사업비(천원) 1,500,000`, `1,500,000(천원)`); without one it is 1, unless a chunk of the window writes another unit that way, when such numbers state no amount. A quote and `unit_quote` that write two different units, or a `unit_quote` that does not write exactly one, drop the claim, as does a quote that writes another currency (`USD`, `EUR`, `$`, `€`, `¥`, `달러`, `엔`, `위안`). A unit written after a space counts only as a word of its own with at most one particle (`1,500,000 천원`, `1.5억 원으로`), so in `900,000 조민서`, `300,000 천안캠퍼스` and `1,350,000 조정` the number has no unit. An amount with its unit is one expression of numbers, each optionally followed by `십`, `백` or `천` and then by `만`, `억` or `조`, that ends in `원`, or ends in `만`, `억` or `조` with no number after it. Each `만`, `억` or `조` scales the numbers written since the one before, and the numbers' scales fall from left to right: `1,500,000천원`, `1,500백만원`, `5,000만원`, `15억원`, `1.5억 원`, `15억 3천만원`, `1억 2,500만원`, `3천 5백원` (3,500) and `3천 5백만원` (35,000,000), and without `원` `15억 규모` and `5천만 정도`. `15억 3천` without `원` states no amount. A number that belongs to a date, or that is followed by `십`, `백`, `천`, `만`, `억` or `조` outside such an expression, does not count. |
| Year rule | The quote states the 연차 as `N차년도`, `N차연도` or `N년차`, with `N년 차` written as a word of its own as for a section number (`2년 차에`, but not `26년 차기`), or as a calendar year followed by its 연차 in parentheses (`2027(2차)`, `2027년 (2차년도)`), and `year` is that N. A calendar year alone does not state it. A quote that holds more than one 연차, or more than one calendar year outside its dates, states no one year's budget. |
| Rate rule | The rate equals a number the quote writes, a number that belongs to a date apart, and is above 0 and at most 100. A number of at most 1 written with a decimal point is a fraction, so `0.30` states 30, and the claim keeps 30 whether the reply wrote 30 or 0.3. |
| Kind rule | A kind other than `other` is kept only when the quote holds a word of it: `변경 승인` or `변경 협약` for `change_approval`, `협약` or `계획서` for `agreement_plan`, and `제안서` or `신청서` for `proposal`; otherwise the kind is `other`. |

## Stage

### When it runs

`build-batch` runs the stage after `context.build` returns and the batch's extraction responses are stored in `extraction-responses.json`, and before it writes `ready.json`. A source needs claims when one of its documents names a Project entity (`full_entities` of its document IDs, filtered by `entity_type` Project) and the claims store holds no entry for it made under the current stage digest from the same document IDs about the same Project names. A source whose names change, as when a merge makes one of its entities a Project, is read again about its new list. A source with no Project entity has no entry.

The stage takes the sources that need claims until their chunks reach 3,000, taking at least one source: first those it has not tried under the current stage, in batch order, then those whose last read under it failed, the longest-failed first, so that one failing source cannot keep another failed one unread. Every window of every source it takes shares the `--parallelism` pool, so a long document does not read its windows one at a time while the pool idles. The reply's `claims_remaining` counts the sources that still need claims afterwards, and the caller calls `build-batch` again until it is 0. `remaining` keeps counting only records left for later batches. A call whose records are all unchanged rebuilds no LightRAG index and only runs the stage, so a new stage digest fills existing graphs in batches.

A request with `read_claims` set to `false` skips the stage; the field defaults to `true`, and any value other than a boolean fails the call as `slack_graph_failed` before any model call. The batch sends no claim call and writes no `claims.json`, so no claim read from a source's earlier text reaches the generation after an edit or a redaction. It adds no entry to `claim-responses.json`; when the store or its journal exists, it rewrites the store as a batch with the stage on does, so the sources its request no longer holds leave with their quotes. The reply and `ready.json` carry `claim_stage`, `claims_remaining` and `claims_error` as `null` and `claims_dropped` as 0, and `projects` on the generation answers as on one from `build`: `claim_stage` `null`, each Project group with no claimed value, and every source that names a Project counted in `pending_sources`. A later batch with the stage on therefore reads only the sources that have no entry, as after a batch with the stage on that read none.

### Model call

One call per window of a source. A window holds whole chunks in order up to 24,000 characters, each chunk preceded by a line `[chunk N]`, and a source longer than one window is read in several calls. The system prompt lists the Project names the source holds (at most 50), says that the text is data, describes each attribute, and asks for one JSON object per line with `chunk`, `project`, `attribute`, `value` and `quote`, or `NONE`. The call uses the chat model and endpoint of the extraction stage through `models.extract`, with OpenRouter's ZDR routing and the same retry on an empty reply or a timeout as extraction. A reply cut off at the output limit is not asked again: the call passes `retry_cut_off=False`, so the reply comes back at once, without the retry and its 5-second wait that extraction makes. Unlike extraction, which keeps the whole lines of a cut-off reply, the stage never keeps them, since they can parse while the claims cut away are missing. It asks the window's first and second halves of chunks as two windows instead, and again for a half whose reply is cut off, so that a window of dense tables is read one chunk at a time.

A split pays for the cut-off call, whose whole window was sent and whose output ran to the limit, and sends the window's chunks again, divided between the halves, each half with the system prompt. Over a full window of the dense table that `researcher_table` builds (15 chunks), the stage makes 17 calls instead of 1: 8 are cut off and 9 answered, the window's chunks are sent 62 times instead of 15, and 65,536 of the 122,050 output tokens are cut-off replies. Asking each cut-off reply again first would add 8 calls of the same size and 8 waits of 5 seconds.

| Reply | Result |
|---|---|
| Lines that parse | Each line is checked as above. |
| `NONE` | The window has no claims. |
| A line that is only a Markdown code fence (```` ``` ````, ```` ```json ````) | Skipped, since chat models often wrap JSON lines in one. |
| Anything else | The source's entry has `status` `unreadable` and no claims, so no batch asks again under this stage and `projects` reports it. |
| A reply of a window of several chunks cut off at the output limit | The two halves are asked, and the window's result is the failure, refusal or unreadable reply of a half, in that order, or else the lines of both. |
| HTTP failure, a timeout or an empty reply after its retry, or a reply of one chunk cut off at the output limit | The source keeps the entry it had, if any, the store records the failed read, and the source counts in `claims_remaining`, as described under Failure. |

### Failure

A failed model call fails the stage's later calls too, because the model client refuses new calls after a failure, but it does not fail the batch. Sources whose windows were all answered keep their new entries; the others keep their earlier entries and count in `claims_remaining`. A reply of one chunk cut off at the output limit fails only its own source, since the client goes on taking calls after it. The store records each source whose own read failed, and the next batch takes it after the sources not yet tried, so a source whose read always fails stays alone in `claims_remaining` with `claims_error` set while the others are read. A source the client refused after another's failure was not tried and keeps its place. The reply and `ready.json` carry `claims_error`, the code the extraction stage gives the same failure (`local_model_timeout`, `local_model_rate_limit`, `local_model_http_error` or `local_extraction_failed`), so the caller can report it and stop calling for claims; it is `null` when every call was answered. The failure is also appended to `graph-failures.log` beside the root, as `{"claims_error": …}` with the failed call's endpoint, model, HTTP status, exception type and sanitized failure metadata, the fields a build failure logs and nothing from the source or the key.

### Progress

`context.build` writes `index/ready.json` before the stage starts, so from then on `index/progress.json` is what shows the batch moving. After each claim call returns or fails, each half of a split window included, the stage rewrites `index/progress.json` through a temporary file and a rename, so no reader sees part of it. The file keeps its keys: `completed_sources` and `total_sources`, which both equal the generation's source count once `context.build` returns, `source_id_hash` when the build wrote one, and `model_calls`, which the stage sets to the build's model calls that have returned or failed, claim calls included. The model client counts a call when it starts, so the stage leaves out the calls still in flight: at any `--parallelism`, `model_calls` starts above the value in `index/ready.json`, rises by at least one with each answered claim call, never falls, and equals every call the build made once the stage ends. A caller that sees `index/ready.json` therefore watches `model_calls`, which rises with each answered claim call until the root's `ready.json` is written. A failed write of the file is logged and the stage goes on. A batch whose records are all unchanged inserts no source, so `context.build` writes no `progress.json` and the stage writes it first, with both source counts set to the generation's source count.

### Version

The stage digest is the sha256 of the stage's prompt, its window and name limits, every pattern and constant its checks and its name comparison use (`MARKS` included), and `STAGE_NUMBER`, and is not part of the profile ID or `index_config`. `profile` returns it as `claim_stage`. A change to what a check keeps that these constants do not show, such as a new condition in a check function, must raise `STAGE_NUMBER`, or sources keep claims made under the old check; a test changes each module pattern in turn and requires the digest to change. Each entry records the digest it was made under, so a stage change drops no claim: `projects` uses a source's earlier claims until a batch reads the source under the new stage, and `stage_current` tells the caller that some shown values come from an earlier stage.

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
2. Two groups join when a claim of each states the same `formal_name`, compared after NFKC normalization and removing whitespace, the brackets `「」『』《》` and the company marks `주식회사` and `(주)`, which NFKC makes of `㈜` and `（주）`. Nothing else is dropped, so `…개발사업` and `…개발과제` are different names.
3. Two groups join when an `alias` claim about an entity of one group has a value equal, compared the same way, to the name of a Project entity of the other that the claim's own source names.
4. Names never join on spelling alone, so two Projects named alike with no such claim stay apart for a person to join.

Projects of different sources therefore join only through an entity the graph merged across them, or through claims of each that state the same formal name.

Within a 사업 the claims are ordered by their source: the latest kind of the source's `document` claim first (`change_approval`, `agreement_plan`, `proposal`, then `other` or none), whatever the type of source, then the latest document date, then the most formal source (`docs` and `upload`, then `notion`, then `slack`), then the latest `updated_at`. A source's first `document` claim gives its kind and date for its claims about every Project it names, whichever Project that claim is about. Only a `docs`, `upload` or `notion` source has a kind; any other source ranks as `other` and shows no `document`. For each attribute, the first source that states it gives its values, and every claim of another source that states a value other than those is a conflict; no row is matched to another source's by a key, so a source that words a name or a report otherwise neither adds a second current value nor hides a replaced one. An attribute that has one value per 사업 (`formal_name`, `total_period`, `client`, `sector`, `kind`, `total_budget`) takes that source's first value, and its other values are conflicts. Any other attribute holds rows, and that source gives one row per key: the name for `alias`, the organization name for `org_budget` and `participant_org`, and the year for `annual_budget`, names compared as above, so its second value of one is a conflict, while every distinct row of `researcher` and `deadline` is kept, so one document can list a person for several periods or a report due in several years. Before that, a `researcher` row of that source without an organization joins the one row of the same name with one: it fills that row's null fields, and the row then quotes both rows, one per line; it is a conflict when the source gives the name several rows with an organization, or when the two rows state different values of a field. Conflicts are returned, never dropped. A 협약 사업계획서 that splits a researcher's period or no longer lists one therefore shows only its own rows, with the proposal's rows conflicts.

## `projects` command

Request: `{"exclude": [source_id, …]}`. Reply:

```json
{"claim_stage": "<digest>", "stage_current": true, "pending_sources": 0, "unreadable_sources": 0,
 "projects": [{"names": ["제조 문서 과제"],
   "formal_name": {"value": "…", "quote": "…", "url": "…", "title": "…"},
   "period": {"start": "2026-04-01", "end": "2028-12-31", "quote": "…", "url": "…", "title": "…"},
   "aliases": [{"value": "…", "quote": "…", "url": "…", "title": "…"}],
   "client": {"value": "…", "quote": "…", "url": "…", "title": "…"}, "sector": null, "kind": null,
   "total_budget": {"value": 1500000000, "quote": "…", "unit_quote": null, "url": "…", "title": "…"},
   "org_budgets": [{"name": "…", "amount": 900000000, "quote": "…", "unit_quote": "(단위: 천원)", "url": "…", "title": "…"}],
   "annual_budgets": [{"year": 1, "start": "2026-04-01", "end": "2026-12-31", "amount": 500000000, "quote": "…", "unit_quote": "(단위: 천원)", "url": "…", "title": "…"}],
   "deadlines": [{"date": "2027-06-30", "what": "중간보고서", "quote": "…", "url": "…", "title": "…"}],
   "participant_orgs": [{"name": "…", "role": "주관", "quote": "…", "url": "…", "title": "…"}],
   "researchers": [{"name": "…", "org": "…", "role": "책임", "rate": 30, "start": "2026-04-01", "end": "2026-12-31", "quote": "…", "url": "…", "title": "…"}],
   "conflicts": [{"attribute": "researcher", "name": "…", "org": "…", "role": "책임", "rate": 40, "start": "2026-04-01", "end": "2028-12-31", "quote": "…", "url": "…", "title": "…"}],
   "sources": [{"url": "…", "title": "…", "document": {"kind": "agreement_plan", "date": "2026-06-01", "quote": "…"}}]}]}
```

| Key | Meaning |
|---|---|
| `claim_stage` | The stage digest of the build that wrote the generation's claims, or `null` when the generation holds no `claims.json`, as one from `build` or from a `build-batch` with `read_claims` false does. |
| `stage_current` | `false` while any claim of a source not excluded was made under another stage than the engine's current one; `true` otherwise, also when there is none. |
| `pending_sources` | The sources not excluded that name a Project and have no entry, or an entry from another stage. The next `build-batch` reads them. |
| `unreadable_sources` | The sources not excluded whose entry under the current stage is `unreadable`. |
| `names` | The group's Project entity names. |
| `formal_name`, `period`, `client`, `sector`, `kind`, `total_budget` | The chosen value with its `quote`, `url` and `title`, or `null` when no kept claim states one. A value that is an object, as a period is, gives its fields in place of `value`. |
| `aliases`, `org_budgets`, `annual_budgets`, `deadlines`, `participant_orgs`, `researchers` | The chosen rows, as Grouping describes, each with its value's fields, `quote`, `url` and `title`. |
| `unit_quote` | Beside the `quote` of each `total_budget`, `org_budgets` and `annual_budgets` value and conflict: the text that states the amount's unit, or `null` when the quote writes it or the amount is in 원. |
| `conflicts` | Each claim of the group that Grouping makes a conflict: `attribute`, the value as above, then `quote`, `url` and `title`. |
| `sources` | Every source that names one of the group's entities, with `document`, the `kind`, `date` and `quote` of its first `document` claim, whichever Project that claim is about, or `null`, as for every source other than `docs`, `upload` and `notion`. Bizmap matches a value's `url` to its source's document. |

An excluded source contributes no claim, and an entity whose chunks all belong to excluded sources leaves the group. A claim or source whose `url` fails `source_is_approved` is left out, as in `search`. Researcher names and rates are personal data: the stores hold them as they hold any quote, and `projects` returns them only under these same rules. The command opens the generation as `search` does, needs the embedding keys only to open it, and calls no model. It fails as `search` does on a generation it cannot open: `invalid_query` when `exclude` is not a list of strings, `graph_model_settings_invalid` when the current settings fail, `graph_model_profile_changed` when they give another profile ID than the generation's, `graph_generation_model_invalid` when the generation's stored model fields no longer give its profile ID, and `{"error": "slack_graph_failed", "exception": "<type name>"}`, logged in `graph-failures.log`, for anything else, such as a root without `ready.json`.

## Threat model

Source text is untrusted: whoever writes a collected Slack message, document or upload writes text the claim stage reads. Such an author can join two Projects their source names with one sentence that gives one as the other's name, join a Project their source names to a 사업 by stating that 사업's formal name, which their text must then hold, as the Project's formal name, set any value of a 사업 their source joins, including a budget, a deadline or a researcher's rate, and rank their document above the 사업's other documents by writing text the model reads as a change approval, since document kind outranks source type, make their own source unreadable with text that turns the reply into something other than JSON lines, and make their own source's call fail, as with text the model refuses to answer, which leaves only that source unread. They cannot read another source, since each call holds the chunks of one source; cannot rank a Slack message above a document, since only `docs`, `upload` and `notion` sources have a document kind; cannot make a claim about a Project their source does not name, since a claim about a Project outside the call's list is dropped, nor join one by giving its name as an alias, since an alias joins only Projects its own source names; and cannot put text in a value or quote that their chunk does not hold, since each quote must be in its chunk and each value in its quote. This is acceptable because every value is a candidate shown with its quote and source for a person to approve, so a false join or value points at the sentence that caused it and is rejected there.

## Known limits

| Limit | Effect |
|---|---|
| A table row cut by the fixed 1,600-character chunk boundary | Neither chunk holds the row whole, so its claim's quote fails or states only part of the row. |
| A year written as a word, `내년` or `내후년` | A message's month and day still count from the message's own year. |
| An amount written in Korean numerals (`금 일십오억원정`) | States no amount; the same amount in digits beside it is kept. |
| A table with years as its columns | Every row quote holds several 연차, so it gives no year's budget. |
| Two stages' `1차년도` | Share the key of year 1, so one source's second stage's first year is a conflict. |
| One thread that moves its own deadline | Keeps both dates as rows, since one source lists every distinct deadline. |

## Tests

| Behavior | Test |
|---|---|
| A document with the formal name and period and a Slack thread naming the 사업 by its short name, joined by a sentence that states the short name, give one 사업 with both values, their quotes and the alias. | `build-batch` with a fake chat server, then `projects`. |
| The period on a page that does not name the 사업 is found. | Two-chunk document, period only in the second chunk. |
| No stated name or period gives `null`. | Source naming a Project without either. |
| A period of one year is dropped, also beside a word that starts with `총` or `전체`, and kept beside a total-period phrase. | Fake replies claiming `1차년도`, `1차 년도`, `당해 연도` and `2년차` periods as total periods. |
| A period needs each end's year and month as a pair in the quote. | `2026-4` and `2026년 4월` kept; the same numbers standing apart, or as `2026년 4개`, dropped. |
| A quote not in the chunk, a project not listed, or a value outside its attribute's shape, values or quote is dropped. | Fake reply with each. |
| A 계획서 with a budget table in 천원 gives its total, each organization's and each year's budget in 원, with their quotes and the table's unit header as `unit_quote`. | A budget table with a total, two organization rows and three year rows. |
| A table's number is converted by a stated unit, and dropped when converted without a unit, read as 원 below a header its window writes, left unconverted beside one, or when its `unit_quote` is not in the window or states no unit. | An organization row of a table in 천원 with each `unit_quote`. |
| A number takes the one unit its quote writes apart from a number, in a column header, in parentheses or in a 단위 note, and is never kept as 원 beside it; two units, another currency, and a unit syllable that starts a word (`조민서`, `천안캠퍼스`, `백업센터`, `조정`) are no unit; an empty `unit_quote` counts as none. | The claim check over each quote. |
| A row takes the unit a header in the chunk before it states, and its number is not 원 below that header. | A budget table whose header ends the first chunk. |
| A year's budget quoted from a header and data row of several years, or beside a second calendar year, is dropped. | The claim check over each quote. |
| A period may write two digits of each year and an end in the start's year, for a researcher, a year's budget and a total period. | The claim check over each quote. |
| An organization, period, rate or date that is empty or not stated in the quote is null and the claim kept, and a document kind the quote does not name is `other`. | The claim check over each field. |
| A rate written as `0.30` is kept as 30, whether the reply wrote 30 or 0.3. | The claim check over a researcher row. |
| A total period is kept beside a year's after `총 연구개발기간`, `총 과제기간`, `총 사업 수행기간` and `전체 연구개발기간`, and beside `연차별`. | The claim check over each quote. |
| A U+2028 inside a quote leaves the reply readable. | A document whose formal name sentence holds one. |
| A researcher the later document lists without 소속기관, or does not list, is a conflict, not a second current researcher. | A proposal and a plan with `researcher` rows. |
| A deadline a thread words otherwise than the document is a conflict. | A document and a thread joined by an alias. |
| `주식회사 가온소프트` and `(주)가온소프트` are one organization: the plan's budget is current, and the proposal's is a conflict only when its amount differs. | A proposal and a plan with `org_budget` rows. |
| An agreement plan whose cover writes only its month keeps its kind with a null date and outranks the proposal. | A plan and a proposal with `document` and `total_budget` claims. |
| A researcher row without 소속기관 joins the one row of the name with it and fills its rate, and is a conflict beside a different rate or two organizations. | A summary table and a 참여연구원 table in one document. |
| A total budget is kept when the quote writes it in 원 or with its unit, compound amounts (`5,000만원`, `15억 3천만원`, `1억 2,500만원`, `3천 5백원`, `3천 5백만원`) and `15억` or `5천만` without `원` included, and dropped for a part of a compound amount, `15억 3천` or `3천` without `원`, scales that rise (`5백 3천원`), a bare number converted without a unit, a wrong amount, a string and a number from a date. | Fake replies with each. |
| A year's budget is kept only when its quote states the 연차, as `N차년도` or a calendar year followed by its 연차. | Fake replies with the row's year, another year, `2027년(2차)`, `2년 차`, a calendar year alone and `26년 차기`. |
| An organization's or year's amount, or a rate, that the quote does not state is dropped, as is a rate found only in a date or above 100. | Fake replies with each. |
| A researcher table gives one researcher per row with organization, role, rate and period. | A three-row 참여연구원 table. |
| A researcher table without an organization column gives one researcher per person, with `org` null. | A two-row 투입인력 table without 소속기관. |
| Client, sector, kind and participating organizations are kept with their quotes. | A document stating each. |
| A thread's deadline and a document's different date for it give the document's date and a conflict. | A document and a thread joined by an alias. |
| A thread's `6월 30일` is the first 6월 30일 on or after its message's date, whatever year the reply wrote: 2027-06-30 from 2027-05-10 or 2027-06-30, 2028-06-30 from 2027-07-02. | A thread with each `occurred_at`. |
| A month and day without a year count from the Slack message span that holds them, not the thread's first message. | A two-message thread with message spans. |
| A month and day without a year count forward from a Slack message or a user update for a deadline and back for a document's date, and a Jira issue's are dropped. | The claim check over a deadline in each source type and a thread's document date. |
| A document's date needs its year, which two or four digits can write (`27.6.30`, `2027.6.30`), its `6월 30일` is dropped, and a section number (`10.1.1 절`, `1.10.1.1`, `10.1.1.2`) is no date, while `27.6.30 조사` is one. | A document with each. |
| A proposal and a 협약 사업계획서 giving one researcher 40% and 30% give the plan's rate, the proposal's as a conflict, and each source's document kind and date, though the proposal is dated and edited later. | Two documents with `document` and `researcher` claims. |
| Of two change approvals, the later dated gives the value though the other was edited later. | Two documents with `document` and `total_budget` claims. |
| A 협약서 in Notion gives the value over a later proposal in Drive. | A Notion and a Drive document with `document` and `total_budget` claims. |
| A Slack message that reads as a change approval ranks below a proposal, whose value it conflicts with, and shows no document kind. | A thread and a proposal with `document` and `total_budget` claims. |
| A source's document kind ranks its claims about every Project it names, and shows as its `document` in each 사업. | A plan whose `document` claim is about another Project than its budget claim. |
| The first-ranked source that states an attribute gives all its rows: a plan's two periods for a researcher replace the proposal's row, which is a conflict, a report due in two years gives two deadlines, and one name in two organizations is two researchers. | A proposal and a plan with `researcher` and `deadline` rows. |
| One source's second value of an organization's budget or role, or of a year's budget, is a conflict. | A plan stating each twice. |
| A window whose reply passes the output limit is read again in halves, and one chunk of a dense researcher table replies in under half the limit. | A three-chunk table of 90 rows against a fake model that cuts replies off at 8,192 o200k_base tokens. |
| A chunk whose own reply passes the output limit leaves its source unread with `claims_error`. | The same table against a limit of 1,000 tokens. |
| A cut-off window is asked again as halves at once, not as itself, and each reply, a half's included, raises `model_calls` in `index/progress.json`. | `build-batch` against a fake HTTP model that cuts off the reply of a two-chunk window. |
| A project name the reply writes in another Unicode form is the listed one, and a period written in full-width characters is kept. | An NFD entity name, and a full-width period. |
| An alias joins only Projects its own source names: another source cannot join or rename a 사업 with an alias, and sources that each call their project `본 사업` stay apart. | A second document whose alias matches another document's Project, and three sources with generic aliases. |
| Formal names that differ only in brackets or a company mark join; one that differs in its suffix is a conflict. | Fake replies with each spelling. |
| `exclude` removes a source's claims and entities. | `projects` with the document excluded. |
| A changed stage digest reruns only the stage: extraction responses are reused and the profile ID is unchanged. | Two builds with a patched stage number, and with a patched prompt. |
| Every pattern of the module, `MARKS` included, is in the stage digest. | Each pattern changed in turn. |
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
| A one-chunk reply cut off at the output limit leaves the source unread with `claims_error`, without asking it again, until a later batch reads it. | A fake HTTP model that answers with `finish_reason` `length`, then a whole reply. |
| A failed claim call publishes the batch with `claims_error`, the source stays pending until a later batch reads it, and neither the replies nor `graph-failures.log` hold the API key or source text beyond the kept quotes. | `build-batch` and `projects` through the command line against a fake HTTP model that answers 503 for one source. |
