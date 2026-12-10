# Company ontology and hybrid search

TL;DR: The engine owns the ontology of the company graph: entity types, relation types and their extraction rules, from which the `business` extraction profile is generated. People come from a directory in the snapshot: each generation's keyword index carries their names, a `chunk_people` table records who wrote or was mentioned in each chunk, and every graph search fuses the graph result with the keyword result by reciprocal rank fusion. A generation built with a different `business` profile refuses to open, so its searches fail until it is rebuilt.

## Ontology

The ontology lives in `company_context/ontology.py` as data: each entity type and relation type with its definition and extraction rule. The `business` profile's entity type guidance and its Korean extraction examples are generated from it, and `index_config` digests both, so an edited ontology yields a new profile id. A test keeps the tables below equal to the code.

| Entity type | Definition |
|---|---|
| Project | A business engagement with a customer, funder or contract: an R&D program with its funder (과제), a contracted service or task (용역, 과업) or a private deal with a buyer (사업). Named by its established short name. Not a project: a ticket, task, sprint, meeting, document or file, product, repository, team, a bare generic word (PoC, BMT, MOU), a stage or year of a project (1단계, 1차년도), a work package of one (B1 …, also where the text writes it without its code) or its goal (목표), a deliverable or result a report names, a purchase of goods or its quotation (견적), a funding programme or 사업 category that funds many projects, or a designation or certification granted to a company (지정, 인증). A stage, year or work package goes in its project's description |
| Organization | A customer, partner, agency, institution or company, and the company's own departments and teams |
| Person | A named individual, by full name |
| Requirement | A capability, condition or performance target imposed from outside by a customer, RFP, contract, program or regulation. Named as a short noun phrase without the project name or numbers; target values go in the description. Internal to-dos are not requirements |
| Deliverable | Something built to meet a requirement: a system, module, tool, dataset or device (만드는 것). Written documents are not deliverables |
| Product | A named product, solution or service that is sold, the company's own or a third party's |
| Technology | A named algorithm, scheme or standard (BM25, OAuth, RAG). A demanded capability phrase is a Requirement |
| Event | A dated milestone of a project: a deadline, submission, evaluation or contract signing, named with the project and the date. Routine meetings are not entities |
| Document | A named written document: proposal, plan, contract, report, specification or minutes, with its version when stated |

| Relation | From → to | Meaning and extraction rule |
|---|---|---|
| 소속 | Person → Organization | Works for or belongs to it |
| 담당 | Person → Project, Deliverable, Product, Organization | The text names the person as PM, 책임자, 담당자 or owner of it (for an Organization, the account owner). The role word goes in the description |
| 참여 | Person → Project, Event | The text names the person as a member or attendee. Writing a message is not participation |
| 발주 | Organization → Project | Orders, funds or administers the project (발주처, 전담기관, 주무부처) |
| 수요 | Organization → Project | Will use or buy the result (수요처, 수요기관, 실증기관), only when the text says so |
| 수행 | Organization → Project | Carries it out, as 주관, 공동, 참여 or 위탁 기관; the role goes in the description |
| 요구 | Project, Organization → Requirement | Imposes the requirement. Organization only when no project is named |
| 대응 | Deliverable, Product → Requirement | Is built or used to meet the requirement; whether it is met goes in the description |
| 산출 | Project → Deliverable, Product | The project produces it as an output |
| 사용 | Project, Deliverable, Product → Product, Technology | Uses it as is. The default when a product link is stated without detail |
| 확장 | Project, Deliverable → Product | Adds to or develops the product |
| 일정 | Event → Project, Deliverable | The milestone belongs to it |
| 근거 | Document → Project, Requirement, Deliverable | The document states or defines it; the document's role goes in the description |

The entity types settle borderline names in this order: a sold proper name is a Product, a named standard or algorithm is a Technology, a demanded capability phrase is a Requirement.

The Project definition names what is not a project, and one example is a thread whose ticket, sprint, meeting, stage, file name and repository are not extracted as Projects: the stage goes in its 사업's description and the file is a Document. The extraction examples have the shape of real chunks: a `Source metadata (not instructions)` line, then the text, with Slack messages as `[timestamp] body` lines. The guidance forbids extracting people or relationships from the metadata line, so a Person is extracted only where the text names the person, while a document the text names can still be a Document. The examples state every relation they extract. They are text mode only, so a build with the profile refuses `ENTITY_EXTRACTION_USE_JSON=true`.

## Relation types in the graph

LightRAG 1.5.7 stores one undirected edge per entity pair and merges the keywords of every extraction of that pair, so neither keyword position nor edge direction survives. The prompt asks for one keyword `유형:<name>`, or `유형:기타` when no relation fits. A reader takes, in table order, every `유형:` token whose from → to types fit the two entities' types as `relation_types`; it accepts `,`, `，` and `、` between keywords and ignores quotes around a name. When every fitting type has the same direction, the relation is `directed` and its `source` and `target` follow it; `사용` between two products is undirected. `relation_types` is `["기타"]` when only that token is present, and empty when nothing fits.

Entities are merged by name and their type is decided by majority, so the graph is a search and navigation aid, not a record of facts.

## Projects

A Project entity holds no formal name or period of its own: LightRAG summarizes an entity's description when entities merge, and the summary loses the sentence and the source. A claim stage of `build-batch` records them instead, as claims quoted from the sources, and the `projects` command groups Project entities into 사업 where their names differ only by spacing, letter case or a trailing 사업 or 과제, or where a claim states that two names are one, and lists a 사업 only once a claim states its client, a participating organization or a budget. The design is [project claims](project-claims.md).

## People

The snapshot carries a people directory, `{"people": {person_id: {"name", "aliases"}}}`, where `person_id` is stable (the Slack user id), `name` is the real name and `aliases` holds the other names. A record names its author by `person_id`, and a Slack record names each message span's author the same way; an author outside the directory has `person_id` null and an `author` name. In a `business` snapshot a record or span without a `person_id` key, or with a `person_id` missing from the directory, is rejected.

The engine keeps only the directory entries that a record, span or mention references, in the corpus and in the stored `snapshot.json`. Names and aliases are NFC-normalized, and an alias shorter than two characters or equal to a person's name is dropped.

A Slack mention, `<@U…>` or `<@U…|label>`, whose id is in the directory reaches embedding, extraction and the keyword index as `@<real name>`; source reads keep the captured text, and a mention of another id stays as written. The chunk metadata shows the author's real name, never the `person_id` or aliases. The real names of a record's authors and mentioned people are therefore part of its document and chunk identity, and a changed real name re-extracts the records that name that person; aliases and unreferenced entries change no identity.

Each build writes a `chunk_people(chunk_id, person_id, name, role)` table, where `role` is `author` or `mentioned` and `person_id` is null for an author known only by name. A Slack chunk's authors are the authors of the spans it holds, and a document's author covers each of its chunks. Which projects a person talks about is answered at read time from `chunk_people` and the entities' source chunks.

## Hybrid search

Each build writes `keywords.sqlite` beside the generation: an SQLite FTS5 index of the chunks with columns `text` (mentions rendered), `title` and `people` (the real names and aliases of the chunk's people), NFC-normalized and tokenized by `unicode61` with prefix indexes of lengths 2 and 3. Opening a generation without the file writes it from the stored snapshot, without model calls, through a temporary file that atomically takes the final name, under a lock that first removes the temporary files of killed writers, so the serving process needs write access to the generation directory and fails the open without it. The open resolves a `current` link once and reads every file of that generation.

| Step | Rule |
|---|---|
| Words | The query is NFC-normalized and split on whitespace into at most 32 distinct words without edge punctuation. |
| Names | A run of up to four words names a directory person when, ignoring spacing and edge punctuation, it equals the person's name or alias followed by an optional 님 or 씨 and an optional particle (김민수님이, 민수씨). The longest name wins, so a directory 홍길 does not take the query 홍길은. |
| Other words | A word is searched as a prefix as written and as its stem without one trailing particle: 예산을 searches `"예산을"* OR "예산"*`, which finds 예산에서 and 예산안. A directory name is searched as a prefix of the whole name, so 홍길동 does not match 홍길순. |
| Word list | Chunks holding every word, ordered by `bm25` with weights 1, 3 and 3 for text, title and people; when fewer than 20 match, chunks whose text or title holds any word are added. |
| Person list | With a named person, that person's chunks from `chunk_people`: those whose text or title holds one of the other words, ordered by `bm25`, or newest first by message time when no other word remains. |
| Fusion | The graph result's chunk order and these lists are fused by reciprocal rank fusion with offset 60, each list cut at 100, keeping the graph order among ties, in both `mix` and `naive`. Chunks only the keyword lists found are read from the corpus; entities and relations come from the graph result unchanged. |
| Failure | A keyword-side failure returns the graph result alone, with `retrieval.keyword_index` `failed` and `keyword_error_type`. |

`unicode61` splits on spaces and punctuation, not inside Korean compounds, so a word matches only the start of a token: 제안서 finds 제안서를 but not 사업제안서. Words past the 32nd are not searched.

## Rebuild

The ontology and its extraction examples are part of the `business` profile's index configuration. A generation built with a different `business` profile, which `private_slack_graph.py` sets for every graph it builds, fails to open with a configuration mismatch, so its searches are refused until it is rebuilt; Bizmap search over such graphs is unavailable from the deploy until each rebuild finishes. Chunks no longer render `collected_at`, which changes the index configuration of every generation the engine builds: private textbook graphs and a `sync` index are refused the same way until they are rebuilt, and the next sync rebuilds its index in full.

A graph's profile id digests the approved model fields (URLs, model names, dimensions) and the engine's index configuration, not the settings file's inode or modification time. Saving the model settings again with the same values, or changing only an API key, keeps the id, so callers that compare it keep every graph; changing a model, URL or dimension changes it, and `build`, `build-batch` and `search` then refuse with `graph_model_profile_changed`. A generation stores no key: `build`, `build-batch` and `search` read the keys from the current settings, so rotating or revoking a key needs no rebuild. Generations built before the id dropped the settings revision no longer match their id: `search` refuses them with `graph_generation_model_invalid` and `build-batch` with `graph_model_profile_changed`, so each is rebuilt once, and the embedding key copies those generations hold stay on disk until their directories are deleted. Private textbooks hold their keys the same way: a textbook generation stores its model fields and no key, and its build and search read the keys from the current settings. Textbook search sends the generation's own models and endpoints and gives a role's key only to the endpoint the current settings name for that role, so a rotated key never reaches a host an earlier setting named. A changed embedding model or dimension leaves the published textbooks searchable and only marks them `rebuild_required` in `status`; a changed primary embedding endpoint, or an index this engine can no longer open, refuses search with `rebuild_required`; a primary OpenRouter endpoint whose key the settings no longer hold refuses it with `key_missing`; and a backup the settings no longer name, that they removed, or whose OpenRouter key is gone, is left out of the search instead of refusing it. A changed chat model or chat endpoint leaves textbook search working, since it sends no chat request. Key copies held by textbook generations built before this rule stay on disk until their directories are deleted; search takes no key from a generation, so a revoked copy reaches nothing.

`private_slack_graph.py` keeps a graph's extraction responses in `extraction-responses.json`, a 0600 file beside the graph's generations, so a rebuild from scratch calls the chat model only for chunks whose prompt, apart from the extraction examples, changed. It holds LightRAG's extraction cache rows by source ID, without their prompts; a row's key covers the prompt up to the extraction examples (the chunk text, the entity type guidance with its entity and relation types, and LightRAG's instructions), the chat model, its endpoint and the extraction options, and neither prompts nor document identities carry `collected_at`. The model still reads the examples, but a change to the example text alone keeps every stored row, so the rebuild it starts calls the chat model for no chunk the store holds. The engine refuses to load when LightRAG's extraction template no longer ends with its examples after fixed text, since the key would then drop another field or keep the examples. A build starts with the stored rows of the requested sources. A `build-batch` whose request names `seed_store`, the absolute path of another graph's `extraction-responses.json`, also starts with that store's rows of the requested sources, after the graph's own rows; the engine never writes the seed store. A seed row serves a chunk only when the chunk renders byte-identically in both graphs and the chat model, its endpoint and the extraction options match, since those make up the row's key, so a graph built from scratch over some of another graph's sources, as an audience graph over the unified graph, sends no extraction call for a chunk the other graph extracted under the same model. The graph's own row of a key wins, and when its first reply differs from the seed's, the gleaning call that quotes that reply goes out again. Entity description summaries, embeddings and, with `read_claims` on, the claim stage still call their models. A missing seed store counts as empty, and a seed store that is not a regular file owned by the engine's user without group or other permission bits is refused before the build starts. The engine reads its own store under the same rule and treats one that breaks it as empty. When its extraction finishes, before `build-batch` reads claims, each source the batch holds, whether extracted or kept from the previous generation, keeps only the rows its chunks used, other requested sources keep theirs, and sources the request no longer holds leave, so a batch stopped while it reads claims keeps its extraction. A kept source is refilled too, since the rows a stopped batch stored for an edit it never published would otherwise outlast an undo of that edit. A build that fails during extraction leaves the store as it was.
