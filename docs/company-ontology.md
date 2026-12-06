# Company ontology and hybrid search

TL;DR: The engine owns the ontology of the company graph: entity types, relation types and their extraction rules. The `business` extraction profile is generated from it. People come from a directory in the snapshot, not from the graph: a keyword index of each generation's chunks carries their names, a `chunk_people` table records who wrote or was mentioned in each chunk, and every graph search fuses the graph result with the keyword result by reciprocal rank fusion. Graphs built with the `business` profile ask for one rebuild after release.

## Ontology

The ontology lives in `company_context/ontology.py` as data: each entity type and relation type with its definition and extraction rule. The `business` profile's entity type guidance and its Korean extraction examples are generated from it, and `index_config` digests both, so an edited ontology yields a new profile id.

| Entity type | Definition |
|---|---|
| Project | A business engagement with a customer or funder and a period: an R&D program, a commercial deal or a contracted task (사업, 과제, 과업). Named by its established short name |
| Organization | A customer, partner, agency, institution or company, and the company's own departments and teams |
| Person | A named individual, by full name |
| Requirement | A capability, condition or performance target imposed from outside by a customer, RFP, contract, program or regulation. Named as a short noun phrase without the project name or numbers; target values go in the description. Internal to-dos are not requirements |
| Deliverable | Something built to meet a requirement: a system, module, tool, dataset or device (만드는 것). Written documents are not deliverables |
| Product | A named product, solution or service that is sold, the company's own or a third party's |
| Technology | A named algorithm, scheme or standard (CKKS, ML-KEM, RAG). A demanded capability phrase is a Requirement |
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

## Relation types in the graph

LightRAG 1.5.7 stores one undirected edge per entity pair and merges the keywords of every extraction of that pair into a sorted set, so neither keyword position nor edge direction survives. The generated prompt therefore asks for exactly one keyword token `유형:<name>`, or `유형:기타` when no relation fits. A reader finds the token by its prefix, takes the direction from the from → to types and the two entities' types, and discards a token whose types do not fit. No relation joins two entities of the same type except `사용` between products, which a reader shows undirected. Search results carry the relation type of each graph relation and do not rank by it.

Entities are merged by name and their type is decided by majority, so the graph is a search and navigation aid. The 사업–요구사항–산출물–제품 map reads Bizmap's reviewed records, which carry quotes and review state; the graph only proposes candidates for review.

## People

The snapshot carries a people directory, `{"people": {person_id: {"name", "aliases"}}}`, where `person_id` is stable (the Slack user id), `name` is the real name and `aliases` holds the other names (display name). Records refer to people by `person_id`: a record's author, and for Slack each message span's author. The chunk header carries only the author's real name, so a real-name change re-extracts that person's records; aliases and other people's entries are excluded from document and chunk identity.

When a generation is published, the engine writes a `chunk_people(chunk_id, person_id, name, role)` table, where `role` is `author` or `mentioned` and `person_id` is empty for an author known only by name. A mention is a Slack `<@U…>` in the chunk text whose id is in the directory. A Slack chunk's authors are the authors of the spans it holds. A Drive or Notion document's author covers each of its chunks; Bizmap sends the document owner, or for a shared drive file the last modifier, and a Notion page's creator. A record or span gives either a directory `person_id` or, with `person_id` null, an `author` name; records without `person_id` are rejected.

The graph holds no metadata people and no co-occurrence edges: a Person entity exists only where the text names the person, and `참여` and `담당` hold only what the text states. "Which projects this person talks about" is answered at read time from `chunk_people` and the entities' source chunks.

## Hybrid search

Each generation holds a SQLite FTS5 index of its chunks with three columns, `text`, `title` and `people` (the real names and aliases of the chunk's people), using `unicode61` with prefix lengths 2 and 3, written when the generation is published. A generation published before this release has no index and is searched graph-only, which `retrieval` reports.

A search strips a trailing Korean particle from each query word, then asks FTS for chunks holding every word as a prefix, ordered by `bm25` with column weights favoring `people` and `title`; when that returns fewer than 20 chunks it adds chunks holding any word. When a query word exactly matches a directory name or alias, that person's chunks form a third ranked list, ordered by `bm25` over the remaining words, or newest first when none remain. The graph result's chunk order and these lists are fused by reciprocal rank fusion with offset 60, each list cut at 50, keeping the graph order among ties. Chunks that only the keyword lists found are read from the corpus. Entities and relations come from the graph result unchanged. Both `mix` and `naive` searches are fused.

## Rebuild

The ontology, its extraction examples and the people directory handling are part of the `business` profile's index configuration, so the first build after release rebuilds every graph built with that profile: the unified company graph, private Slack graphs and shared knowledge bases built from them. Textbooks and other graphs without a profile are unchanged.
