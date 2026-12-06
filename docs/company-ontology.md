# Company ontology and hybrid search

TL;DR: The engine owns the ontology of the company graph: entity types, relation types, and the people known from record metadata. The extraction prompt is generated from it, people and the passages they wrote or were mentioned in become graph structure without relying on the model, and every graph search fuses the graph result with a keyword index of the same generation by reciprocal rank fusion. Changing the ontology changes the profile id, so published graphs ask for one rebuild.

## Ontology

The ontology lives in `company_context/ontology.py` as data: each entity type and relation type with a one-line definition. The `business` extraction profile is generated from it, and `index_config` digests it, so an edited ontology yields a new profile id.

| Entity type | Definition |
|---|---|
| Project | A business engagement of the company: an R&D program, a commercial deal or a contracted task (사업, 과제, 과업) |
| Organization | A customer, partner, government agency, institution or team, including the company's own departments |
| Person | A named individual |
| Requirement | Something a customer, contract, program or regulation requires (요구사항, 규격, 조건) |
| Deliverable | Something the company produces or submits for a project (산출물, 보고서, 납품물) |
| Product | A product, solution or service, the company's own or a third party's |
| Technology | A technical method, algorithm or standard |
| Event | A meeting, review, contract signing, deadline or other dated occurrence |
| Document | A named document such as a proposal, contract, specification or minutes |

| Relation | From → to | Meaning |
|---|---|---|
| 소속 | Person → Organization | The person works for or belongs to the organization |
| 담당 | Person → Project, Deliverable, Product | The person leads or is in charge of it |
| 참여 | Person, Organization → Project, Event | Takes part without leading |
| 발주 | Organization → Project | The organization funds, orders or hosts the project |
| 수행 | Organization → Project | The organization carries out the project |
| 요구 | Project, Organization → Requirement | Requires it |
| 충족 | Deliverable, Product → Requirement | Satisfies the requirement |
| 산출 | Project → Deliverable | The project produces the deliverable |
| 적용 | Product, Technology → Project | Is used in the project |
| 구현 | Product → Technology | The product implements the technology |
| 일정 | Event → Project | The event is a milestone or meeting of the project |
| 근거 | Document → Project, Requirement | The document states or defines it |

LightRAG 1.5.7 relations carry free-form keywords and no type field. The generated prompt asks the model to begin a relation's keywords with one of the relation names above, or `기타` when none fits, and to use the listed entity types exactly. Search and the 사업–요구사항–산출물–제품 map read a relation's type from its first keyword.

## People from metadata

Bizmap sends each record's author and mentioned people as `people`: a list of `{"name", "aliases", "role"}`, where `role` is `author` or `mentioned` and `aliases` holds the person's other names (Slack display name, real name). The chunk header keeps the author's name for embedding and keyword search.

After a source's extraction, the engine upserts one Person entity per person under the canonical name, adds the source's chunk ids to that entity's sources, and merges any extracted entity whose name equals an alias into it. A graph search that reaches the Person entity therefore reaches every passage the person wrote or was mentioned in, whether or not the model extracted them from that passage. For each other entity extracted from a chunk the person wrote, the engine adds or strengthens a `참여` relation from the person to it, weighted by the number of such chunks.

Drive and Notion records carry their owner and last modifier as `author` once Bizmap collects them; until then they have no metadata people.

## Hybrid search

Each generation holds a SQLite FTS5 index of its chunk texts (`unicode61`, prefix lengths 2 and 3), written when the generation is published and created from the stored chunks on the first search of a generation that lacks it. A search runs the existing `mix` retrieval and an FTS query that requires each query word as a word prefix, then orders chunks by reciprocal rank fusion with offset 60, keeping the graph order among ties. Entities and relations come from the graph result unchanged. Bizmap's browser-side relevance rules are removed once every graph it searches is fused this way.

## Rebuild

The ontology and the metadata people change the index configuration, so the first build after release rebuilds every unified graph, shared knowledge base and textbook. The keyword index needs no rebuild.
