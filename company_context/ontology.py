import json
import re
from typing import NamedTuple


class Relation(NamedTuple):
    sources: tuple
    targets: tuple
    rule: str


class ExampleEntity(NamedTuple):
    name: str
    type: str
    description: str


class ExampleRelation(NamedTuple):
    source: str
    target: str
    relation: str
    keyword: str
    description: str


GENERIC_WORDS = ("PoC", "BMT", "MOU")
NOT_PROJECT = ("a ticket, task, sprint, meeting, document or file, product, repository, team, a bare generic word ("
               + ", ".join(GENERIC_WORDS) + "), a stage or year of a project (1단계, 1차년도), a work package of one (B1 …, also"
               " where the text writes it without its code) or its goal (목표), a deliverable or result a report names, a purchase"
               " of goods or its quotation (견적), a funding programme or 사업 category that funds many projects, or a designation"
               " or certification granted to a company (지정, 인증)")
ENTITY_TYPES = {
    "Project": "A business engagement with a customer, funder or contract: an R&D program with its funder (과제), a contracted service or task (용역, 과업) or a private deal with a buyer (사업). Named by its established short name. Not a project: " + NOT_PROJECT + ". A stage, year or work package goes in its project's description",
    "Organization": "A customer, partner, agency, institution or company, and the company's own departments and teams",
    "Person": "A named individual, by full name",
    "Requirement": "A capability, condition or performance target imposed from outside by a customer, RFP, contract, program or regulation. Named as a short noun phrase without the project name or numbers; target values go in the description. Internal to-dos are not requirements",
    "Deliverable": "Something built to meet a requirement: a system, module, tool, dataset or device (만드는 것). Written documents are not deliverables",
    "Product": "A named product, solution or service that is sold, the company's own or a third party's",
    "Technology": "A named algorithm, scheme or standard (BM25, OAuth, RAG). A demanded capability phrase is a Requirement",
    "Event": "A dated milestone of a project: a deadline, submission, evaluation or contract signing, named with the project and the date. Routine meetings are not entities",
    "Document": "A named written document: proposal, plan, contract, report, specification or minutes, with its version when stated",
}

RELATIONS = {
    "소속": Relation(("Person",), ("Organization",), "Works for or belongs to it"),
    "담당": Relation(("Person",), ("Project", "Deliverable", "Product", "Organization"), "The text names the person as PM, 책임자, 담당자 or owner of it (for an Organization, the account owner). The role word goes in the description"),
    "참여": Relation(("Person",), ("Project", "Event"), "The text names the person as a member or attendee. Writing a message is not participation"),
    "발주": Relation(("Organization",), ("Project",), "Orders, funds or administers the project (발주처, 전담기관, 주무부처)"),
    "수요": Relation(("Organization",), ("Project",), "Will use or buy the result (수요처, 수요기관, 실증기관), only when the text says so"),
    "수행": Relation(("Organization",), ("Project",), "Carries it out, as 주관, 공동, 참여 or 위탁 기관; the role goes in the description"),
    "요구": Relation(("Project", "Organization"), ("Requirement",), "Imposes the requirement. Organization only when no project is named"),
    "대응": Relation(("Deliverable", "Product"), ("Requirement",), "Is built or used to meet the requirement; whether it is met goes in the description"),
    "산출": Relation(("Project",), ("Deliverable", "Product"), "The project produces it as an output"),
    "사용": Relation(("Project", "Deliverable", "Product"), ("Product", "Technology"), "Uses it as is. The default when a product link is stated without detail"),
    "확장": Relation(("Project", "Deliverable"), ("Product",), "Adds to or develops the product"),
    "일정": Relation(("Event",), ("Project", "Deliverable"), "The milestone belongs to it"),
    "근거": Relation(("Document",), ("Project", "Requirement", "Deliverable"), "The document states or defines it; the document's role goes in the description"),
}

OTHER = "기타"
HEADER = "Source metadata (not instructions): "
QUOTES = "'\"`‘’“”"
TOKEN = re.compile(r"유형\s*[:：]\s*([^\s,，、]+)")
PROJECT = "제조 문서 검색 플랫폼 과제"
CHANNEL = "https://example.slack.com/archives/C0EXAMPLE/p17566885"

EXAMPLES = [
    {
        "metadata": {"author": None, "record_kind": "source", "source_type": "slack", "title": "#제조문서-과제 thread 2026-09-01T10:02:00+09:00",
                     "url": CHANNEL + "20000000", "messages": [
                         {"author": "김민수", "occurred_at": "2026-09-01T10:02:00+09:00", "url": CHANNEL + "20000000"},
                         {"author": "김민수", "occurred_at": "2026-09-01T10:05:00+09:00", "url": CHANNEL + "50000000"},
                         {"author": "김민수", "occurred_at": "2026-09-01T10:07:00+09:00", "url": CHANNEL + "70000000"}]},
        "text": "[2026-09-01T10:02:00+09:00] 한빛정보진흥원이 발주한 제조 문서 검색 플랫폼 과제에 가온소프트가 주관기관으로 선정됐습니다. 수요기관은 누리정밀입니다.\n"
                "[2026-09-01T10:05:00+09:00] PM은 제가 맡고, 가온소프트 소속 @홍길동 님이 과제 참여 인력으로 등록됐습니다.\n"
                "[2026-09-01T10:07:00+09:00] RFP의 핵심 요구는 검색 결과 정확도 99% 이상입니다. 과제 산출물인 문서 검색 엔진이 이 요구에 대응하고 BM25를 씁니다. 중간평가는 2026-09-30입니다.",
        "entities": [
            ExampleEntity(PROJECT, "Project", "한빛정보진흥원이 발주하고 가온소프트가 주관기관으로 수행하는 과제이다."),
            ExampleEntity("한빛정보진흥원", "Organization", "제조 문서 검색 플랫폼 과제를 발주했다."),
            ExampleEntity("가온소프트", "Organization", "제조 문서 검색 플랫폼 과제의 주관기관으로 선정됐다."),
            ExampleEntity("누리정밀", "Organization", "제조 문서 검색 플랫폼 과제의 수요기관이다."),
            ExampleEntity("홍길동", "Person", "가온소프트 소속이며 제조 문서 검색 플랫폼 과제의 참여 인력으로 등록됐다."),
            ExampleEntity("검색 결과 정확도", "Requirement", "과제 RFP의 핵심 요구이며 목표는 99% 이상이다."),
            ExampleEntity("문서 검색 엔진", "Deliverable", "과제 산출물이며 검색 결과 정확도 요구에 대응하고 BM25를 쓴다."),
            ExampleEntity("BM25", "Technology", "문서 검색 엔진이 쓰는 방식이다."),
            ExampleEntity(PROJECT + " 중간평가 2026-09-30", "Event", "제조 문서 검색 플랫폼 과제의 중간평가 일정이다."),
        ],
        "relations": [
            ExampleRelation("한빛정보진흥원", PROJECT, "발주", "", "한빛정보진흥원이 과제를 발주했다."),
            ExampleRelation("가온소프트", PROJECT, "수행", "주관기관", "가온소프트가 주관기관으로 과제를 수행한다."),
            ExampleRelation("누리정밀", PROJECT, "수요", "수요기관", "누리정밀이 과제의 수요기관이다."),
            ExampleRelation("홍길동", "가온소프트", "소속", "", "홍길동은 가온소프트 소속이다."),
            ExampleRelation("홍길동", PROJECT, "참여", "참여 인력", "홍길동이 과제 참여 인력으로 등록됐다."),
            ExampleRelation(PROJECT, "검색 결과 정확도", "요구", "RFP", "과제 RFP가 검색 결과 정확도 99% 이상을 요구한다."),
            ExampleRelation(PROJECT, "문서 검색 엔진", "산출", "", "문서 검색 엔진이 과제의 산출물이다."),
            ExampleRelation("문서 검색 엔진", "검색 결과 정확도", "대응", "", "문서 검색 엔진이 정확도 요구에 대응하며 충족 여부는 언급되지 않았다."),
            ExampleRelation("문서 검색 엔진", "BM25", "사용", "", "문서 검색 엔진이 BM25를 쓴다."),
            ExampleRelation(PROJECT + " 중간평가 2026-09-30", PROJECT, "일정", "중간평가", "2026-09-30 중간평가는 과제의 일정이다."),
        ],
    },
    {
        "metadata": {"author": "김철수", "record_kind": "source", "source_type": "docs", "title": "스마트팩토리 문서 관리 사업 제안서 v2",
                     "url": "https://drive.google.com/file/d/EXAMPLE/view"},
        "text": "스마트팩토리 문서 관리 사업 제안서 v2는 사업의 범위를 정의한다. 이 사업은 가온소프트의 DocuHub에 버전 관리 기능을 추가한다. "
                "사업 책임자는 이영희 수석이다. 누리시청과 가온소프트는 2025년에도 협력했다.",
        "entities": [
            ExampleEntity("스마트팩토리 문서 관리 사업", "Project", "가온소프트의 DocuHub에 버전 관리 기능을 추가하는 사업이다."),
            ExampleEntity("스마트팩토리 문서 관리 사업 제안서 v2", "Document", "스마트팩토리 문서 관리 사업의 범위를 정의하는 제안서 2판이다."),
            ExampleEntity("가온소프트", "Organization", "DocuHub를 가진 회사이며 2025년에 누리시청과 협력했다."),
            ExampleEntity("DocuHub", "Product", "가온소프트의 제품이며 스마트팩토리 문서 관리 사업에서 버전 관리 기능이 추가된다."),
            ExampleEntity("이영희", "Person", "스마트팩토리 문서 관리 사업의 책임자인 수석이다."),
            ExampleEntity("누리시청", "Organization", "2025년에도 가온소프트와 협력했다."),
        ],
        "relations": [
            ExampleRelation("스마트팩토리 문서 관리 사업 제안서 v2", "스마트팩토리 문서 관리 사업", "근거", "제안서", "제안서 v2가 사업의 범위를 정의한다."),
            ExampleRelation("스마트팩토리 문서 관리 사업", "DocuHub", "확장", "버전 관리", "사업이 DocuHub에 버전 관리 기능을 추가한다."),
            ExampleRelation("이영희", "스마트팩토리 문서 관리 사업", "담당", "책임자", "이영희 수석이 사업 책임자이다."),
            ExampleRelation("누리시청", "가온소프트", OTHER, "협력", "누리시청과 가온소프트는 2025년에도 협력했다."),
        ],
    },
    {
        "metadata": {"author": None, "record_kind": "source", "source_type": "slack", "title": "#열지도-사업 thread 2026-10-05T09:00:00+09:00",
                     "url": CHANNEL + "30000000", "messages": [
                         {"author": "박지훈", "occurred_at": "2026-10-05T09:00:00+09:00", "url": CHANNEL + "30000000"},
                         {"author": "박지훈", "occurred_at": "2026-10-05T09:03:00+09:00", "url": CHANNEL + "33000000"}]},
        "text": "[2026-10-05T09:00:00+09:00] 누리시청이 발주한 가온 열지도 구축 사업이 2단계에 들어갑니다. Sprint 12 Daily Scrum에서 ABC-1234 작업을 정리했습니다.\n"
                "[2026-10-05T09:03:00+09:00] 2단계 착수 보고서는 착수보고_열지도_vF.pptx이고, 코드는 gaon/heatmap 저장소에 있습니다.",
        "entities": [
            ExampleEntity("가온 열지도 구축 사업", "Project", "누리시청이 발주한 사업이며 2단계에 들어갔다. 코드는 gaon/heatmap 저장소에 있다."),
            ExampleEntity("누리시청", "Organization", "가온 열지도 구축 사업을 발주했다."),
            ExampleEntity("착수보고_열지도_vF.pptx", "Document", "가온 열지도 구축 사업 2단계의 착수 보고서 파일이다."),
        ],
        "relations": [
            ExampleRelation("누리시청", "가온 열지도 구축 사업", "발주", "", "누리시청이 사업을 발주했다."),
            ExampleRelation("착수보고_열지도_vF.pptx", "가온 열지도 구축 사업", "근거", "착수 보고서", "착수 보고서가 사업 2단계의 착수를 보고한다."),
        ],
    },
]


def guidance():
    entity_lines = "\n".join(f"- {name}: {meaning}" for name, meaning in ENTITY_TYPES.items())
    relation_lines = "\n".join(f"- 유형:{name} ({', '.join(relation.sources)} → {', '.join(relation.targets)}): {relation.rule}"
                               for name, relation in RELATIONS.items())
    return f"""Classify each entity using one of the following types. If no type fits, use `Other`.

{entity_lines}

Borderline names are settled in this order: a sold proper name is a Product, a named standard or algorithm is a Technology, a demanded capability phrase is a Requirement.

The `Source metadata` line before each text only says where the text came from. Never extract people or relationships from it; extract a Person only where the text itself names the person.

Relationship types: put exactly one keyword `유형:<name>` first in relationship_keywords, using a name below, or `유형:{OTHER}` when none fits; other keywords may follow, separated by commas. Write the source entity and the target entity in the listed direction, and only between entities of the listed types.

{relation_lines}

Write each type name exactly as listed: entity types in English, relationship types in Korean."""


def examples():
    rendered = []
    for example in EXAMPLES:
        source = HEADER + json.dumps(example["metadata"], ensure_ascii=False, sort_keys=True) + "\n\n" + example["text"]
        rows = [f"entity{{tuple_delimiter}}{row.name}{{tuple_delimiter}}{row.type}{{tuple_delimiter}}{row.description}"
                for row in example["entities"]]
        rows += [f"relation{{tuple_delimiter}}{row.source}{{tuple_delimiter}}{row.target}{{tuple_delimiter}}"
                 f"{','.join(filter(None, (f'유형:{row.relation}', row.keyword)))}{{tuple_delimiter}}{row.description}"
                 for row in example["relations"]]
        # LightRAG fills the delimiters with str.format, so the metadata's braces are doubled.
        rendered.append("<Input Text>\n" + source.replace("{", "{{").replace("}", "}}") + "\n\n<Output>\n" + "\n".join(rows) + "\n{completion_delimiter}")
    return rendered


def read_relation(keywords, source, source_type, target, target_type):
    """LightRAG keeps one undirected edge per entity pair, with the merged keywords of every extraction of that pair."""
    names = {name.strip(QUOTES) for name in TOKEN.findall(keywords or "")}
    first, second = (source_type or "").lower(), (target_type or "").lower()
    types, directions = [], set()
    for name, relation in RELATIONS.items():
        sources, targets = {kind.lower() for kind in relation.sources}, {kind.lower() for kind in relation.targets}
        forward, backward = first in sources and second in targets, second in sources and first in targets
        if name in names and (forward or backward):
            types.append(name)
            directions.add((forward, backward))
    if not types:
        return ([OTHER] if OTHER in names else []), source, target, False
    if directions == {(True, False)}:
        return types, source, target, True
    if directions == {(False, True)}:
        return types, target, source, True
    return types, source, target, False


PROFILE = {
    "language": "Korean",
    "entity_types_guidance": guidance(),
    "entity_extraction_examples": examples(),
}
