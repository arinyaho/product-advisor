"""The company ontology: entity and relation types that generate the `business` extraction profile and read relation types back."""

import re


ENTITY_TYPES = {
    "Project": "A business engagement with a customer or funder and a period: an R&D program, a commercial deal or a contracted task (사업, 과제, 과업). Named by its established short name",
    "Organization": "A customer, partner, agency, institution or company, and the company's own departments and teams",
    "Person": "A named individual, by full name",
    "Requirement": "A capability, condition or performance target imposed from outside by a customer, RFP, contract, program or regulation. Named as a short noun phrase without the project name or numbers; target values go in the description. Internal to-dos are not requirements",
    "Deliverable": "Something built to meet a requirement: a system, module, tool, dataset or device (만드는 것). Written documents are not deliverables",
    "Product": "A named product, solution or service that is sold, the company's own or a third party's",
    "Technology": "A named algorithm, scheme or standard (CKKS, ML-KEM, RAG). A demanded capability phrase is a Requirement",
    "Event": "A dated milestone of a project: a deadline, submission, evaluation or contract signing, named with the project and the date. Routine meetings are not entities",
    "Document": "A named written document: proposal, plan, contract, report, specification or minutes, with its version when stated",
}

# name: (from types, to types, meaning and extraction rule)
RELATIONS = {
    "소속": (("Person",), ("Organization",), "Works for or belongs to it"),
    "담당": (("Person",), ("Project", "Deliverable", "Product", "Organization"), "The text names the person as PM, 책임자, 담당자 or owner of it (for an Organization, the account owner). The role word goes in the description"),
    "참여": (("Person",), ("Project", "Event"), "The text names the person as a member or attendee. Writing a message is not participation"),
    "발주": (("Organization",), ("Project",), "Orders, funds or administers the project (발주처, 전담기관, 주무부처)"),
    "수요": (("Organization",), ("Project",), "Will use or buy the result (수요처, 수요기관, 실증기관), only when the text says so"),
    "수행": (("Organization",), ("Project",), "Carries it out, as 주관, 공동, 참여 or 위탁 기관; the role goes in the description"),
    "요구": (("Project", "Organization"), ("Requirement",), "Imposes the requirement. Organization only when no project is named"),
    "대응": (("Deliverable", "Product"), ("Requirement",), "Is built or used to meet the requirement; whether it is met goes in the description"),
    "산출": (("Project",), ("Deliverable", "Product"), "The project produces it as an output"),
    "사용": (("Project", "Deliverable", "Product"), ("Product", "Technology"), "Uses it as is. The default when a product link is stated without detail"),
    "확장": (("Project", "Deliverable"), ("Product",), "Adds to or develops the product"),
    "일정": (("Event",), ("Project", "Deliverable"), "The milestone belongs to it"),
    "근거": (("Document",), ("Project", "Requirement", "Deliverable"), "The document states or defines it; the document's role goes in the description"),
}

OTHER = "기타"
BORDERLINE = ("Product", "Technology", "Requirement")
TOKEN = re.compile(r"유형\s*[:：]\s*([^\s,]+)")

# Extraction examples in the order entity rows, relation rows. Relations run from → to.
EXAMPLES = [
    {
        "text": "[김민수] 한빛정보진흥원이 발주한 의료데이터 암호분석 플랫폼 과제에 가온시큐리티가 주관기관으로 선정됐습니다. 제가 PM을 맡고, RFP의 핵심 요구는 암호문 연산 정확도 99% 이상입니다. 산출물인 암호화 분석 엔진은 CKKS를 씁니다. 중간평가는 2026-09-30입니다.",
        "entities": [
            ("의료데이터 암호분석 플랫폼 과제", "Project", "한빛정보진흥원이 발주하고 가온시큐리티가 주관하는 R&D 과제이다."),
            ("한빛정보진흥원", "Organization", "의료데이터 암호분석 플랫폼 과제를 발주한 전담기관이다."),
            ("가온시큐리티", "Organization", "의료데이터 암호분석 플랫폼 과제의 주관기관이다."),
            ("김민수", "Person", "가온시큐리티 소속으로 의료데이터 암호분석 플랫폼 과제의 PM이다."),
            ("암호문 연산 정확도", "Requirement", "과제 RFP가 요구하는 암호문 연산 정확도이며 목표는 99% 이상이다."),
            ("암호화 분석 엔진", "Deliverable", "의료데이터 암호분석 플랫폼 과제가 만드는 분석 엔진이다."),
            ("CKKS", "Technology", "암호화 분석 엔진이 쓰는 동형암호 방식이다."),
            ("의료데이터 암호분석 플랫폼 과제 중간평가 2026-09-30", "Event", "의료데이터 암호분석 플랫폼 과제의 중간평가 일정이다."),
        ],
        "relations": [
            ("한빛정보진흥원", "의료데이터 암호분석 플랫폼 과제", "발주", "전담기관", "한빛정보진흥원이 과제를 발주했다."),
            ("가온시큐리티", "의료데이터 암호분석 플랫폼 과제", "수행", "주관기관", "가온시큐리티가 주관기관으로 과제를 수행한다."),
            ("김민수", "가온시큐리티", "소속", "", "김민수는 가온시큐리티 소속이다."),
            ("김민수", "의료데이터 암호분석 플랫폼 과제", "담당", "PM", "김민수가 과제의 PM을 맡는다."),
            ("의료데이터 암호분석 플랫폼 과제", "암호문 연산 정확도", "요구", "RFP", "과제 RFP가 암호문 연산 정확도 99% 이상을 요구한다."),
            ("의료데이터 암호분석 플랫폼 과제", "암호화 분석 엔진", "산출", "", "과제의 산출물이 암호화 분석 엔진이다."),
            ("암호화 분석 엔진", "암호문 연산 정확도", "대응", "", "암호화 분석 엔진이 정확도 요구에 대응하며 충족 여부는 아직 언급되지 않았다."),
            ("암호화 분석 엔진", "CKKS", "사용", "", "암호화 분석 엔진이 CKKS를 쓴다."),
            ("의료데이터 암호분석 플랫폼 과제 중간평가 2026-09-30", "의료데이터 암호분석 플랫폼 과제", "일정", "중간평가", "2026-09-30 중간평가는 과제의 일정이다."),
        ],
    },
    {
        "text": "스마트시티 데이터 보호 사업 제안서 v2에 따르면 누리시청이 실증기관으로 사업 결과를 도입한다. 이 사업은 가온시큐리티의 SecuVault에 키 관리 기능을 추가한다. 박지은 선임연구원이 사업 참여 인력으로 등록됐다. 누리시청은 2025년에도 가온시큐리티와 협력했다.",
        "entities": [
            ("스마트시티 데이터 보호 사업", "Project", "누리시청이 실증기관으로 참여하는 사업이다."),
            ("스마트시티 데이터 보호 사업 제안서 v2", "Document", "스마트시티 데이터 보호 사업의 제안서 2판이다."),
            ("누리시청", "Organization", "스마트시티 데이터 보호 사업의 실증기관이다."),
            ("가온시큐리티", "Organization", "SecuVault를 판매하는 회사이다."),
            ("SecuVault", "Product", "가온시큐리티의 제품이며 이 사업에서 키 관리 기능이 추가된다."),
            ("박지은", "Person", "스마트시티 데이터 보호 사업에 참여하는 선임연구원이다."),
        ],
        "relations": [
            ("스마트시티 데이터 보호 사업 제안서 v2", "스마트시티 데이터 보호 사업", "근거", "제안서", "제안서 v2가 사업의 범위와 실증기관을 기술한다."),
            ("누리시청", "스마트시티 데이터 보호 사업", "수요", "실증기관", "누리시청이 실증기관으로 사업 결과를 도입한다."),
            ("스마트시티 데이터 보호 사업", "SecuVault", "확장", "키 관리", "사업이 SecuVault에 키 관리 기능을 추가한다."),
            ("박지은", "스마트시티 데이터 보호 사업", "참여", "", "박지은이 사업 참여 인력으로 등록됐다."),
            ("누리시청", "가온시큐리티", OTHER, "협력", "누리시청과 가온시큐리티는 2025년에도 협력했다."),
        ],
    },
]


def guidance():
    entity_lines = "\n".join(f"- {name}: {meaning}" for name, meaning in ENTITY_TYPES.items())
    relation_lines = "\n".join(f"- 유형:{name} ({', '.join(sources)} → {', '.join(targets)}): {rule}"
                               for name, (sources, targets, rule) in RELATIONS.items())
    product, technology, requirement = BORDERLINE
    return f"""Classify each entity using one of the following types. If no type fits, use `Other`.

{entity_lines}

Borderline names are settled in this order: a sold proper name is a {product}, a named standard or algorithm is a {technology}, a demanded capability phrase is a {requirement}.

The `Source metadata` line before each text only says where the text came from. Never extract entities or relationships from it. Extract a Person only where the text itself names the person.

Relationship types: put exactly one keyword `유형:<name>` first in relationship_keywords, using a name below, or `유형:{OTHER}` when none fits; other keywords may follow, separated by commas. Write the source entity and the target entity in the listed direction, and only between entities of the listed types.

{relation_lines}

Write each type name exactly as listed: entity types in English, relationship types in Korean."""


def examples():
    rendered = []
    for example in EXAMPLES:
        types = {name: kind for name, kind, _ in example["entities"]}
        rows = [f"entity{{tuple_delimiter}}{name}{{tuple_delimiter}}{kind}{{tuple_delimiter}}{description}"
                for name, kind, description in example["entities"]]
        for source, target, relation, extra, description in example["relations"]:
            if relation != OTHER and read_relation(f"유형:{relation}", source, types[source], target, types[target])[1:] != (source, target, True):
                raise ValueError(f"Example relation {source} → {target} does not fit {relation}")
            keywords = ",".join(filter(None, (f"유형:{relation}", extra)))
            rows.append(f"relation{{tuple_delimiter}}{source}{{tuple_delimiter}}{target}{{tuple_delimiter}}{keywords}{{tuple_delimiter}}{description}")
        rendered.append("<Input Text>\n" + example["text"] + "\n\n<Output>\n" + "\n".join(rows) + "\n{completion_delimiter}")
    return rendered


def read_relation(keywords, source, source_type, target, target_type):
    """Return (relation type, from, to, directed) for a graph edge.

    LightRAG keeps one undirected edge per pair with the merged keyword set of every extraction, so the
    type comes from its `유형:` token and the direction from the two entities' types. A token whose types
    do not fit is discarded; `기타` is kept only when no typed token fits.
    """
    names = set(TOKEN.findall(keywords or ""))
    first, second = (source_type or "").lower(), (target_type or "").lower()
    for name, (sources, targets, _) in RELATIONS.items():
        if name not in names:
            continue
        sources, targets = {t.lower() for t in sources}, {t.lower() for t in targets}
        forward, backward = first in sources and second in targets, second in sources and first in targets
        if forward or backward:
            return (name, source, target, False) if forward and backward else (name, source, target, True) if forward else (name, target, source, True)
    return (OTHER if OTHER in names else None), source, target, False


PROFILE = {
    "language": "Korean",
    "entity_types_guidance": guidance(),
    "entity_extraction_examples": examples(),
    # Chunk headers carry the author's real name from the snapshot's people directory; see context.Corpus.
    "people": "person-id-directory-v1",
}
