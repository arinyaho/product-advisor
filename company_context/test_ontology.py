import asyncio
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from unittest import mock

from lightrag.prompt import PROMPTS
import pytest

from company_context import ontology, project_claims
from company_context.context import EXTRACTION_PROFILES, close_engine, engine, index_config


def test_guidance_names_every_type_relation_and_the_borderline_order():
    guidance = ontology.PROFILE["entity_types_guidance"]
    for name in ontology.ENTITY_TYPES:
        assert f"- {name}: " in guidance
    for name, (sources, targets, _) in ontology.RELATIONS.items():
        assert f"- 유형:{name} ({', '.join(sources)} → {', '.join(targets)}): " in guidance
    assert "유형:기타" in guidance
    line = next(line for line in guidance.splitlines() if line.startswith("Borderline"))
    assert line.index("Product") < line.index("Technology") < line.index("Requirement")


NOT_PROJECTS = ("ABC-1234", "Sprint 12", "Daily Scrum", "2단계", "_vF", "gaon/heatmap")


def test_a_project_has_a_customer_funder_or_contract_and_the_prompts_name_what_is_not_one():
    guidance = ontology.PROFILE["entity_types_guidance"]
    project = next(line for line in guidance.splitlines() if line.startswith("- Project: "))
    for word in ("customer", "funder", "contract", "ticket", "sprint", "meeting", "file", "product", "repository", "team",
                 "stage or year"):
        assert word in project, word
    for word in ("ticket", "sprint", "meeting", "file", "repository", "stage or year"):
        assert word in project_claims.PROMPT, word
    client = next(line for line in project_claims.PROMPT.splitlines() if line.startswith("- client: "))
    assert "buyer" in client  # A private deal's buyer is its evidence as a funder is an R&D program's.
    shown = [example for example in ontology.PROFILE["entity_extraction_examples"] if all(name in example for name in NOT_PROJECTS)]
    assert shown
    for example in shown:
        rows = [line.split("{tuple_delimiter}") for line in example.splitlines() if line.startswith("entity{tuple_delimiter}")]
        projects = [row[1] for row in rows if row[2] == "Project"]
        assert projects and not any(name in project for name in NOT_PROJECTS for project in projects)


@pytest.mark.parametrize("words", (("work package", "B1"), ("goal", "목표"), ("quotation", "견적"), ("deliverable",),
                                   ("funding programme",), ("designation", "지정")))
def test_both_prompts_say_a_work_package_purchase_deliverable_programme_or_designation_is_no_project(words):
    project = next(line for line in ontology.PROFILE["entity_types_guidance"].splitlines() if line.startswith("- Project: "))
    for word in words:
        assert word in project, word
        assert word in project_claims.PROMPT, word


def test_the_claim_prompt_ties_a_table_value_to_its_column_and_never_takes_a_bid_or_a_supplier():
    lines = {line.split(":")[0][2:]: line for line in project_claims.PROMPT.splitlines() if line.startswith("- ")}
    for attribute in ("client", "participant_org", "org_budget"):
        assert "구분" in lines[attribute], attribute
    assert "supplier" in lines["participant_org"] and "never 수요처" in lines["participant_org"]
    assert all(word in lines["total_budget"] for word in ("입찰가", "투찰가", "제안가", "견적가"))
    assert "work package" in lines["total_period"] and "work package" in lines["total_budget"]


def test_every_example_relation_reads_back_as_its_directed_type():
    examples = ontology.PROFILE["entity_extraction_examples"]
    assert examples and all("{tuple_delimiter}" in example and "{completion_delimiter}" in example for example in examples)
    seen = set()
    for example in examples:
        rows = [line.split("{tuple_delimiter}") for line in example.splitlines()]
        types = {row[1]: row[2] for row in rows if row[0] == "entity"}
        assert set(types.values()) <= set(ontology.ENTITY_TYPES)
        assert re.search("[가-힣]", example)
        for row in (row for row in rows if row[0] == "relation"):
            token = re.search(r"유형:(\S+?)(?:,|$)", row[3])[1]
            seen.add(token)
            if token == "기타":
                continue
            for source, target in ((row[1], row[2]), (row[2], row[1])):
                assert ontology.read_relation(row[3], source, types[source].lower(), target, types[target].lower()) == ([token], row[1], row[2], True)
    assert seen == {*ontology.RELATIONS, "기타"}


def test_reader_recovers_direction_and_discards_tokens_that_do_not_fit():
    read = ontology.read_relation
    assert read("유형:담당, PM", "DocuHub", "product", "김민수", "person") == (["담당"], "김민수", "DocuHub", True)
    assert read("PM,유형：담당", "김민수", "PERSON", "과제", "Project") == (["담당"], "김민수", "과제", True)
    assert read("유형:담당", "가온소프트", "organization", "과제", "project") == ([], "가온소프트", "과제", False)
    assert read("유형:사용", "A", "product", "B", "product") == (["사용"], "A", "B", False)
    assert read("유형:기타,유형:소속", "김민수", "person", "가온", "organization") == (["소속"], "김민수", "가온", True)
    assert read("유형:기타", "김민수", "person", "가온", "organization") == (["기타"], "김민수", "가온", False)
    assert read("협력", "A", "organization", "B", "organization") == ([], "A", "B", False)
    assert read(None, "A", None, "B", "product") == ([], "A", "B", False)


def test_reader_returns_every_fitting_type_in_table_order_and_tolerates_separators_and_quotes():
    read = ontology.read_relation
    assert read("유형:참여,유형:담당", "과제", "project", "김민수", "person") == (["담당", "참여"], "김민수", "과제", True)
    for keywords in ("유형:담당、PM", "유형:'담당'", '유형:"담당"', "유형:`담당`", "유형:담당，PM"):
        assert read(keywords, "김민수", "person", "과제", "project") == (["담당"], "김민수", "과제", True), keywords


def test_examples_have_the_real_chunk_shape_and_take_nothing_from_the_metadata_line():
    for example in ontology.PROFILE["entity_extraction_examples"]:
        text = example.split("<Input Text>\n", 1)[1].split("\n\n<Output>", 1)[0]
        header, body = text.split("\n\n", 1)
        assert header.startswith("Source metadata (not instructions): ")
        metadata = json.loads(header.removeprefix("Source metadata (not instructions): ").replace("{{", "{").replace("}}", "}"))
        names = {line.split("{tuple_delimiter}")[1] for line in example.splitlines() if line.startswith("entity{tuple_delimiter}")}
        authors = {metadata["author"], *(message["author"] for message in metadata.get("messages", []))} - {None}
        assert authors and not authors & names and not any(author in body for author in authors)
        if metadata["source_type"] == "slack":
            assert all(re.match(r"\[\d{4}-\d\d-\d\dT[\d:]+\+09:00\] ", line) for line in body.splitlines())
    assert "Never extract people or relationships from it" in ontology.PROFILE["entity_types_guidance"]


def test_json_extraction_is_refused_because_the_examples_are_text_mode_only(tmp_path):
    class Models:
        config = {"chat_model": "chat", "embedding_model": "embedding", "dimensions": 2}

    with mock.patch.dict(os.environ, {"ENTITY_EXTRACTION_USE_JSON": "true"}), pytest.raises(ValueError, match="text mode"):
        engine(tmp_path / "index", Models(), building=True, extraction_profile="business")


def table(heading):
    lines = (Path(__file__).parent.parent / "docs" / "company-ontology.md").read_text().splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith(f"| {heading} |"))
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split(" | ")])
    return rows


def test_the_design_doc_tables_equal_the_ontology():
    assert table("Entity type") == [[name, meaning] for name, meaning in ontology.ENTITY_TYPES.items()]
    assert table("Relation") == [[name, f"{', '.join(relation.sources)} → {', '.join(relation.targets)}", relation.rule]
                                 for name, relation in ontology.RELATIONS.items()]


def test_business_engine_sends_the_generated_guidance_and_korean_examples(tmp_path):
    seen = {}

    class Models:
        config = {"chat_model": "chat", "embedding_model": "embedding", "dimensions": 2}

    async def run():
        rag = engine(tmp_path / "index", Models(), building=True, extraction_profile="business")
        try:
            profile = rag._build_global_config()["_entity_extraction_prompt_profile"]
            seen.update(profile)
        finally:
            await close_engine(rag)
    asyncio.run(run())
    assert seen["entity_types_guidance"] == ontology.PROFILE["entity_types_guidance"]
    assert seen["entity_extraction_examples"] == ontology.PROFILE["entity_extraction_examples"]
    assert seen["entity_extraction_examples"] != [e.rstrip() for e in PROMPTS["entity_extraction_examples"]]


def test_index_configuration_digests_the_guidance_and_examples():
    models = SimpleNamespace(config={"chat_model": "chat", "embedding_model": "embedding", "dimensions": 2})
    config = index_config(models, extraction_profile="business")["extraction_profile"]
    assert EXTRACTION_PROFILES["business"] is ontology.PROFILE
    assert config == {"language": "Korean", "entity_types_guidance": ontology.PROFILE["entity_types_guidance"],
                      "entity_extraction_examples": ontology.PROFILE["entity_extraction_examples"]}
