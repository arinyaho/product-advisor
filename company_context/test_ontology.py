"""The company ontology drives the business extraction prompt and how relation types are read back."""

import asyncio
import re
from types import SimpleNamespace

from lightrag.prompt import PROMPTS

from company_context import ontology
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
            # LightRAG stores the pair undirected, so the reader must recover direction from either order.
            for source, target in ((row[1], row[2]), (row[2], row[1])):
                assert ontology.read_relation(row[3], source, types[source].lower(), target, types[target].lower()) == (token, row[1], row[2], True)
    assert seen == {*ontology.RELATIONS, "기타"}


def test_reader_recovers_direction_and_discards_tokens_that_do_not_fit():
    read = ontology.read_relation
    assert read("유형:담당, PM", "SecuVault", "product", "김민수", "person") == ("담당", "김민수", "SecuVault", True)
    assert read("PM,유형：담당", "김민수", "PERSON", "과제", "Project") == ("담당", "김민수", "과제", True)
    assert read("유형:담당", "가온시큐리티", "organization", "과제", "project") == (None, "가온시큐리티", "과제", False)
    assert read("유형:사용", "A", "product", "B", "product") == ("사용", "A", "B", False)
    assert read("유형:기타,유형:소속", "김민수", "person", "가온", "organization") == ("소속", "김민수", "가온", True)
    assert read("유형:기타", "김민수", "person", "가온", "organization") == ("기타", "김민수", "가온", False)
    assert read("협력", "A", "organization", "B", "organization") == (None, "A", "B", False)
    assert read(None, "A", None, "B", "product") == (None, "A", "B", False)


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


def test_index_configuration_digests_guidance_examples_and_people_handling():
    models = SimpleNamespace(config={"chat_model": "chat", "embedding_model": "embedding", "dimensions": 2})
    config = index_config(models, extraction_profile="business")["extraction_profile"]
    assert EXTRACTION_PROFILES["business"] is ontology.PROFILE
    assert config["entity_types_guidance"] == ontology.PROFILE["entity_types_guidance"]
    assert config["entity_extraction_examples"] == ontology.PROFILE["entity_extraction_examples"]
    assert config["people"] == ontology.PROFILE["people"]
