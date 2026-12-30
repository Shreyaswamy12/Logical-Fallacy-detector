
import pytest

from pydantic import ValidationError

from nyayagpt.core.models import (
    Argument,
    Statement,
    EvidenceSpan,
)

from nyayagpt.extraction import ArgumentExtractor

from nyayagpt.knowledge.store import KnowledgeStore


def test_argument_extraction():

    text = (
        "All humans are mortal. "
        "Socrates is human. "
        "Therefore, Socrates is mortal."
    )

    argument = ArgumentExtractor().extract(text)

    assert len(argument.statements) == 3

    assert argument.statements[0].role == "premise"

    assert argument.statements[1].role == "premise"

    assert argument.statements[2].role == "conclusion"

    assert len(argument.inferences) == 1


def test_evidence_spans_match_original_text():

    text = (
        "All humans are mortal. "
        "Therefore, Socrates is mortal."
    )

    argument = ArgumentExtractor().extract(text)

    for statement in argument.statements:

        span = statement.evidence_spans[0]

        actual = text[
            span.start_char:span.end_char
        ]

        assert actual == statement.text


def test_unclear_argument_is_not_forced_into_roles():

    text = (
        "Clouds are visible. "
        "Rain may occur."
    )

    argument = ArgumentExtractor().extract(text)

    assert all(
        statement.role == "unclassified"
        for statement in argument.statements
    )

    assert argument.inferences == []


def test_cam_rejects_unknown_statement_id():

    with pytest.raises(ValidationError):

        Argument(
            id="A1",
            original_text="A. B.",
            statements=[
                Statement(
                    id="S1",
                    text="A.",
                    role="premise",
                ),
                Statement(
                    id="S2",
                    text="B.",
                    role="conclusion",
                ),
            ],
            inferences=[
                {
                    "id": "I1",
                    "premise_ids": ["S99"],
                    "conclusion_id": "S2",
                }
            ],
        )


def test_cam_rejects_incorrect_evidence_quote():

    with pytest.raises(ValidationError):

        Argument(
            id="A1",
            original_text="Actual sentence.",
            statements=[
                Statement(
                    id="S1",
                    text="Actual sentence.",
                    role="unclassified",
                    evidence_spans=[
                        EvidenceSpan(
                            start_char=0,
                            end_char=16,
                            quoted_text="Wrong sentence.",
                        )
                    ],
                )
            ],
        )


def test_rag_indexes_taxonomy():

    store = KnowledgeStore(
        knowledge_dir="knowledge_base",
        taxonomy_path="taxonomy/taxonomy.json",
    )

    result = store.ingest()

    assert result["records_indexed"] > 0


def test_rag_retrieves_nyaya_concept():

    store = KnowledgeStore()

    results = store.search(
        query="Savyabhicara irregular inconclusive reason",
        framework="nyaya",
        top_k=5,
    )

    assert len(results) > 0

    assert any(
        "NYA-SAVYABHICARA" in result["source_id"]
        for result in results
    )
