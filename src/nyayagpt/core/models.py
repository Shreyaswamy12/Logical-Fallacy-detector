
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceSpan(BaseModel):
    """Exact location of a statement in the original argument."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    quoted_text: str | None = None

    @model_validator(mode="after")
    def validate_span(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char.")
        return self


class Statement(BaseModel):
    """One statement in the argument."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)

    role: Literal[
        "premise",
        "conclusion",
        "intermediate_conclusion",
        "context",
        "counterargument",
        "unclassified"
    ]

    origin: Literal["explicit", "implicit"] = "explicit"

    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)

    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )


class Inference(BaseModel):
    """A support or attack relationship between statements."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)

    premise_ids: list[str] = Field(min_length=1)

    conclusion_id: str = Field(min_length=1)

    inference_type: Literal[
        "deductive",
        "inductive",
        "abductive",
        "analogical",
        "unknown"
    ] = "unknown"

    relation: Literal["supports", "attacks"] = "supports"

    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )


class ArgumentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    language: str = "en"

    source_type: Literal[
        "typed_text",
        "document",
        "transcription"
    ] = "typed_text"

    extraction_status: Literal[
        "pending",
        "completed",
        "partially_completed",
        "failed"
    ] = "pending"


class Argument(BaseModel):
    """The complete Common Argument Model."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)

    original_text: str = Field(min_length=1)

    statements: list[Statement] = Field(min_length=1)

    inferences: list[Inference] = Field(default_factory=list)

    metadata: ArgumentMetadata = Field(
        default_factory=ArgumentMetadata
    )

    @model_validator(mode="after")
    def validate_argument(self):

        statement_ids = [s.id for s in self.statements]

        if len(statement_ids) != len(set(statement_ids)):
            raise ValueError("Statement IDs must be unique.")

        inference_ids = [i.id for i in self.inferences]

        if len(inference_ids) != len(set(inference_ids)):
            raise ValueError("Inference IDs must be unique.")

        known_ids = set(statement_ids)

        for inference in self.inferences:

            if len(inference.premise_ids) != len(set(inference.premise_ids)):
                raise ValueError("Duplicate premise IDs.")

            for premise_id in inference.premise_ids:
                if premise_id not in known_ids:
                    raise ValueError(
                        f"Unknown premise statement ID: {premise_id}"
                    )

            if inference.conclusion_id not in known_ids:
                raise ValueError(
                    f"Unknown conclusion statement ID: "
                    f"{inference.conclusion_id}"
                )

        for statement in self.statements:
            for span in statement.evidence_spans:

                if span.end_char > len(self.original_text):
                    raise ValueError(
                        f"Evidence span exceeds original text: {statement.id}"
                    )

                if span.quoted_text is not None:
                    actual = self.original_text[
                        span.start_char:span.end_char
                    ]

                    if actual != span.quoted_text:
                        raise ValueError(
                            f"Evidence quote mismatch: {statement.id}"
                        )

        return self
