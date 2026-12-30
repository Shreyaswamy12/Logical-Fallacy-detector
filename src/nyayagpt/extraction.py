
import re
import uuid

import spacy

from nyayagpt.core.models import (
    Argument,
    ArgumentMetadata,
    EvidenceSpan,
    Inference,
    Statement,
)


CONCLUSION_CUES = (
    "therefore",
    "thus",
    "hence",
    "consequently",
    "so",
    "it follows that",
    "we can conclude",
    "this shows that",
)


class ArgumentExtractor:

    def __init__(self):
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")

    def split_into_sentences(self, text):

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        if not text.strip():
            return []

        doc = self.nlp(text)

        sentences = []

        for sentence in doc.sents:

            value = sentence.text.strip()

            if value:
                sentences.append(value)

        return sentences

    def split_with_offsets(self, text):

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        if not text.strip():
            return []

        doc = self.nlp(text)
        results = []

        for sentence in doc.sents:

            raw = text[sentence.start_char:sentence.end_char]

            leading_spaces = len(raw) - len(raw.lstrip())
            cleaned = raw.strip()

            if not cleaned:
                continue

            start = sentence.start_char + leading_spaces
            end = start + len(cleaned)

            results.append((cleaned, start, end))

        return results

    @staticmethod
    def is_conclusion(sentence):

        lower = sentence.lower().strip()

        return any(
            re.match(
                r"^" + re.escape(cue) + r"\b",
                lower
            )
            for cue in CONCLUSION_CUES
        )

    def extract(self, text, source_type="typed_text"):

        pieces = self.split_with_offsets(text)

        if not pieces:
            raise ValueError("Please provide non-empty text.")

        conclusion_indexes = [
            i
            for i, (sentence, _, _) in enumerate(pieces)
            if self.is_conclusion(sentence)
        ]

        # Only create a simple inference if exactly one conclusion
        # indicator is found and there are preceding statements.
        clear_structure = (
            len(conclusion_indexes) == 1
            and conclusion_indexes[0] > 0
        )

        statements = []

        for i, (sentence, start, end) in enumerate(pieces):

            if clear_structure and i < conclusion_indexes[0]:
                role = "premise"
                confidence = 0.45

            elif clear_structure and i == conclusion_indexes[0]:
                role = "conclusion"
                confidence = 0.70

            else:
                role = "unclassified"
                confidence = 0.20

            statements.append(
                Statement(
                    id=f"S{i + 1}",
                    text=sentence,
                    role=role,
                    confidence=confidence,
                    evidence_spans=[
                        EvidenceSpan(
                            start_char=start,
                            end_char=end,
                            quoted_text=sentence,
                        )
                    ],
                )
            )

        inferences = []

        if clear_structure:

            conclusion_index = conclusion_indexes[0]

            premise_ids = [
                f"S{i + 1}"
                for i in range(conclusion_index)
            ]

            inferences.append(
                Inference(
                    id="I1",
                    premise_ids=premise_ids,
                    conclusion_id=f"S{conclusion_index + 1}",
                    inference_type="unknown",
                    relation="supports",
                    confidence=0.30,
                )
            )

        return Argument(
            id=f"ARG-{uuid.uuid4().hex[:10]}",
            original_text=text,
            statements=statements,
            inferences=inferences,
            metadata=ArgumentMetadata(
                source_type=source_type,
                extraction_status=(
                    "completed"
                    if clear_structure
                    else "partially_completed"
                ),
            ),
        )
