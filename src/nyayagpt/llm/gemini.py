
import json
import os
import re
from typing import Any

from google import genai
from google.genai import types


FRAMEWORK_PROMPTS = {
    "aristotelian_logic": """
You are an expert in Aristotelian logic, especially Aristotle's
Sophistical Refutations.

Consider Aristotle's distinctions:

Fallacies dependent on language:
- Equivocation
- Amphiboly
- Composition
- Division
- Accent
- Figure of speech

Fallacies independent of language:
- Accident
- Converse accident
- Ignorance of refutation
- Consequent
- Begging the question
- False cause
- Many questions

Do not automatically label a modern informal fallacy as Aristotelian.
Distinguish Aristotle's original categories from later interpretations.
Do not invent historical claims or quotations.
""",

    "nyaya": """
You are an expert in classical Indian Nyaya philosophy.

Pay special attention to the five Hetvabhasas listed in
Nyaya Sutra 1.2.4:

1. Savyabhicara
2. Viruddha
3. Prakaranasama
4. Sadhyasama
5. Kalatita

Use Sanskrit terminology and explain it in English.

Do not casually replace the classical fivefold classification
with later Nyaya or Navya-Nyaya classifications.

Do not force a Hetvabhasa label when evidence is insufficient.
""",

    "buddhist_logic": """
You are an expert in Buddhist logic, especially the traditions
associated with Dignaga and Dharmakirti.

Consider relevant concepts:
- Paksa: subject of inference
- Hetu: reason
- Drstanta: example
- Trairupya: three characteristics of a valid reason
- Defective or inconclusive reasons

Be careful about differences between Buddhist and Nyaya traditions.
Do not assume similarly named concepts have identical meanings.

Do not invent historical classifications or attribute modern
fallacies to Dignaga or Dharmakirti without evidence.
""",

    "modern_informal_logic": """
You are an expert in modern informal logic and argumentation theory.

Consider relevant categories:
- Ad Hominem
- Straw Man
- False Dilemma
- Hasty Generalization
- Circular Reasoning
- False Cause
- Red Herring
- Appeal to Authority
- Appeal to Ignorance
- Appeal to Popularity
- Equivocation
- Slippery Slope
- Loaded Question
- Cherry Picking

Do not label an argument fallacious merely because it is
persuasive, emotional, controversial, or poorly phrased.

Explain the specific reasoning defect.
Distinguish genuine fallacies from reasonable arguments
that merely resemble them.
""",
}


VALID_STATUSES = {
    "analysis_complete",
    "no_fallacy_identified",
    "insufficient_context",
    "cannot_determine",
    "requires_review",
}


class GeminiClient:
    """
    Gemini API client for NyayaGPT.

    Required environment variable:
        GEMINI_API_KEY

    Optional environment variable:
        GEMINI_MODEL

    Default model:
        gemini-3.5-flash-lite
    """

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite",
        )

        self.client = None

        if self.api_key:
            self.client = genai.Client(
                api_key=self.api_key,
            )

    @property
    def is_configured(self) -> bool:
        return self.client is not None

    @staticmethod
    def _to_json(value: Any) -> str:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")

        return json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    @staticmethod
    def _parse_json(content: str) -> dict:
        content = content.strip()

        # Remove Markdown code fences if present.
        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )

        content = re.sub(r"\s*```$", "", content)

        try:
            result = json.loads(content)

        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            start = content.find("{")

            if start == -1:
                raise ValueError(
                    "Gemini did not return a JSON object."
                )

            result, _ = decoder.raw_decode(content[start:])

        if not isinstance(result, dict):
            raise ValueError(
                "Gemini response must be a JSON object."
            )

        return result

    def _generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:

        if not self.client:
            raise RuntimeError(
                "Gemini API key is missing. "
                "Set GEMINI_API_KEY in your .env file."
            )

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=3000,
            ),
        )

        content = response.text

        if not content:
            raise ValueError(
                "Gemini returned an empty response."
            )

        try:
            return self._parse_json(content)

        except (ValueError, json.JSONDecodeError) as exc:
            return {
                "status": "requires_review",
                "summary": (
                    "Gemini returned a response that could not "
                    "be parsed as valid JSON."
                ),
                "findings": [],
                "parse_error": str(exc),
                "raw_response": content,
            }

    def analyze_framework(
        self,
        framework: str,
        original_argument: str,
        argument: Any,
        retrieved_knowledge: list,
    ) -> dict:
        """
        Independently analyze an argument under one framework.
        """

        if framework not in FRAMEWORK_PROMPTS:
            raise ValueError(
                f"Unknown philosophical framework: {framework}"
            )

        system_prompt = """
You are NyayaGPT, a careful philosophical argument analyst.

Analyze the given argument using only the specified framework.

IMPORTANT RULES:

1. Do not invent premises.
2. Do not invent quotations or source references.
3. Distinguish argument structure from truth.
4. A false conclusion does not automatically mean fallacious reasoning.
5. A weak argument is not automatically a formally identifiable fallacy.
6. Use retrieved knowledge as supporting context.
7. Abstain when evidence is insufficient.
8. Do not force equivalence between philosophical traditions.
9. Evidence quotations must be exact substrings of the original argument.
10. Return one valid JSON object only.

Return this structure:

{
  "status": "analysis_complete",
  "framework": "framework_id",
  "summary": "Short explanation",
  "findings": [
    {
      "concept_id": null,
      "term": "Fallacy or philosophical concept",
      "original_term": null,
      "evidence_quotes": [],
      "reasoning_defect": "Explanation",
      "missing_information": [],
      "confidence": 0.0,
      "source_ids": [],
      "limitations": []
    }
  ],
  "limitations": []
}

Allowed status values:
analysis_complete, no_fallacy_identified,
insufficient_context, cannot_determine, requires_review.

If no fallacy is identified, return an empty findings list.

Confidence must be between 0 and 1.
Use null when a concept ID is not known.
Never fabricate source IDs.
"""

        framework_instructions = FRAMEWORK_PROMPTS[framework]

        user_prompt = f"""
FRAMEWORK:
{framework}

FRAMEWORK-SPECIFIC INSTRUCTIONS:
{framework_instructions}

ORIGINAL ARGUMENT:
{original_argument}

COMMON ARGUMENT MODEL:
{self._to_json(argument)}

RETRIEVED PHILOSOPHICAL KNOWLEDGE:
{self._to_json(retrieved_knowledge)}

Analyze the argument independently.

For every finding:
- Identify exact evidence in the original argument.
- Explain the reasoning defect, if one exists.
- Explain missing context where relevant.
- Use source IDs only when they genuinely support the finding.
- Do not invent findings just to fill the response.

Return JSON only.
"""

        result = self._generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        result.setdefault("framework", framework)
        result.setdefault("findings", [])
        result.setdefault("limitations", [])

        if result.get("status") not in VALID_STATUSES:
            result["status"] = "requires_review"

        # Verify that the model's evidence quotations
        # actually occur in the original argument.
        for finding in result.get("findings", []):

            quotes = finding.get("evidence_quotes", [])

            if not isinstance(quotes, list):
                finding["evidence_quotes"] = []
                finding["evidence_validation"] = "invalid_quote_format"
                continue

            invalid_quotes = [
                quote
                for quote in quotes
                if (
                    not isinstance(quote, str)
                    or quote not in original_argument
                )
            ]

            finding["evidence_validation"] = (
                "valid"
                if not invalid_quotes
                else "contains_unverified_quotes"
            )

            if invalid_quotes:
                finding["unverified_quotes"] = invalid_quotes

            confidence = finding.get("confidence")

            if not isinstance(confidence, (int, float)):
                finding["confidence"] = 0.0
            else:
                finding["confidence"] = max(
                    0.0,
                    min(1.0, float(confidence)),
                )

        return result

    def compare_frameworks(
        self,
        original_argument: str,
        analyses: dict,
    ) -> dict:
        """
        Compare the four independent philosophical analyses.
        """

        system_prompt = """
You are NyayaGPT's cross-framework comparison analyst.

You receive independent analyses from:
- Aristotelian logic
- Indian Nyaya
- Buddhist logic
- Modern informal logic

Compare their results without erasing philosophical differences.

RULES:

1. Never force one-to-one mappings between traditions.
2. Similar labels do not automatically mean identical concepts.
3. Preserve historical and philosophical distinctions.
4. Identify agreements and disagreements.
5. Explain why frameworks may reach different conclusions.
6. Do not invent source references.
7. Abstain when evidence is insufficient.
8. Return only valid JSON.

Return this structure:

{
  "overall_comparison": "Short synthesis",
  "comparisons": [
    {
      "frameworks": ["framework_a", "framework_b"],
      "relationship": "agreement",
      "explanation": "Explanation",
      "confidence": 0.0
    }
  ],
  "disagreements": [],
  "limitations": []
}
"""

        user_prompt = f"""
ORIGINAL ARGUMENT:
{original_argument}

INDEPENDENT FRAMEWORK ANALYSES:
{self._to_json(analyses)}

Compare the analyses carefully.

Do not claim that two concepts are equivalent merely because
they appear to identify a similar problem.

Return JSON only.
"""

        return self._generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
