
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from nyayagpt.extraction import ArgumentExtractor
from nyayagpt.knowledge.store import KnowledgeStore
from nyayagpt.llm.gemini import GeminiClient


FRAMEWORKS = [
    "aristotelian_logic",
    "nyaya",
    "buddhist_logic",
    "modern_informal_logic",
]


class NyayaGPT:
    """
    Main NyayaGPT pipeline.

    Workflow:
        1. Extract argument structure.
        2. Retrieve philosophical knowledge.
        3. Run four independent framework analyses.
        4. Compare the framework results.
        5. Return a combined report.
    """

    def __init__(self):
        load_dotenv()

        self.project_root = Path(__file__).resolve().parents[2]

        self.taxonomy_path = (
            self.project_root / "taxonomy" / "taxonomy.json"
        )

        if not self.taxonomy_path.exists():
            raise FileNotFoundError(
                f"Taxonomy file not found: {self.taxonomy_path}"
            )

        with open(
            self.taxonomy_path,
            "r",
            encoding="utf-8-sig",
        ) as file:
            self.taxonomy = json.load(file)

        self.extractor = ArgumentExtractor()
        self.knowledge_store = KnowledgeStore()
        self.gemini = GeminiClient()

    @staticmethod
    def _serialize(value: Any) -> Any:
        """
        Convert Pydantic models and other objects into
        JSON-compatible Python data.
        """

        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")

        if hasattr(value, "dict"):
            return value.dict()

        if isinstance(value, dict):
            return {
                key: NyayaGPT._serialize(item)
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [
                NyayaGPT._serialize(item)
                for item in value
            ]

        if isinstance(value, tuple):
            return [
                NyayaGPT._serialize(item)
                for item in value
            ]

        return value

    def get_taxonomy_for_framework(
        self,
        framework: str,
    ) -> list:
        """
        Get taxonomy concepts for a specific framework.
        """

        concepts = self.taxonomy.get("concepts", [])

        return [
            concept
            for concept in concepts
            if concept.get("framework") == framework
        ]

    def retrieve_knowledge(
        self,
        text: str,
        framework: str,
        top_k: int = 4,
    ) -> list:
        """
        Retrieve relevant knowledge for one framework.
        """

        try:
            results = self.knowledge_store.search(
                query=text,
                framework=framework,
                top_k=top_k,
            )

            return self._serialize(results)

        except Exception as exc:
            return [
                {
                    "framework": framework,
                    "retrieval_error": str(exc),
                }
            ]

    def analyze(
        self,
        text: str,
        use_llm: bool = True,
        top_k: int = 4,
    ) -> dict:
        """
        Execute the complete NyayaGPT analysis pipeline.
        """

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Please provide a non-empty argument."
            )

        text = text.strip()

        # STEP 1: Argument extraction.
        argument = self.extractor.extract(text)
        argument_data = self._serialize(argument)

        # STEP 2: Retrieve knowledge separately
        # for all four philosophical frameworks.
        retrieved_evidence = {}

        for framework in FRAMEWORKS:
            retrieved_evidence[framework] = self.retrieve_knowledge(
                text=text,
                framework=framework,
                top_k=top_k,
            )

        # STEP 3: Create the initial report.
        report = {
            "project": "NyayaGPT",
            "original_argument": text,
            "argument": argument_data,
            "retrieved_evidence": retrieved_evidence,
            "framework_analyses": {},
            "cross_framework_comparison": None,
            "llm_enabled": False,
            "llm_error": None,
            "research_warning": (
                "NyayaGPT is an experimental research prototype. "
                "Argument extraction and philosophical classification "
                "have not yet been scholarly validated. "
                "Human review is required."
            ),
        }

        # STEP 4: Check whether LLM analysis is enabled.
        if not use_llm:
            report["llm_error"] = (
                "LLM analysis disabled by user."
            )
            return report

        if not self.gemini.is_configured:
            report["llm_error"] = (
                "Gemini API key not found. "
                "Set GEMINI_API_KEY in your .env file."
            )
            return report

        report["llm_enabled"] = True

        # STEP 5: Four independent framework analyses.
        for framework in FRAMEWORKS:

            try:
                analysis = self.gemini.analyze_framework(
                    framework=framework,
                    original_argument=text,
                    argument=argument_data,
                    retrieved_knowledge=retrieved_evidence[framework],
                )

                report["framework_analyses"][framework] = analysis

            except Exception as exc:
                # A failure in one framework must not
                # stop the remaining framework analyses.
                report["framework_analyses"][framework] = {
                    "framework": framework,
                    "status": "requires_review",
                    "error": str(exc),
                    "findings": [],
                }

        # STEP 6: Collect successful analyses.
        successful_analyses = {
            framework: result
            for framework, result
            in report["framework_analyses"].items()
            if (
                "error" not in result
                and "parse_error" not in result
                and result.get("status") != "requires_review"
            )
        }

        # STEP 7: Compare the independent analyses.
        if len(successful_analyses) >= 2:

            try:
                report["cross_framework_comparison"] = (
                    self.gemini.compare_frameworks(
                        original_argument=text,
                        analyses=successful_analyses,
                    )
                )

            except Exception as exc:
                report["cross_framework_comparison"] = {
                    "error": str(exc),
                    "limitations": [
                        "Cross-framework comparison failed."
                    ],
                }

        else:
            report["cross_framework_comparison"] = {
                "overall_comparison": (
                    "Not enough successful framework analyses "
                    "were available for comparison."
                ),
                "comparisons": [],
                "disagreements": [],
                "limitations": [
                    "At least two successful framework analyses "
                    "are required."
                ],
            }

        return report
