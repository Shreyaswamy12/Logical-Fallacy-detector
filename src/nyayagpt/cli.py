
import argparse
import json

from dotenv import load_dotenv

from nyayagpt.pipeline import NyayaGPT
from nyayagpt.knowledge.store import KnowledgeStore


load_dotenv()


def main():

    parser = argparse.ArgumentParser(
        prog="nyayagpt",
        description="Cross-framework argument analysis",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # Analyze command.
    analyze_parser = subparsers.add_parser("analyze")

    analyze_parser.add_argument(
        "text",
        nargs="+",
        help="Argument text to analyse",
    )

    analyze_parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run extraction and RAG without calling Qwen",
    )

    analyze_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the complete JSON report",
    )

    # Ingest command.
    subparsers.add_parser("ingest")

    # Search command.
    search_parser = subparsers.add_parser("search")

    search_parser.add_argument(
        "query",
    )

    search_parser.add_argument(
        "--framework",
        default=None,
    )

    search_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.command == "ingest":

        result = KnowledgeStore().ingest()

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

        return

    if args.command == "search":

        results = KnowledgeStore().search(
            query=args.query,
            framework=args.framework,
            top_k=args.top_k,
        )

        print(
            json.dumps(
                results,
                indent=2,
                ensure_ascii=False,
            )
        )

        return

    if args.command == "analyze":

        argument_text = " ".join(args.text)

        system = NyayaGPT()

        report = system.analyze(
            text=argument_text,
            use_llm=not args.no_llm,
        )

        if args.json:

            print(
                json.dumps(
                    report,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            return

        print("\n========== CAM ==========\n")

        for statement in report["argument"]["statements"]:

            print(
                f"{statement['id']} "
                f"[{statement['role']}]: "
                f"{statement['text']}"
            )

        print("\n========== RAG RESULTS ==========\n")

        for framework, passages in (
            report["retrieved_evidence"].items()
        ):

            print(f"\n{framework}:")

            for passage in passages:

                print(
                    f"- {passage['source_id']} "
                    f"| {passage['source_path']} "
                    f"| score={passage['score']}"
                )

        print("\n========== FRAMEWORK ANALYSIS ==========\n")

        for framework, analysis in (
            report["framework_analyses"].items()
        ):

            print(f"\n{framework}:")

            print(
                json.dumps(
                    analysis,
                    indent=2,
                    ensure_ascii=False,
                )
            )

        if report["llm_error"]:

            print("\nLLM ERROR:")
            print(report["llm_error"])

        print("\n" + report["research_warning"])


if __name__ == "__main__":
    main()
