
# NyayaGPT

A source-grounded, four-framework argument analysis research prototype.

## Architecture

- Common Argument Model (CAM)
- Heuristic argument extraction
- Taxonomy-driven knowledge base
- TF-IDF retrieval-augmented generation
- Qwen API integration
- Four separate philosophical analysis passes
- FastAPI backend
- Command-line interface
- Automated tests

## Setup

Install dependencies:

    uv sync --extra dev

Configure Qwen:

    Copy-Item .env.example .env

Edit .env and set the API key, endpoint and model ID.

## Build the knowledge index

    uv run nyayagpt ingest

## Search the knowledge base

    uv run nyayagpt search "Savyabhicara" --framework nyaya

## Analyse without Qwen

    uv run nyayagpt analyze "All humans are mortal. Socrates is human. Therefore, Socrates is mortal." --no-llm

## Analyse with Qwen

    uv run nyayagpt analyze "All humans are mortal. Socrates is human. Therefore, Socrates is mortal."

## Get the complete JSON report

    uv run nyayagpt analyze "Everyone believes this medicine works, so it must work." --json

## Start the API

    uv run uvicorn nyayagpt.api:app --reload

API documentation:

    http://127.0.0.1:8000/docs

## Run tests

    uv run pytest -q

## Limitations

This is an AI-assisted research prototype, not a validated scholarly
fallacy detector. Its initial argument extraction is heuristic and
its retrieval uses lexical TF-IDF matching. Taxonomy entries require
primary-source verification and specialist review.
