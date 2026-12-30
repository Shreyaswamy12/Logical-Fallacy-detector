# NyāyaGPT

### A Cross-Philosophical AI System for Argument Analysis

NyāyaGPT is an AI-powered argument analysis system designed to examine arguments through four distinct philosophical and logical traditions:

- **Aristotelian Logic** – Classical logic and the fallacies discussed in Aristotle's *Sophistical Refutations*.
- **Nyāya Logic** – Classical Indian logic, inference (*anumāna*) and defective reasons (*hetvābhāsa*).
- **Buddhist Logic** – Buddhist theories of inference, particularly the contributions of Dignāga and Dharmakīrti.
- **Modern Informal Logic** – Contemporary approaches to identifying errors in everyday reasoning and argumentation.

The goal is not simply to identify a fallacy. NyāyaGPT aims to understand the structure of an argument, examine its reasoning independently through different philosophical frameworks, and compare their findings.

---

## 1. Project Overview

Given a textual argument, NyāyaGPT processes it through an argument-analysis pipeline.

**Input example:**

> Everyone believes this medicine works, so it must work.

The system aims to:

1. Extract the argument's statements and possible relationships between premises and conclusions.
2. Retrieve relevant philosophical knowledge from its knowledge base.
3. Analyse the argument independently through the four frameworks using Google's Gemini API.
4. Compare the framework-specific findings.
5. Return structured results, including possible reasoning defects, explanations, evidence and confidence.

### Architecture

```text
                 USER INPUT
                      |
                      v
             Argument Extraction
                      |
                      v
           Common Argument Model
                      |
                      v
              RAG Retrieval
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
      Aristotle     Nyaya      Buddhist
          |           |           |
          +-----------+-----------+
                      |
               Modern Logic
                      |
                      v
               Gemini API
                      |
                      v
           Framework-wise Analysis
                      |
                      v
           Cross-framework Comparison
                      |
                      v
                FINAL REPORT
```

*Note: The four framework analyses are separate Gemini requests, not four separate language models.*

---

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Dependency management | uv |
| Argument extraction | spaCy |
| Argument data validation | Pydantic |
| Knowledge retrieval | Scikit-learn TF-IDF |
| Similarity calculation | Cosine similarity |
| LLM | Google Gemini API |
| LLM integration | google-genai |
| API framework | FastAPI |
| API server | Uvicorn |
| PDF extraction | pypdf |
| Testing | pytest |

### How RAG is used

NyāyaGPT uses Retrieval-Augmented Generation (RAG).

The knowledge base contains research notes and documents related to the four philosophical frameworks.

The current retrieval implementation:

1. Reads research documents and taxonomy data.
2. Splits documents into smaller text chunks.
3. Converts text into TF-IDF vectors.
4. Compares the user's query with stored chunks using cosine similarity.
5. Retrieves relevant chunks for the selected philosophical framework.
6. Passes the retrieved context to Gemini along with the original argument and framework-specific instructions.

The current implementation uses lexical retrieval with TF-IDF. It does not yet use semantic embedding models or a dedicated vector database.

---

## 3. Prerequisites

Install the following before running the project:

- Python 3.12 or a compatible version supported by the dependencies.
- Git.
- uv (Python package and project manager).
- A Google Gemini API key.

### Install uv

On Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Verify the installation:

```powershell
uv --version
```

Verify Python:

```powershell
python --version
```

Verify Git:

```powershell
git --version
```

---

## 4. Clone the Repository

Clone the repository:

```powershell
git clone https://github.com/Shreyaswamy12/nyayagpt.git
```

Move into the project directory:

```powershell
cd nyayagpt
```

---

## 5. Install Dependencies

Install all project dependencies:

```powershell
uv sync
```

This creates the project's virtual environment and installs the dependencies declared in `pyproject.toml`.

To verify that the project can be imported:

```powershell
uv run python -c "import nyayagpt; print('NyayaGPT installed successfully')"
```

---

## 6. Configure Environment Variables

NyāyaGPT uses the Google Gemini API for framework-specific argument analysis.

Create a `.env` file in the root project directory.

```powershell
notepad .env
```

Add:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=your_supported_gemini_model
```

Replace the placeholder values with your own API key and a model identifier supported by your Gemini API account.

You can obtain an API key from:

https://aistudio.google.com/app/apikey

**Security note:** Never commit or upload your `.env` file to GitHub. Each developer should configure their own API key.

---

## 7. Prepare the Knowledge Base

NyāyaGPT uses research documents and taxonomy information as its knowledge sources.

The relevant directories are:

```text
research/
    aristotle/
    nyaya/
    buddhist_logic/
    modern_logic/

taxonomy/
    taxonomy.json

knowledge_base/
    raw_documents/
    processed_documents/
```

Add research documents in supported formats:

- Markdown (`.md`)
- Text (`.txt`)
- PDF (`.pdf`)

Place additional documents in the appropriate framework directory under `research/`, or in `knowledge_base/raw_documents/`.

Build or refresh the processed knowledge base:

```powershell
uv run nyayagpt ingest
```

This command reads the available sources, processes their content into chunks, and creates the processed chunk data used by the retrieval system.

The generated chunk file is:

```text
knowledge_base/processed_documents/chunks.jsonl
```

Run ingestion again whenever you add or modify research documents or taxonomy information.

---

## 8. Run NyāyaGPT

### A. Analyse an argument using Gemini

Run:

```powershell
uv run nyayagpt analyze "Everyone believes this medicine works, so it must work."
```

The pipeline extracts the argument, retrieves framework-specific knowledge, and requests analysis from Gemini.

### B. Analyse without the LLM

```powershell
uv run nyayagpt analyze "Everyone believes this medicine works, so it must work." --no-llm
```

This runs the non-LLM processing and retrieval pipeline without requesting Gemini analysis.

### C. Get JSON output

```powershell
uv run nyayagpt analyze "Everyone believes this medicine works, so it must work." --json
```

JSON output is useful for programmatic integration and debugging.

---

## 9. Search the Knowledge Base

You can search the indexed knowledge base independently of the complete analysis pipeline.

### Search across frameworks

```powershell
uv run nyayagpt search "fallacies in reasoning"
```

### Search within a specific framework

For Nyāya:

```powershell
uv run nyayagpt search "Savyabhicara irregular reason" --framework nyaya
```

For Aristotelian logic:

```powershell
uv run nyayagpt search "begging the question" --framework aristotelian_logic
```

For Buddhist logic:

```powershell
uv run nyayagpt search "three characteristics of a valid reason" --framework buddhist_logic
```

For modern informal logic:

```powershell
uv run nyayagpt search "appeal to popularity" --framework modern_informal_logic
```

Search results display relevant knowledge chunks and similarity scores.

**Note:** Similarity scores are retrieval-ranking signals, not probabilities that a fallacy is present.

---

## 10. Run the FastAPI Application

NyāyaGPT also exposes an HTTP API.

Start the development server:

```powershell
uv run uvicorn nyayagpt.api:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check application health |
| POST | `/analyze` | Analyse an argument |
| POST | `/knowledge/ingest` | Rebuild the knowledge base |
| GET | `/knowledge/search` | Search the knowledge base |

### Example API request

Send a POST request to:

```text
http://127.0.0.1:8000/analyze
```

JSON body:

```json
{
  "text": "Everyone believes this medicine works, so it must work.",
  "use_llm": true,
  "top_k": 5
}
```

The API returns a structured analysis response.

You can also test the endpoints directly using the Swagger interface at `/docs`.

---

## 11. Run Tests

Run the test suite:

```powershell
uv run pytest
```

For detailed test output:

```powershell
uv run pytest -v
```

The tests cover components such as:

- Argument extraction.
- Common Argument Model validation.
- Evidence-span validation.
- Taxonomy indexing.
- Nyāya knowledge retrieval.

---

## 12. Project Structure

```text
nyayagpt/
│
├── research/
│   ├── aristotle/
│   ├── nyaya/
│   ├── buddhist_logic/
│   └── modern_logic/
│
├── taxonomy/
│   └── taxonomy.json
│
├── knowledge_base/
│   ├── raw_documents/
│   └── processed_documents/
│
├── src/
│   └── nyayagpt/
│       ├── __init__.py
│       ├── extraction.py
│       ├── pipeline.py
│       ├── api.py
│       ├── cli.py
│       │
│       ├── core/
│       │   └── models.py
│       │
│       ├── knowledge/
│       │   └── store.py
│       │
│       └── llm/
│           ├── gemini.py
│           └── qwen.py
│
├── tests/
│   └── test_project.py
│
├── .env
├── .gitignore
├── pyproject.toml
└── README.md
```

### Important modules

| Module | Responsibility |
|---|---|
| `extraction.py` | Extracts statements and possible argument relationships. |
| `core/models.py` | Defines and validates the Common Argument Model. |
| `knowledge/store.py` | Loads documents, creates chunks and performs TF-IDF retrieval. |
| `llm/gemini.py` | Handles Gemini requests and framework-specific analysis. |
| `pipeline.py` | Coordinates extraction, retrieval, analysis and comparison. |
| `cli.py` | Provides command-line access. |
| `api.py` | Exposes functionality through FastAPI. |

---

## 13. Current Limitations

NyāyaGPT is an ongoing research and development project.

Current limitations include:

- Argument extraction is heuristic-based and does not yet reliably understand complex arguments.
- TF-IDF retrieval primarily matches lexical patterns and may miss semantically related material.
- The research knowledge base is still growing and needs broader scholarly coverage.
- LLM-generated classifications may be incorrect or insufficiently grounded in retrieved sources.
- Framework-specific outputs require further validation against primary philosophical texts and expert-reviewed examples.
- Some analyses may return insufficient information or require manual review.
- Document, image and audio input are not currently part of the initial interface.

The system should not be treated as an authoritative philosophical judgement engine.

---

## 14. Future Improvements

Planned areas of development include:

- Improved argument mining and premise-conclusion extraction.
- Semantic retrieval using embedding models.
- More comprehensive, source-grounded philosophical knowledge bases.
- Better evidence attribution and citation tracking.
- Evaluation datasets for each philosophical framework.
- Improved uncertainty estimation and abstention.
- Support for PDF, document and audio inputs.
- Cross-framework disagreement analysis.
- A user-friendly frontend.

---

## 15. Contributing

Contributions, research suggestions, bug reports and improvements are welcome.

If you would like to contribute:

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Run the tests.
5. Submit a pull request with a description of your changes.

---

## License

Add your chosen open-source license here before publishing the project for reuse. Until a license is added, do not assume that others have permission to reuse or redistribute the code.

---

**NyāyaGPT — Exploring the structure of reasoning across philosophical traditions.**