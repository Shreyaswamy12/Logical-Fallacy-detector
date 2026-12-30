
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nyayagpt.pipeline import NyayaGPT


app = FastAPI(
    title="NyayaGPT",
    description=(
        "Cross-framework philosophical argument analysis "
        "using CAM, RAG and Qwen."
    ),
    version="0.2.0",
)

system = NyayaGPT()


class AnalyzeRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=20000,
    )

    use_llm: bool = True

    top_k: int = Field(
        default=4,
        ge=1,
        le=8,
    )


@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "NyayaGPT",
    }


@app.post("/analyze")
def analyze(request: AnalyzeRequest):

    try:

        return system.analyze(
            text=request.text,
            use_llm=request.use_llm,
            top_k=request.top_k,
        )

    except (ValueError, TypeError) as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )


@app.post("/knowledge/ingest")
def ingest():

    try:

        return system.knowledge.ingest()

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


@app.get("/knowledge/search")
def search(
    q: str,
    framework: str | None = None,
    top_k: int = 5,
):

    if not q.strip():

        raise HTTPException(
            status_code=422,
            detail="Search query cannot be empty.",
        )

    if top_k < 1 or top_k > 10:

        raise HTTPException(
            status_code=422,
            detail="top_k must be between 1 and 10.",
        )

    results = system.knowledge.search(
        query=q,
        framework=framework,
        top_k=top_k,
    )

    return {
        "query": q,
        "framework": framework,
        "results": results,
    }
