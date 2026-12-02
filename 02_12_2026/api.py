from __future__ import annotations

import os
import secrets

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from citation_pipeline import CitationRAG, NoRelevantResults

app = FastAPI(title="Citation-grounded RAG", version="1.0.0")
rag = CitationRAG()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=4, ge=1, le=10)


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    configured = os.environ.get("RAG_API_KEY")
    if not configured:
        raise HTTPException(status_code=503, detail="API key protection is not configured; set RAG_API_KEY.")
    if not x_api_key or not secrets.compare_digest(x_api_key, configured):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.post("/ask", dependencies=[Depends(require_api_key)])
def ask(body: AskRequest) -> dict:
    try:
        return rag.answer(body.question, body.k)
    except NoRelevantResults as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
