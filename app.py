from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Document Intelligence RAG", version="1.0.0")


class AskRequest(BaseModel):
    document: str
    question: str
    top_k: int = 3


class ChunkAnswer(BaseModel):
    chunk: str
    score: float


class AskResponse(BaseModel):
    answer: str
    evidence: List[ChunkAnswer]


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_document(document: str, chunk_size: int = 3) -> List[str]:
    sentences = [s.strip() for s in SENTENCE_RE.split(document) if s.strip()]
    chunks = []
    for i in range(0, len(sentences), chunk_size):
        chunks.append(" ".join(sentences[i:i + chunk_size]))
    return chunks or [document]


def extract_answer(question: str, chunks: List[str], top_k: int) -> AskResponse:
    vectorizer = TfidfVectorizer(stop_words="english")
    docs = chunks + [question]
    matrix = vectorizer.fit_transform(docs)
    chunk_matrix = matrix[:-1]
    q_vec = matrix[-1:]
    scores = cosine_similarity(q_vec, chunk_matrix).flatten()
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[:top_k]

    evidence = [ChunkAnswer(chunk=c, score=round(float(s), 4)) for c, s in ranked]
    answer = " ".join(c for c, _ in ranked)
    return AskResponse(answer=answer[:1200], evidence=evidence)


@app.get("/")
def root() -> dict:
    return {"message": "Document Intelligence RAG API is running."}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    chunks = chunk_document(payload.document)
    return extract_answer(payload.question, chunks, payload.top_k)
