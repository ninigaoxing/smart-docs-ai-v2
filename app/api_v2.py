"""升级版 API：混合检索与主问答。旧接口保持不变。

- ``POST /v2/search``：BM25 + Qdrant dense → RRF → 重排，返回命中片段；
- ``POST /v2/answer``：在检索结果上调用 ``app.rag.answer``（DeepSeek 主 / Ollama 降级）。

Qdrant 或嵌入不可用时自动退化为 BM25-only，保证接口仍能返回结果。
"""

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import document_store

from .config import get_settings
from .rag.answer import generate_answer
from .rag.bm25 import BM25Index
from .rag.chunking import chunk_pages
from .rag.embedding import embed_query
from .rag.hybrid import bm25_items, dense_items, reciprocal_rank_fusion
from .rag.rerank import rerank_llm
from .rag.vector_store import make_client, search_dense

router = APIRouter(prefix="/v2", tags=["v2"])

INSUFFICIENT = "未能根据检索片段生成带页码的回答。"


class SearchRequest(BaseModel):
    question: str
    limit: int = 5


class AnswerRequest(BaseModel):
    question: str
    limit: int = 5


def load_library_chunks():
    """把文档库切成带来源信息的片段，供 BM25 与融合使用。"""
    chunks = []
    for entry in document_store.list_documents():
        document = document_store.load_document(entry["document_id"])
        if not document:
            continue
        for chunk in chunk_pages(document["pages"]):
            chunks.append(
                {
                    **chunk,
                    "document_id": entry["document_id"],
                    "filename": document["filename"],
                }
            )
    return chunks


async def hybrid_retrieve(question, limit=5):
    settings = get_settings()
    chunks = load_library_chunks()
    if not chunks:
        return []

    bm25_ranked = bm25_items(BM25Index(chunks).search(question, limit=30))

    dense_ranked = []
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            vector = await embed_query(question, settings=settings, client=client)
        qdrant = make_client(settings)
        points = search_dense(
            qdrant, settings.qdrant_collection, vector, limit=30
        )
        dense_ranked = dense_items(points)
    except Exception:
        # Qdrant / 嵌入不可用时退化为 BM25-only。
        dense_ranked = []

    fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], limit=20)
    reranked = await rerank_llm(question, fused, settings=settings)
    return reranked[:limit]


@router.post("/search")
async def search(request: SearchRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    matches = await hybrid_retrieve(question, limit=max(1, min(request.limit, 20)))
    return {"mode": "hybrid", "matches": matches}


@router.post("/answer")
async def answer(request: AnswerRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    matches = await hybrid_retrieve(question, limit=max(1, min(request.limit, 20)))
    if not matches:
        return {
            "answer": INSUFFICIENT,
            "citations": [],
            "model_used": None,
            "fallback_used": False,
            "sources": [],
        }

    settings = get_settings()
    multi_document = len({match["document_id"] for match in matches}) > 1
    if multi_document:
        for match in matches:
            match["citation_key"] = f"d{match['document_id']}p{match['page']}"

    result = await generate_answer(
        question, matches, multi_document=multi_document, settings=settings
    )
    result["sources"] = [
        {
            "document_id": match["document_id"],
            "filename": match["filename"],
            "page": match["page"],
        }
        for match in matches
    ]
    return result
