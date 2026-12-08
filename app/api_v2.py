"""升级版 API：混合检索与主问答。旧接口保持不变。

- ``POST /v2/search``：BM25 + Qdrant dense → RRF → 重排，返回命中片段；
- ``POST /v2/answer``：在检索结果上调用 ``app.rag.answer``（DeepSeek 主 / Ollama 降级）。

Qdrant 或嵌入不可用时自动退化为 BM25-only，保证接口仍能返回结果。
"""

import os
from pathlib import Path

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


# 文档库片段与 BM25 索引缓存：按 SQLite 文件 mtime/大小失效，避免每次请求重建。
_CACHE = {"key": None, "chunks": [], "index": None}

# 复用 HTTP / Qdrant 客户端：Windows 上每次新建都要加载证书与连接配置，
# 实测分别约 1 秒和 0.8 秒，是请求慢的主因。
_HTTP_CLIENT = None
_QDRANT_CLIENT = {"url": None, "client": None}


def _get_http_client():
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None:
        _HTTP_CLIENT = httpx.AsyncClient(timeout=60)
    return _HTTP_CLIENT


def _get_qdrant_client(settings):
    if _QDRANT_CLIENT["client"] is None or _QDRANT_CLIENT["url"] != settings.qdrant_url:
        _QDRANT_CLIENT["client"] = make_client(settings)
        _QDRANT_CLIENT["url"] = settings.qdrant_url
    return _QDRANT_CLIENT["client"]


def _database_signature():
    path = Path(
        os.getenv("SMARTDOCS_DATABASE_PATH") or document_store.DEFAULT_DATABASE
    )
    try:
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return (str(path), None, None)


def load_library_index():
    """返回 (片段列表, BM25 索引)；文档库不变时复用缓存。"""
    signature = _database_signature()
    if _CACHE["key"] == signature:
        return _CACHE["chunks"], _CACHE["index"]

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
    index = BM25Index(chunks) if chunks else None
    _CACHE.update(key=signature, chunks=chunks, index=index)
    return chunks, index


async def hybrid_retrieve(question, limit=5):
    settings = get_settings()
    chunks, index = load_library_index()
    if not chunks:
        return []

    bm25_ranked = (
        bm25_items(index.search(question, limit=30)) if index is not None else []
    )

    dense_ranked = []
    try:
        vector = await embed_query(
            question, settings=settings, client=_get_http_client()
        )
        points = search_dense(
            _get_qdrant_client(settings),
            settings.qdrant_collection,
            vector,
            limit=30,
        )
        dense_ranked = dense_items(points)
    except Exception:
        # Qdrant / 嵌入不可用时退化为 BM25-only。
        dense_ranked = []

    fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], limit=20)
    # 尊重 SMARTDOCS_RERANK_MODE：none 时跳过额外的 LLM 调用。
    if settings.rerank_mode == "llm":
        fused = await rerank_llm(question, fused, settings=settings)
    return fused[:limit]


@router.post("/search")
async def search(request: SearchRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    matches = await hybrid_retrieve(question, limit=max(1, min(request.limit, 20)))
    return {"mode": "hybrid", "matches": matches}


def _resolve_citations(citations, matches, multi_document):
    """把模型返回的引用键映射回 {document_id, filename, page}。"""
    by_key = {}
    for match in matches:
        key = match.get("citation_key") if multi_document else match["page"]
        by_key[key] = match
    resolved = []
    seen = set()
    for key in citations:
        match = by_key.get(key)
        if not match:
            continue
        ident = (match["document_id"], match["page"])
        if ident in seen:
            continue
        seen.add(ident)
        resolved.append(
            {
                "document_id": match["document_id"],
                "filename": match["filename"],
                "page": match["page"],
            }
        )
    return resolved


def _load_cited_pages(cited):
    """取引用页的完整正文，供工作台展开核对。"""
    pages = []
    for item in cited:
        document = document_store.load_document(item["document_id"])
        if not document:
            continue
        text = next(
            (page["text"] for page in document["pages"] if page["page"] == item["page"]),
            "",
        )
        pages.append({**item, "text": text})
    return pages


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
            "matches": [],
            "pages": [],
            "model_used": None,
            "fallback_used": False,
        }

    settings = get_settings()
    multi_document = len({match["document_id"] for match in matches}) > 1
    if multi_document:
        for match in matches:
            match["citation_key"] = f"d{match['document_id']}p{match['page']}"

    result = await generate_answer(
        question, matches, multi_document=multi_document, settings=settings
    )
    cited = _resolve_citations(result["citations"], matches, multi_document)
    result["citations"] = cited
    result["matches"] = [
        {
            "document_id": match["document_id"],
            "filename": match["filename"],
            "page": match["page"],
            "text": match["text"],
        }
        for match in matches
    ]
    result["pages"] = _load_cited_pages(cited)
    return result
