"""对比 legacy / dense / bm25 / hybrid 四种检索。

前提：已跑过 ``scripts/reindex.py``，且 Qdrant 服务已启动。

用法：
    python scripts/compare_retrieval.py --query "退货期限是多少？"
    python scripts/compare_retrieval.py --query "Refund" --limit 3
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

import document_store  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.rag.bm25 import BM25Index  # noqa: E402
from app.rag.chunking import chunk_pages  # noqa: E402
from app.rag.embedding import embed_query  # noqa: E402
from app.rag.hybrid import bm25_items, dense_items, reciprocal_rank_fusion  # noqa: E402
from app.rag.rerank import rerank  # noqa: E402
from app.rag.vector_store import make_client, search_dense  # noqa: E402


def load_all_chunks():
    """把全部文档切成带来源信息的片段，供 BM25 与 legacy 使用。"""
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


def legacy_search(chunks, query, limit):
    from main import search_chunks

    matches = search_chunks(chunks, query, False, [""] * len(chunks))
    return [
        {
            "page": match["page"],
            "text": match["text"],
            "filename": match.get("filename"),
            "score": match.get("count", 0),
        }
        for match in matches[:limit]
    ]


def print_results(title, results):
    print(f"\n== {title} ==")
    if not results:
        print("  （无结果）")
        return
    for position, item in enumerate(results, start=1):
        text = " ".join((item.get("text") or "").split())[:80]
        print(
            f"  {position}. {item.get('filename')} p{item.get('page')} "
            f"[{item.get('score')}] {text}"
        )


async def run(query, limit):
    settings = get_settings()
    chunks = load_all_chunks()
    print(f"查询：{query}")
    print(f"候选片段：{len(chunks)}")

    timings = {}

    started = time.perf_counter()
    legacy = legacy_search(chunks, query, limit)
    timings["legacy"] = time.perf_counter() - started
    print_results("legacy（关键词子串）", legacy)

    async with httpx.AsyncClient() as http:
        started = time.perf_counter()
        vector = await embed_query(query, settings=settings, client=http)
        client = make_client(settings)
        points = search_dense(client, settings.qdrant_collection, vector, limit=30)
        timings["dense"] = time.perf_counter() - started
    dense_ranked = dense_items(points)
    print_results("dense（Qdrant 向量）", [
        {
            "page": item["page"],
            "text": item["text"],
            "filename": item.get("filename"),
            "score": round(item["dense_score"], 4),
        }
        for item in dense_ranked[:limit]
    ])

    index = BM25Index(chunks)
    started = time.perf_counter()
    hits = index.search(query, limit=30)
    timings["bm25"] = time.perf_counter() - started
    bm25_ranked = bm25_items(hits)
    print_results("bm25（jieba）", [
        {
            "page": item["page"],
            "text": item["text"],
            "filename": item.get("filename"),
            "score": round(item["bm25_score"], 4),
        }
        for item in bm25_ranked[:limit]
    ])

    fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], limit=20)
    reranked = rerank(query, fused, mode=settings.rerank_mode)
    print_results(
        f"hybrid（RRF + rerank={settings.rerank_mode}）",
        [
            {
                "page": item["page"],
                "text": item["text"],
                "filename": item.get("filename"),
                "score": round(item["rrf_score"], 4),
            }
            for item in reranked[:limit]
        ],
    )

    print("\n耗时（秒）：", {key: round(value, 3) for key, value in timings.items()})


def main():
    parser = argparse.ArgumentParser(description="对比四种检索模式。")
    parser.add_argument("--query", required=True, help="检索问题")
    parser.add_argument("--limit", type=int, default=5, help="每种模式展示前几条")
    args = parser.parse_args()
    asyncio.run(run(args.query, args.limit))


if __name__ == "__main__":
    main()
