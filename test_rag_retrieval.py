"""Stage 1 检索层回归测试：不依赖 Qdrant 服务端和 Ollama。"""

import unittest
from unittest.mock import patch

from app.config import get_settings
from app.rag.bm25 import BM25Index, tokenize
from app.rag.chunking import chunk_digest, chunk_pages
from app.rag.hybrid import bm25_items, dense_items, reciprocal_rank_fusion
from app.rag.rerank import rerank
from app.rag.vector_store import (
    ensure_collection,
    make_client,
    make_point,
    point_id,
    search_dense,
    upsert_points,
)


def make_chunk(page, text, chunk_index, document_id=1, filename="demo.pdf"):
    return {
        "page": page,
        "text": text,
        "chunk_index": chunk_index,
        "document_id": document_id,
        "filename": filename,
    }


def unit_vector(index, dimensions):
    """构造第 index 维为 1、其余为 0 的单位向量。"""
    vector = [0.0] * dimensions
    vector[index] = 1.0
    return vector


class ChunkingTests(unittest.TestCase):
    def test_chunk_pages_keeps_pages_and_skips_blank(self):
        pages = [
            {"page": 1, "text": "a" * 300},
            {"page": 2, "text": "   "},
            {"page": 3, "text": "b" * 600},
        ]
        chunks = chunk_pages(pages)
        self.assertEqual([chunk["chunk_index"] for chunk in chunks], [0, 1, 2])
        self.assertEqual([chunk["page"] for chunk in chunks], [1, 3, 3])
        self.assertEqual(len(chunks[0]["text"]), 300)
        self.assertEqual(len(chunks[1]["text"]), 500)
        self.assertEqual(len(chunks[2]["text"]), 180)

    def test_chunk_digest_is_stable(self):
        self.assertEqual(chunk_digest("同一段"), chunk_digest("同一段"))
        self.assertNotEqual(chunk_digest("同一段"), chunk_digest("另一段"))


class Bm25Tests(unittest.TestCase):
    def test_tokenize_uses_jieba_for_chinese(self):
        tokens = tokenize("退货期限是七天")
        self.assertTrue(tokens)
        self.assertIn("退货", tokens)

    def test_bm25_ranks_matching_chunk_first(self):
        # 语料太小（N=2）时 rank_bm25 的 IDF 会为 0，这里用 4 个片段模拟真实规模。
        chunks = [
            make_chunk(1, "退货期限是签收后七天", 0),
            make_chunk(2, "发货时间是三个工作日", 1),
            make_chunk(3, "会员价格是每月三十元", 2),
            make_chunk(4, "客服电话是工作时间人工服务", 3),
        ]
        hits = BM25Index(chunks).search("退货期限")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["chunk"]["page"], 1)

    def test_bm25_falls_back_to_character_bigrams(self):
        with patch("app.rag.bm25.JIEBA_AVAILABLE", False):
            self.assertEqual(tokenize("退款政策"), ["退款", "款政", "政策"])


class RrfTests(unittest.TestCase):
    def test_rrf_merges_overlapping_ids(self):
        ranking_a = [{"id": "x"}, {"id": "y"}]
        ranking_b = [{"id": "y"}, {"id": "z"}]
        merged = reciprocal_rank_fusion([ranking_a, ranking_b])
        self.assertEqual(merged[0]["id"], "y")
        self.assertEqual({item["id"] for item in merged}, {"x", "y", "z"})

    def test_rrf_limit_and_score(self):
        merged = reciprocal_rank_fusion([[{"id": "a"}, {"id": "b"}]], k=59, limit=1)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["rrf_score"], 1.0 / (59 + 0 + 1))


class VectorStoreTests(unittest.TestCase):
    def test_point_id_is_stable_and_sensitive_to_content(self):
        self.assertEqual(point_id(1, 0, "abc"), point_id(1, 0, "abc"))
        self.assertNotEqual(point_id(1, 0, "abc"), point_id(1, 1, "abc"))
        self.assertNotEqual(point_id(1, 0, "abc"), point_id(1, 0, "abd"))

    def test_memory_collection_upsert_and_search(self):
        settings = get_settings()
        dimensions = settings.embedding_dim
        client = make_client(settings, location=":memory:")
        ensure_collection(client, settings)
        info = client.get_collection(settings.qdrant_collection)
        self.assertEqual(info.config.params.vectors.size, dimensions)

        first = make_chunk(1, "退货期限", 0)
        second = make_chunk(2, "发货时间", 1)
        upsert_points(
            client,
            settings.qdrant_collection,
            [
                make_point(1, "demo.pdf", first, unit_vector(0, dimensions)),
                make_point(1, "demo.pdf", second, unit_vector(1, dimensions)),
            ],
        )
        query = unit_vector(0, dimensions)
        hits = search_dense(client, settings.qdrant_collection, query, limit=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].payload["text"], "退货期限")

    def test_upsert_is_idempotent(self):
        settings = get_settings()
        client = make_client(settings, location=":memory:")
        ensure_collection(client, settings)
        chunk = make_chunk(1, "重复内容", 0)
        point = make_point(1, "demo.pdf", chunk, [0.1] * settings.embedding_dim)
        upsert_points(client, settings.qdrant_collection, [point])
        upsert_points(client, settings.qdrant_collection, [point])
        count = client.count(collection_name=settings.qdrant_collection).count
        self.assertEqual(count, 1)


class RerankTests(unittest.TestCase):
    def test_none_and_llm_passthrough(self):
        candidates = [{"id": "a"}, {"id": "b"}]
        self.assertEqual(rerank("q", candidates, mode="none"), candidates)
        self.assertEqual(rerank("q", candidates, mode="llm"), candidates)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            rerank("q", [], mode="bogus")


class HybridTests(unittest.TestCase):
    def test_hybrid_fusion_prefers_chunk_found_by_both(self):
        settings = get_settings()
        dimensions = settings.embedding_dim
        chunks = [
            make_chunk(1, "退货期限是签收后七天", 0),
            make_chunk(2, "发货时间是三个工作日", 1),
            make_chunk(3, "会员价格是每月三十元", 2),
            make_chunk(4, "客服电话是工作时间人工服务", 3),
        ]
        client = make_client(settings, location=":memory:")
        ensure_collection(client, settings)
        upsert_points(
            client,
            settings.qdrant_collection,
            [
                make_point(1, "demo.pdf", chunk, unit_vector(chunk["chunk_index"], dimensions))
                for chunk in chunks
            ],
        )

        query = unit_vector(0, dimensions)
        dense_ranked = dense_items(
            search_dense(client, settings.qdrant_collection, query, limit=5)
        )
        bm25_ranked = bm25_items(BM25Index(chunks).search("退货期限", limit=5))
        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked])

        self.assertTrue(fused)
        self.assertEqual(fused[0]["page"], 1)
        self.assertEqual(fused[0]["text"], "退货期限是签收后七天")


class ApiV2Tests(unittest.IsolatedAsyncioTestCase):
    async def test_v2_routes_are_registered(self):
        from httpx import ASGITransport, AsyncClient

        from main import app

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            schema = (await client.get("/openapi.json")).json()
        paths = set(schema["paths"])
        self.assertIn("/v2/search", paths)
        self.assertIn("/v2/answer", paths)


if __name__ == "__main__":
    unittest.main()
